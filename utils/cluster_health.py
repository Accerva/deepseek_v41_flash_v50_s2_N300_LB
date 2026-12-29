# SPDX-License-Identifier: Apache-2.0
"""Inspect four LoudBoxes over SSH. Warm reset is an explicit, idle-only operation."""

import argparse
import ast
import json
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from ipaddress import IPv4Address
from pathlib import Path

HOSTS = Path(__file__).resolve().parents[1] / "config" / "hosts"
PEERS = [[str(IPv4Address(ip)) for ip in line.split()] for line in HOSTS.read_text().splitlines()]
if len(PEERS) != 4 or any(len(row) != 2 for row in PEERS) or len({ip for row in PEERS for ip in row}) != 8:
    raise ValueError(f"Expected four distinct management and MPI address pairs in {HOSTS}")


def remote(rank, command):
    addr, lan = PEERS[rank]
    line = "set -eu; hostname -I; " + command
    out = subprocess.check_output(
        ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", f"eswin@{addr}", line],
        text=True,
        timeout=110,
    )
    ips, answer = out.split("\n", 1)
    if not {addr, lan} <= set(ips.split()):
        raise RuntimeError(f"Rank {rank} identity mismatch on {ips}")
    return answer.strip()


def parallel(fn):
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(fn, range(4)))


def refs():
    def read(rank):
        value = remote(rank, "cat /sys/module/es/refcnt")
        if not value.isdigit():
            raise ValueError(f"Rank {rank} returned a non-numeric refcount {value!r}")
        return int(value)

    return parallel(read)


def require_idle():
    values = refs()
    if any(values):
        raise RuntimeError(f"Device holders detected on {values}")
    return values


@contextmanager
def exclusive():
    remote(0, "mkdir -p .cache/dsv41; mkdir .cache/dsv41/busy")
    try:
        yield
    finally:
        remote(0, "rmdir .cache/dsv41/busy")


def on_host(rank, script):
    command = "timeout -k 10 45 python3 -B -c " + shlex.quote(script)
    raw = remote(rank, command)
    for line in reversed(raw.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(f"Missing status from rank {rank}")


PORT_SCAN = """
from pathlib import Path
import es_umd
import json

module = Path("/sys/module/es")
if int((module / "refcnt").read_text()) != 0:
    raise RuntimeError("Device busy before topology discovery")
mesh, devices = es_umd.TopologyDiscovery.discover()
ids = [mesh.get_chip_unique_ids()[chip] for chip in range(8)]
ports = []
for chip in range(4):
    device = devices[chip]
    desc = device.get_soc_descriptor()
    active = mesh.get_active_eth_channels(chip)
    for channel in (0, 1, 6, 7):
        row = dict(chip=chip, channel=channel, active=channel in active)
        ports.append(row)
        if row["active"]:
            core, = desc.get_eth_cores_for_channels({channel}, es_umd.CoordSystem.TRANSLATED)
            read = lambda addr: device.noc_read32(core.x, core.y, addr)
            row.update(train=read(0x1104), error=read(0x1440),
                       peer=read(0x1FE0) + (read(0x1FE4) << 32), remote_channel=read(0x1FF0))
data = dict(ids=ids, ports=ports, errors=str(mesh.get_health_errors()))
print("RESULT", json.dumps(data))
"""


def ports():
    before = require_idle()
    hosts = parallel(lambda rank: on_host(rank, PORT_SCAN))
    after = require_idle()
    links = {}
    devices = {uid: rank for rank, host in enumerate(hosts) for uid in host["ids"]}
    counts = [[0] * 4 for _ in hosts]
    for host in hosts:
        errors = ast.literal_eval(host["errors"])
        if any(errors.values()):
            raise RuntimeError(f"Discovery errors on {host['ids']}: {errors}")
        for row in host["ports"]:
            if row["active"] and row["train"] == 1 and row["error"] == 0:
                local = host["ids"][row["chip"]], row["channel"]
                links[local] = row["peer"], row["remote_channel"]
    for src, dst in links.items():
        if links.get(dst) == src and src[0] != dst[0]:
            counts[devices[src[0]]][devices[dst[0]]] += 1
    # Each box has eight local endpoints and 2, 4, 2 channels to its XOR peers.
    expected = [[(8, 2, 4, 2)[rank ^ peer] for peer in range(4)] for rank in range(4)]
    return dict(
        before=before,
        after=after,
        hosts=hosts,
        reciprocal=sum(map(sum, counts)),
        channels=counts,
        ok=counts == expected and len(devices) == 32,
    )


def recover():
    """Schedule the four hosts for the same reset epoch after verifying all are idle."""
    require_idle()
    check = "test -e /dev/es/3; command -v fuser >/dev/null; if fuser /dev/es/[0-9]* 2>/dev/null; then exit 1; fi; date +%s.%N"
    clocks = parallel(lambda rank: float(remote(rank, check)))
    if max(clocks) - min(clocks) >= 4 or abs(time.time() - max(clocks)) >= 4:
        raise RuntimeError(f"Cannot schedule synchronized recovery with host clocks {clocks}")
    epoch = max(clocks) + 19
    print(f"Coordinated warm reset scheduled for {epoch}", file=sys.stderr, flush=True)
    source = f"""
from pathlib import Path
import es_umd
import json
import subprocess
import time

delay = {epoch} - time.time()
if not 0 < delay < 23:
    raise RuntimeError("Missed reset deadline")
time.sleep(delay)
if int(Path("/sys/module/es/refcnt").read_text()) or subprocess.run("fuser /dev/es/[0-9]*", shell=True).returncode != 1:
    raise RuntimeError("Device holder detected. Aborting reset.")
print("RESULT", json.dumps(bool(es_umd.WarmReset.warm_reset([0, 1, 2, 3]))))
"""
    results = parallel(lambda rank: on_host(rank, source))
    if not all(results):
        raise RuntimeError(f"Warm reset incomplete {results}")
    time.sleep(15)
    return dict(reset=results, **ports())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refs", action="store_true", help="Check all four refcounts (default)")
    mode.add_argument("--ports", action="store_true", help="Verify 64 reciprocal Ethernet endpoints while idle")
    mode.add_argument("--recover", action="store_true", help="Warm reset all four idle hosts, then verify all links")
    args = parser.parse_args()
    if args.recover or args.ports:
        with exclusive():
            report = recover() if args.recover else ports()
    else:
        values = refs()
        report = dict(refcnt=values, ok=not any(values))
    report.update(hosts_config=PEERS, utc=datetime.now(timezone.utc).isoformat())
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
