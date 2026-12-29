#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Serialize discovery, asset checks, launch, receipt collection and final health.
set -euo pipefail
pkg=$(cd "$(dirname "$0")/.." && pwd -P)
assets=${DSV41_CLUSTER_ROOT:-/home/eswin/lb4-v41}
out=${DSV41_OUTPUT:-$(mktemp -d "${TMPDIR:-/tmp}/dsv41-output.XXXXXXXX")}
[[ $assets =~ ^/[a-zA-Z0-9._/-]+$ && $out == /* ]]
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
[[ "$out/" != "$pkg/"* && -z $(ls -A "$out") ]]
echo "DSV41_OUTPUT=$out"
dry=0
for arg in "$@"; do if [[ $arg == --dry-run ]]; then dry=1; fi; done
hosts=()
while read -r management lan; do
    [[ $management =~ ^[0-9.]+$ && $lan =~ ^[0-9.]+$ ]]
    hosts+=("eswin@$management")
done < "$pkg/config/hosts"
[[ ${#hosts[@]} == 4 ]]
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20)
leader() { ssh "${ssh_opts[@]}" "${hosts[0]}" "$@"; }
probe() { python3 -B "$pkg/utils/cluster_health.py" --refs; }
# The same lock is held from before the first check until after the final check.
ports() {
    python3 -B - "$pkg" "$run_id" "$sha" "$1" <<'PY'
import json, sys, runpy, uuid
from datetime import datetime, timezone
from pathlib import Path
pkg, parent, digest, phase = sys.argv[1:]
health = runpy.run_path(str(Path(pkg)/"utils/cluster_health.py"))
data = dict(run_id=uuid.uuid4().hex, parent=parent, source_sha256=digest, phase=phase,
            timeout="timeout -k 10 45", hosts_config=health["PEERS"], utc=datetime.now(timezone.utc).isoformat())
try:
    data.update(health["ports"]())
    if not (data["ok"] and data["before"]==data["after"]==[0]*4 and data["reciprocal"]==64):
        raise RuntimeError("Inconsistent reciprocal links")
except Exception as exc:
    data.update(ok=False, error=str(exc))
    raise
finally:
    print(json.dumps(data,indent=2))
PY
}
# Canonical, complete source image, including a verified manifest, for every ID.
python3 -B - "$pkg" "$out" "$dry" "$@" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import gzip, hashlib, io, json, sys, tarfile, uuid
pkg,out = map(Path,sys.argv[1:3])
files = {}
for path in sorted(pkg.rglob("*")):
    if path.is_symlink(): raise ValueError(path)
    if path.is_file() and not {"__pycache__",".pytest_cache"}.intersection(path.parts):
        files[str(path.relative_to(pkg))] = path.read_bytes()
sha = lambda b: hashlib.sha256(b).hexdigest()
manifest = files["manifest.sha256"]
if manifest != "".join(f"{sha(b)}  {n}\n" for n,b in files.items() if n!="manifest.sha256").encode():
    raise ValueError("Source manifest mismatch")
with (out/"source.tar.gz").open("xb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f,mtime=0) as g, tarfile.open(fileobj=g,mode="w") as t:
    for name,b in files.items():
        h = tarfile.TarInfo(name)
        h.size = len(b)
        h.mode = 0o755 if name.endswith(".sh") else 0o644
        t.addfile(h,io.BytesIO(b))
record = dict(run_id=uuid.uuid4().hex, source_sha256=sha((out/"source.tar.gz").read_bytes()),
              manifest_sha256=sha(manifest), files=len(files), utc=datetime.now(timezone.utc).isoformat(),
              dry_run=bool(int(sys.argv[3])), argv=sys.argv[4:], probe_timeout="timeout -k 10 45",
              mpi_timeout="timeout -k 15 650")
(out/"started.json").write_text(json.dumps(record,indent=2)+"\n")
(out/"source.sha256").write_bytes(manifest)
print(json.dumps(record),flush=True)
PY
read -r run_id sha manifest count < <(python3 -B -c 'import json,sys; d=json.load(open(sys.argv[1]));print(d["run_id"],d["source_sha256"],d["manifest_sha256"],d["files"])' "$out/started.json")
stage=".cache/dsv41/packages/$sha"
result=".cache/dsv41/runs/$run_id"
module=models/demos/deepseek_v41_flash_v50_s2
locked=0
finish() {
    local rc=$?
    trap - EXIT
    if (( locked )); then
        probe > "$out/after.json" || { if (( rc == 0 )); then rc=1; fi; }
        ports after > "$out/ports_after.json" || { if (( rc == 0 )); then rc=1; fi; }
        leader 'rmdir .cache/dsv41/busy' || { if (( rc == 0 )); then rc=1; fi; }
    fi
    python3 -B - "$out" "$rc" <<'PY'
import json, sys
from pathlib import Path
from datetime import datetime,timezone
out=Path(sys.argv[1])
def value(key,field):
    try:
        return json.loads((out/f"{key}.json").read_text())[field]
    except (OSError,ValueError,KeyError):
        return None
record = json.loads((out/"started.json").read_text())
record.update(before=value("before","refcnt"),after=value("after","refcnt"),
              ports_before=value("ports_before","reciprocal"),ports_after=value("ports_after","reciprocal"),
              exit_code=int(sys.argv[2]),finished_utc=datetime.now(timezone.utc).isoformat())
(out/"health.json").write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps(record))
PY
    exit "$rc"
}
trap finish EXIT
leader 'mkdir -p .cache/dsv41; mkdir .cache/dsv41/busy'
locked=1
probe > "$out/before.json"
ports before > "$out/ports_before.json"
stage_rank() {
    local rank=$1
    ssh "${ssh_opts[@]}" "${hosts[$rank]}" "set -eu
        mkdir -p .cache/dsv41/packages .cache/dsv41/runs
        mkdir '$result'
        archive='$result/package.tar.gz'
        cat > \"\$archive\"
        echo '$sha  $result/package.tar.gz' | sha256sum --check --status
        if [ ! -d '$stage' ]; then
            mkdir -p '$result/staging/$module'
            tar -xzf \"\$archive\" -C '$result/staging/$module'
            mv '$result/staging' '$stage'
        fi
        rm \"\$archive\"
        (cd '$stage/$module'
            test -z \"\$(find . -type l -print -quit)\"
            test \"\$(find . -type f | wc -l)\" -eq '$count'
            echo '$manifest  manifest.sha256' | sha256sum --check --status
            sha256sum --quiet --strict -c manifest.sha256)
        export DSV41_CLUSTER_ROOT='$assets' DSV41_PREFLIGHT_RANK='$rank'
        exec timeout -k 10 45 /bin/bash '$stage/$module/demo/worker.sh'" < "$out/source.tar.gz" > "$out/preflight_$rank.json"
}
pids=()
for rank in 0 1 2 3; do
    stage_rank "$rank" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status || dry )); then
    cat "$out"/preflight_*.json
    exit "$status"
fi

# All hosts have identical absolute paths under the eswin home directory.
quoted=''
if (( $# )); then printf -v quoted ' %q' "$@"; fi
rc=0
leader "bash -s -- $stage $assets $result $quoted" <<'MPI' 2>&1 | tee "$out/run.log" || rc=$?
set -euo pipefail
cd "$HOME/$1"
export DSV41_CLUSTER_ROOT="$2" DSV41_OUTPUT="$HOME/$3"
shift 3
pkg="$PWD/models/demos/deepseek_v41_flash_v50_s2"
lan=$(awk '{print $2}' "$pkg/config/hosts" | paste -sd, -)
mpi="$DSV41_CLUSTER_ROOT/opt/mpi/openmpi-5.0.8.data/data"
export OPAL_PREFIX="$mpi" PATH="$mpi/bin:$PATH" LD_LIBRARY_PATH="$mpi/lib"
exec timeout -k 15 650 "$mpi/bin/mpirun" --prefix "$mpi" --host "$lan" --bind-to none \
    --prtemca oob_tcp_if_include eno1 --mca pml ob1 --mca coll basic,libnbc,self,tuned \
    --mca coll_tuned_use_dynamic_rules 1 --mca coll_tuned_barrier_algorithm 1 \
    --mca btl self,tcp --mca btl_tcp_if_include eno1 --oversubscribe -np 4 \
    -x DSV41_CLUSTER_ROOT -x DSV41_OUTPUT /bin/bash "$pkg/demo/worker.sh" "$@"
MPI

echo "$rc" > "$out/mpi_exit_code"
leader "cd '$result' && tar -czf - ./*.json" | tar -xzf - -C "$out" || { if (( rc == 0 )); then rc=1; fi; }
if [[ ! -s "$out/run.json" && $rc == 0 ]]; then rc=1; fi
exit "$rc"
