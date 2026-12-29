# SPDX-License-Identifier: Apache-2.0
"""Read-only asset preflight, packed expert audit and resident fault advisory."""

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from importlib.util import find_spec
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "config"
L6_W13_SHA256 = (
    "e73875691a086e9807b7894dcf4e7e650b5518f462d36efcfe65f4c5bd9fee93",
    "3f8e146a7d6d83871b4f81432d5b79f896235f6830e403c34c124d36cbd2249a",
    "97e12d73dda067d8d1ce59d04fe3797de5fdc486516c6bc051048694d5efa501",
    "6480b3cc22bc298015ec29fa0ac8919ace936e564f4d93fd1a2544acc2488817",
)
ADVISORY = {
    "rank": 2,
    "host": "100.79.63.1",
    "chip": 2,
    "layer": 6,
    "tensor": "w13",
    "expert": 85,
    "slot": 64,
    "source_tile": 204,
    "lane": 1,
    "page": 67249,
    "byte": 455,
    "file_offset": 407096519,
    "expected": "0x9f",
    "observed": "0x60",
    "status": "Resident byte mismatch observed. Physical cause undetermined.",
}


def packed_record(directory, rank, layer):
    meta = json.loads((directory / f"{layer:02}.json").read_text())
    if (meta["rank"], meta["layer"]) != (rank, layer):
        raise ValueError(f"Incorrect packed rank or layer for rank {rank}, layer {layer}")
    if layer == 6 and meta[".w13"]["sha256"] != L6_W13_SHA256[rank]:
        raise ValueError(f"Unexpected L6 W13 digest in rank {rank} metadata")
    return meta


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def audit_layer(directory, rank, layer, checksum=True):
    """Check all declared pages, including the 48 spare slots."""
    meta = packed_record(directory, rank, layer)
    result = {}
    for kind, pages in (("w13", 960), ("w2", 480)):
        path = directory / f"{layer:02}.{kind}"
        size = path.stat().st_size
        recorded = meta[path.suffix]["sha256"]
        if size != 8 * 336 * pages * 576 or len(bytes.fromhex(recorded)) != 32:
            raise ValueError(f"Invalid size or SHA-256 metadata for {path}")
        if checksum:
            sha = _sha(path)
            if sha != recorded:
                raise ValueError(f"SHA-256 mismatch for {path} (got {sha}, expected {recorded})")
            result[kind] = sha
    return result


def resolve_shard(directory, number, fallback_dir=None):
    """Only fall back on absence. Never mask a damaged or unreadable primary shard."""
    name = f"model-{number:05d}-of-00048.safetensors"
    primary = Path(directory) / name
    if fallback_dir is not None:
        try:
            primary.stat()
        except FileNotFoundError:
            return Path(fallback_dir) / name
    return primary


def _check_shard(path):
    """Require the complete checkpoint file, including the last tensor's payload."""
    with path.open("rb") as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        if not 0 < size < 128 << 20:
            raise ValueError(f"Invalid safetensors header at {path}")
        header = json.loads(stream.read(size))
    expected = 8 + size + max(item["data_offsets"][1] for key, item in header.items() if key != "__metadata__")
    if path.stat().st_size != expected:
        raise ValueError(f"Expected {expected} bytes in {path}")


def preflight(root, rank):
    """Collect all missing assets on one host. No TTNN import or device initialization."""
    assets = json.loads((CONFIG / "model_config.json").read_text())["assets"]
    model = Path(assets["model"])
    fallback = root.joinpath(*assets["checkpoint_fallback_parts"])
    packed = root / "full41" / "packed"
    seed = root.joinpath(*assets["seed_parts"])
    errors = []
    missing = []
    for path in (
        Path(os.environ["PYTHONPATH"].split(":")[-1]) / "ttnn/build/lib/lb4_s2.so",
        root / "tt-metal/tt_metal/impl/data_format/bfp_simd.hpp",
        root / "opt/mpi/openmpi-5.0.8.data/data/bin/mpirun",
    ):
        if not path.is_file() or not os.access(path, os.R_OK):
            errors.append(f"Unreadable {path}")
    if not shutil.which("g++"):
        errors.append("g++ is unavailable")
    for package in ("ttnn", "torch", "numpy"):
        if find_spec(package) is None:
            errors.append(f"Missing Python package {package}")
    if len(list((Path(os.environ["PYTHONPATH"].split(":")[-1]) / "ttnn.libs").glob("libmpi-*.so.40.*"))) != 1:
        errors.append("Expected one TTNN Open MPI runtime library")
    checksums = {seed: assets["seed_sha256"][rank], CONFIG / "token_map.u32": assets["token_map_sha256"]}
    if rank == 0:
        checksums[model / "tokenizer.json"] = assets["tokenizer_sha256"]
    for path, digest in checksums.items():
        try:
            if _sha(path) != digest:
                errors.append(f"Checksum mismatch for {path}")
        except OSError as error:
            errors.append(str(error))
    valid = 0
    for layer in range(40):
        try:
            audit_layer(packed, rank, layer, checksum=False)
            valid += 1
        except (OSError, KeyError, ValueError, TypeError) as error:
            errors.append(str(error))
    # Shard 1 contains the visual encoder. The text path needs all the others.
    primary_shards = fallback_shards = 0
    for number in range(2, 49):
        try:
            path = resolve_shard(model, number, fallback)
            _check_shard(path)
            if path.parent == model:
                primary_shards += 1
            else:
                fallback_shards += 1
        except FileNotFoundError:
            missing.append(number)
        except (OSError, KeyError, IndexError, ValueError, TypeError, struct.error) as error:
            errors.append(f"Shard {number}: {error}")
    return dict(
        rank=rank,
        model=str(model),
        primary_shards=primary_shards,
        fallback_shards=fallback_shards,
        missing_shards=missing,
        packed_layers=valid,
        errors=errors,
        ok=not (missing or errors),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", choices=range(4), type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--advisory", action="store_true")
    mode.add_argument("--all-layers", action="store_true")
    mode.add_argument("--layer", type=int, choices=range(40), default=6)
    mode.add_argument("--preflight", action="store_true", help="Check all files without reading full expert packs")
    args = parser.parse_args()
    if args.advisory:
        print(json.dumps(ADVISORY, indent=2))
        return 0
    root = Path(os.environ.get("DSV41_CLUSTER_ROOT", "~/lb4-v41")).expanduser()
    packed = root / "full41" / "packed"
    if args.preflight:
        if args.rank is None:
            parser.error("--preflight requires --rank")
        report = preflight(root, args.rank)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    rank = args.rank if args.rank is not None else json.loads((packed / "06.json").read_text())["rank"]
    if rank not in range(4):
        raise ValueError("Invalid host rank")
    for layer in range(40) if args.all_layers else [args.layer]:
        print(json.dumps(dict(rank=rank, layer=layer, **audit_layer(packed, rank, layer))), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
