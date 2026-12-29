# SPDX-License-Identifier: Apache-2.0
"""One Open MPI process per LoudBox and one 2×4 Wormhole mesh per process."""

import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import ttnn as tt

CONFIG = Path(__file__).resolve().parents[1] / "config"
RANK = int(os.environ.get("OMPI_COMM_WORLD_RANK", "0"))
WORLD_SIZE = 4


def open_mesh():
    if int(os.environ["OMPI_COMM_WORLD_SIZE"]) != WORLD_SIZE or int(os.environ["TT_MESH_ID"]) != RANK:
        raise RuntimeError("Expected a single MPI process on each of four distinct hosts")
    torch.set_grad_enabled(False)
    master = (CONFIG / "hosts").read_text().splitlines()[0].split()[1]
    os.environ["TT_MESH_GRAPH_DESC_PATH"] = str(CONFIG / "mesh.textproto")
    os.environ["GLOO_SOCKET_IFNAME"] = "eno1"
    dist.init_process_group(
        "gloo", init_method=f"tcp://{master}:29741", rank=RANK, world_size=WORLD_SIZE, timeout=timedelta(seconds=600)
    )
    tt.init_distributed_context()
    tt.distributed_context_barrier()
    tt.set_fabric_config(tt.FabricConfig.FABRIC_2D)
    return tt.open_mesh_device(mesh_shape=tt.MeshShape(2, 4), trace_region_size=40 << 20, num_command_queues=1)


def finish(d):
    try:
        dist.barrier()
        tt.close_mesh_device(d)
    finally:
        dist.destroy_process_group()


def gather(value):
    rows = [None] * WORLD_SIZE
    dist.all_gather_object(rows, value)
    return rows


def log(*args):
    if RANK == 0:
        print(*args, flush=True)


def save(name, data):
    """Atomically publish completed rank-zero artifacts in the launch directory."""
    if RANK == 0:
        root = Path(os.environ["DSV41_OUTPUT"])
        path = root / f"{name}.json"
        temp = path.with_suffix(".tmp")
        with temp.open("w") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temp.replace(path)
