# SPDX-License-Identifier: Apache-2.0
"""Load a four-request 4096-token seed onto one TP8 mesh.

A long pool reserves capacity for the requested context. Only the prompt suffix
is populated, ending at the midpoint of each sequence's physical range. The
device appends accepted nodes in the following pages.
"""

import hashlib
import json
from math import prod
from pathlib import Path

import torch

from .model_config import ModelConfig

CONFIG = Path(__file__).resolve().parents[1] / "config"
MLA = Path(__file__).resolve().parent / "kernels" / "mla"
RATIOS = {2: 2, 8: 2, 14: 2, 20: 1}


def _pages(tensor):
    """Read the actual DRAM page size. L1 and sharded accessors are not interchangeable."""
    import ttnn as tt

    args = list(tt.TensorAccessorArgs(tensor).get_compile_time_args())
    if len(args) != 2 or args[0] != 2:
        raise ValueError(f"Expected interleaved DRAM, got accessor {args}")
    shape = tuple(tensor.shape)
    if tensor.layout == tt.TILE_LAYOUT:
        count = prod(shape[:-2]) * ((shape[-1] + 31) // 32) * ((shape[-2] + 31) // 32)
    else:
        count = prod(shape[:-1])
    return count, args


def _launch(file, tensors, args, page_size, runtime):
    import ttnn as tt

    grid = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(7, 7))])
    rt = tt.RuntimeArgs()
    for core in range(64):
        rt[core % 8][core // 8] = runtime(core)
    op = tt.KernelDescriptor(
        kernel_source=str(MLA / file),
        core_ranges=grid,
        config=tt.WriterConfigDescriptor(),
        compile_time_args=args,
        runtime_args=rt,
    )
    fmt = tt.CBFormatDescriptor(buffer_index=0, data_format=tt.uint32, page_size=page_size)
    buf = tt.CBDescriptor(core_ranges=grid, total_size=page_size, format_descriptors=[fmt])
    tt.generic_op(tensors, tt.ProgramDescriptor(kernels=[op], cbs=[buf], semaphores=[]))


def clear_pages(tensor):
    """Queue an on-device zero fill of one interleaved DRAM tensor."""
    count, args = _pages(tensor)
    per_core = (count + 63) // 64
    address = tensor.buffer_address()

    def runtime(core):
        return [address, min(core * per_core, count), min((core + 1) * per_core, count)]

    _launch("clear_pages.cpp", [tensor, tensor], [args[1], *args], args[1], runtime)


def copy_pages(linear, pool, offset, count, padded=False, pull=False):
    """Scatter logical pages to the pool. Set pull to read the same range for auditing."""
    source_pages, args = _pages(linear)
    pool_pages, target = _pages(pool)
    last = offset + count - 1
    if padded:
        raise ValueError("This KV pool uses all 12 banks")
    if args != target or offset < 0 or count < 1 or count > source_pages or last >= pool_pages:
        raise ValueError(f"Invalid KV page interval {offset}..{last}")
    row = [linear.buffer_address(), pool.buffer_address(), args[1], offset, count, int(padded), int(pull)]
    _launch("copy_pages.cpp", [linear, pool], args, args[1], lambda core: [*row, core])


def _encode_kv(x):
    """Pack 32 x 512 vectors into 16 native BFP4_B tiles per 9216-byte page."""
    if x.ndim != 2 or x.shape[1] != 512 or x.shape[0] % 32:
        raise ValueError("Expected 32-token blocks of 512-wide vectors")
    # Group face rows before quantization so exponents and nibbles share tile order.
    tiles = x.float().reshape(-1, 2, 16, 16, 2, 16).permute(0, 3, 1, 4, 2, 5).reshape(-1, 64, 16)
    magnitude = tiles.abs()
    maximum = magnitude.amax(-1, True)
    exponent = (maximum.view(torch.int32) >> 23) & 255
    unit = torch.exp2((exponent - 129).float())
    bump = (maximum / unit).round() >= 8
    exponent = (exponent + bump).clamp_max(255)
    unit = torch.where(bump, unit * 2, unit)
    mantissa = (magnitude / unit).round().clamp(0, 7).byte()
    sign = ((tiles < 0) & (mantissa > 0)).byte() << 3
    code = sign | mantissa
    packed = code[..., ::2] | (code[..., 1::2] << 4)
    raw = torch.cat((exponent.byte().squeeze(-1), packed.flatten(1)), 1)
    return raw.view(torch.int32).reshape(1, -1, 2304)


def _index_tiles(values, column):
    # A summary can start in the middle of a 32-row tile. Other rows are empty.
    left = column % 32
    blocks = (left + len(values) + 31) // 32
    rows = torch.zeros(blocks * 32, 128)
    rows[left : left + len(values)] = values
    return rows.reshape(blocks, 32, 4, 32).permute(0, 2, 3, 1).reshape(1, -1, 32).contiguous()


def _load_seed(root, rank):
    config = json.loads((CONFIG / "model_config.json").read_text())
    path = Path(root).joinpath(*config["assets"]["seed_parts"])
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != config["assets"]["seed_sha256"][rank]:
        raise ValueError(f"Prompt seed checksum mismatch on rank {rank}")
    seed = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if (
        seed["rank"] != rank
        or set(seed["win"]) != set(range(40))
        or set(seed["keys"]) != set(RATIOS)
        or set(seed["comp"]) != set(RATIOS)
    ):
        raise ValueError("Invalid local prompt seed")
    return seed


class KVCache:
    """Bind the initialized host prefix to preallocated, trace-stable TTNN buffers."""

    eos = 1

    def __init__(self, d, rank, cluster_root, ctx, buffers):
        import ttnn as tt

        from .mesh import dist

        self.d, self.buffers = d, buffers
        self.capacity = ModelConfig.load(ctx).capacity
        self.seed = _load_seed(cluster_root, rank)
        self.replicate = tt.ReplicateTensorToMesh(d)
        self.shard = tt.ShardTensorToMesh(d, dim=0)
        self.prompt_ids = torch.empty(32, 4096, dtype=torch.long)
        self.anchors = torch.empty(32, dtype=torch.long)
        if rank == 0:
            self.prompt_ids.copy_(self.seed["ids"])
            # Only the root token initializes the online trajectory.
            self.anchors.copy_(self.seed["output"][:, 0])
        dist.broadcast(self.prompt_ids, src=0)
        dist.broadcast(self.anchors, src=0)
        prefix = CONFIG / "prefix" / f"{rank}.bf16"
        shape = (3, 4, 128, 512)
        if prefix.stat().st_size != 2 * prod(shape):
            raise ValueError(f"Incomplete draft ring {prefix}")
        self.prefix = torch.from_file(str(prefix), shared=False, size=prod(shape), dtype=torch.bfloat16).reshape(shape)

    def _copy(self, name, host, shard=False):
        import ttnn as tt

        dest = self.buffers[name]
        expected = list(dest.shape)
        if shard:
            expected[0] *= 8
        if list(host.shape) != expected:
            raise ValueError(f"Wrong host shape for {name}: {list(host.shape)}, expected {expected}")
        pin = tt.from_torch(
            host.contiguous(), dtype=dest.dtype, layout=dest.layout, mesh_mapper=self.shard if shard else self.replicate
        )
        self._pins.append(pin)
        tt.copy_host_to_device_tensor(pin, dest)

    def _long(self, i, ratio):
        import ttnn as tt

        base = f"index.layers.{i}."
        for name in ("kv_bfp4", "k_bfp8", "l0_c", "l0_r", "l1_c", "l1_r"):
            clear_pages(self.buffers[base + name])

        def upload(name, data, offset):
            dest = self.buffers[base + name]
            tile = tt.from_torch(data, dtype=dest.dtype, layout=dest.layout, mesh_mapper=self.replicate, device=self.d)
            try:
                count, _ = _pages(tile)
                copy_pages(tile, dest, offset, count)
            finally:
                tt.deallocate(tile)

        def keys(name, data, column):
            upload(name, _index_tiles(data, column), (column // 32) * 4)

        count = 4096 // ratio
        stride = self.capacity // (8 * ratio)
        for seq in range(4):
            start = seq * stride + stride // 2 - count
            upload("kv_bfp4", _encode_kv(self.seed["comp"][i][seq, :count]), start // 32)
            k = self.seed["keys"][i][seq, :count].float()
            keys("k_bfp8", k, start)
            for level, size in ((0, 1024), (1, 32)):
                groups = k.reshape(-1, size, 128)
                low, high = groups.amin(1), groups.amax(1)
                keys(f"l{level}_c", (high + low) * 0.5, start // size)
                keys(f"l{level}_r", (high - low) * 0.5, start // size)

    def _control(self):
        for name in ("positions", "chip_pos"):
            self._copy(name, torch.full((1, 1, 8), 4096, dtype=torch.int32))
        for name in ("compact_win", "compact_c1", "compact_c2", "draft.attn.pos"):
            clear_pages(self.buffers[name])
        for name in ("draft.tap_src_dev", "draft.attn.row_ids"):
            self._copy(name, torch.full(tuple(self.buffers[name].shape), -1, dtype=torch.int32))
        if self.capacity > 4096:
            clear_pages(self.buffers["store.raw"])
            stride = self.capacity // 8
            first = torch.arange(4, dtype=torch.int32) * stride + stride // 2 - 4096
            candidates = first[:, None] // 32 + torch.arange(512, dtype=torch.int32)
            self._copy("index.cand_ids", candidates[None])

    @torch.inference_mode()
    def reset(self):
        """Restore all four live rows outside the timed trace and discard stale pages."""
        import ttnn as tt

        self._pins = []
        for i in range(40):
            ring = torch.zeros(4, 136, 512, dtype=torch.bfloat16)
            ring[:, torch.arange(3968, 4096) % 136] = self.seed["win"][i][:4]
            self._copy(f"rows.{i}.win", ring)
        for i, ratio in RATIOS.items():
            n = 4096 // ratio
            cap = 4224 // ratio
            compressed = torch.zeros(4, cap, 512, dtype=torch.bfloat16)
            compressed[:, :n] = self.seed["comp"][i][:4]
            self._copy(f"rows.{i}.comp", compressed)
            clear_pages(self.buffers[f"store.stage.{i}"])
            if ratio == 2:
                clear_pages(self.buffers[f"rows.{i}.prev"])
            if self.capacity > 4096:
                self._long(i, ratio)
            else:
                # The two chip groups each own one copy of the same four requests.
                keys = torch.zeros(8, cap, 128, dtype=torch.bfloat16)
                keys[:, :n] = self.seed["keys"][i][:4].repeat(2, 1, 1)
                tiles = keys.view(8, -1, 32, 4, 32).permute(0, 1, 4, 3, 2).reshape_as(keys)
                self._copy(f"rows.{i}.keys", tiles, shard=True)
        for i, history in enumerate(self.prefix):
            ring = torch.zeros(8, 128, 512, dtype=torch.bfloat16)
            ring[:4] = history
            self._copy(f"draft.attn.rows.{i}.ring", ring)
        self._control()
        tt.synchronize_device(self.d)
        self._pins.clear()
