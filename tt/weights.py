# SPDX-License-Identifier: Apache-2.0
"""Load TP8 weights from safetensors and a host's 96 prepacked Target experts.

Opaque BFP4 tiles travel as 144 little-endian uint32 words. Target W13 and W2
use all twelve banks. Each burst is physically contiguous in its bank.
"""

import ctypes
import json
import math
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

if __package__ == "tt":
    from reference.reference_model import Checkpoint, _frequencies, _rotate
else:
    from ..reference.reference_model import Checkpoint, _frequencies, _rotate


def _build_packer(root):
    include = Path(root) / "tt-metal" / "tt_metal"
    source = Path(__file__).parent / "kernels" / "host"
    with tempfile.TemporaryDirectory(prefix="dsv41-weights-") as directory:
        path = Path(directory) / "pack.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-march=native",
                "-fPIC",
                "-shared",
                "-fopenmp",
                f"-I{include}",
                f"-I{include / 'api'}",
                source / "clip.cpp",
                source / "pack.cpp",
                "-o",
                path,
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(path))
    lib.pack_mtp.argtypes = [ctypes.c_void_p] * 4
    lib.pack_mtp.restype = None
    lib.clip_shared.argtypes = [ctypes.c_void_p]
    lib.clip_shared.restype = None
    return lib


def _tiled(weight):
    chips, k, n = weight.shape
    tiles = weight.reshape(chips, k // 32, 32, n // 32, 32).transpose(2, 3).flatten(1, 2)
    return tiles


def burst_pages(tiles, down):
    """Place adjacent groups of bursts across all twelve interleaved banks."""
    burst = {"w13": 6, "w2": 6}["w2" if down else "w13"]
    chips, slots, count, words = tiles.shape
    if slots != 288 or words != 144 or count != (480 if down else 960):
        raise ValueError(f"Unexpected routed tile layout {tuple(tiles.shape)}")
    if down:
        # W2 consumes [expert, core, K, column] in this order.
        tiles = tiles.view(chips, slots, 3, 40, 4, words).transpose(2, 3).contiguous()
    # [group, bank, within] -> [group, within, bank]. Last dim stays a 576 B page.
    runs = tiles.reshape(chips, -1, 12, burst, words)
    return runs.transpose(2, 3).contiguous().view(chips, 12, -1, words)


def routed_pages(directory, rank, layer, kind):
    """Map the local packed Target file, dropping two unused groups per chip."""
    path = Path(directory) / f"{layer:02d}.{kind}"
    info = json.loads(path.with_suffix(".json").read_text())
    if (info["rank"], info["layer"]) != (rank, layer):
        raise ValueError(f"Incorrect rank or layer for {path}")
    count = {"w13": 960, "w2": 480}[kind]
    words = 8 * 336 * count * 144
    if path.stat().st_size != words * 4:
        raise ValueError(f"Incorrect file length for {path}")
    flat = torch.from_file(str(path), shared=False, size=words, dtype=torch.int32)
    return burst_pages(flat.view(8, 336, count, 144)[:, :288], down=kind == "w2")


def _matrix_shape(k):
    return (5120, 2304) if k == 2 else (2304, 5120)


def _shared(src, k):
    data = src.weight(f"ffn.shared_experts.w{k}").bfloat16()
    if data.shape != _matrix_shape(k):
        raise ValueError("Invalid shared expert dimensions")
    return data.contiguous()


def _draft_experts(lib, src, rank):
    """Pack 32 local routed experts plus the shared expert, three slices each."""
    params = []
    for expert in range(32 * rank, 32 * (rank + 1)):
        for k in (1, 3, 2):
            key = f"ffn.experts.{expert}.w{k}"
            data, scale = src.raw(key + ".weight"), src.raw(key + ".scale")
            rows, cols = _matrix_shape(k)
            if data.shape != (rows, cols // 2) or scale.shape != (rows, cols // 32):
                raise ValueError(f"Bad FP4 block dimensions for {key}")
            if data.dtype != torch.uint8 or scale.dtype != torch.uint8:
                raise ValueError(f"Expected E2M1 data and E8M0 scales for {key}")
            params.extend((data, scale))
    shared = [_shared(src, k) for k in (1, 3, 2)]

    def pointers(items):
        return (ctypes.c_void_p * len(items))(*(x.data_ptr() for x in items))

    up, down = [torch.empty(8, 99 * count, 144, dtype=torch.int32) for count in (960, 480)]
    lib.pack_mtp(pointers(params), pointers(shared), up.data_ptr(), down.data_ptr())
    return up, down


def _split_mhc(matrix):
    """Interleave a BFP8 high term and its FP32 residual per 32x32 function tile."""
    tiles = torch.zeros(8, 4, 20, 32, 32, dtype=torch.float32)
    tiles[..., :24] = matrix.view(24, 4, 8, 20, 32).permute(2, 1, 3, 4, 0)
    rows = tiles.view(-1, 16)
    maximum = rows.abs().amax(dim=1, keepdim=True)
    scale = torch.exp2(maximum.clamp_min(2**-126).log2().floor() - 6)
    scale = torch.where((maximum / scale).round() >= 128, scale * 2, scale)
    quantized = (rows / scale).round().clamp(-127, 127) * scale
    high = torch.where(maximum == 0, 0.0, quantized).view_as(tiles)
    return torch.stack((high, tiles - high), dim=3).reshape(8, 160, 32, 32)


class Device:
    """Permanent tensors and host-side embeddings for one TP8 rank."""

    @torch.inference_mode()
    def __init__(self, d, rank, cluster_root, model_dir, draft="ctrl"):
        import ttnn as tt

        if rank not in range(4) or draft not in ("ctrl", "sweet"):
            raise ValueError("Invalid rank or draft")
        self.d, self.rank, self.draft = d, rank, draft
        self.tt = tt
        self.shard = tt.ShardTensorToMesh(d, dim=0)
        self.replicate = tt.ReplicateTensorToMesh(d)
        self.root = Path(cluster_root)
        config = Path(__file__).resolve().parents[1] / "config" / "model_config.json"
        assets = json.loads(config.read_text())["assets"]
        self.checkpoint_fallback = self.root.joinpath(*assets["checkpoint_fallback_parts"])
        self.packed = self.root / "full41" / "packed"
        self.model_dir = Path(model_dir)
        self.packer = _build_packer(cluster_root)
        self.weights, self.tables, self.controls = {}, {}, {}
        self.rows = []
        self.embed = Checkpoint(self.model_dir, 2, fallback_dir=self.checkpoint_fallback).raw("embed.weight")
        self._target()
        self._engram()
        self._draft()
        self._constants()
        tt.synchronize_device(d)

    def _put(self, name, data, dtype, *, replicated=False, row=False):
        if name in self.weights:
            raise ValueError(f"Duplicate weight {name}")
        tt = self.tt
        value = tt.from_torch(
            data.contiguous(),
            dtype=dtype,
            device=self.d,
            layout=tt.ROW_MAJOR_LAYOUT if row else tt.TILE_LAYOUT,
            mesh_mapper=self.replicate if replicated else self.shard,
        )
        self.weights[name] = value
        return value

    def _projection(self, name, data, explicit_tiles):
        matrix = data.bfloat16()
        self._put(name, _tiled(matrix) if explicit_tiles else matrix, self.tt.bfloat8_b)

    def _attention(self, prefix, src, *, draft=False):
        bf = self.tt.bfloat16
        qkv = torch.cat((src.weight("attn.wq_a"), src.weight("attn.wkv")))
        self._projection(prefix + "qkv", qkv.reshape(8, 224, 5120).transpose(1, 2), True)
        self._projection(
            prefix + "qb",
            src.weight("attn.wq_b").view(8, 4096, 1280).transpose(1, 2),
            True,
        )
        self._projection(prefix + "oa", src.weight("attn.wo_a").view(8, 1024, 4096).transpose(1, 2), not draft)
        self._projection(prefix + "ob", src.weight("attn.wo_b").T.reshape(8, 1024, 5120), True)
        self._put(prefix + "qn", src.raw("attn.q_norm.weight").view(1, 1, -1), bf, replicated=True)
        self._put(prefix + "kn", src.raw("attn.kv_norm.weight").view(1, 1, -1), bf, replicated=True)
        sink = src.raw("attn.attn_sink").view(8, 1, 8)
        if draft:
            mask = torch.zeros(8, 4, 64, 160)
            mask[..., 134:] = -1e9
            mask[..., 133] = sink.repeat(1, 4, 8)
            self._put(prefix + "mask", mask.flatten(0, 1), self.tt.float32)
        else:
            columns = torch.full((8, 32, 8, 32), -1e9)
            columns[..., 0] = sink
            self._put(prefix + "sink", columns.flatten(0, 1), self.tt.float32)

    def _index(self, prefix, src, i):
        bf = self.tt.bfloat16
        if i in (2, 8, 14, 20):
            kv = src.raw("attn.compressor.wkv.weight")
            if i < 20:
                kv = torch.cat((kv, src.raw("attn.compressor.wgate.weight")))
            self._put(prefix + "compressor", kv.T.reshape(5120, 8, -1).transpose(0, 1), bf)
            self._put(prefix + "cn", src.raw("attn.compressor.norm.weight").view(1, 1, -1), bf, replicated=True)
            self._put(prefix + "wk", src.raw("attn.indexer.wk.weight").T[None], bf, replicated=True)
            self._put(prefix + "ink", src.raw("attn.indexer.k_norm.weight").view(1, 1, -1), bf, replicated=True)
        if i in (2, 8, 14, 20, 24, 28, 32, 36):
            query = src.weight("attn.indexer.wq_b").T.reshape(1280, 8, -1)
            self._put(prefix + "iq", query.transpose(0, 1).bfloat16(), bf)
            self._put(prefix + "iw", src.raw("attn.indexer.weights_proj.weight").T[None], bf, replicated=True)

    def _moe(self, prefix, src, layer):
        tt = self.tt
        row = SimpleNamespace()
        for kind in ("w13", "w2"):
            pages = routed_pages(self.packed, self.rank, layer, kind)
            weight = self._put(prefix + kind, pages.view(torch.uint32), tt.uint32, row=True)
            setattr(row, kind, weight)
            tt.synchronize_device(self.d)
            del pages
        for k in (1, 3, 2):
            matrix = _shared(src, k).T
            local = matrix.reshape(8, 288, 5120) if k == 2 else matrix.reshape(5120, 8, 288).transpose(0, 1)
            local = local.contiguous()
            self.packer.clip_shared(local.data_ptr())
            self._put(prefix + f"shared.w{k}", _tiled(local), tt.bfloat4_b)
        gate = (src.weight("ffn.gate").T / 8).bfloat16().reshape(2, 2560, 384)
        self._put(prefix + "gate", gate, tt.bfloat16, replicated=True)
        bias = src.raw("ffn.gate.bias").float()
        shifted = (bias - (math.floor(bias.min().item()) - 1)) / 4
        codes = (shifted * 2**20).round().int().view(1, 8, 48)
        self._put(prefix + "bias", codes, tt.uint32, replicated=True, row=True)
        self.rows.append(row)

    def _mhc(self, name, stages, head):
        norms, functions, controls = [], [], []
        for src in stages:
            for block in ("attn", "ffn"):
                norms.append(src.weight(block + "_norm").reshape(8, 640))
                key = "hc_" + block
                functions.append(_split_mhc(src.raw(key + "_fn")))
                args = torch.cat((src.raw(key + "_base"), src.raw(key + "_scale")))
                controls.append(args.view(torch.uint32).tolist())
        norms.append(head.weight("norm").reshape(8, 640))
        self._put(name + ".norm", torch.stack(norms, 1), self.tt.float32, row=True)
        self._put(name + ".fn", torch.cat(functions, 1), self.tt.bfloat8_b)
        self.controls[name] = controls

    def _target(self):
        def layers():
            for i in range(40):
                src = Checkpoint(self.model_dir, i + 3, f"layers.{i}.", fallback_dir=self.checkpoint_fallback)
                prefix = f"layers.{i}."
                self._moe(prefix, src, i)
                self._attention(prefix, src)
                self._index(prefix, src, i)
                yield src

        head = Checkpoint(self.model_dir, 43, fallback_dir=self.checkpoint_fallback)
        self._mhc("mhc", layers(), head)
        self._projection("head", head.raw("head.weight").view(8, 16160, 5120).transpose(1, 2), False)
        for layer in (37, 38, 39):
            self._put(f"tap.{layer}", torch.zeros(8, 1, 32, 640, dtype=torch.bfloat16), self.tt.bfloat16, row=True)

    def _engram(self):
        for j, layer in enumerate((1, 14)):
            src = Checkpoint(
                self.model_dir, 47 + j, f"layers.{layer}.engram.", fallback_dir=self.checkpoint_fallback
            )
            self.tables[layer] = (src.raw("embed.weight").view(torch.uint8), src.raw("embed.scale"))
            qk = src.raw("q_weight").float() * src.raw("k_weight").float()
            self._put(f"engram.{layer}.qk", qk.view(4, 8, 640).transpose(0, 1).unsqueeze(2), self.tt.float32, row=True)
            # Keep each chip's key[4] and value slices together for the local merge.
            w = src.weight("wkv").view(5, 8, 640, 6144).permute(1, 0, 2, 3).reshape(8, 3200, 6144)
            self._projection(f"engram.{layer}.wkv", w.transpose(1, 2), True)
            del w

    def _draft(self):
        tt = self.tt
        stages = [
            Checkpoint(self.model_dir, 44 + i, f"mtp.{i}.", fallback_dir=self.checkpoint_fallback)
            for i in range(3)
        ]
        self._mhc("draft.mhc", stages, stages[-1])
        main = stages[0].weight("main_proj").reshape(8, 640, 3, 8, 640)
        # tap_cat is gathered chip-first, with three consecutive taps per chip.
        self._projection("draft.main", main.permute(0, 1, 3, 2, 4).reshape(8, 640, 15360).transpose(1, 2), False)
        del main
        self._put("draft.norm", stages[0].raw("main_norm.weight").view(1, 1, -1), tt.bfloat16, replicated=True)
        history = torch.cat([s.weight("attn.wkv") for s in stages])
        self._projection("draft.history", history.view(8, 192, 5120).transpose(1, 2), False)
        for i, src in enumerate(stages):
            prefix = f"draft.layers.{i}."
            self._attention(prefix, src, draft=True)
            self._put(prefix + "gate", src.weight("ffn.gate").T[None], tt.bfloat16, replicated=True)
            bias = src.raw("ffn.gate.bias").view(1, 1, 128).expand(1, 32, 128)
            self._put(prefix + "bias", bias, tt.float32, replicated=True)
            for name, tiles in zip(("w13", "w2"), _draft_experts(self.packer, src, self.rank)):
                self._put(prefix + name, tiles, tt.uint32, row=True)
                tt.synchronize_device(self.d)
                del tiles
        embedding = stages[-1].raw("markov_head.embed.weight")
        # Each Markov slot consumes the full embedding for four locally resolved IDs.
        self._put("draft.local_embedding", embedding[None], tt.bfloat16, row=True, replicated=True)
        bias = stages[-1].raw("markov_head.head.weight").reshape(8, 16160, 256)
        self._put("draft.markov", bias.transpose(1, 2), tt.bfloat16)

    def _constants(self):
        tt = self.tt
        chip = torch.arange(8, dtype=torch.int32)
        self._put("chip_id", chip[:, None, None].expand(8, 1, 8), tt.uint32, row=True)
        self._put("router.expert_base", (self.rank * 96 + chip * 12)[:, None].repeat(1, 8), tt.uint32, row=True)
        live = torch.tensor([255] * 4 + [0] * 4, dtype=torch.int32)
        self._put("router.enabled", live.view(1, 1, 8), tt.uint32, row=True, replicated=True)
        grid = (torch.arange(4096, dtype=torch.float64) / 256 - 5) * 8
        lut = (torch.nn.functional.softplus(grid).sqrt() * 2**22).round().clamp_min(1).int()
        self._put("router.lut", lut.reshape(1, 1, 4096).repeat(1, 12, 1), tt.uint32, row=True, replicated=True)
        perm = torch.arange(32, dtype=torch.int32).repeat(2).view(1, 1, 64)
        self._put("draft.permutation", perm, tt.uint32, row=True, replicated=True)
        self._put("mhc.permutation", perm, tt.int32, row=True, replicated=True)

        def ones(name, start, count):
            x = torch.zeros(1, count, 32, 32)
            for j in range(count):
                x[0, j, :, j + start] = 1
            if name == "engram":
                self._put(name + ".ones", x.bfloat16(), tt.bfloat16, replicated=True)
            else:
                self._put(name + ".ones", x, tt.bfloat8_b, replicated=True)

        ones("mhc", 24, 2)
        ones("engram", 0, 12)
        ones("attention", 0, 1)
        ones("flash", 0, 1)
        if self.draft == "sweet":
            ones("draft.flash", 0, 1)
        positions = torch.cat((torch.arange(4096, 4224), torch.tensor([0])))
        for j in (0, 1):
            phase = _frequencies(positions, bool(j))
            m = _rotate(torch.eye(64)[None].expand(129, -1, -1), phase[:, None]).bfloat16()
            self._put(f"rope.{2 * j}", m, tt.bfloat16, replicated=True)
            self._put(f"rope.{2 * j + 1}", m.transpose(1, 2), tt.bfloat16, replicated=True)
        phase = _frequencies(torch.arange(3968, 4224), False)
        for j, theta in enumerate((phase, phase.conj())):
            m = _rotate(torch.eye(64)[None].expand(256, -1, -1), theta[:, None]).bfloat16()
            self._put(f"draft.rope.{j}", m, tt.bfloat16, replicated=True)
