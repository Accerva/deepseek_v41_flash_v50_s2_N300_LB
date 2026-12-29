# SPDX-License-Identifier: Apache-2.0
"""CPU text reference for the 1214 checkpoint and the held-input logits gate.

Run from the demo directory with "python -m reference.reference_model --help".
Only checkpoint data is read. No distributed initialization or TTNN dependency.
"""

import argparse
import json
import math
import mmap
import struct
from pathlib import Path

import torch
import torch.nn.functional as F

MODEL = Path("/data/models/DeepSeek-V4.1-Flash-1214")
DTYPES = {
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "I8": torch.uint8,
    "F8_E8M0": torch.uint8,
}


class Checkpoint:
    """Map one safetensors shard. Decode only the rows or experts used by this call."""

    def __init__(self, directory, number, prefix="", fallback_dir=None):
        if __package__ == "reference":
            from utils.weight_audit import resolve_shard
        else:
            from ..utils.weight_audit import resolve_shard

        path = resolve_shard(directory, number, fallback_dir)
        with path.open("rb") as stream:
            (size,) = struct.unpack("<Q", stream.read(8))
            if not 0 < size < 128 << 20:
                raise ValueError(f"Bad tensor header in {path}")
            header = json.loads(stream.read(size))
            self.storage = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)
        self.start = size + 8
        self.tensors = {
            key[len(prefix) :]: desc for key, desc in header.items() if key != "__metadata__" and key.startswith(prefix)
        }
        if not self.tensors or self.start + max(v["data_offsets"][1] for v in self.tensors.values()) > len(
            self.storage
        ):
            raise ValueError(f"Missing checkpoint data in {path}")

    def raw(self, name):
        desc = self.tensors[name]
        lo, hi = desc["data_offsets"]
        data = torch.frombuffer(self.storage, dtype=torch.uint8, count=hi - lo, offset=self.start + lo)
        return data.view(DTYPES[desc["dtype"]]).reshape(desc["shape"])

    def weight(self, name):
        data = self.raw(name + ".weight")
        if name + ".scale" not in self.tensors:
            return data.float()
        scale = torch.exp2(self.raw(name + ".scale").float() - 127)
        if data.dtype == torch.uint8:
            # E2M1 experts use the low nibble first and one scale per 32 weights.
            levels = torch.tensor(
                [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
            )
            codes = torch.stack((data & 15, data >> 4), -1)
            blocks = levels[codes.long()].reshape(len(data), -1, 32)
            return (blocks * scale[..., None]).flatten(1)
        if data.dtype != torch.float8_e4m3fn:
            raise ValueError(f"Unsupported scaled weight {name}")
        blocks = data.float().reshape(scale.size(0), 32, scale.size(1), 32)
        return (blocks * scale[:, None, :, None]).reshape_as(data)


def _bf(x):
    return x.bfloat16().float()


def _fp8(x):
    blocks = _bf(x).reshape(-1, 32)
    scale = (blocks.abs().amax(1, True).clamp_min(1e-4) / 448).log2().ceil().exp2()
    rounded = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return _bf(rounded.float() * scale).reshape_as(x)


def _fp4(x, group):
    blocks = _bf(x).reshape(-1, group)
    scale = blocks.abs().amax(1, True) / 6
    if group == 16:
        scale = scale.clamp_min(2**-9).to(torch.float8_e4m3fn).float()
    else:
        scale = scale.clamp_min(2**-126).log2().ceil().exp2()
    a = blocks.abs() / scale
    # E2M1 midpoint ties round to the even code.
    code = (a > 0.25).float() + (a >= 0.75) + (a > 1.25) + (a >= 1.75)
    q = code * 0.5 + (a > 2.5) + (a >= 3.5) + (a > 5) * 2
    return _bf(q.copysign(blocks) * scale).reshape_as(x)


def _frequencies(positions, compressed):
    k = torch.arange(32, dtype=torch.float32)
    if compressed:

        def cutoff(rotations):
            return 32 * math.log(65536 / (rotations * 2 * math.pi)) / math.log(160000)

        low, high = math.floor(cutoff(32)), math.ceil(cutoff(1))
        ramp = 1 - ((k - low) / (high - low)).clamp(0, 1)
        omega = 1 / (160000 ** (k / 32))
        omega = omega / 16 * (1 - ramp) + omega * ramp
    else:
        omega = 10000 ** (-k / 32)
    angles = positions[:, None] * omega
    return torch.polar(torch.ones_like(angles), angles)


def _rotate(x, phase):
    pairs = torch.view_as_complex(x[..., -64:].contiguous().unflatten(-1, (32, 2)))
    xy = torch.view_as_real(pairs * phase).flatten(-2)
    return torch.cat((x[..., :-64], _bf(xy)), -1)


def _norm(x, weight):
    return _bf(x * torch.rsqrt(x.square().mean(-1, True) + 1e-20) * weight)


def _mix(x, src, block):
    h = x.flatten(1)
    z = F.linear(h, src.raw(block + "_fn")) * torch.rsqrt(h.square().mean(-1, True) + 1e-20)
    base, scale = src.raw(block + "_base"), src.raw(block + "_scale")
    pre = (z[:, :4] * scale[0] + base[:4]).sigmoid() + 1e-6
    post = 2 * (z[:, 4:8] * scale[1] + base[4:8]).sigmoid()
    matrix = (z[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4).softmax(-1) + 1e-6
    for i in range(20):
        if i:
            matrix = matrix / (matrix.sum(-1, True) + 1e-6)
        matrix = matrix / (matrix.sum(1, True) + 1e-6)
    return pre, post, matrix


def _engram(x, src, indices):
    bytes_ = src.raw("embed.weight").view(torch.uint8)[indices]
    table = bytes_.view(torch.float8_e4m3fn).float().reshape(len(x), 24, 8, 32)
    scale = torch.exp2(src.raw("embed.scale")[indices].float() - 127)
    z = (table * scale[..., None]).flatten(1)
    kv = _bf(F.linear(_fp8(z), src.weight("wkv")))
    key = kv[:, :-5120].reshape_as(x)
    factors = src.raw("q_weight").float() * src.raw("k_weight").float()
    dot = (x * factors * key).sum(-1)
    dot = dot * torch.rsqrt(x.square().mean(-1) + 1e-20) * torch.rsqrt(key.square().mean(-1) + 1e-20)
    dot = dot / math.sqrt(5120)
    gate = dot.abs().clamp_min(1e-6).sqrt().copysign(dot).sigmoid()
    return _bf(x + gate[..., None] * kv[:, None, -5120:])


def _moe(x, src):
    scores = F.softplus(F.linear(x, src.weight("ffn.gate"))).sqrt()
    choices = (scores + src.raw("ffn.gate.bias")).topk(6).indices
    selected = scores.gather(1, choices)
    weights = selected / selected.sum(1, True) * 1.5

    def expert(inputs, name, gain=1):
        up = _bf(F.linear(inputs, src.weight(name + ".w1")))
        gate = _bf(F.linear(inputs, src.weight(name + ".w3")))
        activation = F.silu(up.clamp(max=10)) * gate.clamp(-10, 10) * gain
        return _bf(F.linear(_fp8(activation), src.weight(name + ".w2")))

    h = _fp8(x)
    output = expert(h, "ffn.shared_experts")
    for number in choices.unique().tolist():
        rows, slot = torch.where(choices == number)
        output[rows] += expert(h[rows], f"ffn.experts.{number}", weights[rows, slot, None])
    return _bf(output)


def _attention(layer, x, src, positions, phase, cache):
    n = len(x)

    def weight(name):
        return src.weight("attn." + name)

    def project(h, name):
        return _bf(F.linear(_fp8(h), weight(name)))

    latent = _norm(project(x, "wq_a"), weight("q_norm"))
    local = _fp8(_rotate(_norm(project(x, "wkv"), weight("kv_norm")), phase))
    ratio = 0 if layer < 2 else (2 if layer < 20 else 1)
    if layer in (2, 8, 14, 20):
        z = F.linear(x, weight("compressor.wkv"))
        if ratio == 2:
            pairs = n // 2
            gates = F.linear(x, weight("compressor.wgate"))
            pair_weights = gates[: pairs * 2].reshape(pairs, 2, 512).softmax(1)
            z = (z[: pairs * 2].reshape(pairs, 2, 512) * pair_weights).sum(1)
        z = _norm(_bf(z), weight("compressor.norm"))
        keys = _norm(_bf(F.linear(z, weight("indexer.wk"))), weight("indexer.k_norm"))
        angles = phase[: len(z) * ratio : ratio]
        cache["keys"] = _fp4(_rotate(keys, angles), 32)
        cache["values"] = _fp4(_rotate(z, angles), 16)
    if layer in (2, 8, 14, 20, 24, 28, 32, 36):
        q = project(latent, "indexer.wq_b").reshape(n, 32, 128)
        q = _fp4(_rotate(q, phase[:, None]), 32)
        scale = _bf(F.linear(x, weight("indexer.weights_proj"))) / 64
        chosen = []
        for start in range(0, n, 128):
            chunk = slice(start, start + 128)
            scores = ((q[chunk] @ cache["keys"].T).relu() * scale[chunk, :, None]).sum(1)
            count = (positions[chunk, None] + 1) // ratio
            scores.masked_fill_(positions[: scores.size(1)] >= count, -torch.inf)
            ix = scores.topk(min(512, scores.size(1)), sorted=False).indices.sort(1).values
            chosen.append(torch.where(ix < count, ix, -1))
        cache["indices"] = torch.cat(chosen)
    sink = src.raw("attn.attn_sink")[None, :, None]
    query_weight = weight("wq_b")
    projection = weight("wo_a").reshape(8, 1024, 4096)
    outputs = []
    for start in range(0, n, 64):
        chunk = slice(start, start + 64)
        query = _bf(F.linear(_fp8(latent[chunk]), query_weight)).reshape(-1, 64, 512)
        query = _rotate(query, phase[chunk, None])
        window = positions[chunk, None] - torch.arange(127, -1, -1)
        kv, mask = local[window.clamp_min(0)], window >= 0
        if ratio:
            index = cache["indices"][chunk]
            kv = torch.cat((kv, cache["values"][index.clamp_min(0)]), 1)
            mask = torch.cat((mask, index >= 0), 1)
        score = (query @ kv.transpose(1, 2)) * (512**-0.5)
        score.masked_fill_(~mask[:, None, :], -torch.inf)
        probs = torch.cat((score, sink.expand(len(query), -1, -1)), 2).softmax(2)[:, :, :-1]
        z = _rotate(_bf(probs @ kv), phase[chunk, None].conj())
        first = torch.einsum("tgd,grd->tgr", _fp8(z).reshape(-1, 8, 4096), projection)
        outputs.append(_bf(first).flatten(1))
    return project(torch.cat(outputs), "wo_b")


@torch.inference_mode()
def reference_logits(token_ids, model_dir=MODEL, positions=(-1,), fallback_dir=None):
    """Run one causal sequence with original FP4/FP8 weights. Return selected [N, 129280] rows."""
    if __package__ == "reference":
        from tt.engram import EngramHash
    else:
        from ..tt.engram import EngramHash

    ids = torch.as_tensor(token_ids, dtype=torch.long, device="cpu")
    if ids.ndim != 1 or not 1 <= ids.numel() <= 4224 or ids.min() < 0 or ids.max() >= 129280:
        raise ValueError("Expected 1 to 4224 text token IDs")
    hash_rows = EngramHash.from_checkpoint(model_dir)(ids)
    time = torch.arange(len(ids))
    phases = [_frequencies(time, flag) for flag in (False, True)]
    embedding = Checkpoint(model_dir, 2, fallback_dir=fallback_dir).raw("embed.weight")[ids].float()
    x = embedding[:, None].expand(-1, 4, -1)
    pre = torch.zeros(len(ids), 4)
    pre[:, 0] = 1
    cache = {}
    for layer in range(40):
        if layer in (1, 14):
            index = int(layer == 14)
            table = Checkpoint(model_dir, 47 + index, f"layers.{layer}.engram.", fallback_dir=fallback_dir)
            x = _engram(x, table, hash_rows[:, index])
            del table
        src = Checkpoint(model_dir, layer + 3, f"layers.{layer}.", fallback_dir=fallback_dir)
        # Carry pre-mixing weights from the preceding residual operation.
        for block in ("attn", "ffn"):
            h = _norm(_bf((x * pre[..., None]).sum(1)), src.weight(block + "_norm"))
            pre, post, combine = _mix(x, src, "hc_" + block)
            if block == "attn":
                y = _attention(layer, h, src, time, phases[int(layer >= 2)], cache)
            else:
                y = _moe(h, src)
            x = _bf(post[..., None] * y[:, None] + combine.transpose(1, 2) @ x)
        if not torch.isfinite(x).all():
            raise ArithmeticError(f"Nonfinite hidden states in layer {layer}")
    head = Checkpoint(model_dir, 43, fallback_dir=fallback_dir)
    select = torch.as_tensor(positions, dtype=torch.long).flatten()
    hidden = _bf((x[select] * pre[select, :, None]).sum(1))
    return F.linear(_norm(hidden, head.weight("norm")), head.weight("head"))


@torch.inference_mode()
def frozen_quality(reference, candidate):
    """Compare matched step-12 FP32 logits from teacher-forced runs in FP64 on CPU."""
    if len(reference) != 4 or len(candidate) != 4:
        raise ValueError("All four ranks are required")
    ranks = []
    for expected, actual in zip(reference, candidate):
        x, y = (torch.as_tensor(z, device="cpu", dtype=torch.float64) for z in (expected, actual))
        if x.shape != (32, 129280) or y.shape != x.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("Expected 32 finite full-vocabulary rows per rank")
        dx, dy = x - x.mean(), y - y.mean()
        pcc = ((dx * dy).sum() / (dx.norm() * dy.norm())).item()
        first, second = x.log_softmax(-1), y.log_softmax(-1)
        kl = (first.exp() * (first - second)).sum(-1)
        if not math.isfinite(pcc) or not torch.isfinite(kl).all() or kl.min() < -1e-12:
            raise ArithmeticError("Invalid PCC or KL divergence")
        same = int((x.argmax(1) == y.argmax(1)).sum())
        ranks.append(dict(pcc=pcc, top1=same, mean_kl=kl.mean().item()))
    pcc = min(r["pcc"] for r in ranks)
    count = sum(r["top1"] for r in ranks)
    worst = min(r["top1"] for r in ranks)
    mean_kl = sum(r["mean_kl"] for r in ranks) / 4
    return dict(
        by_rank=ranks,
        min_pcc=pcc,
        top1=count,
        worst_top1=worst,
        mean_kl=mean_kl,
        passed=pcc >= 0.995 and count >= 122 and worst >= 30 and 0 <= mean_kl < 0.02,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+", type=int)
    parser.add_argument("--model-dir", type=Path, default=MODEL)
    parser.add_argument("--fallback-dir", type=Path)
    args = parser.parse_args()
    logits = reference_logits(args.ids, model_dir=args.model_dir, fallback_dir=args.fallback_dir)
    print(json.dumps({"top1": logits.argmax(-1).tolist()}))
