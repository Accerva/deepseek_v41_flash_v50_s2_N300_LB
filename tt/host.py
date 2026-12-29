# SPDX-License-Identifier: Apache-2.0
"""Single-CQ uploads, direct Engram gathers and TP8 receipt validation."""

import ctypes as C
import subprocess
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import ttnn as tt

from .engram import EngramHash

HOST_KERNELS = Path(__file__).resolve().parent / "kernels" / "host"
LIBC = C.CDLL(None, use_errno=True)
PTR = C.c_void_p
INT = C.c_int


def compile_host(*files):
    """Compile into a process-private directory and keep the mapped library alive."""
    with TemporaryDirectory() as work:
        obj = Path(work) / "cpu.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-shared",
                "-fPIC",
                "-pthread",
                *(str(HOST_KERNELS / source) for source in files),
                "-o",
                str(obj),
            ],
            check=True,
        )
        return C.CDLL(str(obj))


@lru_cache(maxsize=1)
def _load():
    lib = compile_host("host_direct.cpp", "tree.cpp")
    for name, args, result in (
        ("lookup", [PTR] * 8 + [C.c_int64, C.c_int64, INT, PTR, PTR], INT),
        ("pack_controls", [PTR] * 5, None),
        ("build_tree", [PTR] * 4 + [INT], INT),
        ("hash_tree", [PTR] * 8 + [INT, INT], None),
        ("match_rows", [PTR] * 3, None),
        ("start_workers", [], None),
        ("pack_draft", [PTR] * 7 + [INT] * 3, INT),
        ("decode_draft", [PTR, INT, PTR], INT),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    lib.start_workers()
    return lib


def _populate(tensors):
    """Fault in the read-only checkpoint mappings without retaining a second copy."""
    spans = []
    for tensor in tensors:
        start = tensor.data_ptr()
        end = (start + tensor.nbytes + 4095) & ~4095
        base = start & ~4095
        if LIBC.madvise(PTR(base), C.c_size_t(end - base), 0):
            raise OSError(C.get_errno(), "madvise MADV_NORMAL")
        spans.extend((addr, min(end - addr, 1 << 29)) for addr in range(base, end, 1 << 29))

    def populate(span):
        addr, size = span
        if LIBC.madvise(PTR(addr), C.c_size_t(size), 22):
            raise OSError(C.get_errno(), "madvise MADV_POPULATE_READ")

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(populate, spans))


def _fp8_blocks(x):
    blocks = x.bfloat16().float().reshape(-1, 32)
    scale = ((blocks.abs().amax(1, True).clamp_min(1e-4) / 448).log2().ceil()).exp2()
    return ((blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale).bfloat16().reshape_as(x)


def _lookup_table():
    # A finite E4M3 number rescales exactly by a smaller power of two,
    # including groups at the common minimum scale. Reject NaN encodings.
    raw = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    values = torch.exp2(torch.arange(246).float()[:, None] - 127) * raw[None]
    rounded = _fp8_blocks(values[:, :, None].expand(-1, -1, 32).contiguous())[:, :, 0]
    table = rounded.contiguous().view(torch.int16).int() & 65535
    table[:, [127, 255]] = -1
    return table


class Packet:
    """One sharded host image. The graph owns its device destination."""

    def __init__(self, tensor, shape, dtype, device_dtype, mapper):
        self.dev = tensor
        self.host = torch.zeros(shape, dtype=dtype)
        self.pin = tt.from_torch(self.host, dtype=device_dtype, layout=tt.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
        self.ptr = PTR(self.host.data_ptr())
        self.length = C.c_size_t(self.host.nbytes)
        if LIBC.mlock(self.ptr, self.length):
            raise OSError(C.get_errno(), "mlock H2D packet")

    def send(self):
        tt.copy_host_to_device_tensor(self.pin, self.dev, cq_id=0)

    def close(self):
        if self.ptr and LIBC.munlock(self.ptr, self.length):
            raise OSError(C.get_errno(), "munlock H2D packet")
        self.ptr = None


class HostIO:
    """Own the two page-locked packets and all buffers borrowed by the native workers."""

    def __init__(
        self, device, embedding, engram_hash: EngramHash, tables, prompt_ids, rank, noise, *, target_input, draft_input
    ):
        self.device, self.rank = device, rank
        self.embedding, self.hash, self.tables = embedding, engram_hash, tables
        self.noise = int(noise)
        if embedding.shape != (129280, 5120) or embedding.dtype != torch.bfloat16 or not embedding.is_contiguous():
            raise ValueError("Invalid BF16 token embedding")
        if not 0 <= self.noise < len(embedding):
            raise ValueError("Invalid Draft noise token")
        self.lib = _load()
        self.shard = tt.ShardTensorToMesh(device, dim=0)
        self.cat = tt.ConcatMeshToTensor(device, dim=0)

        self.positions = torch.full((4,), 4096, dtype=torch.long)
        self.cursor = self.positions.numpy()
        self.token_map = engram_hash.token_map.numpy()
        self.memory = torch.empty((4, 4224), dtype=torch.long)
        self.history = self.memory.numpy()
        self.prefix = engram_hash.token_map[prompt_ids[rank * 8 : rank * 8 + 4, -3:]].numpy()
        self.history[:, 4093:4096] = self.prefix

        self.ins = np.empty((4, 18), np.int32)
        self.tok = torch.empty(32, dtype=torch.int32)
        self.meta = torch.empty((32, 8), dtype=torch.int32)
        self.perm = torch.empty(64, dtype=torch.int32)
        self.request = torch.zeros(16, dtype=torch.int32)
        self.request_words = self.request.numpy()
        self.h = torch.empty((2, 32, 24), dtype=torch.long)
        self.predicted = torch.empty_like(self.h)
        self.hashes, self.forecast_hashes = self.h.numpy(), self.predicted.numpy()
        self.valid = np.empty(32, dtype=np.uint8)
        self.lookup_table = _lookup_table()
        self.tree_args = (
            self.ins.ctypes.data,
            self.tok.data_ptr(),
            self.meta.data_ptr(),
            self.perm.data_ptr(),
            len(embedding),
        )
        arrays = (engram_hash.token_map, self.memory, engram_hash.multipliers, engram_hash.primes, engram_hash.offsets)
        if not all(v.dtype == torch.long and v.is_contiguous() for v in arrays):
            raise ValueError("Invalid Engram hash layout")
        if [v.numel() for v in arrays] != [129280, 4 * 4224, 8, 48, 48]:
            raise ValueError("Invalid Engram hash dimensions")
        self.hash_args = (*(v.data_ptr() for v in (self.tok, self.meta, *arrays, self.h)), 4, 4224)
        self.match_args = (self.predicted.data_ptr(), self.h.data_ptr(), self.valid.ctypes.data)
        left, right = tables[1], tables[14]
        for (weight, scale), count in zip((left, right), engram_hash.primes.sum((1, 2)).tolist()):
            if (
                weight.numel() != count * 256
                or scale.numel() != count * 8
                or not all(v.is_contiguous() and v.dtype == torch.uint8 for v in (weight, scale))
            ):
                raise ValueError("Invalid Engram embedding tables")
        _populate((*left, *right, embedding))

        self.row_ids = torch.empty(64, dtype=torch.int32)
        self.anchor_ids = torch.empty(8, dtype=torch.int32)
        self.decoded = np.empty(24, dtype=np.int64)
        self.draft_result, self.draft_pin = self._return_buffer((8, 6, 8))
        self.receipt, self.receipt_pin = self._return_buffer((8, 1, 8))
        self.draft_words = self.draft_result.numpy()

        self.target = Packet(target_input, (8, 36, 2048), torch.bfloat16, tt.bfloat16, self.shard)
        try:
            self.draft = Packet(draft_input, (8, 6, 320), torch.int32, tt.int32, self.shard)
        except Exception:
            self.target.close()
            raise
        self.draft.host.view(torch.bfloat16)[:, :5].copy_(embedding[self.noise].reshape(8, 1, 640))
        self.draft_args = tuple(
            v.data_ptr() for v in (self.positions, embedding, self.row_ids, self.anchor_ids, self.draft.host)
        )
        self.lookup_args = (
            self.h.data_ptr(),
            self.valid.ctypes.data,
            self.target.host.data_ptr(),
            self.lookup_table.data_ptr(),
            *(v.data_ptr() for v in (*left, *right)),
            left[0].numel() // 256,
            right[0].numel() // 256,
        )
        self.controls = tuple(v.data_ptr() for v in (self.target.host, self.tok, self.meta, self.perm, self.request))
        self._pending = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engram")
        self.epoch = 0

    @contextmanager
    def inference(self):
        """Keep TTNN's native thread placement throughout capture and inference."""
        original = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            yield
        finally:
            torch.set_num_threads(original)

    def read(self, tensor):
        return tt.to_torch(tensor, mesh_composer=self.cat).as_subclass(torch.Tensor)

    def _return_buffer(self, shape):
        host = torch.zeros(shape, dtype=torch.int32)
        pin = tt.from_torch(
            host.view(torch.uint32), dtype=tt.uint32, layout=tt.ROW_MAJOR_LAYOUT, mesh_mapper=self.shard
        )
        host.copy_(torch.arange(host.numel(), dtype=torch.int32).reshape(shape) + 1)
        if not torch.equal(self.read(pin).long(), host.long()):
            raise RuntimeError("TP8 host buffer lost its zero-copy alias")
        host.zero_()
        return host, pin

    def prime(self, anchors):
        """Install valid zero-history controls before the device graph is recorded."""
        roots = anchors[self.rank * 8 : self.rank * 8 + 4].tolist()
        self._pack_draft([0, 1, 2, 3], roots)
        self.draft.send()
        self._build([0] * 4, [4096] * 4, [([], [])] * 4, [[]] * 4)
        self.meta[:, [0, 3, 7]] = 0
        self.lib.pack_controls(*self.controls)
        self.target.send()
        tt.synchronize_device(self.device)

    def _build(self, roots, positions, cache, branches):
        for s, (top, alt) in enumerate(cache):
            options = branches[s]
            chain, confidence = options[0] if options else ([], 0)
            second = options[1][0][0] if len(options) > 1 else -1
            r = self.ins[s]
            r[:7] = roots[s], positions[s], len(top), alt[0] if alt else -1, len(chain), confidence, second
            if top:
                r[7 : 7 + len(top)] = top
            if chain:
                r[12 : 12 + len(chain)] = chain
        if self.lib.build_tree(*self.tree_args):
            raise ValueError("Invalid C8 tree input")
        self.lib.hash_tree(*self.hash_args)

    def _lookup(self, early):
        rc = self.lib.lookup(*self.lookup_args, int(early), self.embedding.data_ptr(), self.tok.data_ptr())
        if rc:
            raise ValueError(f"Unrepresentable Engram code or invalid row index ({rc})")

    def prefetch(self, roots, positions, cache, branches, missing):
        """Read known ancestors concurrently with the Draft trace."""
        self.valid.fill(1)
        for s in missing:
            self.valid[4 + s :: 4] = 0
        self._pending = (roots.copy(), positions.copy(), cache.copy(), branches)
        # A nonempty missing list guarantees a Draft call. Otherwise Hybrid may skip it.
        if not missing:
            self._submit_prefetch()

    def _submit_prefetch(self):
        if self._pending is not None:
            args, self._pending = self._pending, None
            self.future = self.pool.submit(self._forecast, *args)

    def _forecast(self, *args):
        self._build(*args)
        self.forecast_hashes[:] = self.hashes
        self._lookup(True)

    def warmup(self, roots, positions, cache):
        """Exercise both lookup paths on a mixed batch before starting the timer."""
        self.prefetch(roots, positions, cache, [[]] * 4, [0, 2])
        self._submit_prefetch()
        self.future.result()
        self._lookup(False)
        payload = self.target.host[:, 11:35].reshape(2, 32, 6144)
        for layer, ref in enumerate(self._reference_rows()):
            if not torch.equal(payload[layer].view(torch.int16), ref.view(torch.int16)):
                raise RuntimeError("Host Engram lookup differs from the PyTorch reference")

    def prepare(self, roots, positions, cache, branches):
        self.future.result()
        self._build(roots, positions, cache, branches)
        self.lib.match_rows(*self.match_args)
        self.epoch += 1
        self.request_words[0] = self.epoch
        self.lib.pack_controls(*self.controls)
        self._lookup(False)
        self.target.send()

    def _pack_draft(self, rows, anchors):
        slots, ids = np.asarray(rows, np.int64), np.asarray(anchors, np.int64)
        if len(slots) != len(ids) or self.lib.pack_draft(
            slots.ctypes.data, ids.ctypes.data, *self.draft_args, len(slots), len(self.embedding), self.noise
        ):
            raise ValueError("Invalid DSpark row or anchor")

    def _trace(self, trace, output, pin, *, draft, tail=None):
        tt.execute_trace(self.device, trace, cq_id=0, blocking=False)
        ready = tt.record_event(self.device, 0)
        if draft:
            self.draft_words[:, 0, 0] = -1
            # Start Python forecast work after the upload and trace launch, overlapping device execution.
            self._submit_prefetch()
        tt.copy_device_to_host_tensor(output, pin, blocking=False)
        done = tt.record_event(self.device, 0)
        if tail is not None:
            # done fences the borrowed receipt only. All subsequent restores,
            # packet writes and traces use this same queue, after history.
            tt.execute_trace(self.device, tail, cq_id=0, blocking=False)
        # ready covers the trace only. Retain the separate completion fence for the borrowed D2H buffer.
        tt.event_synchronize(ready)
        tt.event_synchronize(done)

    def propose(self, model, rows, anchors):
        self._pack_draft(rows, anchors)
        self.draft.send()
        self._trace(model.draft_trace, model.pred, self.draft_pin, draft=True)
        n = len(rows)
        if self.lib.decode_draft(self.draft_result.data_ptr(), n, self.decoded.ctypes.data):
            raise RuntimeError("Draft predictions differ across TP8")
        return self.decoded[: 5 * n].reshape(n, 5).tolist(), self.decoded[20 : 20 + n].tolist()

    def verify(self, model):
        self._trace(model.target_trace, model.result, self.receipt_pin, draft=False, tail=model.tail_trace)
        words = self.receipt.view(8, 8)
        if not torch.equal(words, words[:1].expand_as(words)):
            raise RuntimeError("Target receipts differ across TP8")
        ids = self.tok.view(8, 4).tolist()
        words = words[0].tolist()
        paths, tokens = [], []
        for s in range(4):
            header, bonus = words[2 * s : 2 * s + 2]
            count = header >> 24
            if not 1 <= count <= 8 or not 0 <= bonus < len(self.embedding) or header & 7:
                raise RuntimeError(f"Malformed Target receipt {header} {bonus}")
            path = [(header >> (3 * i)) & 7 for i in range(count)]
            paths.append(path)
            tokens.append([ids[k][s] for k in path[1:]] + [bonus])
        return paths, tokens

    def _reference_rows(self):
        for j, i in enumerate((1, 14)):
            w, s = self.tables[i]
            rows = w.view(-1, 256)[self.h[j]].view(torch.float8_e4m3fn).float().reshape(-1, 32)
            decoded = rows * torch.exp2(s.view(-1, 8)[self.h[j]].float().reshape(-1, 1) - 127)
            yield _fp8_blocks(decoded).view(32, 6144)

    def audit(self, model, prefixes):
        """Check ancestry, table addresses and unpacked bytes against independent CPU results."""
        ids = self.tok.tolist()
        parents = (self.meta[:, 5] >> 16).tolist()
        sequences = []
        for i, token in enumerate(ids):
            parent = parents[i]
            if i < 4 and i == parent:
                context = prefixes[i]
            elif 0 <= parent < i and i % 4 == parent % 4:
                context = sequences[parent][-3:]
            else:
                raise RuntimeError(f"Bad parent {parent} for tree row {i}")
            sequences.append([*context, token])
        addresses = self.hash(torch.tensor(sequences))[:, -1].transpose(0, 1)
        if not torch.equal(addresses, self.h):
            raise RuntimeError("Engram row addresses disagree with committed text")
        embedding = self.embedding[self.tok.long()].view(32, 8, 640).transpose(0, 1)
        expected = [self.tok, self.meta, self.perm, embedding, self.request, self.request, self.request]
        expected.extend(self._reference_rows())
        for index, (tensor, ref) in enumerate(zip(model.target_outputs, expected, strict=True)):
            actual = self.read(tensor).reshape(8, -1)
            ref = ref.reshape(8 if index == 3 else 1, -1).expand(8, -1)
            if not torch.equal(actual.to(ref.dtype).contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)):
                raise RuntimeError(f"Target unpack mismatch at output {index}")
        return ids, parents

    def close(self):
        self.pool.shutdown(wait=True)
        self.target.close()
        self.draft.close()
