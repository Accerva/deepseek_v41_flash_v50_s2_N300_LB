# SPDX-License-Identifier: Apache-2.0
"""Single-batch B16C8 generation with synchronized speculative proposals."""

import ctypes as C
import gc
import hashlib
import json
import os
import sys
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import ttnn as tt

from .host import compile_host
from .mesh import dist, gather
from .model_config import CONFIG

RESTORE = Path(__file__).resolve().parent / "kernels" / "draft" / "restore.cpp"


class Vote:
    """Duplicate the initialized Open MPI world. A MAX also acknowledges each receipt."""

    def __init__(self, rank):
        folder = Path(tt.__file__).resolve().parents[1] / "ttnn.libs"
        (path,) = folder.glob("libmpi-*.so.40.*")
        self.lib = lib = C.CDLL(str(path.resolve()), mode=os.RTLD_NOLOAD)

        def scalar(name, *args):
            result = C.c_int()
            if getattr(lib, name)(*args, C.byref(result)):
                raise RuntimeError(f"Open MPI call failed in {name}")
            return result.value

        def handle(name):
            return C.c_void_p(C.addressof(C.c_int.in_dll(lib, "ompi_mpi_" + name)))

        world = handle("comm_world")
        if (
            not scalar("MPI_Initialized")
            or scalar("MPI_Comm_size", world) != 4
            or scalar("MPI_Comm_rank", world) != rank
        ):
            raise RuntimeError("Unexpected Open MPI group")
        if not scalar("MPI_Is_thread_main") and scalar("MPI_Query_thread") < 2:
            raise RuntimeError("Open MPI thread support is insufficient")
        self.comm = C.c_void_p()
        if lib.MPI_Comm_dup(world, C.byref(self.comm)):
            raise RuntimeError("Cannot create the verification communicator")
        self.send, self.recv = C.c_int(), C.c_int()
        self.args = (C.byref(self.send), C.byref(self.recv), 1, handle("int"), handle("op_max"), self.comm)
        self.reduce = lib.MPI_Allreduce
        self.reduce.argtypes = [C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_int, C.c_void_p, C.c_void_p, C.c_void_p]
        for mask in (0, 15, 0, 1, 2, 4, 8, 3, 7, 10, 15, 0):
            if self.maximum(bool(mask & (1 << rank))) != bool(mask):
                self.close()
                raise RuntimeError("Incorrect all-reduce during vote warmup")

    def barrier(self):
        # The ledger retains both step boundaries, including the checkpoint
        # inside Draft timing. Use the existing four-rank MPI communicator.
        if self.lib.MPI_Barrier(self.comm):
            raise RuntimeError("Ledger MPI barrier failed")

    def maximum(self, value):
        self.send.value = value
        if self.reduce(*self.args):
            raise RuntimeError("Open MPI vote failed")
        return self.recv.value

    def close(self):
        if self.comm and self.lib.MPI_Comm_free(C.byref(self.comm)):
            raise RuntimeError("Failed to release verification communicator")


@lru_cache(maxsize=1)
def _load_suffix():
    lib = compile_host("suffix.cpp")
    ptr, integer = C.c_void_p, C.c_int
    lib.suffix_create.argtypes = [integer] * 3
    lib.suffix_create.restype = ptr
    lib.suffix_destroy.argtypes = [ptr]
    lib.suffix_destroy.restype = None
    for fn in (lib.suffix_reset_row, lib.suffix_append_tokens):
        fn.argtypes = [ptr, integer, ptr, integer]
        fn.restype = None
    lib.suffix_lookup_batch.argtypes = [ptr, ptr, integer, integer, ptr, ptr, ptr, ptr]
    lib.suffix_lookup_batch.restype = None
    return lib


class SuffixIndex:
    """Search only the frozen document and previously committed output."""

    def __init__(self, config, rank, prompts, roots):
        path = CONFIG / "corpora" / f"{config.mode}_{config.ctx}.json"
        data = json.loads(path.read_text())
        prompt_hash = hashlib.sha256(prompts.long().contiguous().numpy().tobytes()).hexdigest()
        if (data["mode"], data["ctx"], data["boundary"], data["prompt_sha256"]) != (
            config.mode,
            config.ctx,
            -1,
            prompt_hash,
        ):
            raise ValueError(f"Prompt or corpus mismatch for {path.name}")
        self.history = []
        for s, record in enumerate(data["by_rank"][rank]):
            prefix = prompts[rank * 8 + s].tolist()
            document = record["document"]
            if document[:5] != prefix[-4:] + [roots[s]]:
                raise ValueError("Retrieval document does not match the current anchor")
            self.history.append(np.array(document + [-1] + prefix + [roots[s]], np.int32))
        self.lib = _load_suffix()
        self.handle = self.lib.suffix_create(4, 2, 5)
        self.ids = np.arange(4, dtype=np.int32)
        self.tokens = np.empty((4, 2, 6), np.int32)
        self.lens = np.empty((4, 2), np.int32)
        self.match = np.empty((4, 2), np.int32)
        self.n = np.empty(4, np.int32)
        self.args = (
            self.handle,
            self.ids.ctypes.data,
            4,
            6,
            *(x.ctypes.data for x in (self.tokens, self.lens, self.match, self.n)),
        )
        for s in range(4):
            self.reset(s)

    def reset(self, s):
        history = self.history[s]
        self.lib.suffix_reset_row(self.handle, s, history.ctypes.data, len(history))

    def append(self, s, tokens):
        x = np.asarray(tokens, dtype=np.int32)
        self.lib.suffix_append_tokens(self.handle, s, x.ctypes.data, len(x))

    def lookup(self):
        self.lib.suffix_lookup_batch(*self.args)
        branches = [[] for _ in range(4)]
        for s in range(4):
            for i in range(self.n[s]):
                tokens = self.tokens[s, i, : self.lens[s, i]].tolist()
                if -1 in tokens:
                    tokens = tokens[: tokens.index(-1)]
                if tokens:
                    branches[s].append([tokens, int(self.match[s, i])])
        return branches

    def close(self):
        self.lib.suffix_destroy(self.handle)


def _rings(model, mask, save=False):
    """One core per ring. Only the four local rows selected by mask are copied."""
    backup = model.backup
    if len(model.rings) != 43 or not 1 <= mask <= 15:
        raise ValueError("Invalid Hybrid ring restore")
    workers = tt.CoreRangeSet(
        [tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(7, 4)), tt.CoreRange(tt.CoreCoord(0, 5), tt.CoreCoord(2, 5))]
    )
    rt = tt.RuntimeArgs()
    offset = 0
    for j, ring in enumerate(model.rings):
        n = int(ring.shape[-2])
        if n != (136 if j < 40 else 128):
            raise ValueError(f"Unexpected ring capacity at index {j}")
        rt[j % 8][j // 8] = [ring.buffer_address(), backup.buffer_address(), offset, n, mask, int(save)]
        offset += 4 * n
    if offset != backup.shape[-2]:
        raise ValueError("Hybrid backup size mismatch")
    kernel = tt.KernelDescriptor(
        kernel_source=str(RESTORE),
        core_ranges=workers,
        config=tt.WriterConfigDescriptor(),
        runtime_args=rt,
        compile_time_args=list(tt.TensorAccessorArgs(backup).get_compile_time_args()),
    )
    fmt = tt.CBFormatDescriptor(buffer_index=0, data_format=tt.uint32, page_size=8192)
    cb = tt.CBDescriptor(core_ranges=workers, total_size=8192, format_descriptors=[fmt])
    tt.generic_op([*model.rings, backup], tt.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[]))


def _audit_restore(model, mask):
    saved = model.host.read(model.backup).reshape(8, -1, 512).view(torch.int16)
    offset = 0
    for layer, ring in enumerate(model.rings):
        length = int(ring.shape[-2])
        restored = model.host.read(ring).reshape(8, -1, length, 512).view(torch.int16)
        for s in range(4):
            start = offset + length * s
            if mask & (1 << s) and not torch.equal(restored[:, s], saved[:, start : start + length]):
                raise RuntimeError(f"Hybrid restore mismatch at layer {layer}, row {s}")
        offset += 4 * length


def _audit_step(model, positions, paths, tokens, prefixes):
    host = model.host
    ids, parents = host.audit(model, prefixes)
    predictions = host.read(model.predictions).reshape(8, 32)
    if not torch.equal(predictions, predictions[:1].expand_as(predictions)):
        raise RuntimeError("TP8 greedy IDs disagree")
    greedy = predictions[0].long().tolist()
    for s in range(4):
        path, output = [], []
        node = s
        while node is not None:
            output.append(greedy[node])
            path.append(node // 4)
            node = next((k for k in range(node + 4, 32, 4) if parents[k] == node and ids[k] == output[-1]), None)
        if path != paths[s] or output != tokens[s]:
            raise RuntimeError(f"Greedy verification failed for row {s}")
        prefixes[s] = [*prefixes[s], ids[s], *output[:-1]][-3:]
    _check_positions(model, [positions[s] + len(outputs) for s, outputs in enumerate(tokens)])
    return dict(greedy=greedy, tree_ids=ids, parents=parents)


def _check_positions(model, expected):
    cursor = model.host.read(model.positions).reshape(8, 8).long()
    if not torch.equal(cursor, torch.tensor(expected * 2).expand(8, 8)):
        raise RuntimeError("Device KV cursor disagrees with host")


@contextmanager
def _submission_scope():
    """Limit interpreter stalls while the prefetch thread shares the Python process."""
    original = sys.getswitchinterval()
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    sys.setswitchinterval(0.0004)
    try:
        yield
    finally:
        sys.setswitchinterval(original)
        if enabled:
            gc.enable()


def run_window(model, config):
    """Run one 24-step window after trace capture, prompt loading and weight validation."""
    host = model.host
    roots = model.anchors[model.rank * 8 : model.rank * 8 + 4].tolist()
    current = roots.copy()
    positions = [4096] * 4
    emitted = [[root] for root in roots]
    cache = [([], []) for _ in roots]
    rows = []
    audit = config.audit or config.ledger
    if audit:
        initial = model.prompt_ids[model.rank * 8 : model.rank * 8 + 4, -3:].tolist()
        prefixes = initial.copy()
    hits, calls, refills = 0, 0, 0

    with ExitStack() as stack:
        vote = Vote(model.rank)
        stack.callback(vote.close)
        suffix = None
        if config.mode != "dspark":
            suffix = SuffixIndex(config, model.rank, model.prompt_ids, roots)
            stack.callback(suffix.close)
            _rings(model, 15, save=True)
            _rings(model, 15)
            tt.synchronize_device(model.d)

        host.warmup(current, positions, cache)
        stack.enter_context(_submission_scope())
        dist.barrier()
        start = perf_counter()
        for step in range(24):
            if config.ledger and step:
                vote.barrier()
            t0 = perf_counter()
            branches = suffix.lookup() if suffix else [[], [], [], []]
            matches = [row[0][1] if row else 0 for row in branches]
            hits += sum(length >= 3 for length in matches)
            missing = [s for s in range(4) if matches[s] < 3 and len(cache[s][0]) < 2]
            host.prefetch(current, positions, cache, branches, missing)
            called = bool(vote.maximum(min(matches) < 3)) if suffix else True
            raw = None
            if called:
                calls += 1
                # Every rank must participate in the EP32 collective, including a
                # rank with four local hits. Its extra prediction is discarded.
                slots = missing or [0]
                anchors = [current[s] for s in slots]
                proposed, alternate = host.propose(model, slots, anchors)
                for j, s in enumerate(missing):
                    cache[s] = (proposed[j], [alternate[j]])
                if suffix:
                    raw = [slots, anchors, proposed, alternate]
            before_commit = cache.copy()
            if config.ledger:
                if step == 12:
                    model.ledger.checkpoint()
                vote.barrier()
            t1 = perf_counter()
            host.prepare(current, positions, cache, branches)
            t2 = perf_counter()
            paths, tokens = host.verify(model)
            valid = len(paths) == len(tokens) == 4 and all(len(p) == len(v) > 0 for p, v in zip(paths, tokens))
            ack = vote.maximum(step + 1 if valid else 255)
            if ack != step + 1:
                raise RuntimeError(f"Unexpected receipt epoch {ack} at step {step}")
            t3 = perf_counter()

            detail = {}
            if audit:
                detail = _audit_step(model, positions, paths, tokens, prefixes)
                if model.device_timing:
                    model.ledger.observer.record_draft(step, called)
                if config.ledger and step == 12:
                    model.ledger.replay(step, paths, tokens)
            commit_start = perf_counter() if audit else t3
            mask = 0
            for s, words in enumerate(tokens):
                # Commit the former anchor and accepted proposal tokens. The bonus
                # token is the next anchor and remains outside the KV history.
                for j, token in enumerate([current[s], *words[:-1]]):
                    host.history[s, positions[s] + j] = host.token_map[token]
                if suffix:
                    suffix.append(s, words)
                emitted[s].extend(words)
                positions[s] += len(words)
                current[s] = words[-1]
                chain = cache[s][0]
                cache[s] = (chain[len(words) :], []) if chain[: len(words)] == words else ([], [])
            expected = positions.copy()
            for s in range(4):
                if positions[s] >= 4160 or current[s] == model.eos:
                    refills += 1
                    mask |= 1 << s
                    current[s] = roots[s]
                    positions[s] = 4096
                    cache[s] = ([], [])
                    host.history[s, 4093:4096] = host.prefix[s]
                    if audit:
                        prefixes[s] = initial[s]
                    if suffix:
                        suffix.reset(s)
            host.cursor[:] = positions
            if suffix and mask:
                _rings(model, mask)
                if audit:
                    _audit_restore(model, mask)
                if step == 23:
                    tt.synchronize_device(model.d)
            # The next CQ0 operation normally waits for the preceding tail.
            # Charge the final drain to step 23, also on the no-refill path.
            if step == 23 and model.tail_trace is not None and not (suffix and mask):
                tt.synchronize_device(model.d)
            t4 = perf_counter()
            rows.append(
                dict(
                    paths=paths,
                    tokens=tokens,
                    bonus=[words[-1] for words in tokens],
                    cache=before_commit,
                    suffix=branches,
                    called=called,
                    proposed=raw,
                    refilled=mask,
                    ack_word=ack,
                    draft=t1 - t0,
                    body=t3 - t1,
                    head=0.0,
                    commit=t4 - commit_start,
                    prepare_ms=1000 * (t2 - t1),
                    audit_ms=1000 * (commit_start - t3),
                    **detail,
                )
            )
        wall = perf_counter() - start

    _check_positions(model, expected)
    ranks = gather(dict(rows=rows, elapsed_s=wall, hits=hits, refills=refills))
    generated = gather(dict(dspark=emitted))
    wall = max(rank["elapsed_s"] for rank in ranks)
    count = sum(len(seq) - 1 for rank in generated for seq in rank["dspark"])
    maxima = [
        1000 * max(sum(row[field] for field in ("draft", "body", "commit")) for row in group)
        for group in zip(*(rank["rows"] for rank in ranks))
    ]
    return dict(
        ctx=config.ctx,
        mode=config.mode,
        draft=config.draft,
        audit=audit,
        ledger=config.ledger,
        batch=16,
        tree_nodes=8,
        steps=24,
        by_rank=ranks,
        generated=generated,
        wall=wall,
        tokens=count,
        step_ms=median(maxima),
        cluster_tok_s=count / wall,
        e_accept=count / 384,
        dspark_calls=calls,
        dspark_skipped=24 - calls,
        suffix_hits=sum(r["hits"] for r in ranks),
        refills=sum(r["refills"] for r in ranks),
    )
