# SPDX-License-Identifier: Apache-2.0
"""Fixed-input device timing for the diagnostic Target trace.

The timestamps are comparable only on their own chip. Snapshot transfers,
calibration, the MPI barrier and output hashing are outside each timed interval.
"""

import hashlib
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns, sleep

import torch

from .kv_cache import RATIOS, copy_pages

CLOCK = Path(__file__).parent / "kernels" / "head" / "clock.cpp"
SLOTS = 1536
PROBES = 33
TRIALS = 9


def _digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def _append_ranges(positions):
    """Cover every page reachable by eight accepted nodes, including both summary levels."""
    if len(positions) != 4 or any(not 4096 <= pos <= 4208 for pos in positions):
        raise ValueError(f"Bad replay cursors {positions}")
    for layer, ratio in RATIOS.items():
        stride = 1048576 // (8 * ratio)
        for seq, pos in enumerate(positions):
            origin = seq * stride + stride // 2 - 4096 // ratio
            first = origin + pos // ratio
            last = origin + (pos + 8) // ratio - 1
            # The index has four 32-wide tiles per page, the KV cache one 9216-byte page.
            for field, width, tiles, size, pad in (
                ("kv_bfp4", 32, 1, 9216, False),
                ("k_bfp8", 32, 4, 1088, False),
                ("l1_c", 1024, 4, 1088, False),
                ("l1_r", 1024, 4, 1088, False),
                ("l0_c", 32768, 4, 1088, False),
                ("l0_r", 32768, 4, 1088, False),
            ):
                offset = first // width * tiles
                count = (last // width + 1) * tiles - offset
                yield f"index.layers.{layer}.{field}", seq, offset, count, size, pad


class Ledger:
    """Embed page-tagged clock reads during warmup and capture, then replay step 12 nine times."""

    def __init__(self, model):
        import ttnn as tt

        self.tt = tt
        self.model = model
        self.d = model.d
        self.shard = tt.ShardTensorToMesh(self.d, dim=0)
        self.concat = tt.ConcatMeshToTensor(self.d, dim=0)
        self.work = tt.CoreRangeSet([tt.CoreRange(tt.CoreCoord(0, 0), tt.CoreCoord(0, 0))])
        self.memory = tt.from_torch(
            torch.zeros(1, SLOTS, 8, dtype=torch.int32),
            dtype=tt.uint32,
            layout=tt.ROW_MAJOR_LAYOUT,
            mesh_mapper=tt.ReplicateTensorToMesh(self.d),
            device=self.d,
        )
        self.observer = None
        if model.device_timing:
            from .device_observer import Observer
            self.observer = Observer(self)
        self.expected = None
        self.trials = []
        self.saved = None

    def _read(self, tensor):
        x = self.tt.to_torch(tensor, mesh_composer=self.concat).as_subclass(torch.Tensor)
        return x.contiguous()

    def _write(self, slot):
        tt = self.tt
        rt = tt.RuntimeArgs()
        rt[0][0] = [self.memory.buffer_address(), slot]
        op = tt.KernelDescriptor(
            kernel_source=str(CLOCK),
            core_ranges=self.work,
            compile_time_args=list(tt.TensorAccessorArgs(self.memory).get_compile_time_args()),
            runtime_args=rt,
            config=tt.WriterConfigDescriptor(),
        )
        fmt = tt.CBFormatDescriptor(buffer_index=0, data_format=tt.uint32, page_size=128)
        cb = tt.CBDescriptor(core_ranges=self.work, total_size=128, format_descriptors=[fmt])
        desc = tt.ProgramDescriptor(kernels=[op], cbs=[cb], semaphores=[])
        tt.generic_op([self.memory, self.memory], desc)

    def begin(self):
        self.markers = []
        for _ in range(PROBES):
            self.mark("empty")

    def mark(self, label, layer=-1):
        key = [label, layer]
        if self.markers and label != "empty" and self.markers[-1] == key:
            return
        if len(self.markers) >= SLOTS - 1:
            raise RuntimeError("Too many Target clock markers")
        self._write(len(self.markers))
        self.markers.append(key)

    def end(self):
        self.mark("end")
        if self.expected is not None and self.markers != self.expected:
            raise RuntimeError("Timing boundaries changed during capture")
        self.expected = self.markers.copy()

    def _ticks(self, first, count):
        samples = self._read(self.memory).reshape(8, SLOTS, 8)[:, first : first + count].long()
        if not (samples[..., 2] == torch.arange(first, first + count)).all() or not (samples[..., 3] == 17018).all():
            raise RuntimeError("Missing or misdirected device clock writes")
        ticks = (samples[..., 1] << 32) | (samples[..., 0] & 0xFFFFFFFF)
        if count > 1 and not (ticks.diff(dim=1) > 0).all():
            raise RuntimeError("Device ticks did not increase")
        return ticks

    def _calibrate(self):
        samples = []
        self.tt.synchronize_device(self.d)
        for i in range(4):
            if i:
                sleep(0.12)
            begin = perf_counter_ns()
            self._write(SLOTS - 1)
            self.tt.synchronize_device(self.d)
            end = perf_counter_ns()
            ticks = self._ticks(SLOTS - 1, 1)[:, 0]
            samples.append(dict(before_ns=begin, after_ns=end, ticks=ticks.tolist()))
        return samples

    def _recurrent(self):
        m = self.model
        if len(m.rings) != 43:
            raise ValueError("Expected 40 Target and 3 Draft rings")
        yield from ((f"ring.{i}", x) for i, x in enumerate(m.rings))
        for i, ratio in RATIOS.items():
            yield f"rows.{i}.comp", m.buffers[f"rows.{i}.comp"]
            if ratio == 2:
                yield f"rows.{i}.prev", m.buffers[f"rows.{i}.prev"]
        yield "positions", m.positions
        for key in (
            "store.raw",
            "chip_pos",
            "draft.tap_src_dev",
            "draft.attn.row_ids",
            "compact_win",
            "compact_c1",
            "compact_c2",
        ):
            yield key, m.buffers[key]

    @contextmanager
    def _raw_pages(self, count, size, host=None):
        # A BFP8 tile must return unchanged, including its shared exponents. A
        # row-major uint32 scratch page keeps the entire 1088-byte payload opaque.
        tt = self.tt
        if host is None:
            tile = tt.allocate_tensor_on_device(
                tt.Shape([1, count, size // 4]), tt.uint32, tt.ROW_MAJOR_LAYOUT, self.d, tt.DRAM_MEMORY_CONFIG
            )
        else:
            tile = tt.from_torch(
                host, dtype=tt.uint32, layout=tt.ROW_MAJOR_LAYOUT, mesh_mapper=self.shard, device=self.d
            )
        try:
            yield tile
        finally:
            tt.deallocate(tile)

    def _state(self):
        for name, value in self._recurrent():
            yield name, self._read(value)
        for key, seq, offset, count, size, padded in self.ranges:
            with self._raw_pages(count, size) as tmp:
                copy_pages(tmp, self.model.buffers[key], offset, count, padded, pull=True)
                yield f"{key}.{seq}", self._read(tmp)

    def _restore(self, values):
        tt = self.tt
        pins = []
        for key, tensor in self._recurrent():
            pin = tt.from_torch(values[key], dtype=tensor.dtype, layout=tensor.layout, mesh_mapper=self.shard)
            pins.append(pin)
            tt.copy_host_to_device_tensor(pin, tensor)
        for key, seq, offset, count, size, padded in self.ranges:
            with self._raw_pages(count, size, values[f"{key}.{seq}"]) as tmp:
                copy_pages(tmp, self.model.buffers[key], offset, count, padded)
        tt.synchronize_device(self.d)

    def checkpoint(self):
        if self.saved is not None or self.trials:
            raise RuntimeError("Duplicate fixed-input checkpoint")
        self.positions = self.model.host.positions.tolist()
        self.ranges = list(_append_ranges(self.positions))
        self.saved = dict(self._state())

    def _signature(self, state):
        m = self.model
        values = {"head": m.predictions, "receipt": m.result}
        values.update({f"tap.{i}": m.buffers[f"tap.{i}"] for i in (37, 38, 39)})
        out = {name: _digest(self._read(t)) for name, t in values.items()}
        for name, t in state:
            out[name] = _digest(t)
        return out

    def replay(self, step, paths, tokens):
        """Restore the pre-step image before each execution and the original post-step image at exit."""
        from .mesh import dist

        if step != 12 or self.saved is None or self.trials:
            raise RuntimeError("Ledger requires one checkpoint at step 12")
        m = self.model
        after = dict(self._state())
        reference = self._signature(after.items())
        self.snapshot = dict(
            step=step,
            paths=paths,
            tokens=tokens,
            tree=m.host.tok.flatten().tolist(),
            positions=self.positions,
            meta=m.host.meta.reshape(32, 8).tolist(),
            packet_sha256=_digest(m.host.target.host),
            restored={k: _digest(v) for k, v in self.saved.items()},
            reference=reference,
        )
        self.calibration = self._calibrate()
        try:
            for rep in range(TRIALS):
                self._restore(self.saved)
                dist.barrier()
                before = perf_counter_ns()
                receipt = m.host.verify(m)
                elapsed = perf_counter_ns() - before
                ticks = self._ticks(0, len(self.markers)).tolist()
                if self.observer is not None:
                    self.observer.record_target(rep)
                signature = self._signature(self._state())
                self.trials.append(
                    dict(
                        rep=rep,
                        host_ns=elapsed,
                        receipt_equal=receipt == (paths, tokens),
                        signature=signature,
                        ticks=ticks,
                    )
                )
        finally:
            self._restore(after)
            self.saved = None
        if self._signature(self._state()) != reference:
            raise RuntimeError("Fixed replay changed committed inference state")

    def finish(self):
        from .mesh import gather, save

        if len(self.trials) != TRIALS:
            raise RuntimeError("Incomplete fixed replay")
        report = dict(snapshot=self.snapshot, markers=self.markers, calibration=self.calibration, trials=self.trials)
        if self.observer is not None:
            report["operators"] = self.observer.finish()
        results = gather(report)
        save("ledger", dict(by_rank=results))
        for rank in results:
            if any(not t["receipt_equal"] or t["signature"] != rank["snapshot"]["reference"] for t in rank["trials"]):
                raise RuntimeError("Fixed replay output mismatch")
