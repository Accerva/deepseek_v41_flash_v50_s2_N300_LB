# SPDX-License-Identifier: Apache-2.0
"""Diagnostic-only clock pages and worker-local communication timers."""
import base64
import hashlib
import os
import shutil
import tempfile
import json
from pathlib import Path
import zlib

import numpy as np
import torch

from .ccl import _cores
from .mesh import RANK, gather

PLAN = json.loads(Path(__file__).with_suffix(".json").read_text())
SOURCES = {s["source"] for g in ("target", "draft") for s in PLAN[g]["slots"]}


class Observer:
    def __init__(self, ledger):
        self.ledger = ledger
        self.manifest = hashlib.sha256((Path(__file__).parents[1] / "manifest.sha256").read_bytes()).hexdigest()
        # Timed sources are fixed in the manifest. Materialize only the private
        # diagnostic copy, keeping relative includes and the original source intact.
        cache = Path(os.environ["TT_METAL_CACHE"]).resolve()
        if cache.parent != (Path.home() / ".cache").resolve() or not (
            cache.name == "dsv41_s2" or cache.name.startswith("dsv41_s2_")
        ):
            raise RuntimeError("Unexpected device timer cache root")
        cache.mkdir(parents=True, exist_ok=True)
        self.overlay = tempfile.TemporaryDirectory(prefix="device_", dir=cache)
        self.kernels = Path(self.overlay.name) / "kernels"
        shutil.copytree(Path(__file__).parent / "kernels", self.kernels)
        readback = {}
        for src, text in PLAN["timed_sources"].items():
            dest = (self.kernels / src).resolve(strict=True)
            if not dest.is_relative_to(self.kernels) or dest.suffix != ".cpp":
                raise ValueError("Invalid kernel path")
            dest.write_text(text)
            readback[src] = dest.read_text()
        self.timer_digest = hashlib.sha256(json.dumps(readback, sort_keys=True).encode()).hexdigest()
        if self.timer_digest != PLAN["timer_sha256"]:
            raise RuntimeError("Timer kernel materialization mismatch")
        self.draft = []
        self.target = []
        self.locations = {}
        self.indices = {}
        tt = ledger.tt
        workers = _cores((0, 0, 7, 7))
        spec = tt.ShardSpec(workers, (256, 8), tt.ShardOrientation.ROW_MAJOR)
        mem = tt.MemoryConfig(tt.TensorMemoryLayout.HEIGHT_SHARDED, tt.BufferType.L1, spec)
        self.storage = tt.allocate_tensor_on_device(tt.Shape([64 * 256, 8]), tt.uint32, tt.ROW_MAJOR_LAYOUT, ledger.d, mem)
        self.base = self.storage.buffer_address()
        for graph in ("target", "draft"):
            indices = []
            for slot in PLAN[graph]["slots"]:
                idx = len(self.locations)
                number = PLAN[graph]["operators"][slot["op_index"]]["index"]
                self.locations[graph, slot["section"], number, slot["source"]] = idx
                for chip, workers in enumerate(slot["cores"]):
                    indices.extend((chip, w, idx) for w in workers)
            self.indices[graph] = tuple(np.asarray(indices, dtype=np.int64).T)
        if not (0 < len(self.locations) == sum(len(PLAN[g]["slots"]) for g in ("target","draft")) <= 512
                and self.base > 0 and not self.base % 16):
            raise RuntimeError("Bad L1 timer allocation")

    def kernel(self, source, root):
        return str((self.kernels if source in SOURCES else root) / source)

    def args(self, draft, section, number, source, values):
        if source not in SOURCES:
            return values
        idx = self.locations["draft" if draft else "target", section, number, source]
        return [self.base + 16 * idx, idx, *values]

    def begin_draft(self):
        self.markers = []
        for _ in range(33):
            self.mark_draft("empty", -1)

    def mark_draft(self, label, index):
        slot = PLAN["draft"]["offset"] + len(self.markers)
        if slot >= PLAN["draft"]["clock_stop"]:
            raise RuntimeError("Draft clock slots exhausted")
        self.ledger._write(slot)
        self.markers.append([label, index])

    def end_draft(self):
        self.mark_draft("end", -1)
        self._check("draft", self.markers)

    @staticmethod
    def _check(graph, markers):
        expected = [["empty", -1]] * 33 + [op["tag"] for op in PLAN[graph]["operators"]] + [["end", -1]]
        if markers != expected:
            raise RuntimeError(f"Unexpected {graph} marker sequence")

    def _extract(self, graph):
        # The clock and L1 reads occur after synchronization, outside the
        # service spans. Store only active records, in deterministic plan order.
        raw = self.ledger._read(self.storage).view(torch.int32).reshape(8, 64, 512, 4).numpy().view("<u4")
        chip, worker, idx = self.indices[graph]
        rows = raw[chip, worker, idx]
        if not (np.array_equal(rows[:, 3], (0xB1500000 | (idx << 6) | worker)) and np.all(rows[:, 2] > 0)):
            raise RuntimeError(f"Missing communication rows for {graph}")
        return base64.b64encode(zlib.compress(rows.tobytes(), level=1)).decode("ascii")

    def _collect(self, graph, number, called):
        error = None
        try:
            if graph == "draft":
                if number != len(self.draft) or not called:
                    raise RuntimeError("Expected 24 DSpark Draft executions")
                ticks = self.ledger._ticks(PLAN["draft"]["offset"], len(self.markers)).tolist()
                self.draft.append(dict(step=number, ticks=ticks, workers=self._extract(graph)))
            else:
                self._check("target", self.ledger.markers)
                if number != len(self.target):
                    raise RuntimeError("Unexpected replay index")
                self.target.append(self._extract(graph))
        except Exception as exc:
            error = dict(rank=RANK, error=type(exc).__name__, detail=str(exc)[:512])
        errors = [status for status in gather(error) if status is not None]
        if errors:
            raise RuntimeError(f"Device profile extraction failed on {errors}")

    def record_target(self, rep):
        self._collect("target", rep, True)

    def record_draft(self, step, called):
        self._collect("draft", step, called)

    def finish(self):
        if len(self.draft) != 24 or len(self.target) != 9:
            raise RuntimeError("Incomplete operator profile")
        self.overlay.cleanup()
        return dict(rank=RANK, parent_manifest=self.manifest, worker_base=self.base,
                    timer_sha256=self.timer_digest, mode="DSV41_DEVICE=1",
                    draft_markers=self.markers, draft=self.draft, target_workers=self.target)
