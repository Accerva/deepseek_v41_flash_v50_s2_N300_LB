# SPDX-License-Identifier: Apache-2.0
"""One replicated decoder per LoudBox. All eight chips share a single command queue."""

import os
from pathlib import Path

import ttnn as tt

from . import drafter, integrity, lm_head, mhc, mla, moe
from .ccl import Fabric, Workspace
from .engram import EngramHash
from .generator import run_window
from .host import HostIO
from .kv_cache import KVCache, clear_pages
from .ledger import Ledger
from .mesh import RANK, dist, save
from .program import Program, allocate, load
from .weights import Device


class DeepSeekV41FlashModel:
    """Own the traces, recurrent state and pinned host packets for a single window."""

    def __init__(self, device, config):
        switch = os.environ.get("DSV41_DEVICE", "0")
        if switch not in ("0", "1"):
            raise ValueError("Invalid device timing switch")
        self.device_timing = switch == "1"
        graph_type = Program
        if self.device_timing:
            if not config.ledger or (config.ctx, config.mode, config.draft) != ("1m", "dspark", "ctrl"):
                raise ValueError("Device timing requires a dedicated 1M DSpark Ctrl Ledger")
            from .program import TimedProgram
            graph_type = TimedProgram
        self.d, self.rank = device, RANK
        self.config, self.profile = config, config.model
        self.traces = []
        self.host = None
        self.ledger = None
        self.root = Path(os.environ["DSV41_CLUSTER_ROOT"])
        self.fabric = Fabric(device, RANK)
        self.workspace = Workspace(device, long_ctx=config.ctx != "4k", sweet=config.draft == "sweet")
        self.device_weights = Device(device, RANK, self.root, self.profile.model_dir, config.draft)
        # A failed page rewrite can replace both routed tensors. Bind all
        # buffers, program descriptors and traces only after final publication.
        self.pads = []
        self.ready = integrity.publish(self.d, self.device_weights.rows, weights=self.device_weights, pads=self.pads)
        catalogue = load("operators")
        target = load(config.ctx)
        draft = load(config.draft_plan)
        work = allocate(device, (target, draft))
        self.buffers = work | self.device_weights.weights
        self.target = graph_type(self, target, catalogue, draft=False)
        self.draft = graph_type(self, draft, catalogue, draft=True)
        self.rings = [work[f"rows.{i}.win"] for i in range(40)] + [work[f"draft.attn.rows.{i}.ring"] for i in range(3)]
        self.backup = None
        if config.mode != "dspark":
            count = 4 * (40 * 136 + 3 * 128)
            self.backup = tt.allocate_tensor_on_device(
                tt.Shape([1, count, 512]), tt.bfloat16, tt.ROW_MAJOR_LAYOUT, device, tt.DRAM_MEMORY_CONFIG
            )
        self.result = work["ctrl.result"]
        self.positions = work["positions"]
        self.predictions = work["greedy.token"]
        self.pred = work["draft.head.pred"]
        self.target_outputs = [self.buffers[key] for key in target["blocks"]["input"][-1][1][2:]]
        self.cache = KVCache(device, RANK, self.root, config.ctx, work)
        self.anchors = self.cache.anchors
        self.prompt_ids = self.cache.prompt_ids
        self.eos = self.cache.eos
        for tensor in work.values():
            clear_pages(tensor)
        if config.ledger:
            self.ledger = Ledger(self)
        self.host = HostIO(
            device,
            self.device_weights.embed,
            EngramHash.from_checkpoint(self.profile.model_dir if RANK == 0 else None),
            self.device_weights.tables,
            self.prompt_ids,
            RANK,
            self.profile.noise,
            target_input=work["target_input"],
            draft_input=work["draft_input"],
        )

    def _verify(self):
        graph = self.target
        graph.begin()
        if self.ledger:
            self.ledger.begin()
        graph.run("input")
        for layer in range(40):
            if layer in (1, 14):
                graph.run("engram", layer)
            mhc.mix(graph, layer * 2)
            mla.attention(graph, layer)
            mhc.mix(graph, layer * 2 + 1)
            moe.experts(graph, layer)
        mhc.mix(graph, 80)
        lm_head.project(graph)
        # No transient may cross this split. The ordinary service returns
        # the receipt while CQ0 advances the two state-mutation sections.
        if self.ledger or self._warming:
            self._commit_tail()
        elif any(k.startswith("$") for k in graph.buffers):
            raise RuntimeError("Live temporary across receipt boundary")

    def _commit_tail(self):
        graph = self.target
        mla.commit(graph)
        if self.ledger:
            self.ledger.end()
        graph.end()

    def _capture(self, body, *, split=False):
        tt.synchronize_device(self.d)
        dist.barrier()
        self._warming = True
        body()
        self._warming = False
        tt.synchronize_device(self.d)
        dist.barrier()
        trace = tt.begin_trace_capture(self.d, cq_id=0)
        try:
            body()
        finally:
            tt.end_trace_capture(self.d, trace, cq_id=0)
            self.traces.append(trace)
        tt.synchronize_device(self.d)
        self.tail_trace = None
        if split:
            # Warmup above issued both parts together, in original order.
            # Continue the same Program.begin/end scope during capture.
            tail = tt.begin_trace_capture(self.d, cq_id=0)
            try:
                self._commit_tail()
            finally:
                tt.end_trace_capture(self.d, tail, cq_id=0)
                self.traces.append(tail)
            tt.synchronize_device(self.d)
            self.tail_trace = tail
        return trace

    def _check_communications(self):
        # The reserved region is used by attention. Test the actual communication
        # programs in isolation with the warmed buffers, before restoring the seed.
        def invoke(node):
            op, ports = node
            self.target.submit(op, [self.target.buffers[x] for x in ports])

        block = self.target.blocks

        def replay(layer):
            self.target.section = f"experts.{layer}"
            # A partial slice would skip the dispatch completion and leave
            # Combine in flight. Drain all senders and their receives per scan.
            dist.barrier()
            for number, node in enumerate(block[f"experts.{layer}"]):
                if self.device_timing:
                    self.target.timer_number = number
                invoke(node)

        self.workspace.sentinel([lambda: replay(0), lambda: replay(39)])

    def run(self):
        if self.traces:
            raise RuntimeError("A fresh model instance is required for a cold window")
        try:
            self.cache.reset()
            self.host.prime(self.anchors)
            self.draft_trace = self._capture(lambda: drafter.propose(self.draft))
            self.target_trace = self._capture(self._verify, split=self.ledger is None)
            self._check_communications()
            self.cache.reset()
            with self.host.inference():
                result = run_window(self, self.config)
            if self.ledger:
                self.ledger.finish()
            save("run", result)
            return result
        finally:
            integrity.finish(self.d, self.device_weights.rows, self.ready)

    def close(self):
        try:
            tt.synchronize_device(self.d)
            for trace in reversed(self.traces):
                tt.release_trace(self.d, trace)
            self.traces.clear()
        finally:
            try:
                if self.host:
                    self.host.close()
                    self.host = None
            finally:
                integrity.release_pads(self.pads)
