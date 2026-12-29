# SPDX-License-Identifier: Apache-2.0
"""TP8 first-hop routing, EP32 unicast and persistent on-chip resources."""

import json

import torch
import ttnn as tt

from . import ep_combine, ep_dispatch, implicit_mcast, implicit_rs
from .mesh import CONFIG, gather, save


def _point(chip):
    return tt.MeshCoordinate(chip // 4, chip % 4)


def _ep_worker(chip, mask):
    # Only chips 5 and 6 have separate port workers for masks 1 and 3.
    return 0 if mask == 3 and chip not in (5, 6) else mask - 1


def _cores(*rectangles):
    return tt.CoreRangeSet({tt.CoreRange(tt.CoreCoord(x, y), tt.CoreCoord(u, v)) for x, y, u, v in rectangles})


class Fabric:
    """Verify TP8 and inter-mesh first hops before any worker connects to an EDM."""

    def __init__(self, d, rank):
        self.d, self.rank = d, rank
        plan = json.loads((CONFIG / "planes.json").read_text())
        self.direct = {(i, j, k): c for r, i, p, j, k, c in plan["direct"] if r == p == rank}
        self.ep = {(i, mask): (k, c) for r, i, mask, k, c in plan["ep"] if r == rank}
        ids = [int(d.get_device_id(_point(i))) for i in range(8)]
        if (plan["selection"] != "C" or ids != plan["device_ids"][rank]
                or len(self.direct) != 32 or len(self.ep) != 24):
            raise RuntimeError(f"Unqualified mesh or routing plan on rank {rank}: {ids}")
        self.nodes = [d.get_fabric_node_id(_point(i)) for i in range(8)]
        self.remote = {
            (chip, peer): type(src)(type(src.mesh_id)(peer), chip)
            for chip, src in enumerate(self.nodes) for peer in range(4) if peer != rank
        }
        for chip, node in enumerate(self.nodes):
            if (int(node.mesh_id), int(node.chip_id)) != (rank, chip):
                raise RuntimeError(f"Unexpected fabric endpoint {node} for rank {rank}, chip {chip}")
            self._check_ports(chip)
        for (i, j, k), channel in self.direct.items():
            # ETH 0 also occurs on the qualified symmetric 5-6 link.
            # Exclude MMIO/remote pairs by edge, and check both channel endpoints.
            if k and (tuple(sorted((i, j))) not in ((1, 2), (5, 6), (0, 4), (1, 5), (2, 6), (3, 7))
                      or self.direct.get((j, i, k)) != channel):
                raise RuntimeError("Attempt to take the dispatch tunnel")
            if self._port(self.nodes[i], self.nodes[j], k)[1] != channel:
                raise RuntimeError(f"TP8 route changed on {i}->{j} plane {k}")
        save("plane_binding", gather(dict(rank=rank, ids=ids, tp=len(self.direct), ep=len(self.ep),
                                          ep_link1=sum(k for k, _ in self.ep.values()))))
        # The worker coordinates packed into the 2-D NoC routing tables are
        # translated coordinates on an 8×8 worker grid starting at (18, 18).
        for worker in range(64):
            x, y = worker % 8, worker // 8
            p = d.worker_core_from_logical_core(tt.CoreCoord(x, y))
            if (p.x, p.y) != (18 + x, 18 + y):
                raise RuntimeError(f"Incompatible translated NoC coordinate {p} for worker {worker}")

    def _port(self, src, dst, plane=0):
        if plane not in tt.get_forwarding_link_indices(self.d, src, dst):
            raise RuntimeError(f"No forwarding link {plane} from {src} to {dst}")
        return tuple(tt.compute_fabric_connection_rt_args(self.d, src, [dst], [plane], [0], [1])[:2])

    def _check_ports(self, chip):
        """One TP8 producer per first-hop port. The reduction order is fixed."""
        src = self.nodes[chip]
        groups = {}
        for mask in (7, 6, 3, 2, 5, 4, 1):
            peer = chip ^ mask
            port = self._port(src, self.nodes[peer])
            groups.setdefault(port, set()).add(peer)
        left = set(range(chip // 4 * 4, chip))
        right = set(range(chip + 1, chip // 4 * 4 + 4))
        other = {i ^ 4 for i in range(chip // 4 * 4, chip // 4 * 4 + 4)}
        if any(branch not in (left, right, other) for branch in groups.values()):
            raise RuntimeError(f"Incompatible 2×4 multicast routes on chip {chip}: {groups}")
        # One EP worker must cover exactly one forwarding port. Verify both
        # destinations when two masks share the same transmit core.
        egress = {}
        for mask in (1, 2, 3):
            peer = self.rank ^ mask
            dst = self.remote[chip, peer]
            if (int(dst.mesh_id), int(dst.chip_id)) != (peer, chip):
                raise RuntimeError(f"Unexpected peer endpoint {dst} on chip {chip}")
            x = _ep_worker(chip, self.rank ^ peer)
            plane, channel = self.ep[chip, self.rank ^ peer]
            port = self._port(src, dst, plane)
            if port[1] != channel or plane != int(chip in (1, 2, 5, 6)):
                raise RuntimeError(f"EP32 route changed on chip {chip} to rank {peer}")
            if egress.setdefault(x, port) != port or len(set(egress.values())) != len(egress):
                raise RuntimeError(f"Incompatible EP32 routing on chip {chip}: {egress}")

    def connect(self, desc, op, chip, dst, x, y, *, claimed, peer=None, stripe=False):
        """Bind the physical sender core and append the runtime's connection words."""
        src = self.nodes[chip]
        if peer is None:
            node = self.nodes[dst]
            planes = (0, 1) if stripe else (0,)
            if stripe and (chip, dst, 1) not in self.direct:
                raise RuntimeError("Unqualified TP8 stripe")
        else:
            if (x, y) != (_ep_worker(chip, self.rank ^ peer), 0) or dst is not None:
                raise ValueError(f"Invalid EP32 endpoint {chip}, {peer}, {(x, y)}")
            node = self.remote[chip, peer]
            # Each fused notification uses the same VC and plane as its payload.
            planes = (self.ep[chip, self.rank ^ peer][0],)
        used = set()
        for plane in planes:
            words = list(tt.setup_fabric_connection(self.d, src, node, plane, desc, tt.CoreCoord(x, y)))
            if len(words) != 3 or words[0] in claimed or used.intersection(words[1:]) or words[1] == words[2]:
                raise RuntimeError(f"Aliased EDM or flow-control state {chip} {words}")
            claimed.add(words[0])
            used.update(words[1:])
            desc.kernels[op].runtime_args[x][y].extend(words)


class Workspace:
    """The two device traces reuse the same 640 KiB per worker on one command queue."""

    def __init__(self, d, long_ctx, sweet):
        self.d = d
        self.long_ctx = long_ctx
        self.tensors = {}
        self.semaphores = {}
        self._handles = []

        all_workers = _cores((0, 0, 7, 7))
        comm = _cores((0, 5, 7, 6), (0, 7, 1, 7))
        mix = _cores((0, 0, 7, 1), (0, 2, 3, 2))
        helpers = _cores((0, 0, 6, 0))
        fold = _cores((0, 6, 7, 6), (0, 7, 1, 7))

        def tiles(name, *shape):
            self.tensors[name] = tt.allocate_tensor_on_device(
                tt.Shape(list(shape)), tt.bfloat16, tt.TILE_LAYOUT, d, tt.L1_MEMORY_CONFIG
            )

        def sharded(name, dtype, workers, count, height, width):
            layout = tt.ROW_MAJOR_LAYOUT if dtype == tt.uint32 else tt.TILE_LAYOUT
            spec = tt.ShardSpec(workers, (height, width), tt.ShardOrientation.ROW_MAJOR)
            mem = tt.MemoryConfig(tt.TensorMemoryLayout.HEIGHT_SHARDED, tt.BufferType.L1, spec)
            shape = tt.Shape([count * height, width])
            self.tensors[name] = tt.allocate_tensor_on_device(shape, dtype, layout, d, mem)
            return self.tensors[name]

        def flags(name, count, cores=all_workers):
            group = [tt.create_global_semaphore(d, cores, 0) for _ in range(count)]
            self._handles.extend(group)
            self.semaphores[name] = tuple(tt.get_global_semaphore_address(v) for v in group)

        tiles("actbuf", 1, 768, 32, 96)
        tiles("gate_scratch", 1, 768, 32, 96)
        tiles("x", 1, 1, 128, 5120)
        self.pool = sharded("pool", tt.bfloat16, all_workers, 64, 640, 512)
        sharded("mhc_bcast", tt.uint32, mix, 20, 1, 1024)
        sharded("mhc_x", tt.float32, mix, 20, 128, 32)
        sharded("mhc_y", tt.float32, mix, 20, 32, 32)
        sharded("mhc_fold", tt.bfloat16, fold, 10, 64, 32)
        sharded("qkv_part", tt.float32, helpers, 7, 96, 32)
        if long_ctx:
            tiles("moe_in_tile", 1, 32, 5120)
            tiles("qr_out", 1, 32, 1280)
            tiles("kr_out", 1, 32, 512)
            flags("flash", 4)
        else:
            flags("kv", 1, _cores((0, 0, 7, 3)))
        tiles("oa", 1, 32, 1024)

        flags("mhc", 7)
        # TP8 multicast has its own even/odd completion words. All eight
        # sources must finish before the next gather can retire. A sender
        # starting i+2 has therefore received every peer's i+1, so that
        # peer's old slot i is free. Trace warmups and ledger replays drain.
        flags("tp8", 2, all_workers)
        flags("mhc_y", 1)
        flags("mhc_mix", 1)
        flags("qkv", 3)
        flags("projection", 9)
        flags("experts", 5)
        flags("dense", 5)
        flags("flow", 2, comm)
        flags("packet", 5, comm)
        flags("w2", 37, comm)
        flags("ob", 10, comm)
        flags("draft_ob", 10, comm)
        flags("draft_flow", 2, comm)
        flags("draft_projection", 6)
        if sweet:
            flags("draft_qkv", 3)
        else:
            flags("draft_qkv", 1, helpers)
            flags("draft_norm", 1, comm)

        # A distinct allocation outlives every program. Workers 0..49 store
        # Combine pages and 52..63 hold Dispatch payloads. It never aliases KV.
        ep = sharded("ep", tt.uint32, all_workers, 64, 48, 512)
        for protocol in (implicit_mcast, implicit_rs, ep_combine, ep_dispatch):
            protocol.allocate(flags, all_workers, comm, mix, helpers, fold)

        tt.synchronize_device(d)
        layout = dict(base=ep.buffer_address(), pool=self.pool.buffer_address(), size=96 * 1024,
                      completion={k: list(v) for k, v in self.semaphores.items() if k.startswith("ep")})
        layouts = gather(layout)
        save("ep_layout", layouts)
        base, pool = layout["base"], layout["pool"]
        sems = [x for group in layout["completion"].values() for x in group]
        if (not all(row == layout for row in layouts) or not sems or len(set(sems)) != len(sems)
                or not (base + layout["size"] <= pool or pool + 640 * 1024 <= base)
                or any(base <= x < base + layout["size"] for x in sems)):
            raise RuntimeError(f"Inconsistent EP32 L1 mapping {layouts}")

    def sentinel(self, replay):
        """Scan L1 scratch before installing live KV state. Restore every tile on exit."""
        callbacks = [replay] if callable(replay) else list(replay)
        if not callbacks:
            raise ValueError("A sentinel check requires at least one device replay")
        workers, lo, hi = (64, 384, 544) if self.long_ctx else (32, 128, 640)

        def guard(x):
            # One height row is 512 BF16 values. Both ends are 32-row tile boundaries.
            return x.view(torch.int32).reshape(8, 64, 640, 256)[:, :workers, lo:hi]

        def read():
            tensor = tt.to_torch(self.pool, mesh_composer=tt.ConcatMeshToTensor(self.d, dim=0))
            return tensor.as_subclass(torch.Tensor).contiguous()

        def write(host):
            pin = tt.from_torch(
                host, dtype=tt.bfloat16, layout=tt.TILE_LAYOUT, mesh_mapper=tt.ShardTensorToMesh(self.d, dim=0)
            )
            tt.copy_host_to_device_tensor(pin, self.pool)
            tt.synchronize_device(self.d)

        saved = read().clone()
        pattern = saved.clone()
        # Finite BF16 values avoid NaN payload canonicalization by the host converter.
        rng = torch.Generator().manual_seed(4106)
        bits = pattern.view(torch.int16).reshape(8, 64, 640, 512)[:, :workers, lo:hi]
        bits.random_(0x1000, 0x3F80, generator=rng)
        expected = guard(pattern)
        diffs = []
        try:
            write(pattern)
            ok = gather(torch.equal(guard(read()), expected))
            if not all(ok):
                raise RuntimeError(f"L1 sentinel initialization failed on {ok}")
            for run in callbacks:
                run()
                tt.synchronize_device(self.d)
                diffs.append(int((guard(read()) != expected).count_nonzero()))
        finally:
            write(saved)
        scans = gather(dict(words=sum(diffs), workers=workers, scans=len(diffs), per_scan=diffs))
        result = dict(guard_kib=[lo, hi], by_rank=scans)
        save("sentinel", result)
        if any(row["words"] for row in scans):
            raise RuntimeError(f"Device replay modified reserved KV space: {result}")
        return result
