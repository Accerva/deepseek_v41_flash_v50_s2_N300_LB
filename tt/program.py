# SPDX-License-Identifier: Apache-2.0
"""Build native TTNN descriptors for a fixed 2×4 Wormhole mesh.

The operator catalogue describes the kernel ABI, core sets and FIFO sizes. No
device allocation address or fabric connection can survive a mesh reopen.
Resolve them from the actual tensors, semaphores and validated routes at construction.
"""

import json
from collections import Counter
from pathlib import Path

import ttnn as tt

from . import ep_combine, ep_dispatch, implicit_mcast, implicit_rs
from .model_config import CONFIG

KERNELS = Path(__file__).parent / "kernels"
FORMATS = {0: tt.float32, 5: tt.bfloat16, 6: tt.bfloat8_b, 7: tt.bfloat4_b, 24: tt.uint32}
NATIVE = {
    "add": tt.add,
    "all_gather": tt.all_gather,
    "allocate_tensor_on_device": tt.allocate_tensor_on_device,
    "matmul": tt.matmul,
    "multiply": tt.multiply,
    "rms_norm": tt.rms_norm,
    "sigmoid": tt.sigmoid,
    "slice": lambda x, start, end: x[:, :, start:end],
    "softmax": tt.softmax,
    "softplus": tt.softplus,
    "sqrt": tt.sqrt,
    "subtract": tt.subtract,
    "to_layout": tt.to_layout,
    "typecast": tt.typecast,
}


def cores(rectangles):
    return tt.CoreRangeSet({tt.CoreRange(tt.CoreCoord(x, y), tt.CoreCoord(u, v)) for x, y, u, v in rectangles})


def engine(spec):
    if spec == "W":
        return tt.WriterConfigDescriptor()
    if spec == "R":
        return tt.ReaderConfigDescriptor()
    _, math, approx, fp32, unpack = spec
    cfg = tt.ComputeConfigDescriptor(
        math_fidelity=getattr(tt.MathFidelity, math), math_approx_mode=approx, fp32_dest_acc_en=fp32
    )
    if unpack:
        mode = tt.UnpackToDestMode
        cfg.unpack_to_dest_mode.extend([mode.UnpackToDestFp32 if i in unpack else mode.Default for i in range(32)])
    return cfg


def packet_layout(spec, kernels):
    """Reserve private immutable headers on the actual TX cores, including Draft."""
    buffers = list(spec["circular_buffers"])
    for key in spec["kernels"]:
        k = kernels[key]
        source = k["source"]
        if source == "mhc/multicast_send.cpp":
            index, slots = 2, 16  # four ready packets, one reduction, up to ten gather packets
        elif source == "mla/qkv_multicast.cpp":
            index, slots = 2, 8   # four ready packets and four data packets
        elif source in ("ccl/reduce_scatter_tx.cpp", "ccl/output_multicast.cpp"):
            waves, elements = k["compile_time_args"][:2]
            if waves not in (1, 4) or elements != 2048:
                raise ValueError(f"Unknown reduce-scatter packet geometry: {waves}, {elements}")
            index, slots = 5, 1 + 40 * waves
        else:
            continue
        old = [k["cores"], index, 24, 512, 1, None, 0]
        if k["engine"] != "W" or buffers.count(old) != 1:
            raise ValueError(f"Invalid sender descriptor for {source}")
        buffers[buffers.index(old)] = [k["cores"], index, 24, slots * 256, 1, None, 0]
    return buffers


def circular_buffer(spec, tensors):
    rects, index, fmt, size, depth, addr, offset = spec
    work = cores(rects)
    formats = [tt.CBFormatDescriptor(buffer_index=index, data_format=FORMATS[fmt], page_size=size)]
    if addr is None:
        return tt.CBDescriptor(total_size=size * depth, core_ranges=work, format_descriptors=formats)
    if not addr.startswith("@"):
        raise ValueError(f"Unbound circular buffer {addr}")
    desc = tt.cb_descriptor_from_sharded_tensor(
        index, tensors[int(addr[1:])], address_offset=offset, total_size=size * depth, core_ranges=work
    )
    desc.format_descriptors = formats
    return desc


def load(name):
    return json.loads((CONFIG / "programs" / f"{name}.json").read_text())


def _rank_ports(ports, rank):
    """Translate absolute EP rank order to legacy tensor slots indexed by XOR distance."""
    # W2 emits four destination pages. Checks and folds consume four source
    # pages in the same absolute order. Distance zero aliases the local send.
    # Exchange descriptors already use distances 1, 2, 3 and have no local port.
    local = "ep.sendbuf.0"
    if local not in ports:
        return ports
    start = ports.index(local)
    group = ports[start : start + 4]
    sends = [local, "ep.sendbuf.1", "ep.sendbuf.2", "ep.sendbuf.3"]
    receives = [local, "draft.ex.mesh.nrecv.1", "draft.ex.mesh.nrecv.2", "draft.ex.mesh.nrecv.3"]
    if group not in (sends, receives):
        raise ValueError(f"Invalid EP rank group {group}")
    return ports[:start] + [group[rank ^ peer] for peer in range(4)] + ports[start + 4 :]


def allocate(d, plans):
    """Allocate the union of live DRAM tensors once, including shared receivers."""
    buffers = {}
    layouts = {}
    for plan in plans:
        for name, spec in plan["buffers"].items():
            if name in layouts:
                if spec != layouts[name]:
                    raise ValueError(f"Conflicting shapes for {name}")
                continue
            dims, dtype, layout = spec
            layouts[name] = spec
            buffers[name] = tt.allocate_tensor_on_device(
                tt.Shape(dims), getattr(tt, dtype.lower()), getattr(tt, layout + "_LAYOUT"), d, tt.DRAM_MEMORY_CONFIG
            )
    return buffers


class Program:
    def __init__(self, model, plan, catalogue, *, draft):
        self.model = model
        self.rank = model.rank
        self.fabric = model.fabric
        self.draft = draft
        self.controls = model.device_weights.controls["draft.mhc" if draft else "mhc"]
        self.boundary = 0
        self.section = None
        self.tables = catalogue
        self.blocks = {
            name: [[op, _rank_ports(ports, self.rank), *rest] for op, ports, *rest in nodes]
            for name, nodes in plan["blocks"].items()
        }
        workspace = model.workspace
        self.buffers = (
            model.buffers | model.device_weights.weights | {"l1." + n: v for n, v in workspace.tensors.items()}
        )
        self.registers = {
            f"!{name}.{i}": value for name, group in workspace.semaphores.items() for i, value in enumerate(group)
        }
        self.registers.update({f"^{mask}": self.rank ^ mask for mask in range(4)})
        self.constants = {
            "%device": model.d,
            "%ring": tt.Topology.Ring,
            "%DRAM_MEMORY_CONFIG": tt.DRAM_MEMORY_CONFIG,
            "%TILE_LAYOUT": tt.TILE_LAYOUT,
            "%ROW_MAJOR_LAYOUT": tt.ROW_MAJOR_LAYOUT,
        }
        self.constants.update(
            {"%" + n: getattr(tt, n) for n in ("float32", "bfloat16", "bfloat8_b", "uint32", "int32")}
        )
        for math in ("HiFi2", "HiFi3", "HiFi4"):
            self.constants["%" + math] = tt.WormholeComputeKernelConfig(
                math_fidelity=getattr(tt.MathFidelity, math),
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )

    def descriptor(self, spec, tensors, chip):
        if self.section is None:
            raise RuntimeError("Missing TP8 slot owner")
        # A trace captures concrete addresses per layer. Never mutate the
        # catalogue shared by the draft, target and isolated guard replays.
        table = self.tables["kernels"]
        for protocol in (implicit_mcast, implicit_rs):
            spec, table = protocol.patch(
                spec, table, self.section, self.draft, self.model.workspace.long_ctx, chip
            )
        for protocol in (ep_combine, ep_dispatch):
            spec, table = protocol.patch(
                spec, table, self.section, self.draft, self.model.workspace.long_ctx, chip, self.rank
            )
        addresses = [x.buffer_address() for x in tensors]

        def resolve(words):
            out = []
            for v in words:
                if type(v) is int:
                    out.append(v)
                elif v[0] == "@":
                    out.append(addresses[int(v[1:])])
                elif v[0] == "+":
                    name, offset = v[1:].split(".")
                    out.append(self.buffers["l1." + name].buffer_address() + int(offset))
                elif v == "#controls":
                    out.extend(self.controls[self.boundary])
                elif v == "#tile":
                    out.append(160 * self.boundary)
                elif v == "#norm":
                    out.append(self.boundary)
                else:
                    out.append(self.registers[v])
            return out

        kernels = []
        striped = set()
        for name in spec["kernels"]:
            k = table[name]
            args = tt.RuntimeArgs()
            for xy, words in k["runtime_args"].items():
                x, y = map(int, xy.split(","))
                values = resolve(words)
                if k["source"] in ("mhc/multicast_send.cpp", "mla/qkv_multicast.cpp"):
                    peers = values[15 if k["source"].startswith("mhc/") else 11]
                    if not 1 <= peers <= 4:
                        raise ValueError(f"Invalid handshake header count: {peers}")
                if k["source"] in ("ccl/reduce_scatter_tx.cpp", "ccl/output_multicast.cpp"):
                    if (not 1 <= values[3] <= 4 or values[8:10] != [0, 1]
                            or (chip, values[6], 0) not in self.fabric.direct):
                        raise ValueError(f"Unexpected reduction route on chip {chip}")
                    if (chip, values[6], 1) in self.fabric.direct:
                        values[9] = 2
                        striped.add((len(kernels), xy, values[6]))
                args[x][y] = values
            # WH Reader uses NoC0, Writer NoC1. QKV endpoints use Writers
            # (RMS or projection). mHC and reduction consumers are Readers.
            dm = "R" if k["source"] == "mla/qkv_multicast.cpp" else k["engine"]
            kernels.append(
                tt.KernelDescriptor(
                    kernel_source=str(KERNELS / k["source"]),
                    core_ranges=cores(k["cores"]),
                    config=engine(dm),
                    compile_time_args=resolve(k["compile_time_args"]),
                    runtime_args=args,
                )
            )
        cbs = [circular_buffer(cb, tensors) for cb in packet_layout(spec, table)]
        sems = [
            tt.SemaphoreDescriptor(id=i, core_ranges=cores(work), initial_value=value)
            for i, work, value in spec["semaphores"]
        ]
        desc = tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        claimed = set()
        for op, xy, dst in spec["connections"]:
            x, y = map(int, xy.split(","))
            if isinstance(dst, list):
                self.fabric.connect(desc, op, chip, None, x, y, claimed=claimed, peer=self.rank ^ dst[1])
            else:
                key = (op, xy, dst)
                self.fabric.connect(desc, op, chip, dst, x, y, claimed=claimed, stripe=key in striped)
                striped.discard(key)
        if striped:
            raise RuntimeError(f"Missing second sender for {striped}")
        return desc

    def submit(self, op, tensors):
        ids = self.tables["operators"][op]
        programs = self.tables["programs"]
        if len(ids) == 1:
            desc = self.descriptor(programs[ids[0]], tensors, 0)
        else:
            desc = tt.MeshProgramDescriptor()
            for chip, name in enumerate(ids):
                point = tt.MeshCoordinate(chip // 4, chip % 4)
                desc[tt.MeshCoordinateRange(point, point)] = self.descriptor(programs[name], tensors, chip)
        tt.generic_op(tensors, desc)

    def begin(self):
        self.done = set()
        self.uses = Counter()
        for block in self.blocks.values():
            for node in block:
                self.uses.update(self.inputs(node))

    @staticmethod
    def inputs(node):
        kw = node[2] if len(node) == 4 else {}
        return [s for s in (*node[1], *kw.values()) if isinstance(s, str) and s.startswith("$")]

    def value(self, item):
        if isinstance(item, list):
            return tt.Shape(item)
        if not isinstance(item, str):
            return item
        return self.constants[item] if item.startswith("%") else self.buffers[item]

    def run(self, module, index=None):
        """Issue one named layer section, dropping transient tensors at their last use."""
        name = module if index is None else f"{module}.{index}"
        if name in self.done:
            raise RuntimeError(f"Duplicate trace section {name}")
        self.done.add(name)
        self.section = name
        if not self.draft and self.model.ledger:
            self.model.ledger.mark(module, -1 if index is None else index)
        for node in self.blocks[name]:
            op, ports = node[:2]
            if len(node) == 2:
                self.submit(op, [self.buffers[x] for x in ports])
            else:
                kwargs, dst = node[2:]
                self.buffers[dst] = NATIVE[op](
                    *(self.value(a) for a in ports), **{k: self.value(a) for k, a in kwargs.items()}
                )
                if dst.startswith("$") and self.uses[dst] == 0:
                    del self.buffers[dst]
            for ref in self.inputs(node):
                self.uses[ref] -= 1
                if self.uses[ref] == 0:
                    del self.buffers[ref]

    def end(self):
        if self.done != self.blocks.keys() or any(self.uses.values()):
            raise RuntimeError(f"Unissued sections {self.blocks.keys() - self.done}")


class TimedProgram(Program):
    """Device-only per-program timestamps. The normal Program path above is unchanged."""

    def begin(self):
        super().begin()
        if self.draft:
            self.model.ledger.observer.begin_draft()

    def end(self):
        super().end()
        if self.draft:
            self.model.ledger.observer.end_draft()

    def descriptor(self, spec, tensors, chip):
        if self.section is None:
            raise RuntimeError("Missing TP8 slot owner")
        # A trace captures concrete addresses per layer. Never mutate the
        # catalogue shared by the draft, target and isolated guard replays.
        table = self.tables["kernels"]
        for protocol in (implicit_mcast, implicit_rs):
            spec, table = protocol.patch(
                spec, table, self.section, self.draft, self.model.workspace.long_ctx, chip
            )
        for protocol in (ep_combine, ep_dispatch):
            spec, table = protocol.patch(
                spec, table, self.section, self.draft, self.model.workspace.long_ctx, chip, self.rank
            )
        addresses = [x.buffer_address() for x in tensors]

        def resolve(words):
            out = []
            for v in words:
                if type(v) is int:
                    out.append(v)
                elif v[0] == "@":
                    out.append(addresses[int(v[1:])])
                elif v[0] == "+":
                    name, offset = v[1:].split(".")
                    out.append(self.buffers["l1." + name].buffer_address() + int(offset))
                elif v == "#controls":
                    out.extend(self.controls[self.boundary])
                elif v == "#tile":
                    out.append(160 * self.boundary)
                elif v == "#norm":
                    out.append(self.boundary)
                else:
                    out.append(self.registers[v])
            return out

        kernels = []
        striped = set()
        for name in spec["kernels"]:
            k = table[name]
            args = tt.RuntimeArgs()
            for xy, words in k["runtime_args"].items():
                x, y = map(int, xy.split(","))
                values = resolve(words)
                if k["source"] in ("mhc/multicast_send.cpp", "mla/qkv_multicast.cpp"):
                    peers = values[15 if k["source"].startswith("mhc/") else 11]
                    if not 1 <= peers <= 4:
                        raise ValueError(f"Invalid handshake header count: {peers}")
                if k["source"] in ("ccl/reduce_scatter_tx.cpp", "ccl/output_multicast.cpp"):
                    if (not 1 <= values[3] <= 4 or values[8:10] != [0, 1]
                            or (chip, values[6], 0) not in self.fabric.direct):
                        raise ValueError(f"Unexpected reduction route on chip {chip}")
                    if (chip, values[6], 1) in self.fabric.direct:
                        values[9] = 2
                        striped.add((len(kernels), xy, values[6]))
                args[x][y] = self.model.ledger.observer.args(
                    self.draft, self.section, self.timer_number, k["source"], values)
            # WH Reader uses NoC0, Writer NoC1. QKV endpoints use Writers
            # (RMS or projection). mHC and reduction consumers are Readers.
            dm = "R" if k["source"] == "mla/qkv_multicast.cpp" else k["engine"]
            kernels.append(
                tt.KernelDescriptor(
                    kernel_source=self.model.ledger.observer.kernel(k["source"], KERNELS),
                    core_ranges=cores(k["cores"]),
                    config=engine(dm),
                    compile_time_args=resolve(k["compile_time_args"]),
                    runtime_args=args,
                )
            )
        cbs = [circular_buffer(cb, tensors) for cb in packet_layout(spec, table)]
        sems = [
            tt.SemaphoreDescriptor(id=i, core_ranges=cores(work), initial_value=value)
            for i, work, value in spec["semaphores"]
        ]
        desc = tt.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        claimed = set()
        for op, xy, dst in spec["connections"]:
            x, y = map(int, xy.split(","))
            if isinstance(dst, list):
                self.fabric.connect(desc, op, chip, None, x, y, claimed=claimed, peer=self.rank ^ dst[1])
            else:
                key = (op, xy, dst)
                self.fabric.connect(desc, op, chip, dst, x, y, claimed=claimed, stripe=key in striped)
                striped.discard(key)
        if striped:
            raise RuntimeError(f"Missing second sender for {striped}")
        return desc

    def run(self, module, index=None):
        """Issue one named layer section, dropping transient tensors at their last use."""
        name = module if index is None else f"{module}.{index}"
        if name in self.done:
            raise RuntimeError(f"Duplicate trace section {name}")
        self.done.add(name)
        self.section = name
        for number, node in enumerate(self.blocks[name]):
            op, ports = node[:2]
            self.timer_number = number
            if op != "allocate_tensor_on_device":
                label = f"{name}/{number}/{op}"
                if self.draft:
                    self.model.ledger.observer.mark_draft(label, -1 if index is None else index)
                else:
                    self.model.ledger.mark(label, -1 if index is None else index)
            if len(node) == 2:
                self.submit(op, [self.buffers[x] for x in ports])
            else:
                kwargs, dst = node[2:]
                self.buffers[dst] = NATIVE[op](
                    *(self.value(a) for a in ports), **{k: self.value(a) for k, a in kwargs.items()}
                )
                if dst.startswith("$") and self.uses[dst] == 0:
                    del self.buffers[dst]
            for ref in self.inputs(node):
                self.uses[ref] -= 1
                if self.uses[ref] == 0:
                    del self.buffers[ref]
