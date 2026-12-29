# SPDX-License-Identifier: Apache-2.0
"""Bind EP32 Dispatch to dedicated remote L1 mailboxes on the same TP chip.

Every peer must see both completions of layer i+1 before sending i+2.
Each is issued after the peer's local gather_pack (or Draft copy)
of i, so neither the early payload nor its completion can lap the reader.
The two traces have separate slots. Mesh drains cover the odd Draft wrap
and isolated guard replays. No queue position is inferred at replay time.
"""

_PAYLOAD = "ccl/dispatch_payload.cpp"
_HEADER = "ccl/dispatch_header.cpp"
_PACK = "ccl/gather_pack.cpp"
# (wire bytes here, valid Draft payload pages after the 1 KiB routing header).
# Target sends the 40 KiB of activations earlier in the split-reader program.
_TERMINAL = {_HEADER: (1024, 0), "draft/dispatch_exchange.cpp": (28672, 25), "draft/dispatch_link.cpp": (16384, 14)}


def allocate(flags, all_workers, comm, mix, helpers, fold):
    # 0..11 complete Target routing headers and Draft wire images.
    # 12..17 independently complete the earlier Target activation program.
    flags("epd", 18, all_workers)


def _xy(worker):
    return (18 + worker % 8) | ((18 + worker // 8) << 8)


def _pack(kernel, base, rank):
    # The former DRAM layout is [lane, ascending nonlocal rank, 5 x 2 KiB].
    # Each pack reader consumes three strips. At most one peer boundary
    # falls inside a group and no group crosses into a different lane.
    peers = [_xy(base + (rank ^ peer) - 1) for peer in range(4) if peer != rank]
    args = {}
    if kernel["engine"] != "R" or kernel["compile_time_args"] != [2, 4096]:
        raise ValueError("Unexpected gather_pack reader")
    for xy, words in kernel["runtime_args"].items():
        x, y = map(int, xy.split(","))
        first = 3 * (x + 8 * y - 32)
        if words != ["@0", first] or not 0 <= first < 60:
            raise ValueError(f"Unknown gather_pack strip on {xy}")
        lane, strip = divmod(first, 15)
        peer, off = divmod(strip, 5)
        take = min(3, 5 - off)
        args[xy] = ["+ep.0", peers[peer], lane * 10240 + off * 2048, take * 2048,
                    peers[peer + 1] if take < 3 else 0, lane * 10240]
    if len(args) != 20:
        raise ValueError("Incomplete gather_pack cover")
    return dict(kernel, compile_time_args=[], runtime_args=args)


def patch(spec, table, section, draft, long_ctx, chip, rank):
    """Replace only the port kernel's descriptor, preserving its physical binding."""
    # The first routing pass fills the two DMs' common LUT on workers 3..63.
    # Per-worker EP [72,88) KiB excludes both RX rings and checked BF16 outputs.
    # Only the three port workers may stage more than 72 KiB of TX data.
    rankers = [k for k in spec["kernels"] if table[k]["source"] == "moe/rank_pair.cpp"]
    if rankers:
        if draft or len(rankers) != 2 or not section.startswith("experts."):
            raise ValueError(f"Unbound Target router at {section}")
        updates = {}
        for key in rankers:
            worker_args = table[key]["runtime_args"]
            if len(worker_args) != 64 or any(w[4] != x + 8 * y for x in range(8) for y in range(8)
                                             for w in [worker_args[f"{x},{y}"]]):
                raise ValueError("LUT residency requires a row-major 8x8 Tensix grid")
            args = {xy: [*w[:5], "+ep.73728", int(section == "experts.0"), *w[5:]]
                    for xy, w in worker_args.items()}
            updates[key] = dict(table[key], runtime_args=args)
        return spec, table | updates
    selected = [k for k in spec["kernels"]
                if table[k]["source"] in (_PAYLOAD, _PACK) or table[k]["source"] in _TERMINAL]
    if not selected:
        return spec, table
    key, = selected
    kernel = table[key]
    source = kernel["source"]
    block, _, index = (section or "").partition(".")
    if (block != "experts" or not index.isdecimal() or int(index) >= (3 if draft else 40)
            or draft != source.startswith("draft/") or chip not in range(8) or rank not in range(4)):
        raise ValueError(f"Missing Dispatch owner {section!r}: {source} on {rank}/{chip}")
    base = 52 + 6 * int(draft) + 3 * (int(index) & 1)
    if source == _PACK:
        return spec, table | {key: _pack(kernel, base, rank)}

    # Port and stream index depend only on chip and XOR mask. Both ends
    # therefore agree on the receiving port and its slot, even for mask 3.
    ports = ((1,), (2,), (3,)) if chip in (5, 6) else ((1, 3), (2,))
    ordinal = spec["kernels"].index(key)
    expected = [[ordinal, f"{p},0", ["peer", masks[-1]]] for p, masks in enumerate(ports)]
    if (kernel["engine"] != "W" or sorted(spec["connections"]) != expected
            or set(kernel["runtime_args"]) != {p[1] for p in expected}):
        raise ValueError(f"Incompatible physical Dispatch owners on chip {chip}")
    if source == _PAYLOAD:
        old_ct = new_ct = [4, 2, 1024]
        old_bytes, cb_bytes = 41984, 40960 + 20 * 256
    else:
        nbytes, pages = _TERMINAL[source]
        old_ct = [0, 4, 2, 1024] + ([] if draft else [4096, 4])
        new_ct = [nbytes, pages, 2, 1024]
        # One TX image and up to two concurrent receives. Each logical
        # destination owns its own immutable header per 4 KiB fragment.
        old_bytes, cb_bytes = 91136, 3 * nbytes + 2 * ((nbytes + 4095) // 4096) * 256
    buffers = list(spec["circular_buffers"])
    old = [kernel["cores"], 0, 24, old_bytes, 1, None, 0]
    if kernel["compile_time_args"] != old_ct or buffers.count(old) != 1:
        raise ValueError(f"Incompatible Dispatch CB or geometry for {source}")
    buffers[buffers.index(old)] = [kernel["cores"], 0, 24, cb_bytes, 1, None, 0]

    args = {}
    for port, masks in enumerate(ports):
        xy = f"{port},0"
        if source == _PAYLOAD:
            expected = ["@3", chip, len(masks)]
            words = [*expected, "+ep.0", _xy(port)]
        else:
            expected = [len(masks), "@6", "^0", int(port == 1)]
            # The last 4 KiB on each port is outside Combine's expanded
            # output. Two 1 KiB headers per parity, indexed by stream j.
            address = "+ep.0" if draft else f"+ep.{92 * 1024 + (int(index) & 1) * 2048}"
            words = [*expected, "@0", "@1" if draft else 0, chip, address, _xy(port)]
        for mask in masks:
            worker = base + mask - 1
            expected.append(f">send.{mask}")
            words.extend((f"^{mask}", _xy(port if source == _HEADER else worker)))
            if source == _PAYLOAD:
                words.append(f"!epd.{12 + worker - 52}")
            else:
                expected.extend((f">recv.{mask}", "@0", "@1", 0, 11, f"^{mask}"))
                words.append(f"!epd.{worker - 52}")
        if source == _HEADER:
            words.extend(f"!epd.{12 + base + mask - 1 - 52}" for mask in masks)
        if expected != kernel["runtime_args"][xy]:
            raise ValueError(f"Dispatch logical streams changed on {chip}/{xy}")
        args[xy] = words
    local = dict(kernel, compile_time_args=new_ct, runtime_args=args)
    return dict(spec, circular_buffers=buffers), table | {key: local}
