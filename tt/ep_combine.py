# SPDX-License-Identifier: Apache-2.0
"""Bind EP32 Combine to permanent, per-worker L1.

Each W2 encoder fills its own j slice on the physical injection worker.
One immutable contiguous buffer per peer contains 10 groups of 4 lanes.
Remote writes target a dedicated RX worker for each (mask, generation)
and notify the worker that owns the reciprocal physical send port. That
port retires all outgoing writes before waiting for its inbound streams.
The next program checks each j independently, writing the same 40 BF16
shards as before. No TX, RX, self or decoded interval overlaps another.

Each rank consumes all three inbound streams before entering the next
layer. To start i+2, a peer must have received our i+1, so we have
already checked i. Intervening reciprocal Dispatch further guarantees
that the peer has retired the previous Combine before sending the next,
including Draft layer 2 followed by an even layer 0. Standalone captures
drain the mesh at their boundaries.
"""

_ENCODE = ("ccl/encode_pages.cpp", "ccl/encode_bfp8.cpp")
_SEND = ("ccl/combine.cpp", "ccl/combine_bfp8.cpp", "ccl/exchange.cpp")
_CHECK = ("ccl/check_pages.cpp", "ccl/check_bfp8.cpp")
_UNSTRIPE = "ccl/unstripe.cpp"
_FOLD = "mhc/expert_fold_reader.cpp"
_ALL = _ENCODE + _SEND + _CHECK + (_UNSTRIPE, _FOLD)
_TX = "+ep.0"
_SELF = "+ep.49152"
_OUTPUT = "+ep.90112"


def allocate(flags, all_workers, comm, mix, helpers, fold):
    flags("epc", 6)


def _receive(mask, odd):
    return 40 + 3 * odd + mask - 1


def _endpoint(chip, mask, j, lane):
    if not mask:
        return 40 + j, _SELF
    shared = mask == 3 and chip not in (5, 6)
    return (0 if shared else mask - 1), f"+ep.{(j + 10 * shared) * 4 * lane}"


def _sender(spec, kernel, chip, rank, odd, lane):
    # The first hop is shared on six chips. The two software queues
    # must share exactly one hardware sender there (plan C).
    separate = chip in (5, 6)
    routes = {"0,0": [1] if separate else [1, 3], "1,0": [2]}
    if separate:
        routes["2,0"] = [3]
    if (len(spec["kernels"]) != 1 or kernel["runtime_args"].keys() != routes.keys()
            or len(spec["connections"]) != len(routes)
            or {xy for _, xy, _ in spec["connections"]} != routes.keys()
            or any(i or dst[0] != "peer" or dst[1] not in routes[xy] for i, xy, dst in spec["connections"])):
        raise ValueError(f"Unexpected EP32 Combine route owners on chip {chip}")
    args = {}
    for xy, masks in routes.items():
        words = kernel["runtime_args"][xy]
        if (words[0] != len(masks) or words[10::7] != [f"^{m}" for m in masks]
                or words[1:3] != [0, "^0"]):
            raise ValueError(f"Invalid Combine route for chip {chip} worker {xy}")
        row = [len(masks), chip, _TX, int(xy[0])]
        for mask in masks:
            row.extend((rank ^ mask, _receive(mask, odd), f"!epc.{odd * 3 + mask - 1}"))
        args[xy] = row + [0] * (10 - len(row))
    # Payloads already reside on the sending core. The only scratch is
    # a route template plus one immutable header per packet and peer.
    parts = (40 * lane + 4095) // 4096
    cb = max(map(len, routes.values())) * (parts + 1) * 256
    old, = spec["circular_buffers"]
    if old != [kernel["cores"], 0, 24, 91136, 1, None, 0]:
        raise ValueError("Unexpected Combine staging CB")
    spec = dict(spec, circular_buffers=[[*old[:3], cb, *old[4:]]])
    return spec, dict(kernel, compile_time_args=[lane], runtime_args=args)


def patch(spec, table, section, draft, long_ctx, chip, rank):
    """Produce capture-local descriptors and leave the shared catalogue intact."""
    keys = [k for k in spec["kernels"] if table[k]["source"] in _ALL]
    if not keys:
        return spec, table
    key, = keys
    kernel = table[key]
    src = kernel["source"]
    if kernel["engine"] != "W" or not 0 <= rank < 4 or not 0 <= chip < 8:
        raise ValueError(f"Invalid Combine descriptor for {src}")
    if src != _FOLD:
        kind, _, suffix = (section or "").partition(".")
        if kind != "experts" or not suffix.isdecimal() or int(suffix) >= (3 if draft else 40):
            raise ValueError(f"Missing Combine layer owner {section!r}")
        layer = int(suffix)
        odd = layer & 1
        packed = not draft and layer >= (10 if long_ctx else 30)
        if ((src != _UNSTRIPE and packed != src.endswith("_bfp8.cpp"))
                or (src in _SEND and draft != (src == "ccl/exchange.cpp"))):
            raise ValueError(f"Unmatched EP32 format {src} for {section}")
        lane = 608 if packed else 1088
    if src in _SEND:
        spec, kernel = _sender(spec, kernel, chip, rank, odd, lane)
    else:
        args = {}
        for xy, words in kernel["runtime_args"].items():
            x, y = map(int, xy.split(","))
            worker = x + 8 * y
            if src in _ENCODE:
                if words[2:4] != [chip, worker - 48] or words[8:] != ["@7", "@8", "@9", "@10"]:
                    raise ValueError(f"Unexpected W2 encoder on {xy}")
                dest = [_endpoint(chip, rank ^ q, worker - 48, lane) for q in range(4)]
                ids = sum(w << (8 * q) for q, (w, _) in enumerate(dest))
                args[xy] = [ids, *words[1:8], *(offset for _, offset in dest)]
            elif src in _CHECK:
                if not 0 <= worker < 40 or words[4:6] != ["@4", worker]:
                    raise ValueError(f"Unexpected Combine check on {xy}")
                source, j = divmod(worker, 10)
                mask = rank ^ source
                remote = _receive(mask, odd) if mask else 40 + j
                base = f"+ep.{j * 4 * lane}" if mask else _SELF
                args[xy] = [base, remote, _OUTPUT, 0, *words[4:]]
            else:
                start = 16 if src == _FOLD else 0
                if words[:4] != [f"@{start + i}" for i in range(4)]:
                    raise ValueError(f"Unexpected Combine fold inputs on {xy}")
                args[xy] = [_OUTPUT, 0, 0, 0, *words[4:]]
        kernel = dict(kernel, runtime_args=args)
    return spec, table | {key: kernel}
