# SPDX-License-Identifier: Apache-2.0
"""Bind the TP8 receive banks at descriptor construction, including Draft.

On one queue each multicast waits for all eight sources. Before A can send
generation k+2 it must consume B's k+1, so B has retired k. Host completion
events delimit traces whose last and first sections may have equal parity.
Only the receiver resets a consumed global counter. An arriving packet can
precede the start of its local program.
"""

KIB = 1024
MHC = "mhc/multicast_send.cpp"
QKV = "mla/qkv_multicast.cpp"
GATHER = "ccl/gather_multicast.cpp"
MODULE = {MHC: "mhc", QKV: "attention", GATHER: "experts"}


def allocate(flags, all_workers, comm, mix, helpers, fold):
    # One even/odd pair each for AR, AG, QKV, local gather and remote gather.
    flags("multicast", 10, all_workers)


def _require(ok, label):
    if not ok:
        raise ValueError(f"Unknown multicast layout: {label}")


def _pool(offset):
    return f"+pool.{offset}"


def _move(buffers, original, offset):
    _require(buffers.count(original) == 1, original)
    buffers[buffers.index(original)] = [*original[:-1], offset]


def _mhc_cb(buffers, odd, bf16):
    # The early AR touches only [0,64) KiB on worker 58. The 20 local
    # partials are live only during this program. Its CB0 is separate from
    # both AR banks even when a peer arrives before the local producers.
    reducer = [[2, 7, 2, 7]]
    _move(buffers, [reducer, 0, 0, 4096, 20, "@11", 32768], 64 * KIB)
    _move(buffers, [reducer, 2, 0, 4096, 8, "@11", 0], odd * 32 * KIB)
    # Workers 32..39. 68 KiB is aligned for both 1088 and 2048 byte tiles.
    ag = [0, 5, 2048] if bf16 else [2, 6, 1088]
    _move(buffers, [[[0, 4, 7, 4]], *ag, 20, "@11", 0], odd * 68 * KIB)


def _mhc(source, ct, w, chip, odd):
    ag = _pool(odd * 68 * KIB)
    if source == MHC:
        _require(w[0] == w[-1] == chip and len(w) == 17 + 3 * w[15] and w[2] == "!mhc.0", source)
        w[2] = ag
        w[-1] += 8 * odd
    elif source == "mhc/reduce_writer.cpp":
        _require(w[0] == chip, source)
        w[0] += 8 * odd
    elif source in ("mhc/worker_writer.cpp", "mhc/draft_writer.cpp"):
        split = source == "mhc/worker_writer.cpp" and ct[7]
        _require(len(w) == 15 + w[14] + 2 * split, source)
        w.append(ag)
    elif source in ("mhc/multicast_receive.cpp", "mhc/draft_receive.cpp"):
        _require(w[2] == "@11", source)
        w[2] = ag
    # The split worker's helper also uses !mhc.6 on its own core. Both
    # endpoints are rebound here. Engram is a different program entirely.
    for i, word in enumerate(w):
        if word == "!mhc.3":
            w[i] = f"!multicast.{odd}"
        elif word == "!mhc.6":
            w[i] = f"!multicast.{2 + odd}"


def _qkv(source, w, odd):
    # Endpoints 48..55 use [0,14) and [50,64) KiB. Keep the RMS reduction
    # at +16 KiB, including its inverse coefficients at +48 KiB.
    offset = odd * 50 * KIB
    if source == QKV:
        _require(w[1] == "@2" and len(w) == 12 + 3 * w[11], source)
        w[1] = _pool(offset)
    elif source == "mla/qkv_writer.cpp" and len(w) > 7:
        _require(w[7] == "@2", source)
        w[7] = _pool(offset)
    elif source == "mla/projection_receive.cpp":
        _require(w[2] == "@2", source)
        w[2] = _pool(offset)
    elif source == "mla/rms_reader.cpp":
        _require(w[3] == "@2" and len(w) == 7 + 4 * w[5], source)
        for i in range(8, len(w), 4):
            _require(0 <= w[i] < w[i] + w[i + 2] <= 14 * KIB, source)
            w[i] += offset
    for i, word in enumerate(w):
        if word in ("!flow.1", "!draft_flow.1"):
            w[i] = f"!multicast.{4 + odd}"


def _gather(source, w, odd):
    # TX workers 56..58 retain their contiguous four-lane input. The two
    # RX banks on 0..31 straddle CB16, the fixed output read by pair_reader.
    base = _pool(odd * 64 * KIB)
    local, remote = f"!multicast.{6 + odd}", f"!multicast.{8 + odd}"
    if source == GATHER:
        _require(len(w) == 18 and w[5] == "!dense.4", source)
        # Word 5 is also lane three's local packer counter. Use the former
        # peer-count word for the independent remote notification address.
        w[1], w[16] = base, remote
    elif source == "ccl/gather_push.cpp":
        _require(len(w) == 7 + w[6] and w[4] == "!dense.1", source)
        w[4] = local
        w.append(base)
    elif source == "ccl/gather_receive.cpp":
        _require(w[1] == "!dense.1" and w[4] == "!dense.4", source)
        w[1], w[4] = local, remote


# The last compile-time word selects the coefficient layout for this graph.
# early_reader.cpp includes worker_reader.cpp. Both have the same accessor list.
_MIX_FLAG_OFFSET = {
    "mhc/reduce_writer.cpp": 5,
    "mhc/early_reader.cpp": 26,
    "mhc/worker_reader.cpp": 26,
    "mhc/worker_writer.cpp": 14,
    "mhc/sinkhorn_writer.cpp": 0,
}


def patch(spec, table, section, draft, long_ctx, chip):
    """Return a local descriptor and kernel table, without editing the catalogue."""
    senders = [table[k] for k in spec["kernels"] if table[k]["source"] in MODULE]
    if not senders:
        return spec, table
    _require(len(senders) == 1 and isinstance(section, str), section)
    sender = senders[0]
    kind = sender["source"]
    module, _, index = section.partition(".")
    depth = 3 if draft else 40
    _require(module == MODULE[kind] and index.isdecimal(), section)
    _require(int(index) < (2 * depth + 1 if kind == MHC else depth), section)
    odd = int(index) & 1
    buffers = list(spec["circular_buffers"])
    if kind == MHC:
        _require(sender["compile_time_args"][0] in (21760, 40960), section)
        _mhc_cb(buffers, odd, sender["compile_time_args"][0] == 40960)
    elif kind == QKV:
        _require(sender["compile_time_args"] == [32], section)
    else:
        _require(not draft, section)
        _move(buffers, [[[0, 0, 7, 3]], 0, 6, 1088, 15, "@1", 0], odd * 64 * KIB)

    # Same layout on both context profiles. The 4K guard covers only workers
    # 0..31 from +128 KiB onward. The long-context guard starts at +384 KiB.
    updated = table.copy()
    for key in spec["kernels"]:
        kernel = table[key]
        source = kernel["source"]
        args = {}
        for xy, words in kernel["runtime_args"].items():
            w = list(words)
            if kind == MHC:
                _mhc(source, kernel["compile_time_args"], w, chip, odd)
            elif kind == QKV:
                _qkv(source, w, odd)
            else:
                _gather(source, w, odd)
            args[xy] = w
        if kind == MHC and source in _MIX_FLAG_OFFSET:
            ct = kernel["compile_time_args"]
            _require(len(ct) == _MIX_FLAG_OFFSET[source], source)
            kernel = dict(kernel, compile_time_args=[*ct, int(not draft)])
        updated[key] = dict(kernel, runtime_args=args)
    return dict(spec, circular_buffers=buffers), updated
