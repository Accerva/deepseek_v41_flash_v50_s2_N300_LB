# SPDX-License-Identifier: Apache-2.0
"""Layer-indexed RS receive storage on the validated 8x8 Tensix grid.

The two ends of each directed pair must receive from one another before
leaving RS. Entering i+2 thus requires a packet from the peer's i+1, after
the peer has drained i. The host drains the mesh at trace boundaries,
including the odd-length Draft. Never infer the layer from submission count.
"""

_TX = ("ccl/reduce_scatter_tx.cpp", "ccl/output_multicast.cpp")
_RX = "ccl/reduce_scatter_reader.cpp"
_W13 = ("moe/w13_burst.cpp", "draft/w13_reader.cpp")
_SPARE = (44, 45, 46, 47, 58, 59, 60, 61, 62, 63)


def allocate(flags, all_workers, comm, mix, helpers, fold):
    # Match the original global semaphores on every local producer and reader.
    # Index zero in the old groups was ready and is never referenced here.
    for group, size in (("ob", 9), ("draft_ob", 9), ("w2", 36)):
        flags(group + "_odd", size, comm)


def _xy(worker):
    # Fabric checks all 64 translated worker coordinates when opening the mesh.
    return (18 + worker % 8) | ((18 + worker // 8) << 8)


def _w13_buffers(spec, table, long_ctx):
    # In 4K the upper half owns no KV. Move only CB1's 270 KiB weight
    # staging window above incoming W2. Keep the 48-page lower half intact.
    pool = "@5" if long_ctx else "@6"
    upper = [[[0, 4, 7, 7]], 1, 7, 576, 480, pool, 0]
    buffers = list(spec["circular_buffers"])
    if buffers.count(upper) != 1:
        raise ValueError("Unexpected W13 weight staging layout")
    writers = [table[key] for key in spec["kernels"] if table[key]["source"].startswith("moe/split_writer")]
    ring = "+pool.589824" if long_ctx else "@5"
    if len(writers) != 2 or any(a[3] != ring for k in writers for a in k["runtime_args"].values()):
        raise ValueError("Unexpected W13 split staging layout")
    if not long_ctx:
        buffers[buffers.index(upper)] = [*upper[:-1], 256 * 1024]
    return dict(spec, circular_buffers=buffers)


def patch(spec, table, section, draft, long_ctx, chip):
    """Return local descriptors without changing the catalogue shared across captures."""
    keys = spec["kernels"]
    senders = [key for key in keys if table[key]["source"] in _TX]
    if not senders:
        if any(table[key]["source"] in _W13 for key in keys):
            return _w13_buffers(spec, table, long_ctx), table
        return spec, table
    key, = senders
    waves, size, column, _ = table[key]["compile_time_args"]
    expected = "attention" if waves == 1 else "experts"
    kind, _, suffix = (section or "").partition(".")
    if (waves not in (1, 4) or size != 2048 or column != chip % 4 or kind != expected
            or not suffix.isdecimal() or int(suffix) >= (3 if draft else 40)):
        raise ValueError(f"Unbound RS layer or geometry {section!r} on chip {chip}")
    odd = int(suffix) & 1
    mode = odd | (int(not long_ctx) << 1)
    group = "w2" if waves == 4 else "draft_ob" if draft else "ob"
    even = [f"!{group}.{i + 1}" for i in range(waves * 9)]
    rename = {word: f"!{group}_odd.{i}" for i, word in enumerate(even)} if odd else {}
    readers = [_xy(i) for i in range(48, 58)]
    storage = [_xy(i) for i in _SPARE] if waves == 4 and odd else readers
    changed = {}
    for name in keys:
        kernel = table[name]
        source = kernel["source"]
        if not (source in _TX or source == _RX or odd):
            continue
        args = {}
        for xy, words in kernel["runtime_args"].items():
            # Local producer increments share vertical counters with the remote
            # increments. Remap every use, including output_b_writer and w2_emit.
            values = [rename.get(word, word) for word in words]
            if source in _TX:
                if (words[10:20] != readers or words[20:] != even
                        or (words[3], words[5]) not in ((4, 4), (3, 8), (1, 8), (2, 11))):
                    raise ValueError(f"Unexpected RS transmitter {xy}")
                values[1] = mode
                # Low half is always the consuming worker (fused atomic target).
                values[10:20] = [r | (s << 16) for r, s in zip(readers, storage)]
            elif source == _RX:
                if words[4:] != even or not 0 <= words[1] < 10:
                    raise ValueError(f"Unexpected RS receiver {xy}")
                values.extend((mode, storage[words[1]]))
            args[xy] = values
        changed[name] = dict(kernel, runtime_args=args)
    return spec, table | changed
