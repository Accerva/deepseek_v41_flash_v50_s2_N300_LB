# SPDX-License-Identifier: Apache-2.0
"""Verify every W13 byte on all 32 chips before serving and after the last step."""

import hashlib
import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..utils.weight_audit import packed_record

LAYER = 6
TILE_BYTES = 576
PAGES_PER_CHIP = 288 * 960
W2_PAGES = 288 * 480
W13_BURST = 6
W2_BURST = 6
PACKED_SHAPE = (8, 336, 960, TILE_BYTES)
PAD_BYTES = 64 * 1024


def _mapping():
    """Derive physical page numbers independently from the upload implementation."""
    logical = np.arange(288 * 960).reshape(288, 960)
    burst, within = divmod(logical, W13_BURST)
    group, lane = divmod(burst, 12)
    return (group * W13_BURST + within) * 12 + lane


def _w2_mapping():
    # File [slot, 3, 40, 4], physical reader order [slot, 40, 3, 4].
    ordinal = np.arange(288 * 480).reshape(288, 480)
    triple, within = divmod(ordinal, 160)
    slot, column = divmod(triple, 3)
    logical = slot * 480 + (within // 4 * 3 + column) * 4 + within % 4
    burst, within = divmod(logical, W2_BURST)
    return (burst // 12 * W2_BURST + within) * 12 + burst % 12


def _location(mapping, rank, chip, page, byte):
    positions = np.flatnonzero(mapping == page)
    result = dict(
        chip=chip,
        page=page,
        byte=byte,
        byte_offset=page * TILE_BYTES + byte,
        lane=page % 12,
        lane_offset=page // 12 * TILE_BYTES + byte,
        padding=not positions.size,
    )
    if positions.size:
        count = mapping.shape[1]
        slot, tile = divmod(int(positions[0]), count)
        group, index = divmod(slot, 3)
        expert = 4 * group + index + int(index >= rank)
        result.update(
            slot=slot,
            source_tile=tile,
            expert=expert,
            part=(rank - expert - 1) % 4,
            file_offset=((chip * 336 + slot) * count + tile) * TILE_BYTES + byte,
        )
    return result


def _packed(rank, layer, kind="w13"):
    directory = Path(os.environ["DSV41_CLUSTER_ROOT"]) / "full41" / "packed"
    record = packed_record(directory, rank, layer)
    path = directory / f"{layer:02}.{kind}"
    shape = PACKED_SHAPE if kind == "w13" else (8, 336, 480, TILE_BYTES)
    if path.stat().st_size != int(np.prod(shape)):
        raise ValueError(f"Incorrect pack size for {path}")
    source = np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
    return source, record["." + kind]["sha256"]


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file(rank, layer, kind):
    source, recorded = _packed(rank, layer) if kind == "w13" else _packed(rank, layer, kind)
    return source, recorded, _sha(source)


def _prefetch(files, rank, layer, kind="w13"):
    # Surface local submission failures at the same collective as failed I/O.
    try:
        return files.submit(_file, rank, layer, kind)
    except Exception as error:
        failed = Future()
        failed.set_exception(error)
        return failed


def _image(source, mapping, dst):
    # All unused pages start at zero and are never touched across layers.
    dst[mapping] = source[:288]
    return _sha(dst)


def _read(tensor):
    """Keep the host tensor alive with every borrowed packed byte view."""
    import ttnn as tt

    if tensor.dtype != tt.uint32:
        raise TypeError("Expert verification requires a packed uint32 buffer")
    host = tensor.cpu(blocking=True)
    views = []
    for chip in range(8):
        raw = np.from_dlpack(host.host_buffer().get_shard(tt.MeshCoordinate(*divmod(chip, 4))))
        if raw.ndim != 1 or raw.dtype != np.uint8 or not raw.flags.c_contiguous:
            raise TypeError("Expected a contiguous physical uint8 readback")
        views.append(raw.reshape(-1, TILE_BYTES))
    return host, views


def _evidence(rank, layer, chip, mapping, expected, reads, hashes, phase):
    """Take the union across three observations before deciding on a repair.

    Save every changed position on a single page. For an unrecoverable
    multi-page fault, keep bounded samples plus exact union cardinalities.
    """
    count = tiles = 0
    bank_pages = np.zeros(12, dtype=np.int64)
    samples = []
    for start in range(0, len(expected), 4096):
        part = slice(start, start + 4096)
        changes = reads[0][part] != expected[part]
        for data in reads[1:]:
            changes |= data[part] != expected[part]
        if not changes.any():
            continue
        count += int(np.count_nonzero(changes))
        changed = np.flatnonzero(changes.any(axis=1))
        tiles += len(changed)
        bank_pages += np.bincount((start + changed) % 12, minlength=12)
        if len(samples) < TILE_BYTES:
            for index in np.flatnonzero(changes)[: TILE_BYTES - len(samples)]:
                rel, byte = divmod(int(index), TILE_BYTES)
                page = start + rel
                samples.append(dict(page=page, byte=byte, cpu=int(expected[page, byte]),
                                    reads=[int(r[page, byte]) for r in reads]))
    if not samples:
        raise RuntimeError("W13 digest mismatch with no byte difference")
    first = samples[0]
    issue = _location(mapping, rank, chip, first["page"], first["byte"])
    issue.update(cpu=first["cpu"], device=next(x for x in first["reads"] if x != first["cpu"]))
    return dict(phase=phase, rank=rank, layer=layer, chip=chip, first=issue,
                different_bytes=count, different_tiles=tiles, reads=hashes, bytes=samples,
                omitted_bytes=count-len(samples), bank_pages=bank_pages.tolist())


def _check(rows, layer, pending, pool, mapping, images, phase, kind="w13"):
    """One mesh-wide decision on rereads. Each rank follows the same collectives."""
    from .mesh import RANK, gather

    record = dict(rank=RANK, layer=layer, ok=False)
    retry = False
    try:
        tensor = getattr(rows[layer], kind)
        source, recorded, disk = pending.result()
        record.update(file_sha256=disk, recorded_sha256=recorded, address=tensor.buffer_address())
        tasks = [pool.submit(_image, source[i], mapping, images[i]) for i in range(8)]
        frames = [_read(tensor)]
        if any(view.shape != images[0].shape for view in frames[0][1]):
            raise ValueError(f"Invalid {kind} shard shape")
        observed = [list(pool.map(_sha, frames[0][1]))]
        refs = [task.result() for task in tasks]
        retry = observed[0] != refs
        record["chips"] = [dict(chip=i, sha256=value, cpu_sha256=refs[i], different_bytes=0, different_tiles=0)
                           for i, value in enumerate(observed[0])]
    except Exception as error:
        record["error"] = repr(error)
    faults = []
    if any(gather(retry)) and "error" not in record:
        try:
            # No device writes, allocations or kernel launches between the three reads.
            frames.extend((_read(tensor), _read(tensor)))
            observed.extend(list(pool.map(_sha, views)) for _, views in frames[1:])
            for chip, row in enumerate(record["chips"]):
                hashes = [values[chip] for values in observed]
                if all(value == refs[chip] for value in hashes):
                    continue
                issue = _evidence(RANK, layer, chip, mapping, images[chip],
                                  [views[chip] for _, views in frames], hashes, phase)
                faults.append(issue)
                row.update(first=issue["first"], different_tiles=issue["different_tiles"],
                           different_bytes=issue["different_bytes"])
        except Exception as error:
            record["error"] = repr(error)
    record["ok"] = "error" not in record and disk == recorded and not faults and not retry
    gathered = gather((record, faults))
    return [r for r, _ in gathered], [f for _, group in gathered for f in group]


def _write(d, tensor, page, source):
    import ttnn as tt

    temp = tt.from_torch(
        torch.from_numpy(source).view(torch.uint32).reshape(8, 1, 144),
        dtype=tt.uint32,
        mesh_mapper=tt.ShardTensorToMesh(d, dim=0),
        layout=tt.ROW_MAJOR_LAYOUT,
        device=d,
    )
    try:
        core = tt.CoreCoord(0, 0)
        work = tt.CoreRangeSet([tt.CoreRange(core, core)])
        rt = tt.RuntimeArgs()
        rt[0][0] = [temp.buffer_address(), tensor.buffer_address(), page]
        ct = [arg for x in (temp, tensor) for arg in tt.TensorAccessorArgs(x).get_compile_time_args()]
        kernel = tt.KernelDescriptor(
            kernel_source=str(Path(__file__).parent / "kernels" / "moe" / "w13_recover.cpp"),
            core_ranges=work,
            runtime_args=rt,
            compile_time_args=ct,
            config=tt.WriterConfigDescriptor(),
        )
        fmt = tt.CBFormatDescriptor(buffer_index=0, data_format=tt.uint32, page_size=TILE_BYTES)
        cb = tt.CBDescriptor(core_ranges=work, total_size=TILE_BYTES, format_descriptors=[fmt])
        tt.generic_op([temp, tensor], tt.ProgramDescriptor(kernels=[kernel], cbs=[cb], semaphores=[]))
        tt.synchronize_device(d)
    finally:
        tt.deallocate(temp)


def _correct(d, tensor, layer, issue):
    """One physical page index on each of 8 chips per rank, using that chip's own bytes."""
    from .mesh import RANK, gather

    try:
        packed, recorded = _packed(RANK, layer)
        source = packed[:, issue["slot"], issue["source_tile"]].copy()
        if _sha(packed) != recorded or recorded != issue["files"][RANK]:
            raise ValueError("W13 checksum changed")
        written = [dict(rank=RANK, chip=i, page=issue["page"], source_sha256=_sha(data))
                   for i, data in enumerate(source)]
        error = None
    except Exception as exc:
        error = repr(exc)
    errors = gather(error)
    if any(errors):
        raise RuntimeError(f"Untrusted W13 recovery source: {errors}")
    try:
        _write(d, tensor, issue["page"], source)
    except Exception as exc:
        # A failed device call has unknown write status on this rank.
        error, written = repr(exc), []
    results = gather((error, written))
    return [row for _, group in results for row in group], [err for err, _ in results]


def _save(name, data):
    from .mesh import gather, save

    try:
        save(name, data)
        error = None
    except Exception as exc:
        error = repr(exc)
    failures = gather(error)
    if any(failures):
        raise RuntimeError(f"W13 receipt {name}: {failures}")


def _guard(faults):
    if any(f["different_tiles"] != 1 or f["first"]["padding"] for f in faults):
        raise RuntimeError("W13 multi-page or padding error")
    if len(faults) > 2:
        raise RuntimeError("W13 global limit of two faulty shard pages exceeded")


def _layer(report, layer):
    return report["by_rank"] if layer == LAYER else report["other_layers"][str(layer)]


def _put(report, layer, ranks):
    if layer == LAYER:
        report["by_rank"] = ranks
    else:
        report["other_layers"][str(layer)] = ranks


def release_pads(pads):
    import ttnn as tt

    while pads:
        tt.deallocate(pads.pop())


def _pad(d, base, bad):
    """Keep the bad bank offsets out of both weights and subsequent work.

    A small allocation alone can land in an earlier hole. Hold temporary
    reservations only until the allocator places the pad over the bad line.
    512 interleaved rows of 128 bytes reserve ceil(512/12) rows per bank.
    """
    import ttnn as tt

    start = min(bad) // 64 * 64
    if max(bad) >= start + 43 * 128:
        raise RuntimeError("Bad offsets do not fit one 64 KiB pad")
    scratch = []

    def reserve(rows, words):
        tensor = tt.allocate_tensor_on_device(
            tt.Shape([1, rows, words]), tt.uint32, tt.ROW_MAJOR_LAYOUT, d, tt.DRAM_MEMORY_CONFIG
        )
        scratch.append(tensor)
        return tensor.buffer_address()

    try:
        # A prefix of 64-byte rows ends at the selected bank offset.
        if start > base:
            for _ in range(64):
                if reserve(12 * ((start - base) // 64), 16) == base:
                    break
            else:
                raise RuntimeError("Cannot position guard prefix")
        for _ in range(4096):
            if reserve(512, 32) == start:
                return scratch.pop()
        raise RuntimeError("Cannot position 64 KiB pad at the faulty line")
    finally:
        release_pads(scratch)


def _collect(action):
    """Publish rank-local allocation or I/O errors before the next collective."""
    from .mesh import gather

    try:
        result = dict(value=action())
    except Exception as exc:
        result = dict(error=repr(exc))
    results = gather(result)
    if len(results) != 4 or any("error" in r for r in results):
        raise RuntimeError(f"Relocation failed: {results}")
    return [r["value"] for r in results]


def _addresses(row):
    from .mesh import RANK

    return dict(rank=RANK, w13=row.w13.buffer_address(), w2=row.w2.buffer_address())


def _swap(d, weights, layer, pads, base, bad):
    import ttnn as tt

    from .weights import routed_pages

    row = weights.rows[layer]
    prefix = f"layers.{layer}."
    tt.synchronize_device(d)
    for kind in ("w13", "w2"):
        tensor = weights.weights.pop(prefix + kind)
        if getattr(row, kind) is not tensor:
            raise RuntimeError("Stale routed tensor binding")
        delattr(row, kind)
        tt.deallocate(tensor)
    tt.synchronize_device(d)
    if bad:
        pads.append(_pad(d, base, bad))
    for kind in ("w2", "w13"):
        pages = routed_pages(weights.packed, weights.rank, layer, kind)
        tensor = weights._put(prefix + kind, pages.view(torch.uint32), tt.uint32, row=True)
        setattr(row, kind, tensor)
        tt.synchronize_device(d)
        del pages
    return dict(_addresses(row), pad=pads[-1].buffer_address() if bad else None)


def _trusted(ranks, layer, before=None):
    if len(ranks) != 4:
        raise RuntimeError("Incomplete expert rank table")
    for rank, record in enumerate(ranks):
        if ("error" in record or record["rank"] != rank or record["layer"] != layer
                or len(record["chips"]) != 8 or record["file_sha256"] != record["recorded_sha256"]):
            raise RuntimeError(f"Untrusted pack or readback failure on layer {layer}")
        if before is not None:
            old = before[rank]
            if (old["file_sha256"] != record["file_sha256"] or
                    [c["cpu_sha256"] for c in old["chips"]] != [c["cpu_sha256"] for c in record["chips"]]):
                raise RuntimeError(f"Expert reference changed on layer {layer}")


def _bad_addresses(faults, addresses, kind):
    return {addresses[f["rank"]][kind] + byte["page"] // 12 * TILE_BYTES + byte["byte"]
            for f in faults for byte in f["bytes"]}


def _relocate(d, weights, pads, report, layer, faults, check):
    """One bounded transaction per layer, with an optional guarded upload."""
    moves = report["relocations"]
    if len(moves) >= 2 or any(m["layer"] == layer for m in moves):
        raise RuntimeError("Relocation budget exhausted")
    before = _collect(lambda: _addresses(weights.rows[layer]))
    original = _layer(report, layer)
    if any(a["w13"] != r["address"] for a, r in zip(before, original, strict=True)):
        raise RuntimeError("W13 address changed before relocation")
    move = dict(layer=layer, before=before, faults=faults, attempts=[], verified=False)
    moves.append(move)
    bad = _bad_addresses(faults, before, "w13")
    base = before[0]["w13"]
    sizes = dict(w13=PAGES_PER_CHIP // 12 * TILE_BYTES, w2=W2_PAGES // 12 * TILE_BYTES)
    for padded in (False, True):
        attempt = dict(padding_bytes=PAD_BYTES if padded else 0, faults={}, verified=False)
        move["attempts"].append(attempt)
        addresses = _collect(lambda: _swap(d, weights, layer, pads, base, bad if padded else None))
        attempt["addresses"] = addresses
        if len({(a["w13"], a["w2"], a["pad"]) for a in addresses}) != 1:
            raise RuntimeError("Inconsistent relocated mesh addresses")
        for kind in ("w13", "w2"):
            table, issues = check(layer, "relocate", kind)
            attempt[kind] = table
            attempt["faults"][kind] = issues
            prior = original if kind == "w13" else (move["attempts"][0]["w2"] if padded else None)
            _trusted(table, layer, prior)
            if any(r["address"] != a[kind] for r, a in zip(table, addresses, strict=True)):
                raise RuntimeError("Stale relocation address")
            if issues:
                if any(f["omitted_bytes"] for f in issues) or not _bad_addresses(issues, addresses, kind) <= bad:
                    raise RuntimeError(f"New {kind} fault during relocation")
        # Even a different value reading correctly at a known bad byte does
        # not quarantine that byte. Do not let the workspace reuse it either.
        if not padded and any(a[k] <= b < a[k] + size for a in addresses
                              for k, size in sizes.items() for b in bad):
            continue
        if (any(attempt["faults"].values()) or
                not all(r["ok"] for k in sizes for r in attempt[k]) or
                any(a["w13"] == old["w13"] for a, old in zip(addresses, before, strict=True))):
            raise RuntimeError(f"Relocation verification failed on layer {layer}")
        move["verified"] = attempt["verified"] = True
        return attempt["w13"]
    raise RuntimeError(f"Relocation exhausted on layer {layer}")


def _recover(d, rows, report, check, weights, pads):
    from .mesh import log

    grouped = {}
    for fault in report["all_layer_faults"]:
        grouped.setdefault(fault["layer"], {}).setdefault(fault["first"]["page"], []).append(fault)
    for layer, pages in grouped.items():
        before = _layer(report, layer)
        repairs = []
        for page, issues in pages.items():
            repair = dict(layer=layer, page=page, affected=[[f["rank"], f["chip"]] for f in issues],
                          rewritten=[], verified=False)
            repairs.append(repair)
            report["repairs"].append(repair)
            log("W13 single page recovery", repair)
            first = dict(issues[0]["first"], files=[r["file_sha256"] for r in before])
            repair["rewritten"], errors = _correct(d, rows[layer].w13, layer, first)
            if any(errors) or len(repair["rewritten"]) != 32:
                repair["errors"] = errors
                raise RuntimeError(f"W13 page write failed on layer {layer}, page {page}")
        # Validate all chips after all page indices for this layer have been written.
        after, faults = check(layer, "verify_after")
        for repair in repairs:
            repair["verify_after"] = after
        _trusted(after, layer, before)
        if any(old["address"] != new["address"] for old, new in zip(before, after, strict=True)):
            raise RuntimeError(f"W13 address changed on layer {layer}")
        if faults:
            if weights is None or pads is None:
                report["all_layer_faults"].extend(faults)
                raise RuntimeError(f"W13 failed full-layer recheck after rewrite on layer {layer}")
            _guard(faults)
            written = {(r["page"], rank, chip) for r in repairs for rank, chip in r["affected"]}
            if any((f["first"]["page"], f["rank"], f["chip"]) not in written for f in faults):
                raise RuntimeError("New W13 fault after rewrite")
            _put(report, layer, _relocate(d, weights, pads, report, layer, faults, check))
            continue
        if not all(r["ok"] for r in after):
            raise RuntimeError("Incomplete W13 recheck")
        for repair in repairs:
            repair["verified"] = True
            report["corrected_pages"] += len(repair["affected"])
        _put(report, layer, after)


def _scan(d, rows, ready=None, weights=None, pads=None):
    from .mesh import RANK, gather, log

    start = perf_counter()
    phase = "exit" if ready is not None else "publish"
    report = dict(layer=LAYER, by_rank=[], other_layers={}, all_layer_faults=[], repairs=[], corrected_pages=0,
                  relocations=[])
    # One count per affected physical page per initial scan. Keep retries separate.
    report["faults_by_bank"] = {str(i): 0 for i in range(12)}
    report["bank_faults_by_scan"] = {}
    snapshot = "resident_exit" if ready is not None else "resident_input"
    saved = False
    try:
        try:
            mapping = _mapping()
            images = np.zeros((8, PAGES_PER_CHIP, TILE_BYTES), dtype=np.uint8)
            error = None
        except Exception as exc:
            error = repr(exc)
        failures = gather(error)
        if any(failures):
            raise RuntimeError(f"W13 allocation failed: {failures}")
        # Separate file hashes can overlap across four layers. The CPU and raw
        # device images use eight chip workers and one layer of reusable memory.
        with ThreadPoolExecutor(8) as pool, ThreadPoolExecutor(4) as files:
            layers = [LAYER] + [i for i in range(40) if i != LAYER]
            pending = {layer: _prefetch(files, RANK, layer) for layer in layers[:4]}

            def check(layer, action, kind="w13"):
                result = read_and_compare(layer, action, kind)
                scan = report["bank_faults_by_scan"].setdefault(
                    f"{action}.{kind}", {str(i): 0 for i in range(12)}
                )
                for fault in result[1]:
                    for i, n in enumerate(fault["bank_pages"]):
                        scan[str(i)] += n
                        if action == phase and kind == "w13":
                            report["faults_by_bank"][str(i)] += n
                return result

            def read_and_compare(layer, action, kind):
                if kind == "w2":
                    try:
                        w2_mapping = _w2_mapping()
                        w2_images = np.zeros((8, W2_PAGES, TILE_BYTES), dtype=np.uint8)
                        error = None
                    except Exception as exc:
                        error = repr(exc)
                    errors = gather(error)
                    if any(errors):
                        raise RuntimeError(f"W2 reference allocation failed: {errors}")
                    source = _prefetch(files, RANK, layer, kind)
                    return _check(rows, layer, source, pool, w2_mapping, w2_images, action, kind)
                source = pending.pop(layer, None) or _prefetch(files, RANK, layer)
                return _check(rows, layer, source, pool, mapping, images, action)

            for index, layer in enumerate(layers):
                ranks, faults = check(layer, phase)
                _put(report, layer, ranks)
                report["all_layer_faults"].extend(faults)
                if faults:
                    log("W13", phase, layer, [(f["rank"], f["chip"], f["first"], f["bytes"][0]) for f in faults])
                if len(ranks) != 4 or any("error" in r or len(r["chips"]) != 8 or
                                           r["file_sha256"] != r["recorded_sha256"] for r in ranks):
                    raise RuntimeError(f"W13 untrusted pack or readback failure on layer {layer}")
                if ready is not None and (faults or ranks != _layer(ready, layer)):
                    raise RuntimeError(f"W13 changed after publication on layer {layer}")
                _guard(report["all_layer_faults"])
                if index + 4 < len(layers):
                    next_layer = layers[index + 4]
                    pending[next_layer] = _prefetch(files, RANK, next_layer)
            if ready is not None:
                for move in ready["relocations"]:
                    layer = move["layer"]
                    table, faults = check(layer, "exit", "w2")
                    verified = not faults and table == move["attempts"][-1]["w2"]
                    report["relocations"].append(dict(layer=layer, w2=table, verified=verified))
                    if not verified:
                        report["all_layer_faults"].extend(faults)
                        raise RuntimeError(f"W2 changed after relocation on layer {layer}")
            report["elapsed_s"] = gather(perf_counter() - start)
            _save(snapshot, report)
            saved = True
            if ready is None:
                _recover(d, rows, report, check, weights, pads)
                if not all(r["ok"] for layer in layers for r in _layer(report, layer)):
                    raise RuntimeError("W13 publication incomplete")
                report["elapsed_s"] = gather(perf_counter() - start)
                _save("resident_ready", report)
    except Exception as exc:
        report["error"] = repr(exc)
        report["elapsed_s"] = gather(perf_counter() - start)
        if not saved:
            _save(snapshot, report)
        _save("resident_failure", report)
        raise
    return report


def publish(d, rows, *, all_layers=True, weights=None, pads=None):
    """Require all 40 layers. Both service and ledger windows follow this path."""
    if not all_layers:
        raise ValueError("Cannot disable full W13 validation")
    try:
        return _scan(d, rows, weights=weights, pads=pads)
    except Exception:
        if pads:
            release_pads(pads)
        raise


def finish(d, rows, report):
    """Require byte-identical resident weights at exit, with no repairs allowed."""
    _scan(d, rows, report)
