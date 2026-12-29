# SPDX-License-Identifier: Apache-2.0
"""Check independent B16C8 capture windows. Hardware evidence is never synthesized."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).with_name("golden.json")
LIMIT_MS = {"4k_dspark_ctrl": 76.5, "512k_dspark_ctrl": 73.5, "1m_dspark_ctrl": 73.8}
CASES = (*LIMIT_MS, "1m_rag_ctrl", "1m_code_ctrl", "1m_dspark_sweet")
RANKS = 4
STEPS = 24
LOCAL_BATCH = 4


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return path, json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def check_ids(ids):
    require(all(type(i) is int and 0 <= i < 129280 for i in ids), "invalid token")


def verify_greedy(row):
    """Walk the interleaved C8 trees using Target IDs collected during an audit."""
    ids, parents, greedy = (row[k] for k in ("tree_ids", "parents", "greedy"))
    require(len(ids) == len(parents) == len(greedy) == 32, "incomplete audit")
    check_ids(ids + greedy)
    for s in range(LOCAL_BATCH):
        require(parents[s] == s, "bad root")
        for child in range(s + 4, 32, 4):
            require(parents[child] in range(s, child, 4), "invalid parent")
        at = s
        path, tokens = [], []
        while at is not None:
            path.append(at // 4)
            tokens.append(greedy[at])
            at = next(
                (child for child in range(at + 4, 32, 4) if parents[child] == at and ids[child] == tokens[-1]), None
            )
        require(path == row["paths"][s] and tokens == row["tokens"][s], "greedy audit failed")


def compare_window(run, case, audit=False):
    """Compare every receipt, pre-verify cache, fallback proposal, suffix and emitted ID."""
    _, cases = read(GOLDEN)
    expected = cases[case]
    ctx, mode, draft = case.split("_")
    require((run["ctx"], run["mode"], run["draft"]) == (ctx, mode, draft), "case mismatch")
    if "seed_hashes" in run:
        require(digest(run["seed_hashes"]) == expected["seed_sha256"], "seed mismatch")
    ranks = run["by_rank"]
    require(len(ranks) == len(run["generated"]) == RANKS, "missing rank")
    require(all(len(rank["rows"]) == STEPS for rank in ranks), "truncated window")
    counts = dict(
        receipt_diff=0,
        proposal_diff=0,
        suffix_diff=0,
        token_step_diff=0,
        anchor_diff=0,
        token_diff=0,
        unmatched=0,
        raw_proposal_rank_steps=0,
        call_rank_steps=0,
        refill_rank_steps=0,
    )
    tokens = 0
    for rank, record in enumerate(ranks):
        gold = expected["by_rank"][rank]
        generated = run["generated"][rank]["dspark"]
        require(len(generated) == LOCAL_BATCH, "missing sequence")
        for step, row in enumerate(record["rows"]):
            ref = gold[step]
            require(row["ack_word"] == step + 1, "wrong receipt epoch")
            require(all(len(row[k]) == LOCAL_BATCH for k in ("paths", "tokens", "cache", "suffix")), "ragged batch")
            require((row.get("greedy") is not None) == audit, "wrong audit mode")
            if audit:
                verify_greedy(row)
            counts["raw_proposal_rank_steps"] += row["proposed"] != ref["proposed"]
            counts["call_rank_steps"] += row["called"] != ref["called"]
            counts["refill_rank_steps"] += row["refilled"] != ref["refilled"]
            for s in range(LOCAL_BATCH):
                ids, path = row["tokens"][s], row["paths"][s]
                check_ids(ids)
                require(
                    len(path) == len(ids)
                    and 1 <= len(ids) <= 8
                    and path[0] == 0
                    and path == sorted(set(path))
                    and path[-1] < 8,
                    "malformed path",
                )
                if "bonus" in row:
                    require(row["bonus"][s] == ids[-1], "inconsistent bonus")
                counts["receipt_diff"] += path != ref["paths"][s] or ids[-1] != ref["tokens"][s][-1]
                counts["proposal_diff"] += row["cache"][s] != ref["cache"][s]
                counts["suffix_diff"] += row["suffix"][s] != ref["suffix"][s]
                counts["token_step_diff"] += ids != ref["tokens"][s]
                tokens += len(ids)
        for s in range(LOCAL_BATCH):
            ids = [t for row in record["rows"] for t in row["tokens"][s]]
            reference = [t for row in gold for t in row["tokens"][s]]
            require(generated[s][1:] == ids, "generated stream disagrees with receipts")
            counts["anchor_diff"] += generated[s][0] != expected["anchors"][rank][s]
            counts["unmatched"] += abs(len(ids) - len(reference))
            counts["token_diff"] += sum(a != b for a, b in zip(ids, reference))
    # Take the slowest complete rank per step before computing the median.
    steps, drafts = [], []
    for group in zip(*(rank["rows"] for rank in ranks)):
        for row in group:
            require(
                all(math.isfinite(row[k]) and row[k] >= 0 for k in ("body", "head", "draft", "commit"))
                and row["body"] > 0,
                "bad timing",
            )
        steps.append(max(1000 * sum(row[k] for k in ("body", "head", "draft", "commit")) for row in group))
        drafts.append(max(1000 * row["draft"] for row in group))
    wall = run["wall"]
    require(math.isfinite(wall) and wall > 0, "bad wall time")
    return dict(
        case=case,
        reference_sha256=expected["source_sha256"],
        reference_seed_sha256=expected["seed_sha256"],
        rounds=384,
        **counts,
        identical=not any(counts.values()),
        tokens=tokens,
        step_ms=median(steps),
        draft_ms=median(drafts),
        draft_gt_10_ms=sum(d > 10 for d in drafts),
        step_maxima_ms=steps,
        draft_maxima_ms=drafts,
        cpu_greedy_paths=384 if audit else 0,
        cluster_tok_s=tokens / wall,
    )


def fixed_device(ledger, run):
    """Reconstruct nine critical-chip times using per-chip cycle counters and calibration."""
    ranks = ledger["by_rank"]
    require(len(ranks) == RANKS, "missing ledger rank")
    maxima = [0.0] * 9
    for rank, record in enumerate(ranks):
        snap = record["snapshot"]
        rows = run["by_rank"][rank]["rows"]
        positions = [4096] * LOCAL_BATCH
        for row in rows[:12]:
            for s, tokens in enumerate(row["tokens"]):
                positions[s] = 4096 if row["refilled"] & (1 << s) else positions[s] + len(tokens)
        step = rows[12]
        require(
            snap["step"] == 12
            and snap["paths"] == step["paths"]
            and snap["tokens"] == step["tokens"]
            and snap["tree"] == step["tree_ids"]
            and [meta[7] for meta in snap["meta"]] == positions * 8
            and [meta[5] >> 16 for meta in snap["meta"]] == step["parents"],
            "wrong fixed input",
        )
        require(
            {"head", "receipt"} <= snap["reference"].keys()
            and snap["restored"]
            and all(len(bytes.fromhex(value)) == 32 for value in snap["reference"].values()),
            "missing replay checksums",
        )
        marks = record["markers"]
        require(marks == ranks[0]["markers"] and marks[-1] == ["end", -1], "inconsistent marker list")
        empty = [i for i, (name, _) in enumerate(marks[:-1]) if name == "empty"]
        keep = [i for i, (name, _) in enumerate(marks[:-1]) if name not in ("empty", "readback")]
        require(len(empty) == 33 and empty[-1] - empty[0] == 32, "missing calibration probes")
        require(set(range(40)) <= {marks[i][1] for i in keep}, "incomplete Target timing")
        calibration = record["calibration"]
        require(len(calibration) == 4, "missing clock calibration")
        for sample in calibration:
            require(len(sample["ticks"]) == 8 and sample["before_ns"] <= sample["after_ns"], "bad calibration sample")
        for x, y in zip(calibration, calibration[1:]):
            require(
                x["after_ns"] < y["before_ns"] and all(a < b for a, b in zip(x["ticks"], y["ticks"])),
                "non-monotonic calibration",
            )
        a, b = calibration[0], calibration[-1]
        lower = b["before_ns"] - a["after_ns"]
        upper = b["after_ns"] - a["before_ns"]
        require(0 < lower <= upper < lower * 1.1, "uncertain clock frequency")
        require(len(record["trials"]) == 9, "incomplete fixed replay")
        for rep, trial in enumerate(record["trials"]):
            require(
                trial["rep"] == rep and trial["receipt_equal"] and trial["signature"] == snap["reference"],
                "replay output changed",
            )
            require(len(trial["ticks"]) == 8, "missing chip")
            for chip, ticks in enumerate(trial["ticks"]):
                require(len(ticks) == len(marks), "missing timing samples")
                cycles_per_ms = (b["ticks"][chip] - a["ticks"][chip]) * 2e6 / (lower + upper)
                widths = [v - u for u, v in zip(ticks, ticks[1:])]
                require(cycles_per_ms > 0 and min(widths) > 0, "non-monotonic clock")
                overhead = median(widths[i] for i in empty[:-1])
                elapsed = sum(max(0, widths[i] - overhead) for i in keep) / cycles_per_ms
                require(math.isfinite(elapsed) and elapsed > 0, "invalid target timing")
                maxima[rep] = max(maxima[rep], elapsed)
    return dict(fixed_device_ms=median(maxima), fixed_step=12, fixed_replays_ms=maxima)


def check_sentinel(data, ctx):
    """The replay fills scratch only when there is no live KV state."""
    short = ctx == "4k"
    interval = [128, 640] if short else [384, 544]
    cores = 32 if short else 64
    require(data["guard_kib"] == interval and len(data["by_rank"]) == RANKS, "wrong L1 scan")
    words = 0
    for rank in data["by_rank"]:
        require(rank["workers"] == cores and type(rank["scans"]) is int and rank["scans"] > 0, "incomplete scan")
        require(rank["words"] == 0 and rank["per_scan"] == [0] * rank["scans"], "L1 sentinel overwritten")
        words += 8 * rank["scans"] * cores * (interval[1] - interval[0]) * 256
    return dict(guard_kib=interval, inspected_words=words, modified_words=0)


def inspect_run(folder, case, *, ledger=False, soak=False):
    paths = {}

    def load(name):
        path, data = read(folder / (name + ".json"))
        paths[path.name] = sha(path)
        return data

    health = load("health")
    require(
        health["before"] == load("before")["refcnt"] == health["after"] == load("after")["refcnt"] == [0] * RANKS
        and health["exit_code"] == 0
        and health["dry_run"] is False,
        "unclean or incomplete run",
    )
    require(
        len(bytes.fromhex(health["run_id"])) == 16 and len(bytes.fromhex(health["source_sha256"])) == 32,
        "missing launch identity",
    )
    ready, final = load("resident_ready"), load("resident_exit")
    require(ready["by_rank"] == final["by_rank"] and len(ready["by_rank"]) == RANKS, "W13 changed")
    for rank, record in enumerate(ready["by_rank"]):
        require(record["rank"] == rank and record["layer"] == 6, "wrong W13 source")
        require(record["ok"] and record["file_sha256"] == record["recorded_sha256"], "disk checksum error")
        require(len(bytes.fromhex(record["file_sha256"])) == 32, "invalid disk SHA-256")
        require(len(record["chips"]) == 8, "missing W13 shard")
        for i, chip in enumerate(record["chips"]):
            require(
                chip["chip"] == i
                and chip["sha256"] == chip["cpu_sha256"]
                and len(bytes.fromhex(chip["sha256"])) == 32
                and chip["different_bytes"] == chip["different_tiles"] == 0,
                "corrupt W13",
            )
    require(ready["corrected_pages"] in (0, 1), "multiple bad pages")
    run = load("run")
    require(
        (run["batch"], run["tree_nodes"], run["steps"]) == (16, 8, STEPS)
        and run["ledger"] is ledger
        and run["audit"] is ledger,
        "wrong measurement mode",
    )
    metrics = compare_window(run, case, audit=ledger)
    require(
        run["wall"] == max(rank["elapsed_s"] for rank in run["by_rank"])
        and run["tokens"] == metrics["tokens"]
        and math.isclose(run["step_ms"], metrics["step_ms"])
        and math.isclose(run["cluster_tok_s"], metrics["cluster_tok_s"]),
        "inconsistent service counters",
    )
    if ledger:
        # 168 section-level probes subtract 0.44 ms (vs 2.35 ms across 883 fine-grained probes in the
        # reference ledger), tracking within ~0.12 ms of the true ~66.24 ms uninstrumented device time.
        metrics.update(fixed_device(load("ledger"), run), fixed_limit_ms=66.5)
        timing_ok = metrics["fixed_device_ms"] <= metrics["fixed_limit_ms"]
    elif soak:
        timing_ok = metrics["draft_gt_10_ms"] <= 2
    else:
        metrics["step_limit_ms"] = LIMIT_MS.get(case)
        timing_ok = case not in LIMIT_MS or metrics["step_ms"] <= LIMIT_MS[case]
    return dict(
        **metrics,
        health=health,
        corrected_pages=ready["corrected_pages"],
        sha256=paths,
        timing_passed=timing_ok,
        passed=metrics["identical"] and timing_ok,
    )


def plan(soak):
    require(soak in (3, 4, 5, 10), "choose 3–5 or 10 cold starts")
    for name in CASES:
        yield name, name, False, False
    yield "ledger", "1m_dspark_ctrl", True, False
    for i in range(soak):
        yield f"cold_{i:02}", ("1m_dspark_ctrl" if i % 2 == 0 else "1m_code_ctrl"), False, True


def matrix(path, soak=10, launch=False):
    """A fresh launch uses unique output directories. Never retry a failed window."""
    path = path.resolve()
    runs, guards = {}, {}
    if launch:
        path.mkdir(parents=True, exist_ok=False)
    stopped = False
    seen = set()
    run_ids = set()
    source = None
    for name, case, ledger, cold in plan(soak):
        folder = path / name
        if stopped:
            runs[name] = dict(case=case, passed=False, reason="not launched after earlier failure")
            continue
        if launch:
            ctx, mode, draft = case.split("_")
            args = ["bash", str(ROOT / "demo/run_cluster.sh"), "--ctx", ctx, "--mode", mode, "--draft", draft]
            if ledger:
                args.append("--ledger")
            completed = subprocess.run(args, env=dict(os.environ, DSV41_OUTPUT=str(folder)), stdout=sys.stderr)
            if completed.returncode:
                runs[name] = dict(case=case, passed=False, exit_code=completed.returncode)
                stopped = True
                continue
        try:
            result = inspect_run(folder, case, ledger=ledger, soak=cold)
            key = result["sha256"]["run.json"]
            run_id = result["health"]["run_id"]
            require(key not in seen and run_id not in run_ids, "a cold start cannot reuse an earlier run")
            source = source or result["health"]["source_sha256"]
            require(source == result["health"]["source_sha256"], "source changed during campaign")
            seen.add(key)
            run_ids.add(run_id)
            runs[name] = result
            if name in LIMIT_MS:
                probe, data = read(folder / "sentinel.json")
                guards[name] = dict(**check_sentinel(data, case.split("_")[0]), sha256=sha(probe))
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            runs.setdefault(name, dict(case=case)).update(passed=False, reason=str(error))
            stopped = launch
    passed = len(runs) == 7 + soak and len(guards) == 3 and all(r["passed"] for r in runs.values())
    return dict(passed=passed, runs=runs, sentinels=guards, soak=soak)


def test_reference_windows():
    _, cases = read(GOLDEN)
    assert set(cases) == set(CASES)
    for case in cases.values():
        assert len(case["anchors"]) == len(case["by_rank"]) == RANKS
        assert all(len(seq) == LOCAL_BATCH for seq in case["anchors"])
        for rows in case["by_rank"]:
            assert len(rows) == STEPS
            for row in rows:
                assert all(len(row[k]) == LOCAL_BATCH for k in ("paths", "cache", "suffix", "tokens"))
                for tokens, path in zip(row["tokens"], row["paths"]):
                    check_ids(tokens)
                    assert 1 <= len(tokens) == len(path) <= 8


def test_frozen_engram_map():
    """Set DSV41_TOKENIZER to the original tokenizer.json for a full CPU regeneration."""
    config = ROOT / "config"
    _, model = read(config / "model_config.json")
    path = config / "token_map.u32"
    assert sha(path) == model["assets"]["token_map_sha256"]
    assert path.stat().st_size == 4 * model["vocab_size"]
    if "DSV41_TOKENIZER" in os.environ:
        from tokenizers import Tokenizer

        if Path.cwd() == ROOT:
            from tt.engram import EngramHash
        else:
            from models.demos.deepseek_v41_flash_v50_s2.tt.engram import EngramHash

        original = Path(os.environ["DSV41_TOKENIZER"])
        assert sha(original) == model["assets"]["tokenizer_sha256"]
        regenerated = EngramHash.from_tokenizer(Tokenizer.from_file(str(original)))
        assert regenerated.token_map.numpy().astype("<u4").tobytes() == path.read_bytes()


def test_missing_campaign_fails(tmp_path):
    report = matrix(tmp_path, soak=3)
    assert not report["passed"] and len(report["runs"]) == 10
    assert all(not result["passed"] and "reason" in result for result in report["runs"].values())


def test_greedy_follows_matching_child():
    import pytest

    row = dict(
        tree_ids=list(range(32)),
        parents=[0, 1, 2, 3] * 8,
        greedy=[8, 9, 10, 11] + [42] * 28,
        paths=[[0, 2] for _ in range(4)],
        tokens=[[s + 8, 42] for s in range(4)],
    )
    verify_greedy(row)
    row["paths"][0] = [0, 1]
    with pytest.raises(ValueError, match="greedy audit failed"):
        verify_greedy(row)


def test_sentinel_checks_each_scan():
    import pytest

    ranks = [dict(workers=64, scans=2, words=0, per_scan=[0, 0]) for _ in range(4)]
    data = dict(guard_kib=[384, 544], by_rank=ranks)
    assert check_sentinel(data, "1m")["inspected_words"] == 4 * 8 * 2 * 64 * 160 * 256
    ranks[1]["per_scan"][0] = 1
    with pytest.raises(ValueError, match="sentinel overwritten"):
        check_sentinel(data, "1m")


def test_cluster_parity():
    import pytest

    if "DSV41_EVIDENCE" not in os.environ:
        pytest.skip("Set DSV41_EVIDENCE to a collected campaign")
    assert matrix(Path(os.environ["DSV41_EVIDENCE"]), int(os.environ.get("DSV41_SOAK", "10")))["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--launch", action="store_true", help="Run each window once into a new directory")
    parser.add_argument("--soak", type=int, choices=(3, 4, 5, 10), default=10)
    cli = parser.parse_args()
    report = matrix(cli.directory, cli.soak, cli.launch)
    print(json.dumps(report, indent=2, allow_nan=False))
    sys.exit(0 if report["passed"] else 1)
