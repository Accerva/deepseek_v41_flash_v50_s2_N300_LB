# SPDX-License-Identifier: Apache-2.0
"""Package closure, profile invariants and ABI checks. No device or TTNN import."""

import ast
import hashlib
import itertools
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
KERNELS = ROOT / "tt" / "kernels"


def files():
    for path in ROOT.rglob("*"):
        assert not path.is_symlink(), path
        if path.is_file() and not {"__pycache__", ".pytest_cache"} & set(path.parts):
            yield path


def test_isolation():
    forbidden = re.compile(
        r"(?:\bopt[/\\]+pha" r"se|full41[/\\]+[^/\s]+\.py|unittest[.]mo" r"ck|\b[sS][2-9]_|--vari" r"ant\b)"
    )
    for p in ROOT.rglob("*"):
        if p.is_dir():
            assert not p.name.lower().startswith("phase"), p
    for p in files():
        if p.suffix in {".cpp", ".h", ".hpp", ".py", ".sh", ".md"}:
            assert not forbidden.search(p.read_text()), p
        if p.suffix == ".py":
            code = p.read_text()
            compile(code, str(p), "exec")
            for n in ast.walk(ast.parse(code)):
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    paths = [n.module or ""] if isinstance(n, ast.ImportFrom) else [x.name for x in n.names]
                    assert not any(re.match(r"^(?:opt|full41|phase\d+)(?:\.|$)", x) for x in paths), p
        if p.suffix == ".sh":
            subprocess.run(["bash", "-n", str(p)], check=True)


def test_python_closure():
    modules = {".".join(p.relative_to(ROOT).with_suffix("").parts): p for p in files() if p.suffix == ".py"}
    roots = {
        "demo.demo",
        "utils.cluster_health",
        "utils.weight_audit",
        "tests.test_static",
        "tests.test_cluster_parity",
    }
    pending = list(roots)
    seen = set()
    while pending:
        mod = pending.pop()
        if mod in seen:
            continue
        seen.add(mod)
        tree = ast.parse(modules[mod].read_text())
        for n in ast.walk(tree):
            if not isinstance(n, ast.ImportFrom):
                continue
            base = mod.split(".")[: -n.level] if n.level else []
            name = (n.module or "").removeprefix("models.demos.deepseek_v41_flash_v50_s2.")
            head = ".".join([*base, name]).strip(".")
            for key in [head, *(head + "." + item.name for item in n.names)]:
                if key in modules:
                    pending.append(key)
    assert set(modules) - seen <= {"tt.__init__"}, set(modules) - seen


def data(name):
    return json.loads((CONFIG / "programs" / f"{name}.json").read_text())


def test_kernel_closure():
    db = data("operators")
    operators = {
        op[0]
        for p in ("4k", "512k", "1m", "ctrl", "sweet", "ctrl_4k", "sweet_4k")
        for block in data(p)["blocks"].values()
        for op in block
        if len(op) == 2
    }
    assert operators == set(db["operators"])
    programs = {key for name in operators for key in db["operators"][name]}
    assert programs == set(db["programs"])
    kernels = {key for name in programs for key in db["programs"][name]["kernels"]}
    assert kernels == set(db["kernels"])
    active = {KERNELS / db["kernels"][name]["source"] for name in kernels}
    native = {
        "host": ("pack", "clip", "host_direct", "tree", "suffix"),
        "mla": ("copy_pages", "clear_pages"),
        "head": ("clock",),
        "moe": ("w13_recover",),
        "draft": ("restore",),
    }
    code = "\n".join(p.read_text() for p in (ROOT / "tt").glob("*.py"))
    for directory, names in native.items():
        for name in names:
            assert f'"{name}.cpp"' in code, name
            active.add(KERNELS / directory / (name + ".cpp"))
    pending = list(active)
    while pending:
        path = pending.pop()
        assert path.is_file() and path.resolve().is_relative_to(KERNELS), path
        for inc in re.findall(r'^\s*#\s*include\s+"([^"]+)"', path.read_text(), re.M):
            dest = (path.parent / inc).resolve()
            if not dest.exists() and not inc.startswith(".") and not inc.endswith(".cpp"):
                continue
            if dest not in active:
                pending.append(dest)
                active.add(dest)
    on_disk = {p for p in files() if p.suffix in {".cpp", ".h", ".hpp"}}
    assert on_disk == active, sorted(on_disk ^ active)


def test_programs():
    db = data("operators")
    for profile in ("4k", "512k", "1m", "ctrl", "sweet", "ctrl_4k", "sweet_4k"):
        plan = data(profile)
        draft = profile.startswith(("ctrl", "sweet"))
        depth = 3 if draft else 40
        expected = ["input"]
        for layer in range(depth):
            if not draft and layer in (1, 14):
                expected.append(f"engram.{layer}")
            expected.extend((f"mhc.{2 * layer}", f"attention.{layer}", f"mhc.{2 * layer + 1}", f"experts.{layer}"))
        expected.extend((f"mhc.{2 * depth}", "head"))
        if not draft:
            expected.extend(("verify", "cache", "history"))
        assert expected == list(plan["blocks"]), profile
        writes = set()
        for nodes in plan["blocks"].values():
            for node in nodes:
                name, ports = node[:2]
                for x in ports:
                    if isinstance(x, str) and x.startswith("$"):
                        assert x in writes, (name, x)
                if len(node) == 4:
                    writes.add(node[-1])
                    continue
                ids = db["operators"][name]
                assert len(ids) in (1, 8)
                for key in ids:
                    program = db["programs"][key]
                    for slot, xy, dst in program["connections"]:
                        assert slot < len(program["kernels"])
                        kernel = db["kernels"][program["kernels"][slot]]
                        assert xy in kernel["runtime_args"]
                        assert dst in range(8) or dst in (["peer", 1], ["peer", 2], ["peer", 3])
                    for _, index, fmt, size, count, addr, offset in program["circular_buffers"]:
                        assert 0 <= index < 32 and fmt in (0, 5, 6, 7, 24) and size > 0 and count > 0
                        if addr is not None:
                            assert ports[int(addr[1:])].startswith("l1.") and offset + size * count <= 640 * 1024
                    for kernel in program["kernels"]:
                        k = db["kernels"][kernel]
                        for arg in itertools.chain(k["compile_time_args"], *k["runtime_args"].values()):
                            if type(arg) is int:
                                assert not (180000 < arg < 1060000000 and arg % 32 == 0), (kernel, arg)
                            elif arg.startswith("@"):
                                assert int(arg[1:]) < len(ports)
                            else:
                                assert re.fullmatch(
                                    r"(?:[!]\w+\.\d+|[+]\w+\.\d+|>(?:send|recv)\.[123]|\^[0-3]|#(?:controls|tile|norm))",
                                    arg,
                                )
        if not draft:
            history = plan["blocks"]["history"]
            projection = next(node[-1] for node in history if "draft.history" in node[1])
            # All three history slices must use one complete TP8 projection.
            [(op, (_, gathered))] = [
                node for node in history
                if node[0].startswith("ccl/tp8_gather.") and node[1][0] == projection
            ]
            assert ["allocate_tensor_on_device",
                    [[1, 32, 1536], "%bfloat16", "%TILE_LAYOUT", "%device", "%DRAM_MEMORY_CONFIG"],
                    {}, gathered] in history
            assert len(db["operators"][op]) == 8
            for key in db["operators"][op]:
                tx, rx = (db["kernels"][k] for k in db["programs"][key]["kernels"])
                assert tx["source"] == "ccl/tp8_send.cpp" and tx["compile_time_args"] == [6, 6, 2, 2048]
                assert rx["source"] == "ccl/tp8_store.cpp" and rx["compile_time_args"] == [6, 2, 2048, 2, 2048]
                assert sorted(row[4:7] for row in rx["runtime_args"].values()) == [[i, 0, 6] for i in range(8)]
            for i in range(3):
                part = next(node[-1] for node in history if node[:2] == ["slice", [gathered, i * 512, (i + 1) * 512]])
                assert any(
                    node[:2] == ["rms_norm", [part]] and node[2]["weight"] == f"draft.layers.{i}.kn"
                    for node in history
                )
            for i in range(40):
                names = [x[0].split(".")[0] for x in plan["blocks"][f"experts.{i}"]]
                assert "all_gather" not in names
                assert names[:4] == ["moe/split_reader", "moe/rank_pair", "ccl/dispatch_header", "ccl/gather_pack"]
                router = plan["blocks"][f"experts.{i}"][1]
                assert router[1][3:] == ["draft.ex.mesh.stripes.0", "router.enabled", "experts.parts.0",
                                          "experts.parts.1", "experts.packed"]
                assert all(len(db["programs"][key]["kernels"]) == 3 for key in db["operators"][router[0]])
                assert ("ccl/combine_bfp8" in names) == (i >= (30 if profile == "4k" else 10))


def test_profiles():
    assert len((CONFIG / "hosts").read_text().splitlines()) == 4
    for rank in range(4):
        assert (CONFIG / "prefix" / f"{rank}.bf16").stat().st_size == 3 * 4 * 128 * 512 * 2
    for ctx, mode, draft in itertools.product(("4k", "512k", "1m"), ("dspark", "rag", "code"), ("ctrl", "sweet")):
        result = subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(ROOT / "demo/demo.py"),
                "--ctx",
                ctx,
                "--draft",
                draft,
                "--mode",
                mode,
                "--dry-run",
            ]
        )
        config = json.loads(result)
        assert not config["hardware_checked"] and config["profile"]["tail_layers"] == (10 if ctx == "4k" else 30)


def test_manifest():
    manifest = ROOT / "manifest.sha256"
    pairs = [line.split("  ", 1) for line in manifest.read_text().splitlines()]
    expected = {key: sha for sha, key in pairs}
    assert len(expected) == len(pairs)
    actual = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files() if p != manifest
    }
    assert actual == expected


if __name__ == "__main__":
    for name, value in list(globals().items()):
        if name.startswith("test_"):
            value()
            print("PASS", name)
    print("Files by suffix", dict(Counter(p.suffix for p in files())))
