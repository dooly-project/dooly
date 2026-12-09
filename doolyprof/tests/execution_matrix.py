"""Focused execution-fingerprint validation; no model downloads/install changes.

python doolyprof/tests/execution_matrix.py rope --results EXISTING_ROPE_DIR --out OUT
python doolyprof/tests/execution_matrix.py controls --python CUDA_PYTHON --out OUT
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def native_info(record, strict):
    from doolyprof.profiler.finput import ProfileInput
    from doolyprof.profiler.module import ModuleInfo
    # Same semantic signature for all executions: isolates the execution guard
    # from the existing input-dtype, engine and device compatibility gates.
    return ModuleInfo("probe", "controlled-operation", [
        ProfileInput("Tensor", "bfloat16", [], [512, 128])],
        dtype="bfloat16", is_module=True, state_hash="controlled-state",
        execution_fingerprint=record if strict else None)


def native_hash(record, strict):
    from doolyprof.profiler.module import ModuleComparator
    os.environ["DOOLY_EXECUTION_FINGERPRINT"] = "0"
    cmp = ModuleComparator()
    return cmp._hash_signature(cmp._module_signature(native_info(record, strict)))


def reuse_count(old, new, strict):
    """Exercise real comparator DB gating with engine/device held identical.

    This tests whether measurement is scheduled, not whether a GPU measurement
    finished. Engine-version segregation cannot cause a pass here.
    """
    from doolyprof.profiler.module import ModuleComparator
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "reuse.db")
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE results(signature_hash TEXT, device TEXT, engine TEXT)")
            db.execute("INSERT INTO results VALUES (?, 'controlled-gpu', 'controlled-engine')",
                       (native_hash(old, strict),))
        selected, _ = ModuleComparator().prune_overlaps(
            [[(native_info(new, strict), None)]], ["probe"], path,
            device="controlled-gpu", engine="controlled-engine")
        return len(selected["probe"])


def finish(out, checks, records):
    out.mkdir(parents=True, exist_ok=True)
    write(out / "fingerprints.json", records)
    passed = all(c["pass"] for c in checks)
    report = {"pass": passed, "checks": checks,
              "scope": "Observed-path stability and actual Dooly scheduling decisions; "
                       "not numerical correctness, full-model latency accuracy, or completed GPU reprofiling."}
    write(out / "report.json", report)
    lines = ["# Execution fingerprint matrix", "", report["scope"], "",
             "| Check | Pass | Details |", "|---|---|---|"]
    for c in checks:
        lines.append(f"| {c['name']} | {c['pass']} | {c.get('detail', '')} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"{sum(c['pass'] for c in checks)}/{len(checks)} checks passed. Report: {out / 'report.md'}")
    if not passed:
        raise SystemExit(1)


def analyze_rope(a):
    from doolyprof.profiler.execution import from_chrome_trace
    rows = []
    for file in sorted(a.results.glob("*.results.json")):
        rows.extend(json.loads(file.read_text()))
    checks, records, groups = [], {}, defaultdict(list)
    checks.append({"name": "48 successful cases", "pass": len(rows) == 48
                   and all(r.get("status") == "ok" for r in rows)})
    for r in rows:
        if r.get("status") != "ok":
            continue
        name = r["case"]
        probe = {"tokens": r["tokens"], "capacity": r["capacity"],
                 "cache_dtype": r["cache_dtype"], "query_dtype": r["query_dtype"],
                 "layout": "contiguous", "positions": "sequential"}
        try:
            record = from_chrome_trace(json.loads((a.results / f"{name}.trace.json").read_text()),
                                       "ROPE_TARGET", probe)
            records[name] = record
            groups[(r["version"], r["capacity"], r["cache_dtype"], r["tokens"])].append(
                (r["repeat"], record))
        except Exception as exc:
            checks.append({"name": name, "pass": False, "detail": repr(exc)})
    for key, values in sorted(groups.items()):
        checks.append({"name": f"repeat stability: {key}",
                       "pass": sorted(v[0] for v in values) == [0, 1, 2]
                       and len({v[1]["sha256"] for v in values}) == 1})
    for capacity in (32768, 131072):
        for tokens in (1, 512):
            key_old = ("0.20.2", capacity, "torch.bfloat16", tokens)
            key_new = ("0.21.0", capacity, "torch.bfloat16", tokens)
            old = groups.get(key_old, [])
            new = groups.get(key_new, [])
            if not old or not new:
                checks.append({"name": f"pair {capacity}/{tokens}", "pass": False,
                               "detail": "missing trace evidence"})
                continue
            old, new = old[0][1], new[0][1]
            checks.extend([
                {"name": f"legacy misses pair {capacity}/{tokens}",
                 "pass": reuse_count(old, new, False) == 0},
                {"name": f"strict schedules pair {capacity}/{tokens}",
                 "pass": reuse_count(old, new, True) == 1},
                {"name": f"strict reuses identical pair {capacity}/{tokens}",
                 "pass": reuse_count(old, old, True) == 0},
            ])
    # All 16 groups must be present, not merely the groups that extracted.
    checks.append({"name": "16 complete workload groups", "pass": len(groups) == 16})
    finish(a.out, checks, records)


def control_worker(out, repeat):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(42)
    rows = []
    for op in ("linear", "layer_norm", "silu"):
        for tokens in (1, 512):
            x = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
            functions = {"linear": lambda z: F.linear(z, w),
                         "layer_norm": lambda z: F.layer_norm(z, (128,)),
                         "silu": lambda z: F.silu(z)}
            fn = functions[op]
            for variant in ("baseline", "outside_noise", "extra_cast", "extra_copy"):
                def call():
                    z = x.float().to(x.dtype) if variant == "extra_cast" else x
                    if variant == "extra_copy":
                        z = z.clone()
                    return fn(z)
                name = f"{op}-t{tokens}-{variant}-r{repeat}"
                row = dict(name=name, op=op, tokens=tokens, variant=variant, repeat=repeat)
                try:
                    with torch.inference_mode():
                        for _ in range(10):
                            call()
                        torch.cuda.synchronize()
                        with torch.profiler.profile(
                            activities=[torch.profiler.ProfilerActivity.CPU,
                                        torch.profiler.ProfilerActivity.CUDA],
                            record_shapes=True) as prof:
                            if variant == "outside_noise":
                                x.clone().add_(1)
                            with torch.profiler.record_function("DOOLY_PROBE"):
                                result = call()
                            if variant == "outside_noise":
                                x.clone().mul_(2)
                            torch.cuda.synchronize()
                        prof.export_chrome_trace(str(out / f"{name}.trace.json"))
                        row.update(status="ok", finite=bool(torch.isfinite(result).all()))
                except Exception as exc:
                    row.update(status="failed", error=repr(exc))
                rows.append(row)
    write(out / f"controls-r{repeat}.json", rows)
    if any(r["status"] != "ok" for r in rows):
        raise SystemExit("Control cases failed; see JSON")


def controls(a):
    from doolyprof.profiler.execution import from_chrome_trace
    a.out.mkdir(parents=True, exist_ok=True)
    raw = a.out / "traces"
    raw.mkdir(exist_ok=True)
    for repeat in range(3):
        subprocess.run([str(a.python), str(Path(__file__).resolve()), "worker",
                        "--out", str(raw), "--repeat", str(repeat)], check=True)
    checks, records, groups = [], {}, defaultdict(list)
    for file in sorted(raw.glob("controls-r*.json")):
        for r in json.loads(file.read_text()):
            name = r["name"]
            try:
                if r["status"] != "ok" or not r["finite"]:
                    raise ValueError(r)
                record = from_chrome_trace(json.loads((raw / f"{name}.trace.json").read_text()),
                                           "DOOLY_PROBE", {"shape": [r["tokens"], 128],
                                                           "dtype": "bfloat16"})
                records[name] = record
                groups[(r["op"], r["tokens"], r["variant"])].append((r["repeat"], record))
            except Exception as exc:
                checks.append({"name": name, "pass": False, "detail": repr(exc)})
    for key, values in sorted(groups.items()):
        checks.append({"name": f"stability {key}", "pass":
                       sorted(v[0] for v in values) == [0, 1, 2]
                       and len({v[1]["sha256"] for v in values}) == 1})
    for op in ("linear", "layer_norm", "silu"):
        for tokens in (1, 512):
            base = groups.get((op, tokens, "baseline"), [])
            for variant in ("outside_noise", "extra_cast", "extra_copy"):
                changed = groups.get((op, tokens, variant), [])
                expected = int(variant != "outside_noise")
                okay = bool(base and changed) and reuse_count(base[0][1], changed[0][1], True) == expected
                checks.append({"name": f"DB gate {op}/{tokens}/{variant}", "pass": okay,
                               "detail": f"expected scheduled measurements: {expected}"})
    checks.append({"name": "24 complete control groups", "pass": len(groups) == 24})
    finish(a.out, checks, records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    rope = sub.add_parser("rope")
    rope.add_argument("--results", type=Path, required=True)
    rope.add_argument("--out", type=Path, required=True)
    ctrl = sub.add_parser("controls")
    ctrl.add_argument("--python", type=Path, required=True)
    ctrl.add_argument("--out", type=Path, required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("--out", type=Path, required=True)
    worker.add_argument("--repeat", type=int, required=True)
    a = p.parse_args()
    if a.command == "rope":
        analyze_rope(a)
    elif a.command == "controls":
        controls(a)
    else:
        control_worker(a.out, a.repeat)


if __name__ == "__main__":
    main()
