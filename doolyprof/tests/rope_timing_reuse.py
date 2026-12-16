"""Test timing sharing across RoPE theta/table capacities; never merges semantic hashes.

Default: 36 cases on the selected Python. --historical also discovers installed
vLLM 0.20.2/0.21.0 environments for the known table-conversion negative control.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import importlib.metadata
import inspect
import itertools
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def worker(a):
    import torch
    import vllm._custom_ops
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
    from doolyprof.tracer.hooks import _extract_module_state_hash
    from doolyprof.profiler.execution import from_chrome_trace
    version = importlib.metadata.version("vllm")
    cases = list(itertools.product((10000.0, 1000000.0), (32768, 131072), (1, 128, 512)))
    random.Random(42 + a.repeat).shuffle(cases)
    rows = []
    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        for theta, capacity, tokens in cases:
            name = f"v{version}-r{a.repeat}-theta{int(theta)}-cap{capacity}-t{tokens}"
            row = dict(name=name, version=version, repeat=a.repeat, theta=theta,
                       capacity=capacity, tokens=tokens, cache_dtype="torch.bfloat16",
                       torch=torch.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(0), layout="contiguous", positions_start=17)
            try:
                params = inspect.signature(RotaryEmbedding.__init__).parameters
                kw = dict(head_size=128, rotary_dim=128, max_position_embeddings=capacity,
                          base=theta, is_neox_style=True, dtype=torch.bfloat16)
                if not set(kw).issubset(params):
                    raise RuntimeError("RoPE constructor changed; inspect it before interpreting this test")
                rope = RotaryEmbedding(**kw).to("cuda")
                cache = rope.cos_sin_cache
                if cache.dtype != torch.bfloat16 or list(cache.shape) != [capacity, 128]:
                    raise RuntimeError(f"Unexpected actual cache contract: {cache.dtype}, {cache.shape}")
                row["module_state_hash"] = _extract_module_state_hash(rope)
                torch.manual_seed(42 + tokens)
                q0 = torch.randn(tokens, 3584, device="cuda", dtype=torch.bfloat16)
                k0 = torch.randn(tokens, 512, device="cuda", dtype=torch.bfloat16)
                q, k = q0.clone(), k0.clone()
                pos = torch.arange(17, 17 + tokens, device="cuda", dtype=torch.long)
                def call():
                    torch.ops._C.rotary_embedding(pos, q, k, 128, cache, True)
                call()
                row["output_sample"] = q[0, :16].float().cpu().tolist()
                for _ in range(10):
                    call()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(10):
                        call()
                graph.replay()
                torch.cuda.synchronize()
                samples = []
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for _ in range(30):
                    # Reset outside timed graph; measured scope is the raw op.
                    q.copy_(q0)
                    k.copy_(k0)
                    begin.record()
                    graph.replay()
                    end.record()
                    end.synchronize()
                    samples.append(begin.elapsed_time(end) * 1000 / 10)
                q.copy_(q0)
                k.copy_(k0)
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA],
                                            record_shapes=True) as prof:
                    with torch.profiler.record_function("ROPE_TIMING_REUSE"):
                        call()
                    torch.cuda.synchronize()
                file = a.out / f"{name}.trace.json"
                prof.export_chrome_trace(str(file))
                evidence = from_chrome_trace(json.loads(file.read_text()), "ROPE_TIMING_REUSE",
                                             {"tokens": tokens, "capacity": capacity,
                                              "cache_dtype": str(cache.dtype)})
                row.update(status="ok", samples_us=samples, median_us=statistics.median(samples),
                           device_work=evidence["streams"], finite=bool(torch.isfinite(q).all()
                                                                       & torch.isfinite(k).all()))
                del graph, q, k, q0, k0, rope, cache
                torch.cuda.empty_cache()
            except Exception as exc:
                row.update(status="failed", error=repr(exc))
            rows.append(row)
            write(a.out / f"v{version}-r{a.repeat}.json", rows)
    if any(r["status"] != "ok" for r in rows):
        raise SystemExit("Some cases failed; inspect case JSON")


def assess(left, right):
    if len(left) != 3 or len(right) != 3:
        return {"candidate": False, "reason": "missing process repeats"}
    med = lambda rs: statistics.median(r["median_us"] for r in rs)
    baseline = med(left)
    tolerance = max(0.05 * baseline, 1.0)
    spread = lambda rs: max(r["median_us"] for r in rs) - min(r["median_us"] for r in rs)
    stable = all(spread(rs) <= max(0.05 * med(rs), 1.0) for rs in (left, right))
    worst = max(abs(a["median_us"] - b["median_us"]) for a in left for b in right)
    # Compare observed device work only for this explicit candidate test.
    # Production execution fingerprints retain complete recorded probe shapes.
    signatures = {json.dumps(r["device_work"], sort_keys=True) for r in left + right}
    same_work = len(signatures) == 1
    return {"candidate": stable and same_work and worst <= tolerance,
            "left_median_us": baseline, "right_median_us": med(right),
            "delta_percent": 100 * (med(right) / baseline - 1),
            "worst_cross_repeat_delta_us": worst, "tolerance_us": tolerance,
            "repeat_stable": stable, "same_device_work": same_work,
            "left_state_hashes": sorted({r["module_state_hash"] for r in left}),
            "right_state_hashes": sorted({r["module_state_hash"] for r in right}),
            "output_sample_changed": left[0]["output_sample"] != right[0]["output_sample"]}


RESULT_NAME = re.compile(r"v(?P<version>.+)-r[0-9]+[.]json")


def result_files(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and RESULT_NAME.fullmatch(p.name))


def read_results(folder):
    rows, errors = [], []
    for file in result_files(folder):
        try:
            values = json.loads(file.read_text())
            if not isinstance(values, list) or not all(isinstance(r, dict) for r in values):
                raise ValueError("Expected a list of result-row objects")
            if any(not {"version", "theta", "capacity", "tokens", "repeat", "status"}.issubset(r) for r in values):
                raise ValueError("Result row is missing required fields")
            rows.extend(values)
        except (ValueError, OSError) as exc:
            errors.append(f"{file.name}: {exc}")
    return rows, errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--historical", action="store_true")
    p.add_argument("--allow-shared", action="store_true", help="Collect diagnostics; never endorse timing sharing")
    p.add_argument("--out", type=Path)
    p.add_argument("--analyze-only", action="store_true", help="Read existing results; launch no GPU workers")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--repeat", type=int, default=0, help=argparse.SUPPRESS)
    a = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.worker:
        worker(a)
        return
    if a.analyze_only:
        if a.out is None or not a.out.is_dir():
            p.error("--analyze-only requires --out pointing to an existing result directory")
        out = a.out.resolve()
        files = result_files(out)
        if not files:
            p.error("No per-process result files found (expected vVERSION-rN.json)")
        interpreters = {RESULT_NAME.fullmatch(file.name).group("version"): None for file in files}
        initially_idle = None
        a.allow_shared = True
        metadata = out / "run_metadata.json"
        if metadata.exists():
            saved = json.loads(metadata.read_text())
            initially_idle = saved.get("clean_start")
            a.allow_shared = saved.get("allow_shared", True)
        else:
            print("Original GPU-isolation metadata unavailable; reporting timing screens as diagnostic-only.")
        failures = []
    else:
        from doolyprof.profiler.utils.gpu_memory import free_gpus
        availability = free_gpus()
        initially_idle = availability is not None and a.gpu in availability[0]
        if not initially_idle and not a.allow_shared:
            raise SystemExit(f"Need an idle GPU for timing equivalence: {availability}. "
                             "--allow-shared permits diagnostics only.")
        out = a.out or Path.home() / ("dooly-rope-sharing-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
        out = out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        a.out = out
        interpreters = {importlib.metadata.version("vllm"): Path(sys.executable)}
        if a.historical:
            for py in sorted((Path.home() / ".venvs").glob("*/bin/python")):
                try:
                    r = subprocess.run([str(py), "-c", "import importlib.metadata; print(importlib.metadata.version('vllm'))"],
                                       capture_output=True, text=True, timeout=15)
                    if r.returncode == 0 and r.stdout.strip() in ("0.20.2", "0.21.0"):
                        interpreters.setdefault(r.stdout.strip(), py)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            missing = {"0.20.2", "0.21.0"} - interpreters.keys()
            if missing:
                raise SystemExit(f"Historical environments missing: {sorted(missing)}")
        write(out / "run_metadata.json", {"clean_start": initially_idle, "allow_shared": a.allow_shared})
        failures = []
        for version, py in sorted(interpreters.items()):
            for repeat in range(3):
                print(f"Collecting vLLM {version}, process {repeat + 1}/3", flush=True)
                with (out / f"v{version}-r{repeat}.log").open("w") as log:
                    r = subprocess.run([str(py), str(Path(__file__).resolve()), "--worker", "--gpu", str(a.gpu),
                                        "--repeat", str(repeat), "--out", str(out)], stdout=log, stderr=log)
                if r.returncode:
                    failures.append(f"v{version}-r{repeat}")
    groups = defaultdict(list)
    rows, read_errors = read_results(out)
    failures.extend(read_errors)
    for row in rows:
        if row.get("status") == "ok" and row.get("finite"):
            groups[(row["version"], row["theta"], row["capacity"], row["tokens"])].append(row)
    comparisons = []
    for version in sorted(interpreters):
        for capacity, tokens in itertools.product((32768, 131072), (1, 128, 512)):
            comparisons.append(dict(version=version, factor="theta", capacity=capacity, tokens=tokens,
                                    **assess(groups[(version, 10000.0, capacity, tokens)],
                                             groups[(version, 1000000.0, capacity, tokens)])))
        for theta, tokens in itertools.product((10000.0, 1000000.0), (1, 128, 512)):
            comparisons.append(dict(version=version, factor="table_capacity", theta=theta, tokens=tokens,
                                    **assess(groups[(version, theta, 32768, tokens)],
                                             groups[(version, theta, 131072, tokens)])))
    complete = not failures and len(rows) == 36 * len(interpreters) and all(
        r.get("status") == "ok" and r.get("finite") for r in rows) and len(groups) == 12 * len(interpreters) and all(
        sorted(r["repeat"] for r in values) == [0, 1, 2] for values in groups.values())
    for comparison in comparisons:
        comparison["timing_screen_pass"] = comparison["candidate"]
        comparison["candidate"] = comparison["candidate"] and complete and bool(initially_idle) and not a.allow_shared
    report = {"collection_complete": complete, "failures": failures, "cases": len(rows),
              "clean_start": initially_idle, "diagnostic_only": a.allow_shared or not initially_idle,
              "comparisons": comparisons, "production_hashes_or_reuse_rules_changed": False,
              "scope": "BF16 cache, contiguous Q/K, head size 128, positions 17 onward; "
                       "theta 1e4/1e6, capacities 32768/131072, tokens 1/128/512. "
                       "Candidates apply only to this observed build/device/workload panel; "
                       "idle-at-start is not proof of isolation throughout the run."}
    write(out / "report.json", report)
    print(f"Collection complete: {complete}. Cases: {len(rows)}. Report: {out / 'report.json'}")
    for version in sorted(interpreters):
        for factor in ("theta", "table_capacity"):
            pairs = [c for c in comparisons if c["version"] == version and c["factor"] == factor]
            print(f"{version} {factor}: {sum(c['timing_screen_pass'] for c in pairs)}/{len(pairs)} timing screens pass; "
                  f"{sum(c['candidate'] for c in pairs)}/{len(pairs)} scoped candidates")
    print("Semantic hashes preserved; automatic timing sharing is not enabled.")
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
