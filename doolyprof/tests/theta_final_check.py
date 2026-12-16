"""Final paired theta timing check. No production reuse policy is changed.

A=theta 1e4, B=theta 1e6, C=independently allocated theta 1e4 control.
Interleaved ABBA/BAAB blocks cancel local linear drift. AC/CA blocks estimate
same-theta noise. Three independent processes must all pass the same budget.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def summarize(deltas, baseline, seed=42):
    tolerance = max(0.05 * baseline, 1.0)
    if len(deltas) != 60 or not math.isfinite(baseline) or baseline <= 0 or not all(math.isfinite(v) for v in deltas):
        return {"pass": False, "reason": "invalid or incomplete paired samples"}
    # Resample groups of consecutive blocks, rather than treating every GPU
    # replay as an independent trial. Inter-process outcomes stay separate.
    chunks = [deltas[i:i + 6] for i in range(0, 60, 6)]
    rng = random.Random(seed)
    boot = sorted(statistics.median([v for chunk in rng.choices(chunks, k=len(chunks)) for v in chunk])
                  for _ in range(2000))
    low, high = boot[49], boot[1949]
    p95 = sorted(abs(v) for v in deltas)[56]
    return {"pass": low >= -tolerance and high <= tolerance and p95 <= tolerance,
            "median_delta_us": statistics.median(deltas),
            "median_delta_percent": 100 * statistics.median(deltas) / baseline,
            "bootstrap_95_interval_us": [low, high], "p95_absolute_paired_delta_us": p95,
            "tolerance_us": tolerance, "baseline_us": baseline}


def worker(a):
    import torch
    import vllm._custom_ops
    from doolyprof.profiler.execution import from_chrome_trace
    import importlib.metadata
    rows = []
    rng = random.Random(42 + a.repeat)
    with torch.inference_mode():
        for capacity in (32768, 131072):
            for tokens in (1, 128, 512):
                torch.manual_seed(42 + tokens)
                q0 = torch.randn(tokens, 3584, device="cuda", dtype=torch.bfloat16)
                k0 = torch.randn(tokens, 512, device="cuda", dtype=torch.bfloat16)
                pos = torch.arange(17, 17 + tokens, device="cuda", dtype=torch.long)
                variants = {}
                for name, theta in (("A", 10000.0), ("B", 1000000.0), ("C", 10000.0)):
                    freq = 1.0 / (theta ** (torch.arange(0, 128, 2).float() / 128))
                    angle = torch.outer(torch.arange(capacity).float(), freq)
                    cache = torch.cat((angle.cos(), angle.sin()), -1).to(device="cuda", dtype=torch.bfloat16)
                    q, k = q0.clone(), k0.clone()
                    def call(q=q, k=k, cache=cache):
                        torch.ops._C.rotary_embedding(pos, q, k, 128, cache, True)
                    for _ in range(10):
                        call()
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        for _ in range(100):
                            call()
                    variants[name] = dict(q=q, k=k, cache=cache, call=call, graph=graph)
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                def measure(name):
                    v = variants[name]
                    v["q"].copy_(q0)
                    v["k"].copy_(k0)
                    begin.record()
                    v["graph"].replay()
                    end.record()
                    end.synchronize()
                    return begin.elapsed_time(end) * 1000 / 100
                # Bring this workload to a sustained clock/thermal state.
                until = time.monotonic() + 1.0
                while time.monotonic() < until:
                    for name in ("A", "B", "C"):
                        measure(name)
                ab, aa, baselines, blocks = [], [], [], []
                for _ in range(60):
                    observations = {}
                    patterns = [("B", "A", "A", "B") if rng.randrange(2) else ("A", "B", "B", "A"),
                                ("C", "A", "A", "C") if rng.randrange(2) else ("A", "C", "C", "A")]
                    rng.shuffle(patterns)
                    for pattern in patterns:
                        times = [measure(name) for name in pattern]
                        means = {name: statistics.mean(t for n, t in zip(pattern, times) if n == name)
                                 for name in set(pattern)}
                        other = "B" if "B" in means else "C"
                        observations[other] = means[other] - means["A"]
                        baselines.append(means["A"])
                        blocks.append({"order": pattern, "per_call_us": times})
                    ab.append(observations["B"])
                    aa.append(observations["C"])
                evidence = []
                for name, v in variants.items():
                    v["q"].copy_(q0)
                    v["k"].copy_(k0)
                    torch.cuda.synchronize()
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
                        with torch.profiler.record_function("THETA_PAIRED_PROBE"):
                            v["call"]()
                        torch.cuda.synchronize()
                    path = a.out / f"r{a.repeat}-cap{capacity}-t{tokens}-{name}.trace.json"
                    prof.export_chrome_trace(str(path))
                    fp = from_chrome_trace(json.loads(path.read_text()), "THETA_PAIRED_PROBE",
                                           {"capacity": capacity, "tokens": tokens, "dtype": "bfloat16"})
                    evidence.append(fp["streams"])
                base = statistics.median(baselines)
                theta, control = summarize(ab, base), summarize(aa, base)
                same_work = evidence[0] == evidence[1] == evidence[2]
                finite = all(bool(torch.isfinite(v["q"]).all() & torch.isfinite(v["k"]).all())
                             for v in variants.values())
                row = {"capacity": capacity, "tokens": tokens, "process": a.repeat,
                       "theta": theta, "same_theta_control": control, "same_device_work": same_work,
                       "finite": finite, "pass": theta["pass"] and control["pass"] and same_work and finite,
                       "paired_theta_deltas_us": ab, "paired_control_deltas_us": aa, "blocks": blocks,
                       "vllm": importlib.metadata.version("vllm"), "torch": torch.__version__,
                       "gpu": torch.cuda.get_device_name(0)}
                rows.append(row)
                (a.out / f"process-{a.repeat}.json").write_text(json.dumps(rows, indent=2))
                del variants, graph, cache, q, k, q0, k0
                torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="auto", help="Idle physical GPU index, or auto")
    p.add_argument("--out", type=Path)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--repeat", type=int, default=0, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
        worker(a)
        return
    from doolyprof.profiler.utils.gpu_memory import free_gpus
    availability = free_gpus()
    if availability is None:
        raise SystemExit("KEEP THETA IN KEY: cannot verify GPU availability")
    idle, busy = availability
    if not idle or (a.gpu != "auto" and int(a.gpu) not in idle):
        raise SystemExit(f"KEEP THETA IN KEY: no selected idle GPU. Availability: {availability}")
    gpu = idle[0] if a.gpu == "auto" else int(a.gpu)
    out = a.out or Path.home() / ("dooly-theta-final-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"Using GPU {gpu}. Results: {out}", flush=True)
    errors = []
    for repeat in range(3):
        print(f"Paired process {repeat + 1}/3", flush=True)
        with (out / f"process-{repeat}.log").open("w") as log:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", "--gpu", str(gpu),
                                "--repeat", str(repeat), "--out", str(out)], stdout=log, stderr=log)
        if r.returncode:
            errors.append(f"process-{repeat}.log")
    rows = []
    for repeat in range(3):
        file = out / f"process-{repeat}.json"
        if file.exists():
            rows.extend(json.loads(file.read_text()))
    keys = {(r["process"], r["capacity"], r["tokens"]) for r in rows}
    passed = not errors and len(rows) == len(keys) == 18 and all(r["pass"] for r in rows)
    verdict = "THETA TIMING REUSE SUPPORTED IN TESTED SCOPE" if passed else "KEEP THETA IN TIMING KEY"
    report = {"pass": passed, "verdict": verdict, "errors": errors, "results": rows,
              "tolerance": "max(5% of baseline, 1 microsecond)",
              "scope": "Current vLLM/build/GPU; BF16 cache; contiguous Q/K; head size 128; "
                       "theta 1e4 versus 1e6; capacities 32768/131072; tokens 1/128/512. "
                       "Startup cache construction excluded. No production reuse changes."}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    for cap in (32768, 131072):
        for tokens in (1, 128, 512):
            cases = [r for r in rows if r["capacity"] == cap and r["tokens"] == tokens]
            okay = len(cases) == 3 and all(r["pass"] for r in cases)
            print(f"capacity={cap} tokens={tokens}: {'PASS' if okay else 'KEEP KEY'}")
    print(verdict)
    print(f"Report: {out / 'report.json'}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
