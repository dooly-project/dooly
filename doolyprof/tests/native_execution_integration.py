"""Native trace -> resolve -> fingerprint -> measure -> database reuse test.

Uses two raw operations discovered in a real model trace. A test-only copy is
inserted into the selected operation's timed callable, and an actual warmed GPU
probe fingerprints that callable before comparison. No hand-edited fingerprints,
engine labels, production model files, or existing profiling databases.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
TARGET = "_C::silu_and_mul"
CONTROL = "_C::rms_norm"


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def snapshot(path):
    if not path.exists():
        return {}
    with sqlite3.connect(str(path)) as db:
        db.row_factory = sqlite3.Row
        return {r["id"]: dict(r) for r in db.execute("SELECT * FROM results ORDER BY id")}


def transition(before, after, expected_new_signatures):
    """Old rows must stay byte-for-byte equal; new rows must be real timings."""
    if any(after.get(key) != value for key, value in before.items()):
        raise AssertionError("Previously measured rows were modified or removed")
    added = [r for key, r in after.items() if key not in before]
    actual = {r["signature_hash"] for r in added}
    if actual != set(expected_new_signatures):
        raise AssertionError(f"New measured signatures {actual} != expected {expected_new_signatures}")
    for row in added:
        value = row["median_latency_ms"]
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise AssertionError("New measurement has invalid latency")
        if row.get("run_id") is None:
            raise AssertionError("New measurement lacks run provenance")
    return len(added)


def wrapped_callable(original, add_copy):
    def call(*args, **kwargs):
        if not add_copy:
            return original(*args, **kwargs)
        # This test targets the known two-tensor silu_and_mul contract:
        # output first, input last. Clone INPUT, preserving output mutation.
        import torch
        if kwargs or len(args) != 2 or not all(isinstance(x, torch.Tensor) for x in args):
            raise RuntimeError("Unexpected silu_and_mul contract; refusing an ambiguous copy injection")
        return original(args[0], args[1].clone())
    return call


def probe(module, original, add_copy, folder):
    import torch
    from doolyprof.profiler.input_generator import InputGenerator
    from doolyprof.profiler.profiler import prepare_op_args
    from doolyprof.profiler.execution import from_chrome_trace
    generator = InputGenerator(module, max_num_request=1, max_num_token=32,
                               test_counts=1, dtype=torch.bfloat16)
    inputs, _ = generator._create_tensor_inputs_from_params({"num_tokens": 32, "num_requests": 1})
    args, kwargs = prepare_op_args(original, module.operation_name, inputs)
    call = wrapped_callable(original, add_copy)
    def describe(value):
        if isinstance(value, torch.Tensor):
            return {"shape": list(value.shape), "dtype": str(value.dtype),
                    "stride": list(value.stride()), "device_type": value.device.type}
        if isinstance(value, (list, tuple)):
            return [describe(v) for v in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"Unrecordable probe argument: {type(value)}")
    descriptor = {"args": describe(args), "kwargs": {k: describe(v) for k, v in kwargs.items()}}
    records = []
    with torch.inference_mode():
        for _ in range(10):
            call(*args, **kwargs)
        torch.cuda.synchronize()
        # Verify the injected clone preserves the op's numerical output here.
        original(*args, **kwargs)
        expected = args[0].clone()
        call(*args, **kwargs)
        if not torch.equal(expected, args[0]):
            raise AssertionError("Controlled copy changed output values")
        for repeat in range(2):
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True) as prof:
                with torch.profiler.record_function("NATIVE_EXECUTION_PROBE"):
                    call(*args, **kwargs)
                torch.cuda.synchronize()
            file = folder / f"probe-{module.operation_name.replace(':', '_')}-{repeat}.json"
            prof.export_chrome_trace(str(file))
            records.append(from_chrome_trace(json.loads(file.read_text()),
                                             "NATIVE_EXECUTION_PROBE", descriptor))
    if records[0]["sha256"] != records[1]["sha256"]:
        raise AssertionError("Repeated native probes are unstable")
    module.execution_fingerprint = records[0]
    return records[0]


def profile_fixed_raw_ops(profiler, model):
    """Exercise the native raw-op timer/writers with test-local copy controls.

    Upstream now profiles raw ops in another process. These probes already own
    a CUDA context and inject local wrappers, so keep this explicitly scoped
    test in its process. This does not validate production process orchestration.
    """
    if any(m.is_module or getattr(m, 'bound_layer', None) is not None
           for m, *_ in model.to_profile_resolved):
        raise ValueError('Fixed raw-op probe cannot execute model-bound layers')
    model_max = model.get_max_model_len()
    profiler.max_model_len = min(profiler.max_seq_len, model_max) if model_max else profiler.max_seq_len
    results = profiler._profile_raw_ops(model, model.to_profile_resolved) if model.to_profile else []
    profiler.write_to_models_db([model])
    profiler.write_to_results_db(results)


def stage(a, root, trace, label, add_copy):
    import torch
    import vllm._custom_ops
    from doolyprof.profiler.model import ModelInfo
    from doolyprof.profiler.profiler import Profiler
    from doolyprof.profiler.resolver import ModuleResolver
    from doolyprof.profiler.importer import OpImporter
    folder = root / label
    folder.mkdir()
    dbpath = root / "native.db"
    before = snapshot(dbpath)
    model = ModelInfo(a.model, str(trace), torch.bfloat16)
    selected = []
    for name in (TARGET, CONTROL):
        matches = [m for m in model.used_ops if m.operation_name == name and not m.is_module]
        if len(matches) != 1:
            raise RuntimeError(f"Need one standalone {name} signature; discovered {len(matches)}")
        selected.append(matches[0])
    resolver = ModuleResolver(None, OpImporter(), dtype=torch.bfloat16,
                              max_batch_size=1, max_seq_len=32,
                              taint_registry=model.taint_registry)
    resolved = resolver.resolve(selected)
    if len(resolved) != 2 or {m.operation_name for m, _ in resolved} != {TARGET, CONTROL}:
        raise RuntimeError("Native resolver did not retain both requested raw operations")
    records = {}
    for module, callable_obj in resolved:
        records[module.operation_name] = probe(module, callable_obj,
                                               add_copy and module.operation_name == TARGET, folder)
    model.to_profile_resolved = resolved
    profiler = Profiler(output_path=str(folder / "profile.csv"), db_path=str(dbpath),
                        workload_mode="vidur", attention_backend="FLASH_ATTN", flash_attn_version=2,
                        max_batch_size=1, max_seq_len=32, test_counts=1,
                        dtype=torch.bfloat16, world_config={"tp": 1, "pp": 1, "dp": 1, "ep": 1}, gpu="0")
    model.compare_with_many([model], db_path=str(dbpath),
                            device=profiler.device, engine=profiler.engine)
    hashes = {m.operation_name: h for m, _, h, _ in model.all_resolved_ops}
    scheduled = {m.operation_name for m, _, _, _ in model.to_profile_resolved}
    # Re-importing raw ops in the native profiler would otherwise lose the
    # controlled copy. Wrap only this instance's timing entry point; production
    # imports/model sources are unchanged. The very same wrapper was probed.
    native_profile = profiler._profile_single_raw_op
    calls = {"target_profile_entries": 0}
    def profile_raw(module, model, callable_obj, *args, **kwargs):
        if module.operation_name == TARGET:
            calls["target_profile_entries"] += 1
            callable_obj = wrapped_callable(callable_obj, add_copy)
        return native_profile(module, model, callable_obj, *args, **kwargs)
    profiler._profile_single_raw_op = profile_raw
    profile_fixed_raw_ops(profiler, model)
    after = snapshot(dbpath)
    result = {"stage": label, "copy_in_timed_callable": add_copy,
              "scheduled": sorted(scheduled), "hashes": hashes, "records": records,
              "device": profiler.device, "engine": profiler.engine,
              "before_rows": len(before), "after_rows": len(after), **calls}
    write(folder / "stage.json", result)
    return result, before, after


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--gpu", type=int, default=0, help="Idle physical GPU index; this test uses only one GPU")
    p.add_argument("--trace-max-model-len", type=int, default=512,
                   help="Engine context limit for generating this short smoke-test trace")
    p.add_argument("--gpu-memory-cap", type=float, default=0.8,
                   help="Maximum GPU fraction used by the short-lived tracing engine")
    p.add_argument("--trace-kv-cache-mib", type=int, default=256,
                   help="Explicit per-GPU tracing KV budget in MiB; avoids automatic free-memory estimation")
    p.add_argument("--out", type=Path)
    p.add_argument("--trace", type=Path, help="Optional existing real-model trace instead of generating one")
    a = p.parse_args()
    if a.trace_max_model_len < 1 or a.trace_kv_cache_mib < 1 or not 0 < a.gpu_memory_cap < 1:
        p.error("Context/KV limits must be positive and memory cap must be between 0 and 1")
    root = a.out or Path.home() / ("dooly-native-fingerprint-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    os.environ["DOOLY_EXECUTION_FINGERPRINT"] = "1"
    checks = []
    try:
        with (root / "native.log").open("w", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            from doolyprof.profiler.utils.gpu_memory import free_gpus
            availability = free_gpus()
            if availability is not None:
                idle, busy = availability
                if a.gpu not in idle:
                    raise RuntimeError(f"GPU {a.gpu} is not idle: {busy.get(a.gpu, 'unavailable')}. "
                                       f"Idle physical GPUs: {idle}. Choose --gpu from that list.")
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable in the selected Python environment")
            trace = a.trace.resolve() if a.trace else None
            if trace is None:
                folder = root / "model-trace"
                folder.mkdir()
                command = [sys.executable, "-m", "doolyprof.run.run-tracer", "--model", a.model,
                           "--dtype", "bfloat16", "--batch-size", "1", "--max-tokens", "1",
                           "--gpu", str(a.gpu), "--gpu-memory-cap", str(a.gpu_memory_cap),
                           "--kv-cache-memory-bytes", str(a.trace_kv_cache_mib * 1024 * 1024),
                           "--max-model-len", str(a.trace_max_model_len), "--attention-backend", "FLASH_ATTN",
                           "--flash-attn-version", "2", "--trace_dir", str(folder)]
                subprocess.run(command, cwd=str(Path(__file__).resolve().parents[2]),
                               stdout=log, stderr=log, check=True)
                traces = list(folder.glob("*_dooly_trace.json"))
                if len(traces) != 1:
                    raise RuntimeError("Expected exactly one generated model trace")
                trace = traces[0]
            if not trace.is_file():
                raise FileNotFoundError(trace)
            stages = []
            for label, add_copy in [("01-baseline", False), ("02-repeat", False),
                                    ("03-copy", True), ("04-copy-repeat", True), ("05-restored", False)]:
                result, before, after = stage(a, root, trace, label, add_copy)
                if not stages:
                    expected = {TARGET, CONTROL}
                elif label == "03-copy":
                    expected = {TARGET}
                else:
                    expected = set()
                if set(result["scheduled"]) != expected:
                    raise AssertionError(f"{label}: scheduled {result['scheduled']}, expected {expected}")
                new_rows = transition(before, after, {result["hashes"][name] for name in expected})
                if result["target_profile_entries"] != int(TARGET in expected):
                    raise AssertionError("Native timing entry point did not match scheduling")
                if stages:
                    baseline = stages[0]
                    if (result["device"], result["engine"]) != (baseline["device"], baseline["engine"]):
                        raise AssertionError("Engine/device changed; cannot isolate execution guard")
                    if result["hashes"][CONTROL] != baseline["hashes"][CONTROL]:
                        raise AssertionError("Unaffected operation changed signature")
                    target_same = result["hashes"][TARGET] == baseline["hashes"][TARGET]
                    if target_same == add_copy:
                        raise AssertionError("Target identity did not follow copy insertion/removal")
                    if add_copy:
                        count = lambda record: sum(len(s) for s in record["streams"])
                        if count(result["records"][TARGET]) <= count(baseline["records"][TARGET]):
                            raise AssertionError("Copy probe did not expose additional device work")
                stages.append(result)
                checks.append({"stage": label, "pass": True, "new_measured_rows": new_rows,
                               "total_rows": len(after), "scheduled": sorted(expected)})
                write(root / "report.json", {"pass": False, "status": "running", "checks": checks})
            write(root / "report.json", {"pass": True, "checks": checks,
                  "scope": "Real-model trace, native resolution of two raw ops, real GPU timings and native DB writes/reuse; "
                           "copy injected into timed callable and freshly probed, in a test-local raw-op process. "
                           "Production subprocess orchestration, whole-model modified tracing, Attention, "
                           "export/import and simulator compatibility are outside this test."})
    except Exception as exc:
        write(root / "report.json", {"pass": False, "checks": checks, "error": repr(exc),
                                    "traceback": traceback.format_exc()})
        print(f"FAIL: {exc}\nReport: {root / 'report.json'}\nLog: {root / 'native.log'}")
        logfile = root / "native.log"
        if logfile.exists():
            print("\nLast log lines:\n" + "\n".join(logfile.read_text(errors="replace").splitlines()[-40:]))
        raise SystemExit(1)
    print("PASS: baseline measured; identical run reused; internal copy remeasured; copy repeat reused; restored execution reused.")
    print(f"Report: {root / 'report.json'}\nLog: {root / 'native.log'}")


if __name__ == "__main__":
    main()
