import argparse
import os
import sys
from pathlib import Path
from time import time

# Add project root to path for doolyprof imports
# run-profiler.py -> run/ -> doolyprof/ -> repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Parse --tp and --gpu early BEFORE importing vLLM / torch / CUDA.
# - VLLM_FAKE_TP: vllm_layer_profiler.py applies fake TP patches at module load.
# - CUDA_VISIBLE_DEVICES: must be set before any CUDA init so the main process
#   (which runs _profile_raw_ops directly) and every spawned child / subprocess
#   (resolve_model, _profile_vllm_modules_subprocess, run_comm_profiler) inherit
#   the same GPU selection. Otherwise --gpu only reaches VLLMLayerProfiler and
#   the main process + comm worker silently fall back to GPU 0.
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--tp", type=int, default=1)
_pre_parser.add_argument("--dp", type=int, default=1)
_pre_parser.add_argument("--gpu", type=str, default="0,1,2,3")
_pre_parser.add_argument("--enable-expert-parallel", action="store_true")
_pre_args, _ = _pre_parser.parse_known_args()
os.environ["VLLM_FAKE_TP"] = str(_pre_args.tp)
os.environ["VLLM_FAKE_DP"] = str(_pre_args.dp)
# VLLM_FAKE_EP: every engine this process or its children build sets
# enable_expert_parallel (see fake_tp.get_fake_ep).
os.environ["VLLM_FAKE_EP"] = "1" if _pre_args.enable_expert_parallel else "0"
os.environ["CUDA_VISIBLE_DEVICES"] = _pre_args.gpu
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch
import multiprocessing as mp
from doolyprof.profiler.model import ModelInfo
from doolyprof.profiler.profiler import Profiler 

DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int8": torch.int8,
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["meta-llama/Llama-3.1-8B", "BioMistral/BioMistral-7B", 
                 "Qwen/Qwen2.5-7B-Instruct", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"],
    )
    parser.add_argument(
        "--traces",
        nargs="+",
        default=[
            "./utns_sim/data/vllm_profile/profiler_traces/llama-trace.json",
            "./utns_sim/data/vllm_profile/profiler_traces/mistral-trace.json",
            "./utns_sim/data/vllm_profile/profiler_traces/qwen-trace.json",
            "./utns_sim/data/vllm_profile/profiler_traces/deepseek-trace.json",
        ],
    )
    parser.add_argument(
        "--dtype",
        choices=DTYPE_MAP.keys(),
        default="bfloat16",
    )
    parser.add_argument(
        "--profile-output",
        default="./vllm_profile/per-model-profile.csv",
    )
    parser.add_argument("--attention-backend", default="FLASHINFER")
    parser.add_argument("--flash-attn-version", type=int, default=2, choices=[2, 3, 4],
                        help="Pin flash-attention version when --attention-backend=FLASH_ATTN. Without this, vLLM auto-picks FA3 on Hopper / FA4 on Blackwell.")
    parser.add_argument("--quantization", type=str, default=None,
                        choices=["fp8", "awq", "gptq"],
                        help="Optional quantization scheme. 'fp8' requires Hopper+ (H100). "
                             "Combined with load_format=dummy, vLLM initializes random "
                             "quantized weights — no quantized checkpoint needed.")
    parser.add_argument("--kv-cache-dtype", type=str, default="auto",
                        help="vLLM KV-cache dtype literal (auto, fp8, fp8_e4m3, fp8_e5m2, ...). Must match the tracer run; "
                             "becomes part of the profiled_models deployment key and of the attention state hash.")
    parser.add_argument("--workload-mode", default="vidur")
    parser.add_argument("--max-batch-size", type=int, default=5)
    parser.add_argument("--gpu-memory-cap", type=float, default=0.9,
                        help="Largest fraction of the GPU the profiling engines may take (what is free, at most this), "
                             "as run-tracer's flag. Raise it when the KV cache left after the weights cannot hold "
                             "the traced engine's max_num_seqs requests (vLLM 0.34 warms up that many at start-up).")
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None,
                        help="the profiling engine's token budget, used as given (default: --max-seq-len, halved "
                             "until the engine starts when it does not fit; profiler/token_budget.py); steps of "
                             "more new tokens than a budget below the default are not measured")
    parser.add_argument("--test-counts", type=int, default=1)
    parser.add_argument("--force-prefill-kernel", action="store_true", default=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--dp", type=int, default=1,
                        help="Fake data parallelism (must match the trace): this process is DP rank 0 of --dp; "
                             "with --enable-expert-parallel the MoE dispatches/combines across the DP ranks")
    parser.add_argument("--enable-expert-parallel", action="store_true",
                        help="Fake EP over the fake TP x DP ranks (vLLM TP+EP, DP+EP); "
                             "stored as ep_degree = tp * dp in profiled_models")
    parser.add_argument("--db-path", type=str, default=None,
                        help="Path to SQLite database for persistent storage and deduplication")
    parser.add_argument("--gpu", type=str, default="0",
                        help="GPU device ID to use (default: 0)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Force re-profiling even if signatures already exist in database")
    parser.add_argument("--rope-theta-reuse", action="store_true",
                        help="Opt-in timing-only theta reuse for scoped vanilla RoPE traces; enables execution guard.")
    parser.add_argument("--execution-fingerprint", action="store_true",
                        help="Strict reuse guard: hash attributed device kernels/copies at the exact trace probe. "
                             "Different probes or symbols reprofile; missing evidence fails. Experimental.")
    parser.add_argument("--profile-method", default="cuda_event",
                        choices=["cuda_event", "kineto", "wall_clock"],
                        help="Profiling method for network operations (default: cuda_event)")
    parser.add_argument("--profile-comm", action="store_true",
                        help="Profile communication operations")
    parser.add_argument("--overwrite-comm", action="store_true",
                        help="Force re-profiling of communication operations")
    parser.add_argument("--no-cuda-graph-comm", action="store_true",
                        help="No effect: the comm workers always run eager (enforce_eager=True)")
    # dooly run-many (doolyprof/run_many.py) splits a run into its stages, one process each:
    parser.add_argument("--plan-out", default=None,
                        help="resolve the model and plan its ops' shapes, write them to this file, and stop")
    parser.add_argument("--plan-in", default=None,
                        help="profile the ops and shapes this file assigns to the model (run-many's global plan), "
                             "without resolving or reading the database")
    parser.add_argument("--results-out", default=None,
                        help="write the results to this file instead of the database")
    parser.add_argument("--write-results", default=None,
                        help="write the results in this file (--results-out) to --db-path as one run (with --plan-in), measure the "
                             "collectives with --profile-comm, and stop")
    parser.add_argument("--comm-timing", choices=["isolated", "amortized", "graph"], default="isolated",
                        help="Collective timing mode for the comm profiler: 'isolated' "
                             "(default, per-call synced median), 'amortized' (measure_iters "
                             "back-to-back between two CUDA events, single sync, divided by iters) or "
                             "'graph' (GPU time only, from CUDA-graph replays captured in the engine's "
                             "graph_capture context; excludes CPU launch time).")
    return parser.parse_args()


def resolve_model(model, dtype, attention_backend, flash_attn_version, quantization, max_seq_len, result_queue, gpu, kv_cache_dtype="auto", max_batch_size=1, gpu_memory_cap=0.9,
                  plan=None, token_budget=None):
    """Resolve the model's traced ops in its engine; with ``plan`` ({tp, test_counts,
    workload_mode}), also the shapes each op's sweep measures (``planned_shapes`` on the
    module), from the same engine, for shape-aware reuse. ``token_budget``: the engine's
    max_num_batched_tokens (None: engine_batch_limits'). Puts {"resolved": ops, "budget": the
    engine's budget} on the queue, or {"memory_failure": why, "budget": ...} when the engine did
    not start for lack of memory (profiler/token_budget.py: the caller tries a smaller budget)."""
    from doolyprof.profiler.importer import OpImporter
    from doolyprof.profiler.resolver import ModuleResolver
    from doolyprof.profiler.vllm_layer_profiler import VLLMLayerProfiler
    
    importer=OpImporter()

    # Get the minimum of user-specified max_seq_len and model's actual max
    model_max = model.get_max_model_len()
    if model_max:
        max_model_len = min(max_seq_len, model_max)
        print(f"[RESOLVER] Using max_model_len={max_model_len} (min of user's {max_seq_len} and model's {model_max})")
    else:
        max_model_len = max_seq_len
        print(f"[RESOLVER] Using max_model_len={max_model_len} from user config")

    from doolyprof.profiler.profiler import engine_batch_limits
    from doolyprof.profiler.token_budget import is_memory_failure, token_cap
    default_tokens, max_seqs = engine_batch_limits(getattr(model, 'taint_registry', {}), max_batch_size, max_model_len)
    max_tokens = int(token_budget) if token_budget else default_tokens
    cap = token_cap(max_tokens, default_tokens)
    print(f"[RESOLVER] Engine limits: max_num_batched_tokens={max_tokens}, max_num_seqs={max_seqs}"
          + (f" (steps of more than {cap} new tokens are not planned)" if cap else ""))
    try:
        vlp = VLLMLayerProfiler(
            model_name=model.name,
            dtype=str(model.dtype).split(".")[-1],
            enforce_eager=True,
            gpu_memory_utilization=None,  # what is free now, at most gpu_memory_cap (utils/gpu_memory.py)
            gpu_memory_cap=gpu_memory_cap,
            max_model_len=max_model_len,
            attn_backend=attention_backend,
            flash_attn_version=flash_attn_version,
            quantization=quantization,
            gpu=gpu,
            kv_cache_dtype=kv_cache_dtype,
            max_num_batched_tokens=max_tokens,
            max_num_seqs=max_seqs,
        )
    except Exception as e:  # noqa: BLE001 -- only a lack of memory is retried, anything else is raised
        if not is_memory_failure(e):
            raise
        import traceback
        traceback.print_exc()
        result_queue.put({"memory_failure": f"{type(e).__name__}: {str(e)[:500]}", "budget": max_tokens})
        return
    resolver = ModuleResolver(
        vlp=vlp,
        importer=importer,
        dtype=dtype,
        taint_registry=getattr(model, 'taint_registry', {}) or {},
    )

    resolved_ops = resolver.resolve(model.used_ops)

    if plan is not None:
        from doolyprof.profiler.profiler import fitting_step_cap, planned_shapes
        sweep = dict(max_batch_size=max_batch_size, limit=max_model_len, test_counts=plan["test_counts"],
                     dtype=dtype, workload_mode=plan["workload_mode"])
        # the start-up pass that accepted the budget skipped the attention layers' core: their
        # largest steps are tried in this engine, and the cap lowered to what fits
        cap = fitting_step_cap(resolved_ops, vlp, token_cap=cap, **sweep)
        n = 0
        for module, callable_obj in resolved_ops:
            module.planned_shapes = planned_shapes(module, callable_obj, vlp, token_cap=cap, **sweep)
            n += len(module.planned_shapes or ())
        print(f"[RESOLVER] Planned {n} shapes over {len(resolved_ops)} ops")

    result_queue.put({"resolved": [(module, None) for module, _ in resolved_ops], "budget": max_tokens,
                      "cap": cap})

    print("\nClosing vLLM instance...")
    vlp.close()
    print(f"=== Resolution complete for {model.name} ({dtype}) ({attention_backend}) ===\n")

def run_comm_profiler(models, dtype_str, tp_size, db_path, overwrite, profile_method="cuda_event", use_cuda_graph=True, comm_timing="isolated",
                      memory_cap=0.9):
    """Run comm profiler via subprocess with clean environment (no fake TP). The worker's engine gets at
    most COMM_MEMORY_CAP (utils/gpu_memory.py) of each GPU first; when it does not start with that (a model whose
    weights per GPU do not fit, e.g. Mixtral-8x7B at TP 2 on 80 GB), the worker runs again, in a new
    process, with memory_cap (--gpu-memory-cap, what the profiler's other engines get)."""
    from doolyprof.profiler.utils.gpu_memory import COMM_MEMORY_CAP, ENGINE_DID_NOT_START
    import subprocess
    import pickle
    import tempfile

    print(f"\n{'='*60}")
    print(f"Launching comm profiler via subprocess (REAL TP={tp_size})")
    print(f"Profile method: {profile_method.upper()}")
    # Both comm workers build the LLM with enforce_eager=True, so no CUDA graphs are captured
    # and use_cuda_graph (--no-cuda-graph-comm) has nothing to switch off.
    print("CUDA Graph: not used (comm workers run with enforce_eager=True)")
    print(f"Clean environment WITHOUT VLLM_FAKE_TP")
    print(f"{'='*60}\n")

    # Extract collective ops from first model
    model_name = models[0].name
    collective_ops = models[0].collective_ops

    # Save collective_ops to temp file
    with tempfile.NamedTemporaryFile(mode='wb', suffix='.pkl', delete=False) as f:
        pickle.dump(collective_ops, f)
        collective_ops_path = f.name

    # Create clean environment WITHOUT VLLM_FAKE_TP
    clean_env = os.environ.copy()
    clean_env.pop('VLLM_FAKE_TP', None)
    clean_env.pop('VLLM_FAKE_DP', None)

    try:
        # Choose worker based on profile method
        if profile_method in ["kineto", "wall_clock"]:
            # Use the KINETO-enabled worker for advanced profiling methods
            comm_worker_path = os.path.join(os.path.dirname(__file__), 'comm_worker_kineto.py')
        else:
            # Use the original worker for cuda_event method
            comm_worker_path = os.path.join(os.path.dirname(__file__), 'comm_worker.py')

        cmd = [
                sys.executable, comm_worker_path,
                '--model', model_name,
                '--collective-ops-pkl', collective_ops_path,
                '--dtype', dtype_str,
                '--tp-size', str(tp_size),
                '--db-path', db_path,
            ]

        # Add profile method for kineto worker
        if profile_method in ["kineto", "wall_clock"]:
            cmd.extend(['--profile-method', profile_method])

        if overwrite:
            cmd.append('--overwrite')

        # Amortized timing option is implemented in comm_worker.py (cuda_event path).
        if profile_method not in ["kineto", "wall_clock"]:
            cmd.extend(['--comm-timing', comm_timing])

        # the kineto worker takes no --memory-cap: its engine keeps its own share, one attempt
        caps = ([None] if profile_method in ["kineto", "wall_clock"] else
                [min(COMM_MEMORY_CAP, memory_cap)] + ([memory_cap] if memory_cap > COMM_MEMORY_CAP else []))
        for i, cap in enumerate(caps):
            result = subprocess.run(cmd + ([] if cap is None else ["--memory-cap", str(cap)]), env=clean_env, check=False)
            if result.returncode != ENGINE_DID_NOT_START or i == len(caps) - 1:
                break
            print(f"[COMM] the collective engine did not start with at most {cap:.2f} of each GPU: starting it "
                  f"again with at most {caps[i + 1]:.2f}", flush=True)

        if result.returncode != 0:
            print(f"\n✗ Comm profiling failed with exit code {result.returncode}")
            sys.exit(result.returncode)
        else:
            print(f"\n✓ Comm profiling ({profile_method}) completed successfully")
    finally:
        # Cleanup temp file
        os.unlink(collective_ops_path)


def _dump(path, data):
    import pickle
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f)
    os.replace(tmp, path)


def _load(path):
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)


def _profiler(args, dtype, stack, profile_output, db_path):
    return Profiler(
        output_path=str(profile_output),
        workload_mode=args.workload_mode,
        max_batch_size=args.max_batch_size,
        max_seq_len=args.max_seq_len,
        test_counts=args.test_counts,
        force_prefill_kernel=args.force_prefill_kernel,
        attention_backend=args.attention_backend,
        flash_attn_version=args.flash_attn_version,
        quantization=args.quantization,
        world_config={"tp": args.tp, "pp": 1, "dp": args.dp,
                      "ep": args.tp * args.dp if args.enable_expert_parallel else 1},
        dtype=dtype,
        db_path=db_path,
        gpu=args.gpu,
        kv_cache_dtype=args.kv_cache_dtype,
        gpu_memory_cap=args.gpu_memory_cap,
        stack=stack,
    )


def _profile_comm(args, models):
    # Run comm profiling in separate processes (no fake TP). Every recorded
    # call is replayed on a real group of the size it ran on: TP x DP traces
    # mix groups (TP all-reduces on tp ranks, an EP dispatch over tp * dp),
    # so there is one real engine per recorded group size, and each run
    # skips the calls recorded on groups of another size.
    from doolyprof.profiler.comm_args import parse_comm_args
    group_sizes = sorted({int(parse_comm_args(op.hierarchy.anchor.args.get('comm_args')).get('world_size')
                              or args.tp) for op in models[0].collective_ops} - {1})
    visible = torch.cuda.device_count()
    for comm_world in group_sizes:
        if comm_world > visible:
            print(f"[WARN] Calls recorded on {comm_world}-rank groups are not profiled: "
                  f"{visible} GPU(s) visible (--gpu)")
            continue
        run_comm_profiler(
            models=models,
            dtype_str=args.dtype,
            tp_size=comm_world,
            db_path=args.db_path,
            overwrite=args.overwrite_comm,
            profile_method=args.profile_method,
            use_cuda_graph=not args.no_cuda_graph_comm,  # Default True unless disabled
            comm_timing=args.comm_timing,
            memory_cap=args.gpu_memory_cap,
        )


def _apply_plan(models, plan_path):
    """Set each model's ops from run-many's plan: ``plan["models"][name]`` holds ``profile``, the ops
    it measures as (position, signature hash, signature json, shapes: None for the whole sweep), and
    ``all``, every op as (position, signature hash, signature json); positions index the model's
    resolved ops, which ``plan["resolved"]`` (written with --plan-out) holds with their callables."""
    plan = _load(plan_path)
    resolved = _load(plan["resolved"])
    for model in models:
        entry, ops = plan["models"][model.name], resolved[model.name]
        model.all_resolved_ops = [(ops[p][0], ops[p][1], h, j) for p, h, j in entry["all"]]
        model.to_profile_resolved = []
        for p, h, j, shapes in entry["profile"]:
            module, callable_obj = ops[p]
            module.allowed_shapes = shapes
            model.to_profile_resolved.append((module, callable_obj, h, j))
        model.to_profile = [module for module, _, _, _ in model.to_profile_resolved]
        model.token_budget, model.token_cap = plan.get("budgets", {}).get(model.name, (None, None))


def _record_budgets(stack, models):
    """The engine's token budget of each model in the run's record (profile_runs.stack_json), with
    the cap on a step's new tokens when the budget was reduced (profiler/token_budget.py)."""
    budgets = {m.name: {"max_num_batched_tokens": m.token_budget, "step_token_cap": m.token_cap}
               for m in models if getattr(m, "token_budget", None)}
    if budgets:
        stack["token_budgets"] = budgets


def _resolve(args, model, dtype, plan, result_queue):
    """Resolve ``model`` in its engine, in a subprocess: with the default token budget, or half of
    it, and so on, while the engine does not start for lack of memory (token_budget.find_budget);
    with --max-num-batched-tokens that budget only. Sets the model's resolved ops, token_budget
    and token_cap."""
    from doolyprof.profiler.profiler import engine_batch_limits, engine_budget_floor
    from doolyprof.profiler.token_budget import find_budget
    from doolyprof.profiler.utils.procs import get_child_result
    registry = getattr(model, 'taint_registry', {})
    model_max = model.get_max_model_len()
    max_model_len = min(args.max_seq_len, model_max) if model_max else args.max_seq_len
    default = engine_batch_limits(registry, args.max_batch_size, max_model_len)[0]

    def attempt(budget):
        p = mp.Process(target=resolve_model, args=(model, dtype, args.attention_backend, args.flash_attn_version,
                                                   args.quantization, args.max_seq_len, result_queue, args.gpu,
                                                   args.kv_cache_dtype, args.max_batch_size, args.gpu_memory_cap,
                                                   plan, budget))
        p.start()
        got = get_child_result(p, result_queue, f"resolver for {model.name}")
        p.join()
        if p.exitcode != 0:
            print(f"[RUNNER] resolver for {model.name} exited with code {p.exitcode}")
        if "memory_failure" in got:
            return False, got["memory_failure"]
        return True, got

    budget, got = find_budget(attempt, args.max_num_batched_tokens or default,
                              engine_budget_floor(registry, args.max_batch_size),
                              strict=args.max_num_batched_tokens is not None)
    model.to_profile_resolved = got["resolved"]
    model.token_budget, model.token_cap = budget, got["cap"]
    if got["cap"]:
        why = ("" if got["cap"] >= budget else
               f" (its attention-style layers run out of memory in larger steps; see the [BUDGET] lines above)")
        print(f"[BUDGET] {model.name}: engine started with max_num_batched_tokens={budget} (default {default}); "
              f"steps of more than {got['cap']} new tokens are not measured on this GPU and TP{why}")


def main() -> None:
    args = parse_args()
    if args.rope_theta_reuse:
        os.environ["DOOLY_ROPE_THETA_REUSE"] = "1"
    if args.execution_fingerprint or args.rope_theta_reuse:
        # Inherited by spawned resolvers. Library users can set the same flag
        # through DOOLY_EXECUTION_FINGERPRINT=1 before parsing any traces.
        os.environ["DOOLY_EXECUTION_FINGERPRINT"] = "1"
    if len(args.models) != len(args.traces):
        raise SystemExit("--models and --traces must have the same length")
    # The trace parser reports a missing file and returns no ops, which left a
    # run that resolved and profiled nothing and still exited 0.
    missing = [t for t in args.traces if not os.path.isfile(t)]
    if missing:
        raise SystemExit(f"trace file not found: {', '.join(missing)}")

    dtype = DTYPE_MAP[args.dtype]
    models = [
        ModelInfo(name, trace_path, dtype)
        for name, trace_path in zip(args.models, args.traces)
    ]

    mp.set_start_method("spawn", force=True)

    # What this run measures on (CUDA_VISIBLE_DEVICES is --gpu, so the first visible GPU is the
    # one profiled): results are stored, and reused, under its device and engine labels.
    from doolyprof.profiler import db as profile_db
    stack = profile_db.run_stack(args.attention_backend, args.flash_attn_version, argv=sys.argv)
    print(f"[RUNNER] device {stack['device']}, engine {stack['engine']}, backend {stack['backend']}")

    profile_output = Path(args.profile_output)
    profile_output.parent.mkdir(parents=True, exist_ok=True)

    if args.plan_in:
        # run-many's global plan: the ops this model measures (each with the shapes it measures)
        # and all of its ops, for model_operations; nothing is resolved again and the database is
        # not read
        _apply_plan(models, args.plan_in)
        _record_budgets(stack, models)
    elif args.write_results or args.results_out:
        raise SystemExit("--write-results and --results-out take the run's --plan-in")

    if args.write_results:
        # run-many's last stage: one run's results into the database (recorded with the stack of
        # the process that measured them), then its collectives
        saved = _load(args.write_results)
        profiler = _profiler(args, dtype, saved.get("stack", stack), profile_output, args.db_path)
        profiler.write_to_models_db(models)
        profiler.write_to_results_db(saved["results"])
        if profiler.run_id is not None:
            os.environ["DOOLY_RUN_ID"] = str(profiler.run_id)  # the comm workers' rows carry it too
        if models[0].collective_ops and len(models) == 1 and args.profile_comm:
            _profile_comm(args, models)
        return

    if not args.plan_in:
        result_queue = mp.Queue()
        plan = {"tp": args.tp, "test_counts": args.test_counts, "workload_mode": args.workload_mode}
        for model in models:
            print(f"[RUNNER] Starting RESOLVER for {model.name}...")
            _resolve(args, model, dtype, plan, result_queue)
        _record_budgets(stack, models)

        if args.plan_out:
            # run-many's first stage: the resolved ops with the shapes they need, for its global
            # plan. The planner reads only the ops (ModuleInfo: plain data), so the callables,
            # which may need the engine's extensions loaded to unpickle, go in a file of their own
            # that only this script reads back (--plan-in).
            resolved = os.path.abspath(args.plan_out) + ".resolved"
            _dump(resolved, {m.name: m.to_profile_resolved for m in models})
            _dump(args.plan_out, {"stack": stack, "resolved": resolved,
                                  "models": {m.name: [module for module, _ in m.to_profile_resolved]
                                             for m in models},
                                  "budgets": {m.name: (m.token_budget, m.token_cap) for m in models}})
            print(f"[RUNNER] Wrote the plan of {len(models)} model(s) to {args.plan_out}")
            return

        # Compare modules across models
        models[0].compare_with_many(models[1:], db_path=args.db_path, overwrite=args.overwrite,
                                    device=stack["device"], engine=stack["engine"])

    print("Profiling Plan (Computation): ")

    for model in models:
        print(f"Model: {model.name}\n Modules to Profile: {len(model.to_profile)}")
        for module in model.to_profile:
            print(f"  - {module.module_name}, {module.operation_name}")
        print()

    import time
    start_time = time.perf_counter()

    if args.results_out:
        # run-many's profiling stage: measure, and leave the writing to its coordinator
        profiler = _profiler(args, dtype, stack, profile_output, None)
        # each finished operation is appended here at once, and a running sweep every few minutes;
        # run-many writes what a stopped job left into the database before its next plan
        # (run_many.py _salvage)
        profiler.checkpoint_path = args.results_out + ".partial"
        results, _, _ = profiler._profile_models(models)
        _dump(args.results_out, {"results": results, "stack": stack})
        if os.path.exists(profiler.checkpoint_path):
            os.remove(profiler.checkpoint_path)  # results_out has them all
        print(f"[RUNNER] Wrote {len(results)} results to {args.results_out}")
        print(f"Profiling completed in {time.perf_counter() - start_time:.2f}s")
        return

    profiler = _profiler(args, dtype, stack, profile_output, args.db_path)
    if profiler.run_id is not None:
        os.environ["DOOLY_RUN_ID"] = str(profiler.run_id)  # the comm workers' rows carry it too

    profiler.profile(models)

    # limit model to profile by one
    if models[0].collective_ops and len(models) == 1 and args.profile_comm:
        _profile_comm(args, models)

    elapsed_s = time.perf_counter() - start_time
    print(f"Profiling completed in {elapsed_s:.2f}s")

if __name__ == "__main__":
    main()
