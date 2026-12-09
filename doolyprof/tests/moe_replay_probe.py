"""Actual loaded vLLM MoE: dynamic routing replay and fixed-layer timer diagnostics.

Single GPU, unquantized experts, dummy model weights. Does not test EP dispatch,
expert relocation, whole-model serving, or real-checkpoint numerical accuracy.
"""
import argparse
from contextlib import nullcontext
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from doolyprof.tests.attention_accuracy_probe import forward_options, relative_error, tensors

REVISIONS = ('baseline', 'hidden_values', 'expert_switch', 'routing_weights',
             'hot', 'skewed', 'balanced', 'restore')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


def routing_ids(tokens, top_k, experts, pattern='balanced', offset=0):
    if tokens < 1 or not 1 <= top_k <= experts or pattern not in ('balanced', 'hot', 'skewed'):
        raise ValueError('Invalid routing workload')
    return [[((t * top_k if pattern == 'balanced' or (pattern == 'skewed' and t % 4 == 0)
               else 0) + j + offset) % experts for j in range(top_k)] for t in range(tokens)]


def tolerance(dtype):
    return dict(rtol=.02, atol=.002) if dtype == 'bfloat16' else dict(rtol=.003, atol=.0005)


def check_requested_experts(actual, requested):
    """Compare integer expert sets without imposing the oracle's index width.

    Requested IDs are int64 for scatter_; vLLM may return int32 indices.
    Promote both to int64 so comparison stays exact and never narrows IDs.
    Graph-versus-eager comparisons still require matching native dtypes.
    """
    import torch
    if actual.dtype not in (torch.int32, torch.int64) or requested.dtype not in (torch.int32, torch.int64):
        raise AssertionError('Expert IDs must be int32 or int64')
    torch.testing.assert_close(actual.to(torch.int64).sort(-1).values,
                               requested.to(torch.int64).sort(-1).values, rtol=0, atol=0)


def check_result(actual, expected, ids, expected_ids, weights, expected_weights, dtype):
    import torch
    if not actual or len(actual) != len(expected):
        raise AssertionError('Missing or changed MoE output structure')
    for a, e in zip(actual, expected):
        if not torch.isfinite(a).all() or not torch.isfinite(e).all():
            raise AssertionError('Nonfinite MoE output')
        torch.testing.assert_close(a, e, **tolerance(dtype))
    torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(weights, expected_weights, rtol=1e-5, atol=1e-6)


def initialize_expert_weights(layer):
    """Give dummy experts an observable scale, including inference-mode parameters."""
    import torch
    initialized = []
    with torch.inference_mode():
        for name, p in layer.named_parameters():
            if name.rsplit('.', 1)[-1] in ('w13_weight', 'w2_weight'):
                if p.ndim != 3 or not p.is_floating_point():
                    raise RuntimeError('Quantized/packed experts need a separate numerical adapter')
                p.normal_(0, .02)
                initialized.append(dict(name=name, shape=list(p.shape), dtype=str(p.dtype)))
    if len(initialized) != 2:
        raise RuntimeError('Expected exactly two unquantized expert matrices; refusing guessed layout')
    return initialized


def collect(a):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu), VLLM_ENABLE_V1_MULTIPROCESSING='0')
    for key in ('VLLM_FAKE_TP', 'VLLM_FAKE_DP', 'VLLM_FAKE_EP'):
        os.environ.pop(key, None)
    import torch
    import vllm
    from vllm import LLM
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from doolyprof.profiler.profiler import Profiler
    from doolyprof.profiler.moe_hook import find_fused_moe, force_moe_routing, moe_expert_placement
    from doolyprof.profiler.execution import from_chrome_trace

    torch.manual_seed(7300 + a.process)
    engine = LLM(model=a.model, dtype=a.dtype, load_format='dummy', skip_tokenizer_init=True,
                 enforce_eager=True, trust_remote_code=False, tensor_parallel_size=1,
                 max_model_len=1024, max_num_seqs=8, max_num_batched_tokens=max(512, max(a.tokens)),
                 kv_cache_memory_bytes=256 * 1024**2, gpu_memory_utilization=.8,
                 enable_prefix_caching=False, attention_backend='FLASH_ATTN',
                 attention_config={'flash_attn_version': 2}, seed=42)
    runner = engine.llm_engine.model_executor.driver_worker.model_runner
    layer = find_fused_moe(runner.model)
    if layer is None:
        raise RuntimeError('No supported loaded MoE layer/router found')
    name = next(n for n, m in runner.model.named_modules() if m is layer)
    local, remote = moe_expert_placement(layer)
    if remote or getattr(layer.moe_config, 'use_ep', False):
        raise RuntimeError('This adapter is single-GPU; expert parallelism is not covered')
    if getattr(layer, 'gate', None) is not None:
        raise RuntimeError('Internal gate replaces controlled logits; needs a separate adapter')
    experts, top_k = len(local), int(layer.moe_config.experts_per_token)
    if experts < 2 * top_k:
        raise RuntimeError('Need disjoint expert sets for the stale-routing negative control')
    hidden_size = int(runner.vllm_config.model_config.hf_config.hidden_size)
    dtype = getattr(torch, a.dtype)
    router = layer.router
    initialized = initialize_expert_weights(layer)
    timer = object.__new__(Profiler)
    def reject(*args, **kwargs):
        raise RuntimeError('Graph timer attempted event fallback')
    timer._profile_standard = reject
    timer_names = dict(graph='_profile_with_batched_cuda_graph', event='_profile_standard', busy='_profile_gpu_busy')
    timers = {k: inspect.unwrap(getattr(Profiler, v)) for k, v in timer_names.items()}
    write(a.out / 'runtime.json', dict(model=a.model, dtype=a.dtype, physical_gpu=a.gpu,
        gpu=torch.cuda.get_device_name(0), vllm=vllm.__version__, torch=torch.__version__,
        layer=name, layer_class=type(layer).__name__, router_class=type(router).__name__,
        experts=experts, top_k=top_k, initialized_expert_matrices=initialized,
        timer_sources={k: inspect.getsource(v) for k, v in timers.items()},
        scope=__doc__))
    checks, failures, rows = [], [], []
    with torch.inference_mode():
        for nt in a.tokens:
            for mode in ('native', 'forced'):
                revision = pattern = method = None
                try:
                    hidden = torch.randn(nt, hidden_size, device='cuda', dtype=dtype) * .2
                    original_hidden = hidden.clone()
                    logits = torch.empty(nt, experts, device='cuda', dtype=torch.float32)
                    seen, observed = {}, {}
                    options = forward_options(set_forward_context, nt, {})
                    context = force_moe_routing(layer, nt, min(experts, nt * top_k)) if mode == 'forced' else nullcontext()
                    with context:
                        compute = router._compute_routing
                        def observe(*args, **kwargs):
                            weights, ids = compute(*args, **kwargs)
                            if mode == 'forced':
                                seen[(ids.data_ptr(), weights.data_ptr())] = (weights, ids)
                            observed.update(weights=weights, ids=ids)
                            return weights, ids
                        router._compute_routing = observe
                        try:
                            def update(pattern='balanced', offset=0, change_weights=False):
                                ids_list = routing_ids(nt, top_k, experts, pattern, offset)
                                ids = torch.tensor(ids_list, device='cuda', dtype=torch.int64)
                                scores = torch.arange(top_k, 0, -1, device='cuda', dtype=torch.float32)
                                if change_weights:
                                    scores = scores * .25
                                logits.fill_(-20)
                                logits.scatter_(1, ids, scores.expand(nt, -1))
                                for weights_buf, ids_buf in seen.values():
                                    if mode == 'forced':
                                        ids_buf.copy_(ids)
                                        weights_buf.copy_(torch.softmax(scores, 0).expand_as(weights_buf))
                                return ids
                            expected_ids = update()
                            def call():
                                observed.clear()
                                with set_current_vllm_config(runner.vllm_config):
                                    with set_forward_context(None, runner.vllm_config, **options):
                                        output = layer(hidden_states=hidden, router_logits=logits)
                                if 'ids' not in observed:
                                    raise RuntimeError('Backend bypasses observable routing; unsupported adapter')
                                return tensors(output), observed['weights'], observed['ids']
                            for _ in range(10):
                                call()
                            # Warmup discovers the dtype-specific forced routing buffers.
                            expected_ids = update()
                            before_hidden, before_logits = hidden.clone(), logits.clone()
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                captured, captured_weights, captured_ids = call()
                            baseline = None
                            for revision in REVISIONS:
                                hidden.copy_(original_hidden)
                                if revision == 'hidden_values':
                                    hidden.mul_(1.5)
                                pattern = revision if revision in ('hot', 'skewed', 'balanced') else 'balanced'
                                expected_ids = update(pattern, top_k if revision == 'expert_switch' else 0,
                                                      revision == 'routing_weights')
                                before_hidden.copy_(hidden); before_logits.copy_(logits)
                                eager, ew, ei = call()
                                eager = [t.clone() for t in eager]; ew, ei = ew.clone(), ei.clone()
                                check_requested_experts(ei, expected_ids)
                                torch.testing.assert_close(hidden, before_hidden, rtol=0, atol=0)
                                torch.testing.assert_close(logits, before_logits, rtol=0, atol=0)
                                graph.replay(); torch.cuda.synchronize()
                                check_result(captured, eager, captured_ids, ei, captured_weights, ew, a.dtype)
                                torch.testing.assert_close(hidden, before_hidden, rtol=0, atol=0)
                                torch.testing.assert_close(logits, before_logits, rtol=0, atol=0)
                                stale_rejected = None
                                if revision == 'baseline':
                                    baseline = [t.clone() for t in eager]
                                if revision in ('hidden_values', 'expert_switch', 'routing_weights'):
                                    stale_rejected = False
                                    for old, new in zip(baseline, eager):
                                        try:
                                            torch.testing.assert_close(old, new, **tolerance(a.dtype))
                                        except AssertionError:
                                            stale_rejected = True
                                    if not stale_rejected:
                                        raise AssertionError('Negative control insensitive: stale output would pass tolerance')
                                checks.append(dict(tokens=nt, mode=mode, revision=revision, passed=True,
                                    expert_ids_dtype=str(ei.dtype), requested_ids_dtype=str(expected_ids.dtype),
                                    distinct_experts=int(ei.unique().numel()), stale_output_rejected=stale_rejected,
                                    max_output_abs_error=max(float((x-y).abs().max()) for x,y in zip(captured,eager)),
                                    same_graph=True, recaptured=False))
                            del graph
                            if a.canary:
                                continue
                            for pattern in ('hot', 'skewed', 'balanced'):
                                hidden.copy_(original_hidden); update(pattern)
                                def base():
                                    return call()
                                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
                                    with torch.profiler.record_function('MOE_REPLAY_PROBE'):
                                        base()
                                    torch.cuda.synchronize()
                                trace = a.out / f'{mode}-t{nt}-{pattern}.trace.json'
                                prof.export_chrome_trace(str(trace))
                                fingerprint = from_chrome_trace(json.loads(trace.read_text()), 'MOE_REPLAY_PROBE',
                                    dict(tokens=nt, mode=mode, pattern=pattern, model=a.model, dtype=a.dtype))
                                for gap in a.gap_us:
                                    def timed():
                                        if gap: time.sleep(gap/1e6)
                                        return base()
                                    for warmup in (5, 100):
                                        for block in range(a.blocks):
                                            for _ in range(warmup): timed()
                                            torch.cuda.synchronize()
                                            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                            wall = time.perf_counter(); start.record()
                                            for _ in range(100): timed()
                                            end.record(); end.synchronize()
                                            eager_wall = (time.perf_counter()-wall)*1e6/100
                                            eager_event = start.elapsed_time(end)*10
                                            ref = torch.cuda.CUDAGraph()
                                            with torch.cuda.graph(ref):
                                                for _ in range(100): base()
                                            samples = []
                                            for _ in range(10):
                                                start.record(); ref.replay(); end.record(); end.synchronize()
                                                samples.append(start.elapsed_time(end)*10)
                                            graph_ref = statistics.median(samples); del ref
                                            candidates = [(m, n) for m in a.methods for n in (a.graph_batches if m == 'graph' else [1])]
                                            offset = (a.process+block) % len(candidates)
                                            for method, batch in candidates[offset:] + candidates[:offset]:
                                                kw = dict(warmup_runs=warmup, profile_runs=max(100, 5*batch))
                                                if method == 'graph': kw['iterations_per_graph'] = batch
                                                raw = list(map(float, timers[method](timer, timed, **kw)))
                                                if not raw or any(not math.isfinite(x) or x <= 0 for x in raw):
                                                    raise RuntimeError('Invalid timer samples')
                                                measured = statistics.median(raw)*1000
                                                row = dict(model=a.model, dtype=a.dtype, physical_gpu=a.gpu,
                                                    process=a.process, block=block, tokens=nt, mode=mode, pattern=pattern,
                                                    gap_us=gap, warmup=warmup, method=method, graph_batch=batch,
                                                    measured_us=measured, samples_ms=raw, graph_reference_us=graph_ref,
                                                    eager_event_reference_us=eager_event, eager_wall_reference_us=eager_wall,
                                                    graph_relative_error=relative_error(measured, graph_ref),
                                                    eager_event_relative_error=relative_error(measured, eager_event),
                                                    eager_wall_relative_error=relative_error(measured, eager_wall),
                                                    graph_correctness_passed=True, fingerprint=fingerprint['sha256'])
                                                rows.append(row)
                                                with (a.out/'timings.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
                        finally:
                            router._compute_routing = compute
                except Exception:
                    failures.append(dict(tokens=nt, mode=mode, revision=revision, pattern=pattern,
                                         method=method, error=traceback.format_exc()))
                write(a.out/'report.json', dict(completed=False, correctness_checks=checks, failures=failures,
                                               timing_blocks=len(rows)))
    write(a.out/'report.json', dict(completed=True, passed=not failures, correctness_checks=checks,
        failures=failures, timing_blocks=len(rows), scope=__doc__,
        production_timer_approved=False, graph_scope='Routing values change in place without recapture; shapes fixed.'))
    if failures: raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--dtype', choices=['bfloat16', 'float16'], required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--process', type=int, default=0)
    p.add_argument('--tokens', type=int, nargs='+', default=[1, 8, 128, 512])
    p.add_argument('--blocks', type=int, default=3)
    p.add_argument('--graph-batches', type=int, nargs='+', default=[1, 10, 100])
    p.add_argument('--methods', nargs='+', choices=['graph', 'event', 'busy'], default=['graph', 'event'])
    p.add_argument('--gap-us', type=int, nargs='+', default=[0])
    p.add_argument('--canary', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if min(a.tokens+a.graph_batches+[a.blocks]) < 1 or min(a.gap_us) < 0: p.error('Invalid matrix dimension')
    a.out.mkdir(parents=True, exist_ok=False)
    try: collect(a)
    except BaseException:
        (a.out/'error.txt').write_text(traceback.format_exc()); raise


if __name__ == '__main__': main()
