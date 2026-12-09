"""Actual vLLM Attention: stateful replay checks and matched timer references.

Fixed-workload layer microbenchmark, not an end-to-end serving simulator.
Unsupported runtime/layout adapters fail explicitly; no fallback is called graph.
"""
import argparse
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
WORKLOADS = ((True, 1, 1, 0), (True, 1, 128, 0), (True, 1, 512, 0),
             (True, 1, 128, 2048), (False, 1, 1, 128), (False, 1, 1, 2048),
             (False, 1, 1, 8192), (False, 8, 1, 2048))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str)+'\n')


def relative_error(measured, reference):
    if not math.isfinite(measured) or not math.isfinite(reference) or measured <= 0 or reference <= 0:
        raise ValueError('Invalid timing comparison')
    return abs(measured/reference-1)


def forward_options(context_function,num_tokens,slot_mapping):
    """Adapt only the obsolete optional keyword; retain required state inputs."""
    params=inspect.signature(context_function).parameters
    variadic=any(p.kind==inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not variadic and not {'num_tokens','slot_mapping'} <= params.keys():
        raise RuntimeError('Unsupported forward context: required token/slot inputs unavailable')
    result=dict(num_tokens=num_tokens,slot_mapping=slot_mapping)
    if 'virtual_engine' in params:result['virtual_engine']=0
    return result


def replay_metadata(captured, build, mapping_changed):
    """Hold the backend plan fixed until a remap requires an explicit recapture.

    FlashInfer builders may replace buffers on a shared wrapper when replanning.
    Rebuilding the eager reference must not invalidate an older captured graph.
    This is a fixed-plan microbenchmark, not a persistent serving-graph adapter.
    """
    return (build(), True) if mapping_changed else (captured, False)


def tensors(value):
    import torch
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in tensors(v)]
    if isinstance(value, dict):
        return [t for v in value.values() for t in tensors(v)]
    return []


def collect(a):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu), VLLM_ENABLE_V1_MULTIPROCESSING='0',
                      DOOLY_EXECUTION_FINGERPRINT='1')
    for key in ('VLLM_FAKE_TP','VLLM_FAKE_DP','VLLM_FAKE_EP'):
        os.environ.pop(key,None)
    import torch
    import vllm
    from vllm import LLM
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from doolyprof.profiler.profiler import Profiler
    from doolyprof.profiler.vllm_layer_profiler import VLLMLayerProfiler
    from doolyprof.profiler.utils.generate_batch import AttentionBatchConfig
    from doolyprof.profiler.execution import from_chrome_trace
    forward_options(set_forward_context,1,{})  # Check API before allocating a model.
    torch.manual_seed(4200+a.process)
    engine = LLM(model=a.model, dtype=a.dtype, load_format='dummy', skip_tokenizer_init=True,
        trust_remote_code=False, enforce_eager=True, tensor_parallel_size=1, seed=42,
        max_model_len=16384, max_num_seqs=8, max_num_batched_tokens=512,
        gpu_memory_utilization=.5, kv_cache_memory_bytes=2*1024**3,
        enable_prefix_caching=False, kv_cache_dtype='auto', attention_backend=a.backend,
        **({'attention_config': {'flash_attn_version': 2}} if a.backend=='FLASH_ATTN' else {}))
    runner = engine.llm_engine.model_executor.driver_worker.model_runner
    # Use the PR's real metadata builder helpers with the initialized engine.
    helper = object.__new__(VLLMLayerProfiler)
    helper.llm, helper.model_runner, helper.model = engine, runner, runner.model
    helper.vllm_config, helper.kv_cache_config = runner.vllm_config, runner.kv_cache_config
    helper.attn_groups, helper.device = runner.attn_groups, torch.device('cuda:0')
    helper.actual_num_blocks = helper.kv_cache_config.num_blocks
    layers = [(n,m) for n,m in runner.model.named_modules()
              if type(m).__name__=='Attention' and hasattr(m, 'kv_cache')]
    if not layers:
        raise RuntimeError('Unsupported runtime: no bound vLLM Attention layer')
    name, layer = sorted(layers)[0]
    cache = tensors(layer.kv_cache)
    # Single-GPU auto KV must be floating point here. Quantized/paged layout
    # extensions need their own adapter rather than guessing byte semantics.
    if not cache or any(not t.is_cuda or not t.is_floating_point() for t in cache):
        raise RuntimeError('Unsupported KV cache representation')
    method_names = {'busy': '_profile_gpu_busy', 'graph': '_profile_with_batched_cuda_graph',
                    'event': '_profile_standard'}
    timers = {k: inspect.unwrap(getattr(Profiler, v)) for k,v in method_names.items()}
    timer = object.__new__(Profiler)
    def reject(*args, **kwargs):
        raise RuntimeError('Graph capture fell back to ordinary events')
    timer._profile_standard = reject
    write(a.out/'runtime.json', dict(model=a.model, backend=a.backend, dtype=a.dtype,
        physical_gpu=a.gpu,
        torch=torch.__version__, vllm=vllm.__version__, layer=name,
        gpu=torch.cuda.get_device_name(0), head_size=layer.head_size,
        heads=layer.num_heads, kv_heads=layer.num_kv_heads,
        timer_sources={k: inspect.getsource(v) for k,v in timers.items()},
        caveat='Dummy weights; actual bound layer and KV state. Not whole-model serving.'))
    checks, failures, rows = [], [], []
    with torch.inference_mode():
        for wi, (prefill, batch, chunk, past) in enumerate(WORKLOADS):
            cfg = AttentionBatchConfig(chunk, past, batch, prefill)
            builder, group, gid = helper._find_metadata_builder_for_layer(name)
            common = helper._build_common_attention_metadata(cfg, gid)
            if common is None:
                raise RuntimeError('KV budget cannot cover planned workload '+str(wi))
            block_size = helper.kv_cache_config.kv_cache_groups[gid].kv_cache_spec.block_size
            blocks = (past+chunk+block_size-1)//block_size
            needed = batch*blocks
            if needed*2 > helper.actual_num_blocks:
                raise RuntimeError('KV budget cannot support disjoint mapping-change control')
            original_table = common.block_table_tensor.clone()
            def mapping(offset):
                ids = torch.arange(offset, offset+needed, device='cuda', dtype=common.block_table_tensor.dtype).reshape(batch, blocks)
                common.block_table_tensor.zero_()
                common.block_table_tensor[:, :blocks].copy_(ids)
                positions = torch.arange(past, past+chunk, device='cuda')
                slots = ids[:, positions//block_size].to(torch.int64)*block_size+positions%block_size
                common.slot_mapping.copy_(slots.reshape(-1))
            # Controlled metadata uses disjoint blocks, unlike a random table
            # which can accidentally alias requests. Record that distinction.
            mapping(0)
            def metadata():
                with set_current_vllm_config(helper.vllm_config):
                    return builder.build(common_prefix_len=0, common_attn_metadata=common)
            captured_meta = metadata()
            q = torch.randn(batch*chunk, layer.num_heads*layer.head_size, device='cuda', dtype=getattr(torch,a.dtype))
            k = torch.randn(batch*chunk, layer.num_kv_heads*layer.head_size, device='cuda', dtype=q.dtype)
            v = torch.randn_like(k)
            context_options=forward_options(set_forward_context,batch*chunk,{name:common.slot_mapping})
            def call(meta=captured_meta):
                with set_current_vllm_config(helper.vllm_config):
                    with set_forward_context({name:meta}, helper.vllm_config,
                            **context_options):
                        return layer(q,k,v)
            for t in cache:
                t.normal_(0,.1)
            seed_cache = [t.clone() for t in cache]
            def restore():
                for dst, src in zip(cache, seed_cache):
                    dst.copy_(src)
            for _ in range(100):
                call()
            torch.cuda.synchronize()
            eligible = True
            graph = None
            revision = None
            try:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured_output = call()
                captured_outputs = tensors(captured_output)
                if not captured_outputs:
                    raise RuntimeError('Attention returned no observable output tensors')
                # Compare eager and graph execution with the same backend plan.
                # Value changes reuse it; physical remapping explicitly replans
                # and recaptures. Do not claim arbitrary serving-graph updates.
                for revision in range(4):
                    for t in (q,k,v):
                        t.normal_(0,.1)
                    for t in seed_cache:
                        t.normal_(0,.1)
                    mapping(needed if revision==3 else 0)
                    if revision == 3:
                        # Release the old graph before a builder may replace
                        # any wrapper buffers to which that graph refers.
                        del graph
                        graph = None
                    reference_meta, recapture = replay_metadata(captured_meta, metadata, revision==3)
                    if recapture:
                        call(reference_meta)
                        torch.cuda.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            captured_output = call(reference_meta)
                        captured_outputs = tensors(captured_output)
                    restore()
                    expected_outputs = [t.clone() for t in tensors(call(reference_meta))]
                    expected_cache = [t.clone() for t in cache]
                    restore()
                    graph.replay()
                    torch.cuda.synchronize()
                    if len(expected_outputs)!=len(captured_outputs):
                        raise AssertionError('Output structure changed')
                    for actual, expected in zip(captured_outputs, expected_outputs):
                        torch.testing.assert_close(actual, expected, rtol=.02 if a.dtype=='bfloat16' else .003,
                                                   atol=.002 if a.dtype=='bfloat16' else .0005)
                    for actual, expected in zip(cache, expected_cache):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    checks.append(dict(workload=wi, revision=revision, passed=True,
                        graph_recaptured=recapture,
                        reference_plan='rebuilt' if recapture else 'same captured plan',
                        max_output_abs_error=max(float((actual-expected).abs().max())
                            for actual,expected in zip(captured_outputs,expected_outputs)),
                        cache_comparison='Exact full-cache comparison, including untouched locations'))
            except Exception:
                eligible = False
                failures.append(dict(workload=wi, revision=revision,
                    kind='graph_correctness', error=traceback.format_exc()))
            del graph
            if a.canary:
                write(a.out/'report.json',dict(completed=False,correctness_checks=checks,failures=failures))
                continue
            mapping(0)
            # Fresh metadata per shape, then held fixed across all timing methods.
            active_meta = metadata()
            def base_call():
                return call(active_meta)
            descriptor = dict(workload=wi, prefill=prefill, batch=batch, query=chunk, past=past,
                              dtype=a.dtype, backend=a.backend, model=a.model,
                              q_stride=list(q.stride()), k_stride=list(k.stride()),
                              controlled_unique_blocks=True,
                              original_table_unique=int(original_table.unique().numel()))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                with torch.profiler.record_function('ATTENTION_ACCURACY_PROBE'):
                    base_call()
                torch.cuda.synchronize()
            tracepath = a.out/f'workload-{wi}.trace.json'
            prof.export_chrome_trace(str(tracepath))
            record = from_chrome_trace(json.loads(tracepath.read_text()), 'ATTENTION_ACCURACY_PROBE', descriptor)
            write(a.out/f'workload-{wi}.fingerprint.json', record)
            for gap_us in (0,200):
                def timed_call():
                    if gap_us:
                        time.sleep(gap_us/1e6)
                    return base_call()
                for warmup in (5,100):
                    for block in range(a.blocks):
                        # Independent eager window: elapsed GPU event interval
                        # AND synchronized host wall time for 100 submitted calls.
                        for _ in range(warmup):
                            timed_call()
                        torch.cuda.synchronize()
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        wall = time.perf_counter()
                        start.record()
                        for _ in range(100):
                            timed_call()
                        end.record()
                        end.synchronize()
                        eager_wall_us = (time.perf_counter()-wall)*1e6/100
                        eager_event_us = start.elapsed_time(end)*1000/100
                        # Independent, longer captured batch as the GRAPH
                        # reference. It is never an eager-serving reference.
                        graph_reference = None
                        if eligible:
                            ref = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(ref):
                                for _ in range(100):
                                    timed_call()
                            ref_samples = []
                            for _ in range(10):
                                start.record();ref.replay();end.record();end.synchronize()
                                ref_samples.append(start.elapsed_time(end)*1000/100)
                            graph_reference = statistics.median(ref_samples)
                            del ref
                        order = ('busy','graph','event')
                        offset = (a.process+block)%3
                        for method in order[offset:]+order[:offset]:
                            if method=='graph' and not eligible:
                                continue
                            try:
                                kw = dict(warmup_runs=warmup, profile_runs=100)
                                if method=='graph':
                                    kw['iterations_per_graph']=10
                                samples = list(map(float,timers[method](timer,timed_call,**kw)))
                                if not samples or any(not math.isfinite(s) or s<=0 for s in samples):
                                    raise RuntimeError('Invalid measured samples')
                                measured = statistics.median(samples)*1000
                                row = dict(**descriptor, gap_us=gap_us, warmup=warmup,
                                    process=a.process, block=block, method=method, samples_ms=samples,
                                    physical_gpu=a.gpu,
                                    actual_method=method,operations_per_sample=10 if method=='graph' else 1,
                                    measured_us=measured, eager_event_reference_us=eager_event_us,
                                    eager_wall_reference_us=eager_wall_us, graph_reference_us=graph_reference,
                                    eager_event_relative_error=relative_error(measured,eager_event_us),
                                    eager_wall_relative_error=relative_error(measured,eager_wall_us),
                                    graph_relative_error=relative_error(measured,graph_reference) if graph_reference else None,
                                    graph_correctness_passed=eligible, fingerprint=record['sha256'])
                                rows.append(row)
                                with (a.out/'timings.jsonl').open('a') as f:
                                    f.write(json.dumps(row)+'\n')
                            except Exception:
                                failures.append(dict(workload=wi, method=method, gap_us=gap_us,
                                    warmup=warmup, block=block, error=traceback.format_exc()))
            write(a.out/'report.json', dict(completed=False, correctness_checks=checks, failures=failures))
    write(a.out/'report.json', dict(completed=True, passed=not failures, timing_blocks=len(rows),
        correctness_checks=checks, failures=failures,
        graph_scope='Fixed backend plan; physical mapping changes trigger graph recapture. '
                    'No serving persistent-graph update guarantee.',
        interpretation='Accuracy is relative to the named fixed-layer execution reference. '
            'No universal winner or full-model serving accuracy claim. Graph capture excludes host sleep.'))
    if failures:
        raise SystemExit(1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--backend',choices=['FLASH_ATTN','FLASHINFER'],required=True)
    p.add_argument('--dtype',choices=['bfloat16','float16'],required=True)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--process',type=int,default=0)
    p.add_argument('--blocks',type=int,default=3)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--canary',action='store_true',help='Only stateful replay correctness, before the timing sweep')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        collect(a)
    except BaseException:
        (a.out/'error.txt').write_text(traceback.format_exc())
        raise


if __name__=='__main__':main()
