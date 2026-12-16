"""Test-only paired Attention instrumentation; production timing policy is untouched."""
import inspect
import json
import os
import sys
from pathlib import Path
import traceback


def profile_engine_overrides(cfg,script):
    """Tracing needs a free batch cardinality; serving/profiling keep their own cap."""
    tracing=Path(script).name=='run-tracer.py'
    return dict(kv_cache_memory_bytes=cfg['kv_bytes'],
                max_num_seqs=cfg.get('trace_num_seqs',32) if tracing else cfg.get('profile_num_seqs',8),
                max_num_batched_tokens=cfg['token_budget'])


def install(cfg):
    import torch
    from vllm import LLM
    original_init=LLM.__init__
    def init(self,*args,**kwargs):
        kwargs.update(profile_engine_overrides(cfg,sys.argv[0]))
        kwargs['max_model_len']=min(kwargs.get('max_model_len') or cfg['profile_context'],cfg['profile_context'])
        return original_init(self,*args,**kwargs)
    LLM.__init__=init
    from doolyprof.profiler.profiler import Profiler
    from doolyprof.profiler.input_generator import InputGenerator
    from doolyprof.profiler.utils.generate_batch import AttentionBatchConfig
    from doolyprof.tests.attention_accuracy_probe import tensors
    busy=inspect.unwrap(Profiler._profile_gpu_busy)
    graph_timer=inspect.unwrap(Profiler._profile_with_batched_cuda_graph)
    prepare=InputGenerator.prepare_inputs
    def grid(self,*args,**kwargs):
        values=prepare(self,*args,**kwargs)
        if self.module.operation_name=='Attention':
            values=list(values)+[AttentionBatchConfig(n,kv,1,True) for n in (1,2,3)
                                 for kv in (0,512,1024) if kv+n<=self.max_num_token]
        return values
    InputGenerator.prepare_inputs=grid
    counter=0
    def append(name,row):
        with (Path(cfg['out'])/name).open('a') as f:f.write(json.dumps(row,default=str)+'\n')
    def paired(self,run_fn,*args,**kwargs):
        nonlocal counter
        frame=inspect.currentframe().f_back
        ctx=frame.f_locals
        module=ctx.get('module')
        if frame.f_code.co_name!='_profile_single_module_for_model' or getattr(module,'operation_name',None)!='Attention':
            return busy(self,run_fn,*args,**kwargs)
        signature=ctx['sig_hash'];workload=dict(ctx['workload_params'])
        entry=dict(signature_hash=signature,workload=workload,device=self.device,engine=self.engine)
        try:
            layer=ctx['callable_obj']
            if not isinstance(layer,torch.nn.Module) or type(layer).__name__!='Attention':
                raise RuntimeError('Attention callable must expose an observable loaded layer')
            cache=tensors(layer.kv_cache)
            if not cache or any(not t.is_floating_point() for t in cache):
                raise RuntimeError('Unsupported Attention cache representation')
            with torch.inference_mode():
                for t in cache:t.normal_(0,.1)
                seed=[t.clone() for t in cache]
                def restore():
                    for dst,src in zip(cache,seed):dst.copy_(src)
                observed=[]
                hook=layer.register_forward_hook(lambda _m,_i,o:observed.__setitem__(slice(None),tensors(o)))
                try:
                    for _ in range(10):run_fn()
                    torch.cuda.synchronize()
                    restore();run_fn();torch.cuda.synchronize()
                    expected=[t.clone() for t in observed];expected_cache=[t.clone() for t in cache]
                    if not expected or any(not torch.isfinite(t).all() for t in expected):raise RuntimeError('Invalid Attention output')
                    restore();g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):run_fn()
                    captured=list(observed)
                    restore();g.replay();torch.cuda.synchronize()
                    if len(captured)!=len(expected):raise RuntimeError('Output structure changed')
                    for x,y in zip(captured,expected):torch.testing.assert_close(x,y,rtol=.02,atol=.002)
                    for x,y in zip(cache,expected_cache):torch.testing.assert_close(x,y,rtol=0,atol=0)
                    del g
                finally:hook.remove()
                results={}
                warmup=kwargs.get('warmup_runs',args[0] if args else 5)
                runs=kwargs.get('profile_runs',args[1] if len(args)>1 else 20)
                for method in (('current','graph') if counter%2==0 else ('graph','current')):
                    restore()
                    if method=='current':results[method]=list(map(float,busy(self,run_fn,warmup_runs=warmup,profile_runs=runs)))
                    else:
                        fallback=self._profile_standard
                        def reject(*a,**k):raise RuntimeError('Attention graph timing fell back to events')
                        self._profile_standard=reject
                        try:results[method]=list(map(float,graph_timer(self,run_fn,warmup_runs=warmup,
                                                    profile_runs=runs,iterations_per_graph=10)))
                        finally:self._profile_standard=fallback
                from doolyprof.tests.sim_attention_ab_common import stats
                stats(results['current']);stats(results['graph'])
                append('attention-pairs.jsonl',dict(entry,current_samples_ms=results['current'],graph_samples_ms=results['graph'],
                    correctness_passed=True,actual_method='graph',warmup=warmup,profile_runs=runs,graph_batch=10,
                    cache_comparison='Exact full cache',max_output_abs_error=max(float((x-y).abs().max()) for x,y in zip(captured,expected))))
                counter+=1
                return results['current']
        except BaseException:
            append('attention-pair-failures.jsonl',dict(entry,error=traceback.format_exc()))
            raise SystemExit('Paired Attention validation failed; refusing partial comparison')
    Profiler._profile_gpu_busy=paired
    append('hook-runtime.jsonl',dict(pid=os.getpid(),torch=torch.__version__,busy_source=inspect.getsource(busy),
                                   graph_source=inspect.getsource(graph_timer)))
