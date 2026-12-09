"""Measure host work independently of prediction errors; never fit a wall-time residual.

This diagnostic records exclusive main-thread CPU costs and blocking wall time
separately. It does not assume that CPU and GPU costs can simply be added when
the engine pipelines them. A timeline is retained to validate that accounting.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import sys
import time

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))


class HostRecorder:
    def __init__(self):
        self.rows=[];self.stack=[];self.originals=[];self.scheduled=[]

    @contextmanager
    def measure(self,name):
        wall=time.perf_counter_ns();cpu=time.thread_time_ns();frame=[0,0,0,0]
        scheduled_start=len(self.scheduled)
        self.stack.append(frame)
        try:yield
        finally:
            elapsed_cpu=time.thread_time_ns()-cpu;elapsed_wall=time.perf_counter_ns()-wall
            self.stack.pop()
            self.rows.append(dict(component=name,start_ns=wall,end_ns=wall+elapsed_wall,
                wall_ms=elapsed_wall/1e6,cpu_ms=elapsed_cpu/1e6,
                self_cpu_ms=max(0,elapsed_cpu-frame[0])/1e6,
                self_wall_ms=max(0,elapsed_wall-frame[1])/1e6,
                processing_cpu_ms=max(0,elapsed_cpu-frame[2])/1e6,
                response_wait_cpu_ms=frame[2]/1e6,response_wait_wall_ms=frame[3]/1e6,
                scheduled=self.scheduled[scheduled_start:] if name=='engine_step' else []))
            if self.stack:
                self.stack[-1][0]+=elapsed_cpu;self.stack[-1][1]+=elapsed_wall
                self.stack[-1][2]+=elapsed_cpu if name.endswith('_wait') else frame[2]
                self.stack[-1][3]+=elapsed_wall if name.endswith('_wait') else frame[3]

    def wrap_context_enter(self,owner,attribute,name):
        """Exclude only queue readiness waiting; retain response deserialization."""
        original=getattr(owner,attribute)
        @contextmanager
        def measured(*args,**kwargs):
            context=original(*args,**kwargs)
            with self.measure(name):value=context.__enter__()
            try:yield value
            except BaseException:
                if not context.__exit__(*sys.exc_info()):raise
            else:context.__exit__(None,None,None)
        self.originals.append((owner,attribute,original));setattr(owner,attribute,measured)

    def exclude_executor_waits(self,executor):
        for queue in executor.response_mqs:
            self.wrap_context_enter(queue,'acquire_read','worker_response_wait')
        self.wrap_context_enter(executor.rpc_broadcast_mq,'acquire_write','worker_dispatch_wait')

    def wrap(self,owner,attribute,name):
        original=getattr(owner,attribute)
        if not callable(original):raise TypeError('Required host component is not callable: '+name)
        def measured(*args,**kwargs):
            with self.measure(name):
                result=original(*args,**kwargs)
                if name=='schedule' and result.total_num_scheduled_tokens:
                    from doolyprof.tests.sim_attention_ab_common import snapshot_batch
                    self.scheduled.append(snapshot_batch(result))
                return result
        self.originals.append((owner,attribute,original));setattr(owner,attribute,measured)

    def restore(self):
        for owner,attribute,original in reversed(self.originals):setattr(owner,attribute,original)
        self.originals=[]


def collect(a):
    import os
    if a.cpu is not None:os.sched_setaffinity(0,{a.cpu})
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),VLLM_ENABLE_V1_MULTIPROCESSING='0',
                      TOKENIZERS_PARALLELISM='false')
    for name in ('VLLM_FAKE_TP','VLLM_FAKE_DP','VLLM_FAKE_EP','DOOLY_ATTENTION_AB_CONFIG'):
        os.environ.pop(name,None)
    import torch,vllm
    from vllm import LLM,SamplingParams
    from vllm.inputs import TokensPrompt
    from doolyprof.tests.sim_attention_ab_common import write
    llm=LLM(model=a.model,dtype='bfloat16',tensor_parallel_size=1,seed=42,
        max_model_len=2048,max_num_seqs=4,max_num_batched_tokens=512,
        enable_chunked_prefill=True,enable_prefix_caching=False,kv_cache_memory_bytes=2*1024**3,
        attention_backend=a.backend,enforce_eager=False,disable_log_stats=True,
        **({'attention_config':{'flash_attn_version':2}} if a.backend=='FLASH_ATTN' else {}))
    engine=llm.llm_engine;core=engine.engine_core.engine_core
    runner=engine.model_executor.driver_worker.model_runner
    params=SamplingParams(max_tokens=16,ignore_eos=True,temperature=0,detokenize=False)
    shapes=[dict(batch=b,prompt=n) for b,n in ((1,192),(4,192),(1,768),(4,768))]
    def execute(shape,prefix,record=None):
        if engine.has_unfinished_requests():raise RuntimeError('Engine was not drained')
        begin=time.perf_counter_ns();cpu=time.thread_time_ns();steps=0;finished=0
        for i in range(shape['batch']):
            engine.add_request(prefix+'-'+str(i),TokensPrompt(prompt_token_ids=[100+i]*shape['prompt']),params)
        while engine.has_unfinished_requests():
            outputs=engine.step();steps+=1
            finished+=sum(bool(o.finished) for o in outputs)
        torch.cuda.synchronize()
        row=dict(wall_ms=(time.perf_counter_ns()-begin)/1e6,
                 main_thread_cpu_ms=(time.thread_time_ns()-cpu)/1e6,steps=steps,completed=finished)
        if finished!=shape['batch']:raise RuntimeError('Actual inference request accounting differs')
        if record is not None:row['host_calls']=record.rows[:]
        return row
    for j,shape in enumerate(shapes):
        for repeat in range(3):execute(shape,f'warm-{j}-{repeat}')
    observations=[]
    calibration=[]
    if a.calibration:
        for batch in (1,2,3,4):
            for prompt in (8,128,512,1024):
                shape=dict(batch=batch,prompt=prompt)
                for repeat in range(3):execute(shape,f'cal-warm-{batch}-{prompt}-{repeat}')
                references=[execute(shape,f'cal-ref-{batch}-{prompt}-{r}') for r in range(3)]
                recorder=HostRecorder()
                try:
                    recorder.wrap(engine,'add_request','request_input')
                    recorder.wrap(engine,'step','engine_step')
                    recorder.wrap(core.scheduler,'schedule','schedule')
                    trials=[]
                    for repeat in range(3):
                        recorder.rows=[];recorder.scheduled=[]
                        trials.append(execute(shape,f'cal-{batch}-{prompt}-{repeat}',recorder))
                finally:recorder.restore()
                calibration.append(dict(shape=shape,references=references,trials=trials))
                write(a.out/'calibration.json',dict(model=a.model,vllm=vllm.__version__,backend=a.backend,
                    capture_sizes=list(runner.vllm_config.compilation_config.cudagraph_capture_sizes),
                    records=calibration,training_source='Measured thread CPU only, not elapsed-time residuals'))
    for j,shape in enumerate(shapes):
        references=[execute(shape,f'ref-{j}-{r}') for r in range(5)]
        light=HostRecorder()
        try:
            light.wrap(engine,'add_request','request_input')
            light.wrap(engine,'step','engine_step')
            light.wrap(core.scheduler,'schedule','schedule')
            cpu_validation_trials=[]
            for repeat in range(3):
                light.rows=[];light.scheduled=[]
                cpu_validation_trials.append(execute(shape,f'held-{j}-{repeat}',light))
        finally:light.restore()
        if a.host_only:
            observations.append(dict(shape=shape,references=references,
                cpu_validation_trials=cpu_validation_trials,
                instrumentation_relative_change=statistics.median(r['wall_ms'] for r in cpu_validation_trials)/statistics.median(r['wall_ms'] for r in references)-1))
            write(a.out/'audit.json',dict(model=a.model,vllm=vllm.__version__,torch=torch.__version__,
                backend=a.backend,gpu=a.gpu,cpu_affinity=sorted(os.sched_getaffinity(0)),
                observations=observations,policy='Lightweight CPU probe only; no profiler or model-method wrapping'))
            continue
        recorder=HostRecorder()
        components=[(engine,'add_request','request_input'),(engine,'step','engine_step'),
            (core.scheduler,'schedule','schedule'),(core.scheduler,'update_from_output','scheduler_output'),
            (engine.output_processor,'process_outputs','output_processing'),
            (runner,'execute_model','model_execution')]
        try:
            for owner,attribute,name in components:recorder.wrap(owner,attribute,name)
            instrumented=execute(shape,f'audit-{j}',recorder)
        finally:recorder.restore()
        # Separate timeline collection: profiling overhead is excluded from the reference.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA]) as prof:
            with torch.profiler.record_function('DOOLY_CPU_AUDIT'):
                execute(shape,f'timeline-{j}')
        trace=a.out/f'timeline-{j}.json';prof.export_chrome_trace(str(trace))
        events=json.loads(trace.read_text()).get('traceEvents',[])
        kernels=[e for e in events if e.get('cat')=='kernel' and e.get('ph')=='X']
        if not kernels:raise RuntimeError('No GPU kernel timeline collected')
        # Union of GPU activity, rather than a sum that double counts concurrent kernels.
        intervals=sorted((e['ts'],e['ts']+e['dur']) for e in kernels)
        merged=[]
        for lo,hi in intervals:
            if merged and lo<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],hi)
            else:merged.append([lo,hi])
        gpu_active=sum(hi-lo for lo,hi in merged)/1000
        observations.append(dict(shape=shape,references=references,instrumented=instrumented,
            cpu_validation_trials=cpu_validation_trials,
            host_instrumentation_relative_change=instrumented['wall_ms']/statistics.median(r['wall_ms'] for r in references)-1,
            timeline=dict(file=trace.name,gpu_active_union_ms=gpu_active,
                gpu_window_ms=(max(hi for _,hi in intervals)-intervals[0][0])/1000,
                caveat='Profiled run only; CPU/GPU overlap and profiler perturbation must be inspected.')))
        write(a.out/'audit.json',dict(model=a.model,vllm=vllm.__version__,torch=torch.__version__,
            backend=a.backend,gpu=a.gpu,observations=observations,
            policy='Measured exclusive CPU work; blocking/overlap separate. No residual fitting.'))
    write(a.out/'report.json',dict(collection_complete=True,passed=True,observations=len(observations),
        cpu_policy_validated=False,reason='Collection only; overlap and held-out validation required before simulation use.'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--backend',choices=['FLASH_ATTN','FLASHINFER'],default='FLASH_ATTN')
    p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--calibration',action='store_true')
    p.add_argument('--host-only',action='store_true')
    p.add_argument('--cpu',type=int)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);collect(a)


if __name__=='__main__':main()
