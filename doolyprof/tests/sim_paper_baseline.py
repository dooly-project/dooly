"""Paper-configuration baseline: no Attention winner until the current arm passes.

The paper's exact trace/seed is not published here. The workload is independently
sampled ShareGPT4; configuration matches the open Qwen3-32B/A100/TP2 case.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from doolyprof.tests.sim_attention_ab_common import write,snapshot_batch,summarize_requests
from doolyprof.tests.sim_cpu_audit import HostRecorder
from doolyprof.tests.sim_host_policy import fit_cpu_policy,validate_cpu_policy


def settings(root):
    result = dict(model='Qwen/Qwen3-32B',dtype='bfloat16',tensor_parallel_size=2,
        max_model_len=16384,max_num_seqs=256,max_num_batched_tokens=8192,
        enable_chunked_prefill=True,enable_prefix_caching=False,kv_cache_dtype='auto',
        kv_cache_memory_bytes=32*1024**3,gpu_memory_utilization=.9,
        attention_backend='FLASHINFER',enforce_eager=False,async_scheduling=True,seed=42,
        disable_log_stats=True)
    overrides=root/'experiment-overrides.json'
    if overrides.exists():
        changes=json.loads(overrides.read_text())
        if changes != dict(load_format='dummy',async_scheduling=False):
            raise ValueError('Only the two released-benchmark settings may be overridden')
        result.update(changes)
    return result


def workload(root):
    from doolysim.tools.generate_openchat_sharegpt4_dataset import load_openchat_sharegpt4,generate_poisson_arrivals
    from transformers import AutoTokenizer
    prompts=load_openchat_sharegpt4(100,tokenizer_name='Qwen/Qwen3-32B',
        max_input_len=7168,min_output_len=2,max_output_len=1024,seed=42)
    if len(prompts)!=100:raise RuntimeError('ShareGPT collection incomplete')
    tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-32B')
    arrivals=generate_poisson_arrivals(100,.5,42)
    rows=[dict(request_id='paper-'+str(i),prompt_token_ids=tok.encode(p['prompt']),
               output_len=p['output_len'],arrival_time=arrivals[i]) for i,p in enumerate(prompts)]
    write(root/'workload.json',rows)
    write(root/'plan.json',dict(settings=settings(root),requests=100,arrival_rate=.5,
        paper_engine='0.17.1',baseline_thresholds=dict(ttft=.05,tpot=.08),
        paper_match='Model, GPU family, TP, engine, backend, asynchronous scheduling and chunk budget',
        deviations=['Two physical A100 GPUs available; the TP2 case uses both',
                    'Independent ShareGPT4 sample/seed; original exact trace not available',
                    'Explicit 32 GiB per-rank KV budget and 16K context; paper does not specify these'],
        prompt_stats=dict(mean=statistics.mean(len(r['prompt_token_ids']) for r in rows),
                          median=statistics.median(len(r['prompt_token_ids']) for r in rows)),
        output_stats=dict(mean=statistics.mean(r['output_len'] for r in rows)),
        timer_comparison_allowed=False))


def actual(root,reference_only=False):
    os.environ.update(CUDA_VISIBLE_DEVICES='0,1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
                      TOKENIZERS_PARALLELISM='false',VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=str(1024**3))
    for k in ('VLLM_FAKE_TP','VLLM_FAKE_DP','VLLM_FAKE_EP','DOOLY_ATTENTION_AB_CONFIG','PYTHONPATH'):
        os.environ.pop(k,None)
    import torch,vllm
    if vllm.__version__!='0.17.1':raise RuntimeError('Paper baseline requires vLLM 0.17.1')
    from vllm import LLM,SamplingParams
    from vllm.inputs import TokensPrompt
    write(root/'reference-progress.json',dict(stage='loading',started_unix=time.time()))
    llm=LLM(**settings(root));engine=llm.llm_engine;core=engine.engine_core.engine_core
    # Pin only the coordinator after TP workers have spawned; workers keep
    # their original affinity instead of competing on a single core.
    os.sched_setaffinity(0,{6})
    cfg=engine.vllm_config
    write(root/'runtime.json',dict(vllm=vllm.__version__,torch=torch.__version__,settings=settings(root),
        num_blocks=cfg.cache_config.num_gpu_blocks,block_size=cfg.cache_config.block_size,
        async_scheduling=cfg.scheduler_config.async_scheduling,
        graph_capture_sizes=list(cfg.compilation_config.cudagraph_capture_sizes),
        batch_queue_size=core.batch_queue_size,cpu_affinity=sorted(os.sched_getaffinity(0))))
    def run_batch(batch,prompt,prefix,recorder=None):
        p=SamplingParams(max_tokens=16,ignore_eos=True,temperature=0,detokenize=False)
        start=time.perf_counter();cpu=time.thread_time();finished=0
        for i in range(batch):engine.add_request(prefix+'-'+str(i),TokensPrompt(prompt_token_ids=[100+i]*prompt),p)
        while engine.has_unfinished_requests():finished+=sum(o.finished for o in engine.step())
        if finished!=batch:raise RuntimeError('Calibration requests incomplete')
        row=dict(wall_ms=(time.perf_counter()-start)*1000,main_thread_cpu_ms=(time.thread_time()-cpu)*1000)
        if recorder:row['host_calls']=recorder.rows[:]
        return row
    if not reference_only:
        calibration=[]
        for batch in (1,2,4,8,16):
            for prompt in (128,512,2048):
                for i in range(2):run_batch(batch,prompt,f'warm-{batch}-{prompt}-{i}')
                references=[run_batch(batch,prompt,f'ref-{batch}-{prompt}-{i}') for i in range(3)]
                recorder=HostRecorder();trials=[]
                try:
                    recorder.exclude_executor_waits(core.model_executor)
                    for owner,attribute,name in [(engine,'add_request','request_input'),(engine,'step','engine_step'),
                                                 (core.scheduler,'schedule','schedule')]:recorder.wrap(owner,attribute,name)
                    for i in range(3):
                        recorder.rows=[];recorder.scheduled=[]
                        trials.append(run_batch(batch,prompt,f'cal-{batch}-{prompt}-{i}',recorder))
                finally:recorder.restore()
                calibration.append(dict(references=references,trials=trials,shape=dict(batch=batch,prompt=prompt)))
                write(root/'cpu-calibration.json',dict(model='Qwen/Qwen3-32B',vllm=vllm.__version__,
                    backend='FLASHINFER',records=calibration))
        policy=fit_cpu_policy(json.loads((root/'cpu-calibration.json').read_text()));heldout=[]
        for batch,prompt in ((1,192),(4,768),(8,1536)):
            for i in range(2):run_batch(batch,prompt,f'held-warm-{batch}-{i}')
            recorder=HostRecorder();trials=[]
            try:
                recorder.exclude_executor_waits(core.model_executor)
                for owner,attribute,name in [(engine,'add_request','request_input'),(engine,'step','engine_step'),
                                             (core.scheduler,'schedule','schedule')]:recorder.wrap(owner,attribute,name)
                for i in range(3):
                    recorder.rows=[];recorder.scheduled=[]
                    trials.append(run_batch(batch,prompt,f'held-{batch}-{i}',recorder))
            finally:recorder.restore()
            heldout.append(dict(cpu_validation_trials=trials))
        cpu_validation=validate_cpu_policy(policy,dict(observations=heldout))
        policy['cpu_accounting_validated']=cpu_validation['passed']
        write(root/'cpu-policy.json',policy);write(root/'cpu-validation.json',cpu_validation)
        if not cpu_validation['passed']:raise RuntimeError('CPU model failed held-out validation; timer comparison blocked')
    else:
        # Actual ground truth is useful even while the CPU prediction model is
        # rejected. This does not authorize a timer comparison or alter its gate.
        write(root/'reference-collection.json',dict(reference_only=True,
            cpu_model_accepted=False,timer_comparison_allowed=False))
        lengths={len(r['prompt_token_ids']) for r in json.loads((root/'workload.json').read_text())}
        write(root/'reference-progress.json',dict(stage='warming',shapes=len(lengths)))
        for i,length in enumerate(sorted(lengths)):
            run_batch(1,length,f'reference-warm-{i}')
    rows=json.loads((root/'workload.json').read_text());references=[]
    for repeat in range(3):
        observed={};position=0;start=time.perf_counter();last_status=-10
        write(root/'reference-progress.json',dict(stage='reference',repeat=repeat+1,repeats=3,completed=0,requests=len(rows),elapsed_s=0))
        while position<len(rows) or engine.has_unfinished_requests():
            elapsed=time.perf_counter()-start
            if elapsed>1200:raise RuntimeError('Paper reference timed out')
            while position<len(rows) and rows[position]['arrival_time']<=elapsed:
                r=rows[position];engine.add_request(r['request_id'],TokensPrompt(prompt_token_ids=r['prompt_token_ids']),
                    SamplingParams(max_tokens=r['output_len'],ignore_eos=True,temperature=0,detokenize=False));position+=1
            if not engine.has_unfinished_requests():time.sleep(.001);continue
            for output in engine.step():
                stamp=time.perf_counter()-start
                if not output.outputs:raise RuntimeError('Missing reference output')
                entry=observed.setdefault(output.request_id,dict(token_times_s=[],finish_time_s=None))
                count=len(output.outputs[0].token_ids)
                entry['token_times_s'].extend([stamp]*(count-len(entry['token_times_s'])))
                if output.finished:entry['finish_time_s']=stamp
            if elapsed-last_status>=5:
                completed=sum(v['finish_time_s'] is not None for v in observed.values())
                write(root/'reference-progress.json',dict(stage='reference',repeat=repeat+1,repeats=3,completed=completed,requests=len(rows),elapsed_s=round(elapsed)))
                last_status=elapsed
        references.append(dict(repeat=repeat,metrics=summarize_requests(rows,observed),requests=observed))
        write(root/'actual.json',references)
    write(root/'reference-progress.json',dict(stage='complete',repeats=3,requests_per_repeat=len(rows)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['workload','actual','reference','status'])
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.stage=='status':
        import subprocess
        for name in ('dooly-paper-profile','dooly-paper-actual','dooly-paper-rerun'):
            running=subprocess.run(['tmux','has-session','-t',name],capture_output=True).returncode==0
            print(name+':', 'running / queued' if running else 'finished; check logs')
        pairs=a.out/'profile/attention-pairs.jsonl'
        print('Attention profile points:',sum(1 for _ in pairs.open()) if pairs.exists() else 0)
        for name in ('cpu-validation.json','actual.json'):
            f=a.out/name
            if f.exists():
                value=json.loads(f.read_text());print(name,('passed='+str(value['passed'])) if name.startswith('cpu') else str(len(value))+' reference repeats complete')
            else:print(name,'pending')
        for name in ('queue-progress.json','reference-progress.json','simulation-progress.json'):
            progress=a.out/name
            if progress.exists():
                try:print(name+':',json.loads(progress.read_text()))
                except json.JSONDecodeError:print(name+': updating')
        print('This collects the baseline; prediction accuracy and Attention selection are not yet validated.')
        return
    if a.stage=='workload':workload(a.out)
    else:actual(a.out,reference_only=a.stage=='reference')


if __name__=='__main__':main()
