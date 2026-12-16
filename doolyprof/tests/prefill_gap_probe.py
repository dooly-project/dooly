"""Locate TTFT error with worker-side GPU events and matched actual-batch predictions."""
import argparse
import io
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from doolyprof.tests.sim_attention_ab_common import write,snapshot_batch,replay_scheduler_output


def install(worker):
    import torch
    worker._gap_records=[]
    torch.cuda.synchronize()
    anchor=torch.cuda.Event(enable_timing=True)
    before=time.perf_counter();anchor.record();anchor.synchronize();after=time.perf_counter()
    worker._gap_anchor=(anchor,(before+after)/2,(after-before)*1000)
    def wrap(label,original):
        def measured(*args,**kwargs):
            batch=None;ids=[];prefill=[]
            if label=='execute':
                sched=args[0] if args else kwargs['scheduler_output']
                batch=snapshot_batch(sched);ids=list(sched.num_scheduled_tokens)
                prefill=[r.req_id for r in sched.scheduled_new_reqs]
                cached=sched.scheduled_cached_reqs
                prefill += [rid for i,rid in enumerate(cached.req_ids) if cached.num_output_tokens[i]==0]
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            begin=time.perf_counter();cpu=time.thread_time();start.record()
            result=original(*args,**kwargs)
            end.record();finish=time.perf_counter()
            worker._gap_records.append(dict(phase=label,start=begin,end=finish,cpu_ms=(time.thread_time()-cpu)*1000,
                batch=batch,request_ids=ids,prefill_ids=prefill,events=(start,end)))
            return result
        return measured
    worker.execute_model=wrap('execute',worker.execute_model)
    worker.sample_tokens=wrap('sample',worker.sample_tokens)
    return True


def collect(worker):
    import torch
    torch.cuda.synchronize();rows=[]
    for item in worker._gap_records:
        row=dict(item);start,end=row.pop('events');row['gpu_ms']=start.elapsed_time(end)
        anchor,host,uncertainty=worker._gap_anchor
        row.update(gpu_start_host=host+anchor.elapsed_time(start)/1000,
                   gpu_end_host=host+anchor.elapsed_time(end)/1000,clock_anchor_uncertainty_ms=uncertainty)
        rows.append(row)
    return rows


def actual(root,async_scheduling=True,quick=False):
    os.environ.update(CUDA_VISIBLE_DEVICES='0,1',VLLM_ENABLE_V1_MULTIPROCESSING='0',TOKENIZERS_PARALLELISM='false')
    for k in ('VLLM_FAKE_TP','VLLM_FAKE_DP','VLLM_FAKE_EP','DOOLY_ATTENTION_AB_CONFIG','PYTHONPATH'):os.environ.pop(k,None)
    from vllm import LLM,SamplingParams
    from vllm.inputs import TokensPrompt
    saved=json.loads(Path('/home/tchauhan/dooly-paper-baseline/workload.json').read_text())
    selected=[3,5] if quick else [0,3,13,10,5,53,23,32]
    write(root/'progress.json',dict(stage='loading actual model'))
    llm=LLM(model='Qwen/Qwen3-32B',dtype='bfloat16',tensor_parallel_size=2,attention_backend='FLASHINFER',
        max_model_len=16384,max_num_seqs=256,max_num_batched_tokens=8192,gpu_memory_utilization=.9,
        enable_prefix_caching=False,enforce_eager=False,async_scheduling=async_scheduling,load_format='dummy',seed=42,disable_log_stats=False)
    engine=llm.llm_engine
    write(root/'settings.json',dict(async_scheduling=async_scheduling,batch_queue_size=engine.engine_core.engine_core.batch_queue_size,quick=quick))
    # Warm the actual prompt shapes and background decode before instrumentation.
    for index in selected:
        llm.generate([TokensPrompt(prompt_token_ids=saved[index]['prompt_token_ids'])],SamplingParams(max_tokens=2,ignore_eos=True,temperature=0),use_tqdm=False)
    llm.generate([TokensPrompt(prompt_token_ids=[100+i]*128) for i in range(8)],SamplingParams(max_tokens=4,ignore_eos=True,temperature=0),use_tqdm=False)
    engine.collective_rpc(method=install,args=())
    trials=[]
    for condition in ('idle','decode8'):
        for index in selected:
            for repeat in range(3):
                label=f'{condition}-{index}-{repeat}';background=[]
                if condition=='decode8':
                    for i in range(8):
                        background.append(engine.add_request(label+'-bg'+str(i),TokensPrompt(prompt_token_ids=[100+i]*128),SamplingParams(max_tokens=32,ignore_eos=True,temperature=0)))
                    seen=set()
                    while len(seen)<8:
                        for out in engine.step():
                            if out.outputs and out.outputs[0].token_ids:seen.add(out.request_id)
                arrival=time.monotonic();rid=engine.add_request(label,TokensPrompt(prompt_token_ids=saved[index]['prompt_token_ids']),SamplingParams(max_tokens=2,ignore_eos=True,temperature=0),arrival_time=arrival)
                first=None;finished=None
                while engine.has_unfinished_requests():
                    outputs=engine.step();stamp=time.monotonic()
                    for out in outputs:
                        if out.request_id!=label:continue
                        if first is None and out.outputs and out.outputs[0].token_ids:first=stamp
                        if out.finished:finished=out
                if first is None or finished is None:raise RuntimeError('Target request missing')
                m=finished.metrics
                fields={k:float(getattr(m,k)) for k in ('arrival_time','queued_ts','scheduled_ts','first_token_ts','last_token_ts')}
                fields.update(submit_to_queue_ms=(m.queued_ts-arrival)*1000,queue_ms=(m.scheduled_ts-m.queued_ts)*1000,
                    schedule_to_first_ms=(m.first_token_ts-m.scheduled_ts)*1000,delivery_ms=(first-m.first_token_ts)*1000,
                    ttft_ms=(m.first_token_ts-arrival)*1000,observed_ttft_ms=(first-arrival)*1000)
                trials.append(dict(condition=condition,prompt_index=index,prompt_tokens=len(saved[index]['prompt_token_ids']),repeat=repeat,request_id=rid,metrics=fields))
                write(root/'trials.json',trials);write(root/'progress.json',dict(stage='measuring first-token components',completed=len(trials),total=len(selected)*6,condition=condition))
    ranks=engine.collective_rpc(method=collect,args=());write(root/'workers.json',ranks)
    write(root/'progress.json',dict(stage='actual complete',trials=len(trials)))


def analyze(root):
    from doolysim.benchmark.batch_predictor import BatchPredictor
    cache='/home/tchauhan/dooly-sim-comm-ab-20261208/graph/cache'
    predictor=BatchPredictor(model_name='Qwen/Qwen3-32B',backend='FLASHINFER',tensor_parallel_size=2,
        topology='nvidia-a100-80gb-pcie-nvlink',cache_dir=cache,db_path='/home/tchauhan/dooly-paper-baseline/current.db').predictor
    trials=json.loads((root/'trials.json').read_text());ranks=json.loads((root/'workers.json').read_text());out=[]
    for trial in trials:
        matched=[]
        for rank in ranks:
            hits=[x for x in rank if trial['request_id'] in x['prefill_ids'] and x['phase']=='execute']
            if len(hits)!=1:raise RuntimeError('Expected one unchunked prefill per worker')
            matched.append(hits[0])
        batch=matched[0]['batch']
        if any(x['batch']!=batch for x in matched):raise RuntimeError('Ranks disagree on batch')
        capture=io.StringIO()
        with redirect_stdout(capture):pred= predictor.estimate_step_latency(replay_scheduler_output(batch))
        breakdown={}
        for line in capture.getvalue().splitlines():
            found=re.search(r'\[([^\]]+)\].*?= ([0-9.]+)\s*ms',line)
            if found:breakdown[found.group(1)]=float(found.group(2))
        gpu=max(x['gpu_ms'] for x in matched)
        out.append(dict(**trial,batch=batch,predicted_gpu_ms=pred,actual_forward_gpu_ms=gpu,
            gpu_prediction_gap_ms=gpu-pred,worker_wall_ms=max((x['end']-x['start'])*1000 for x in matched),
            schedule_to_worker_ms=(min(x['start'] for x in matched)-trial['metrics']['scheduled_ts'])*1000,
            gpu_wait_after_worker_ms=max((x['gpu_start_host']-x['start'])*1000 for x in matched) if 'gpu_start_host' in matched[0] else None,
            forward_end_to_first_ms=(trial['metrics']['first_token_ts']-max(x['gpu_end_host'] for x in matched))*1000 if 'gpu_end_host' in matched[0] else None,
            breakdown=breakdown))
    write(root/'matched.json',out)
    summary=[]
    for condition in ('idle','decode8'):
        for length in sorted({x['prompt_tokens'] for x in out}):
            rows=[x for x in out if x['condition']==condition and x['prompt_tokens']==length]
            summary.append(dict(condition=condition,prompt_tokens=length,
                metrics={k:statistics.median(x['metrics'][k] for x in rows) for k in ('ttft_ms','submit_to_queue_ms','queue_ms','schedule_to_first_ms','delivery_ms')},
                **{k:statistics.median(x[k] for x in rows) for k in ('predicted_gpu_ms','actual_forward_gpu_ms','gpu_prediction_gap_ms','worker_wall_ms','schedule_to_worker_ms')},
                actual_decode_requests=[len(x['batch']['decode']) for x in rows]))
    if 'gpu_start_host' in ranks[0][0]:
        for row in summary:
            group=[x for x in out if x['condition']==row['condition'] and x['prompt_tokens']==row['prompt_tokens']]
            for key in ('gpu_wait_after_worker_ms','forward_end_to_first_ms'):
                row[key]=statistics.median(x[key] for x in group)
    write(root/'summary.json',summary);write(root/'progress.json',dict(stage='complete',result='summary.json'))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['actual','analyze','status']);p.add_argument('--out',type=Path,required=True);p.add_argument('--sync',action='store_true');p.add_argument('--quick',action='store_true');a=p.parse_args()
    if a.stage=='status':print((a.out/'progress.json').read_text());return
    a.out.mkdir(parents=True,exist_ok=True)
    try:
        if a.stage=='actual':actual(a.out,async_scheduling=not a.sync,quick=a.quick)
        else:analyze(a.out)
    except BaseException:
        import traceback
        write(a.out/'progress.json',dict(stage='failed',error=traceback.format_exc()));raise


if __name__=='__main__':main()
