"""Isolated training, real vLLM and DoolySim stages for the Attention A/B test."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from types import MethodType

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from doolyprof.tests.sim_attention_ab_common import write,workloads,summarize_requests,snapshot_batch,replay_scheduler_output


class IncompletePrediction(BaseException):
    """Escape simulator's permissive Exception fallbacks; never score missing ops."""


def practice_token_ids(tokenizer,prompt):
    from collections.abc import Mapping
    if getattr(tokenizer,'chat_template',None):
        value=tokenizer.apply_chat_template([dict(role='user',content=prompt)],tokenize=True,
                                           add_generation_prompt=True,return_dict=False)
    else:value=tokenizer.encode(prompt)
    if isinstance(value,Mapping):value=value['input_ids']
    if hasattr(value,'tolist'):value=value.tolist()
    if not isinstance(value,list) or not value or any(type(i) is not int or i<0 for i in value):
        raise ValueError('Tokenizer did not return one flat integer token sequence')
    return value


def observe_schedule(schedule,batches,observer):
    def capture(*args,**kwargs):
        output=schedule(*args,**kwargs);begin=time.perf_counter()
        if output.total_num_scheduled_tokens:batches.append(snapshot_batch(output))
        observer[0]+=time.perf_counter()-begin
        return output
    return capture


def engine_kwargs(c):
    return dict(model=c['model'],dtype='bfloat16',tensor_parallel_size=1,seed=42,
        max_model_len=c['live_context'],max_num_seqs=c['max_num_seqs'],
        max_num_batched_tokens=c['token_budget'],enable_chunked_prefill=True,
        enable_prefix_caching=False,kv_cache_dtype='auto',kv_cache_memory_bytes=c['kv_bytes'],
        gpu_memory_utilization=.8,attention_backend=c['backend'],
        **({'attention_config':{'flash_attn_version':2}} if c['backend']=='FLASH_ATTN' else {}))


def train(c,arm):
    from doolysim.estimator import EstimatorConfig,SimplifiedExecutionTimeEstimator
    opts={}
    if c['training_grid']=='compact':
        opts=dict(num_estimators=[64],max_depth=[16],min_samples_split=[2],k_fold_cv_splits=3)
    config=EstimatorConfig(db_path=str(Path(c['out'])/(arm+'.db')),cache_dir=str(Path(c['out'])/('cache-'+arm)),
        model_name=c['model'],backend=c['backend'],tp_size=1,dtype='bfloat16',kv_cache_dtype='auto',
        prediction_max_tokens=c['profile_context'],prediction_max_batch_size=c['max_num_seqs'],
        prediction_max_prefill_chunk_size=c['token_budget'],num_training_job_threads=4,**opts)
    estimator=SimplifiedExecutionTimeEstimator(config)
    estimator.train_all_models()
    required=[]
    for (op,sig),group in estimator.operation_groups:
        key=op+'_'+sig[:8]
        if bool(group['is_context'].iloc[0]) and len(group['is_prefill'].unique())>1:
            required += [op+'_prefill_'+sig[:8],op+'_decode_'+sig[:8]]
        else:required.append(key)
    missing=set(required)-set(estimator.predictions)
    if missing:raise RuntimeError('Estimator skipped required operations: '+str(sorted(missing)))
    write(Path(c['out'])/('training-'+arm+'.json'),dict(passed=True,config=vars(config),required=required))


def actual(c):
    import torch
    import vllm
    from vllm import LLM,SamplingParams
    from vllm.inputs import TokensPrompt
    from doolyprof.profiler.utils.topology import device_label
    llm=LLM(**engine_kwargs(c),load_format=c['load_format'],enforce_eager=c['serving_mode']=='eager',
            disable_log_stats=True)
    engine=llm.llm_engine
    runner=engine.model_executor.driver_worker.model_runner
    core=engine.engine_core.engine_core
    cfg=runner.vllm_config
    blocks=int(runner.kv_cache_config.num_blocks)
    block_size=int(cfg.cache_config.block_size or runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size)
    runtime=dict(torch=torch.__version__,vllm=vllm.__version__,physical_gpu=c['gpu'],gpu=torch.cuda.get_device_name(0),
        device=device_label(),num_blocks=blocks,block_size=block_size,model=c['model'],backend=c['backend'],
        dtype=str(cfg.model_config.dtype),kv_cache_dtype=str(cfg.cache_config.cache_dtype),
        max_model_len=cfg.model_config.max_model_len,max_num_seqs=cfg.scheduler_config.max_num_seqs,
        max_num_batched_tokens=cfg.scheduler_config.max_num_batched_tokens,
        chunked_prefill=cfg.scheduler_config.enable_chunked_prefill,
        prefix_caching=cfg.cache_config.enable_prefix_caching,load_format=c['load_format'],
        serving_mode=c['serving_mode'],engine_kwargs=engine_kwargs(c),
        flashinfer_workspace_bytes=os.environ.get('VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE'))
    if cfg.model_config.hf_config.vocab_size<1000:raise RuntimeError('Synthetic token IDs exceed vocabulary')
    datasets=json.loads((Path(c['out'])/'workloads.json').read_text())
    # Warm the same request shapes and max concurrency; exclude initialization from measurements.
    for _ in range(2):
        for w in datasets:
            llm.generate([TokensPrompt(prompt_token_ids=r['prompt_token_ids']) for r in w['requests'][:c['max_num_seqs']]],
                sampling_params=[SamplingParams(max_tokens=r['output_len'],ignore_eos=True,temperature=0,detokenize=False)
                                 for r in w['requests'][:c['max_num_seqs']]],use_tqdm=False)
    torch.cuda.synchronize()
    # Confirm graph-enabled execution really launches a graph, outside the timed workload.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        llm.generate([TokensPrompt(prompt_token_ids=datasets[0]['requests'][0]['prompt_token_ids'])],
                     sampling_params=SamplingParams(max_tokens=4,ignore_eos=True,temperature=0,detokenize=False),use_tqdm=False)
        torch.cuda.synchronize()
    trace=Path(c['out'])/'actual-mode-canary.trace.json';prof.export_chrome_trace(str(trace))
    events=json.loads(trace.read_text()).get('traceEvents',[])
    launches=sum('GraphLaunch' in e.get('name','') for e in events)
    runtime['observed_cuda_graph_launches']=launches
    if (c['serving_mode']=='graph' and launches==0) or (c['serving_mode']=='eager' and launches>0):
        raise RuntimeError('Measured serving mode does not match requested graph/eager mode')
    write(Path(c['out'])/'actual-runtime.json',runtime)
    # Practical text generation: both prediction arms later replay these exact real batches.
    prompts=['Explain why the sky looks blue in two short sentences.',
             'Write a simple Python function that adds two numbers.',
             'Describe the difference between RAM and disk storage.',
             'Give three useful tips for learning programming.']
    tokenizer=llm.get_tokenizer()
    prompt_ids=[]
    for prompt in prompts:
        prompt_ids.append(practice_token_ids(tokenizer,prompt))
    practice={}
    for batch in (1,c['max_num_seqs']):
        for limit in (32,64):
            name=f'chat-b{batch}-out{limit}';practice[name]=[]
            inputs=[TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids[:batch]]
            params=SamplingParams(max_tokens=limit,temperature=0,detokenize=True)
            for _ in range(2):llm.generate(inputs,sampling_params=params,use_tqdm=False)
            for repeat in range(c['repeats']):
                batches=[];observer=[0.0];schedule=core.scheduler.schedule
                core.scheduler.schedule=observe_schedule(schedule,batches,observer)
                start_event,end_event=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                try:
                    torch.cuda.synchronize();begin=time.perf_counter();start_event.record()
                    outputs=llm.generate(inputs,sampling_params=params,use_tqdm=False)
                    end_event.record();end_event.synchronize();wall=(time.perf_counter()-begin)*1000
                finally:core.scheduler.schedule=schedule
                if len(outputs)!=batch or not batches:raise RuntimeError('Practice generation/batch capture incomplete')
                samples=[dict(prompt=prompts[i],prompt_token_ids=prompt_ids[i],
                              text=o.outputs[0].text,output_token_ids=list(o.outputs[0].token_ids)) for i,o in enumerate(outputs)]
                if any(not s['output_token_ids'] for s in samples):raise RuntimeError('Practice model generated no tokens')
                practice[name].append(dict(repeat=repeat,wall_ms=wall,event_window_ms=start_event.elapsed_time(end_event),
                    observer_cpu_ms=observer[0]*1000,batches=batches,samples=samples,
                    output_tokens=sum(len(s['output_token_ids']) for s in samples)))
                write(Path(c['out'])/'actual-practice.json',practice)
    all_results={w['name']:[] for w in datasets}
    for repeat in range(c['repeats']):
        order=datasets[repeat%len(datasets):]+datasets[:repeat%len(datasets)]
        for workload in order:
            requests=workload['requests'];observed={};position=0
            if engine.has_unfinished_requests():raise RuntimeError('Previous workload not drained')
            start=time.perf_counter();deadline=start+600
            while position<len(requests) or engine.has_unfinished_requests():
                now=time.perf_counter()-start
                if time.perf_counter()>deadline:raise RuntimeError('Actual vLLM workload timed out')
                while position<len(requests) and requests[position]['arrival_time']<=now:
                    r=requests[position]
                    engine.add_request(r['request_id'],TokensPrompt(prompt_token_ids=r['prompt_token_ids']),
                        SamplingParams(max_tokens=r['output_len'],ignore_eos=True,temperature=0,detokenize=False))
                    position+=1
                if not engine.has_unfinished_requests():
                    if position<len(requests):time.sleep(min(.001,max(0,requests[position]['arrival_time']-now)))
                    continue
                outputs=engine.step()
                # engine.step returns materialized token outputs; no per-step CUDA synchronizations or logging added.
                stamp=time.perf_counter()-start
                for output in outputs:
                    rid=output.request_id
                    entry=observed.setdefault(rid,dict(token_times_s=[],finish_time_s=None))
                    if not output.outputs:raise RuntimeError('No token output from actual vLLM')
                    count=len(output.outputs[0].token_ids)
                    if count<len(entry['token_times_s']):raise RuntimeError('Noncumulative token output')
                    entry['token_times_s'].extend([stamp]*(count-len(entry['token_times_s'])))
                    if output.finished:entry['finish_time_s']=stamp
            metrics=summarize_requests(requests,observed)
            all_results[workload['name']].append(dict(repeat=repeat,metrics=metrics,requests=observed))
            write(Path(c['out'])/'actual.json',all_results)
    return all_results


def strict_predictor(predictor,collective_bounds=None):
    if not predictor.model_operations or (predictor.model_collectives and not collective_bounds):
        raise IncompletePrediction('Need a complete single-GPU operation inventory without collectives')
    cache=predictor.latency_predictor.predictions
    for (op,sig),count in predictor.model_operations.items():
        keys=([f'{op}_prefill_{sig[:8]}',f'{op}_decode_{sig[:8]}']
              if (op,sig) in predictor.context_split_ops else [f'{op}_{sig[:8]}'])
        if count<=0 or not all(k in cache and cache[k] for k in keys):
            raise IncompletePrediction('Missing required predictor: '+str(keys))
    import sqlite3
    con=sqlite3.connect(predictor.db_path);con.row_factory=sqlite3.Row
    bounds=dict(collective_bounds or {});request_axes=set()
    for key in bounds:
        if key not in cache or not cache[key]:raise IncompletePrediction('Missing collective predictor: '+key)
    try:
        for (op,sig),_ in predictor.model_operations.items():
            rows=[dict(r) for r in con.execute('SELECT * FROM results WHERE signature_hash=?',(sig,))]
            for phase in ('prefill','decode') if (op,sig) in predictor.context_split_ops else ('simple',):
                subset=[r for r in rows if phase=='simple' or bool(r['is_prefill'])==(phase=='prefill')]
                key=op+('_'+phase if phase!='simple' else '')+'_'+sig[:8]
                axes={'num_tokens':'num_tokens'} if phase=='simple' else (
                    {'kv_cache_size':'kv_cache_size','prefill_chunk_size':'prefill_chunk_size'} if phase=='prefill'
                    else {'kv_cache_size':'kv_cache_size','batch_size':'num_requests'})
                bounds[key]={axis:(min(r[col] for r in subset),max(r[col] for r in subset)) for axis,col in axes.items()}
                if (phase=='simple' and len({r['num_requests'] for r in subset})>1
                        and all(r['num_tokens']==r['num_requests'] for r in subset)):
                    request_axes.add(key)
    finally:con.close()
    original=predictor.latency_predictor.predict_simple
    calls=set();active_requests=[None]
    predictor.ab_request_axis_operations=sorted(request_axes)
    def checked(operation_name,*args,**kwargs):
        try:
            import inspect
            bound=inspect.signature(original).bind(operation_name,*args,**kwargs)
            values=bound.arguments
            if operation_name in request_axes:
                if active_requests[0] is None:raise ValueError('Request count unavailable')
                values['num_tokens']=active_requests[0]
            for axis,(low,high) in bounds[operation_name].items():
                value=values.get(axis)
                if axis=='kv_cache_size':
                    high=math.ceil(high/64)*64
                    if value is not None:value=math.ceil(value/64)*64
                if value is None or not low<=value<=high:
                    raise ValueError(f'Outside profiled range: {operation_name} {axis}={value}, [{low},{high}]')
            value=original(*bound.args,**bound.kwargs)
            if not math.isfinite(value) or value<=0:raise ValueError('Nonpositive prediction')
            calls.add(operation_name)
            return value
        except Exception as error:raise IncompletePrediction(str(error)) from error
    predictor.latency_predictor.predict_simple=checked
    original_estimate=predictor.estimate_step_latency
    def step(*args,**kwargs):
        calls.clear()
        scheduled=args[0] if args else kwargs['sched_output']
        active_requests[0]=sum(n>0 for n in scheduled.num_scheduled_tokens.values())
        value=original_estimate(*args,**kwargs)
        for (op,sig),_ in predictor.model_operations.items():
            expected=({f'{op}_prefill_{sig[:8]}',f'{op}_decode_{sig[:8]}'}
                      if (op,sig) in predictor.context_split_ops else {f'{op}_{sig[:8]}'})
            if not calls & expected:raise IncompletePrediction('Operation silently omitted: '+str(expected))
        if set(collective_bounds or {})-calls:
            raise IncompletePrediction('Collective silently omitted: '+str(set(collective_bounds)-calls))
        if not math.isfinite(value) or value<=0:raise IncompletePrediction('Invalid/fallback step prediction')
        return value
    predictor.estimate_step_latency=step


def simulation_kwargs(c,runtime):
    kwargs=engine_kwargs(c)
    kwargs.pop('model');kwargs.pop('tensor_parallel_size')
    kwargs.update(num_gpu_blocks_override=runtime['num_blocks'],block_size=runtime['block_size'])
    return kwargs


def preflight(c):
    """Exercise the CPU emulator/scheduler API before expensive model training."""
    from types import SimpleNamespace
    from doolysim.emulator import emulate_init
    from doolysim.request import create_mock_output
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    runtime=json.loads((Path(c['out'])/'actual-runtime.json').read_text())
    llm=emulate_init(c['model'],simulation_kwargs(c,runtime))
    scheduler=llm.llm_engine.engine_core.engine_core.scheduler
    holder=SimpleNamespace(llm=llm,scheduler=scheduler)
    expected=set();counts={};finished=set()
    for i in range(c['max_num_seqs']):
        rid=llm.llm_engine.add_request('preflight-'+str(i),TokensPrompt(prompt_token_ids=[100]*128),
                     SamplingParams(max_tokens=4,ignore_eos=True,temperature=0,detokenize=False))
        if not isinstance(rid,str):raise RuntimeError('Emulator add_request returned no internal ID')
        expected.add(rid);counts[rid]=0
    for step in range(100):
        if not scheduler.has_requests():break
        scheduled=scheduler.schedule()
        output=create_mock_output(holder,scheduled,1000+step)
        for group in scheduler.update_from_output(scheduled,output).values():
            for item in group.outputs:
                counts[item.request_id]+=len(item.new_token_ids or [])
                if item.finish_reason is not None:finished.add(item.request_id)
    if scheduler.has_requests() or finished!=expected or any(n!=4 for n in counts.values()):
        raise RuntimeError('Emulated scheduler did not complete the expected token work')
    write(Path(c['out'])/'emulator-preflight.json',dict(passed=True,completed=len(finished),tokens_per_request=4))


def simulate(c,arm):
    # Importing DoolySim installs CPU emulation. Never import it in the real-GPU process.
    from doolysim.core.dooly_sim import DoolySim
    from doolysim.request import RequestConfig
    from doolysim.utils import RequestTrace
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    runtime=json.loads((Path(c['out'])/'actual-runtime.json').read_text())
    kwargs=simulation_kwargs(c,runtime)
    # DoolySim's constructor supplies model and TP itself; sampler outputs are fixed-length in both arms.
    sim=DoolySim(model=c['model'],args=kwargs,tensor_parallel_size=1,step_duration_ms=0,
                 cache_dir=str(Path(c['out'])/('cache-'+arm)),db_path=str(Path(c['out'])/(arm+'.db')),
                 backend=c['backend'],cpu_overhead=0,use_actual_process_outputs=False)
    simulated=dict(num_blocks=sim.num_blocks,block_size=sim.block_size,max_model_len=sim.max_model_len,
        max_num_seqs=sim.max_num_seqs,max_num_batched_tokens=sim.max_num_batched_tokens,
        dtype=str(sim.vllm_config.model_config.dtype),kv_cache_dtype=str(sim.vllm_config.cache_config.cache_dtype),
        chunked_prefill=sim.vllm_config.scheduler_config.enable_chunked_prefill,
        prefix_caching=sim.vllm_config.cache_config.enable_prefix_caching)
    if any(simulated[k]!=runtime[k] for k in simulated):
        raise RuntimeError('Simulator/actual deployment or scheduler differs: '+str(simulated))
    strict_predictor(sim.latency_estimator)
    simulated['request_axis_operations']=sim.latency_estimator.ab_request_axis_operations
    aliases={}
    def add(self,config,result,actual_arrival_time_ms):
        rid=self.llm.llm_engine.add_request(config.request_id,TokensPrompt(prompt_token_ids=config.prompt_token_ids),
              SamplingParams(max_tokens=config.max_tokens,ignore_eos=True,temperature=0,detokenize=False))
        if not isinstance(rid,str):raise RuntimeError('Simulator needs an internal request ID from add_request')
        aliases[rid]=config.request_id
        self.request_arrival_times_ms[rid]=actual_arrival_time_ms
        result.request_traces[rid]=RequestTrace(request_id=rid,arrival_time_ms=actual_arrival_time_ms,
                        prompt_len=len(config.prompt_token_ids),max_output_len=config.max_tokens)
        return 0.0  # fixed identical CPU-overhead policy; do not time Python differently in A and B
    sim._add_request=MethodType(add,sim)
    datasets=json.loads((Path(c['out'])/'workloads.json').read_text());results={}
    for w in datasets:
        if sim.scheduler.has_requests():raise RuntimeError('Previous simulation not drained')
        sim.request_arrival_times_ms={};sim.request_first_token_times_ms={};sim.request_finish_times_ms={};aliases.clear()
        configs=[RequestConfig(request_id=r['request_id'],prompt_token_ids=r['prompt_token_ids'],
                               max_tokens=r['output_len'],arrival_time=r['arrival_time']) for r in w['requests']]
        result=sim.run(iter(configs),max_steps=100000,verbose=False)
        observed={}
        for rid,t in result.request_traces.items():
            if t.finish_time_ms is None:raise RuntimeError('Simulation left incomplete requests')
            observed[aliases[rid]]=dict(token_times_s=[e.timestamp_ms/1000 for e in t.token_events],
                                       finish_time_s=t.finish_time_ms/1000)
        results[w['name']]=dict(metrics=summarize_requests(w['requests'],observed),requests=observed,
                               steps=len(result.steps),cpu_overhead_policy='fixed zero in both arms')
        write(Path(c['out'])/('predictions-'+arm+'.json'),results)
    practice=json.loads((Path(c['out'])/'actual-practice.json').read_text());practice_predictions={}
    for name,runs in practice.items():
        practice_predictions[name]=[]
        for run in runs:
            estimates=[float(sim.latency_estimator.estimate_step_latency(replay_scheduler_output(batch),i))
                       for i,batch in enumerate(run['batches'])]
            practice_predictions[name].append(dict(repeat=run['repeat'],predicted_ms=sum(estimates),
                step_estimates_ms=estimates,steps=len(estimates),output_tokens=run['output_tokens']))
    write(Path(c['out'])/('practice-predictions-'+arm+'.json'),practice_predictions)
    write(Path(c['out'])/('simulation-config-'+arm+'.json'),dict(engine_kwargs=kwargs,cpu_overhead_policy='fixed zero',
        request_axis_operations=sim.latency_estimator.ab_request_axis_operations,
        num_blocks=sim.num_blocks,block_size=sim.block_size,max_num_seqs=sim.max_num_seqs,
        max_num_batched_tokens=sim.max_num_batched_tokens))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['train','actual','simulate','preflight'])
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--arm',choices=['current','graph'])
    a=p.parse_args();c=json.loads(a.config.read_text())
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
    for key in ('VLLM_FAKE_TP','VLLM_FAKE_DP','VLLM_FAKE_EP','DOOLY_ATTENTION_AB_CONFIG'):
        os.environ.pop(key,None)
    if a.stage=='actual':actual(c)
    elif a.stage=='preflight':preflight(c)
    elif a.stage=='train':train(c,a.arm)
    else:simulate(c,a.arm)


if __name__=='__main__':
    try:main()
    except BaseException:
        traceback.print_exc();raise
