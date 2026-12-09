"""Fast current-timer baseline with measured native CPU input/output processing.

This enables DoolySim's native CPU path. It does not certify that path models
all host work or overlap correctly. CPU/operation fallbacks are rejected.
"""
import argparse
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from types import MethodType

REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from doolyprof.tests.sim_attention_ab_common import write,summarize_requests


def run(root,reuse_from=None):
    runtime=json.loads((root/'runtime.json').read_text());rows=json.loads((root/'workload.json').read_text())
    cache=(reuse_from or root)/'cache-cpu-enabled-fast'
    database=(reuse_from or root)/'current.db'
    if reuse_from and (not database.is_file() or not cache.is_dir()):
        raise RuntimeError('Saved database or trained cache missing')
    progress=root/'simulation-progress.json'
    write(progress,dict(stage='initializing CPU emulator',cpu_overhead='enabled; measured input/output; no fixed fallback'))
    from doolysim.core.dooly_sim import DoolySim
    from doolysim.core.simulation_predictor import SimulationPredictor
    from doolysim.request import RequestConfig,create_mock_output
    from doolysim.utils import RequestTrace
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    # A single emulated rank runs the shared scheduler; the predictor uses TP2
    # shard/communication profiles and the actual per-rank cache block count.
    settings=dict(runtime['settings'])
    for k in ('model','tensor_parallel_size','enforce_eager','disable_log_stats','load_format'):settings.pop(k,None)
    settings.update(num_gpu_blocks_override=runtime['num_blocks'],block_size=runtime['block_size'])
    # CPU-only preflight does not estimate latency. Defer cache loading until
    # training, then restore the production loader before any simulation runs.
    from unittest.mock import patch
    with patch.object(SimulationPredictor,'_init_predictor',return_value=None):
        sim=DoolySim(model='Qwen/Qwen3-32B',args=settings,tensor_parallel_size=2,
            backend='FLASHINFER',cache_dir=str(cache),db_path=str(database),
            cpu_overhead=float('nan'),use_actual_process_outputs=True,step_duration_ms=float('nan'))
    if sim.vllm_config.scheduler_config.async_scheduling != runtime['async_scheduling']:
        raise RuntimeError('Simulation scheduling differs from actual reference')
    if sim.output_processor is None:raise RuntimeError('Native output CPU accounting unavailable')
    cpu_samples=[];aliases={};finished_outputs=set()
    def add(self,config,result,arrival):
        start=time.perf_counter()
        rid=self.llm.llm_engine.add_request(config.request_id,TokensPrompt(prompt_token_ids=config.prompt_token_ids),
            SamplingParams(max_tokens=config.max_tokens,ignore_eos=True,temperature=0,detokenize=False))
        duration=(time.perf_counter()-start)*1000
        if not isinstance(rid,str) or duration<=0:raise RuntimeError('CPU input accounting failed')
        aliases[rid]=config.request_id;self.request_arrival_times_ms[rid]=arrival
        result.request_traces[rid]=RequestTrace(request_id=rid,arrival_time_ms=arrival,
            prompt_len=len(config.prompt_token_ids),max_output_len=config.max_tokens)
        cpu_samples.append(dict(component='input',ms=duration));return duration
    def output(self,outputs,has_prefill):
        start=time.perf_counter()
        entries=[entry for group in outputs.values() for entry in group.outputs]
        processed=self.output_processor.process_outputs(entries,engine_core_timestamp=None,iteration_stats=None)
        duration=(time.perf_counter()-start)*1000
        if not math.isfinite(duration) or duration<=0:raise RuntimeError('Invalid output CPU accounting')
        for request in processed.request_outputs:
            if request.finished:finished_outputs.add(request.request_id)
        cpu_samples.append(dict(component='output',ms=duration));return duration
    sim._add_request=MethodType(add,sim);sim._estimate_process_outputs=MethodType(output,sim)
    write(progress,dict(stage='CPU processing preflight'))
    # Exercise the real output-processor state machine before training anything.
    from types import SimpleNamespace
    holder=SimpleNamespace(request_traces={})
    sim._add_request(RequestConfig(request_id='cpu-preflight',prompt_token_ids=[100]*128,max_tokens=4,arrival_time=0),holder,0)
    for step in range(100):
        if not sim.scheduler.has_requests():break
        scheduled=sim.scheduler.schedule();mock=create_mock_output(sim,scheduled,1000+step)
        outputs=sim.scheduler.update_from_output(scheduled,mock);sim._estimate_process_outputs(outputs,True)
    if sim.scheduler.has_requests() or 'cpu-preflight' not in finished_outputs:
        raise RuntimeError('CPU preflight did not drain through the real output processor')
    write(root/'cpu-native-preflight.json',dict(passed=True,measured_calls=len(cpu_samples),fallback_used=False))
    write(progress,dict(stage='training fast regression models',trees=64,folds=3,workers=16))
    from doolysim.estimator import EstimatorConfig,SimplifiedExecutionTimeEstimator
    config=EstimatorConfig(db_path=str(database),cache_dir=str(cache),
        model_name='Qwen/Qwen3-32B',backend='FLASHINFER',tp_size=2,dtype='bfloat16',kv_cache_dtype='auto',
        train_comm_models=True,prediction_max_tokens=16384,prediction_max_batch_size=32,
        prediction_max_prefill_chunk_size=8192,num_estimators=[64],max_depth=[16],
        min_samples_split=[2],k_fold_cv_splits=3,num_training_job_threads=16)
    estimator=SimplifiedExecutionTimeEstimator(config)
    if reuse_from:
        write(progress,dict(stage='loading unchanged trained models',source=str(reuse_from)))
    else:estimator.train_all_models()
    from doolysim.core.simulation_predictor import SimulationPredictor
    predictor=SimulationPredictor(model_name='Qwen/Qwen3-32B',tensor_parallel_size=2,
        dtype=sim.vllm_config.model_config.dtype,backend='FLASHINFER',vllm_config=sim.vllm_config,
        cache_dir=config.cache_dir,db_path=config.db_path,fallback_duration_ms=float('nan'),kv_cache_dtype='auto')
    bounds={}
    for (op,dim,ndims),group in estimator.comm_df.groupby(['operation','dim_param','num_dims'],dropna=False):
        dim='None' if dim is None or math.isnan(float(dim)) else str(int(dim))
        key=f'{op}_dim{dim}_ndims{int(ndims)}'
        bounds[key]={'num_tokens':(int(group['num_tokens'].min()),int(group['num_tokens'].max()))}
    from doolyprof.tests.sim_attention_ab_worker import strict_predictor
    strict_predictor(predictor,collective_bounds=bounds);sim.latency_estimator=predictor
    original=predictor.estimate_step_latency;steps=[0]
    def estimate(*args,**kwargs):
        value=original(*args,**kwargs);steps[0]+=1
        if steps[0]%50==0:write(progress,dict(stage='simulating',steps=steps[0],requests=100,cpu_overhead='enabled'))
        return value
    predictor.estimate_step_latency=estimate
    sim.request_arrival_times_ms={};aliases.clear();cpu_samples.clear()
    write(progress,dict(stage='simulating',steps=0,requests=100,cpu_overhead='enabled'))
    requests=[RequestConfig(request_id=r['request_id'],prompt_token_ids=r['prompt_token_ids'],
                            max_tokens=r['output_len'],arrival_time=r['arrival_time']) for r in rows]
    with open(os.devnull,'w') as sink,redirect_stdout(sink):result=sim.run(iter(requests),max_steps=100000,verbose=False)
    observed={aliases[rid]:dict(token_times_s=[e.timestamp_ms/1000 for e in t.token_events],
        finish_time_s=t.finish_time_ms/1000 if t.finish_time_ms is not None else None)
        for rid,t in result.request_traces.items()}
    predicted=summarize_requests(rows,observed);actual=json.loads((root/'actual.json').read_text())
    if {r['request_id'] for r in rows}-finished_outputs:
        raise RuntimeError('Native CPU output processing did not finish every request')
    reference={k:statistics.median(r['metrics'][k] for r in actual) for k in predicted}
    comparison={k:dict(predicted=v,actual=reference[k],relative_error=abs(v/reference[k]-1))
                for k,v in predicted.items() if k not in ('completed','output_tokens')}
    write(root/'simulation-cpu-enabled.json',dict(training_grid='compact',cpu_accounting='native measured input/output',
        cpu_model_validated=False,all_host_costs_validated=False,fallback_used=False,
        settings=runtime['settings'],reused_training_from=str(reuse_from) if reuse_from else None,
        comparison=comparison,cpu_samples=cpu_samples,steps=steps[0],requests=observed))
    write(progress,dict(stage='complete',passed=True,requests=100,result='simulation-cpu-enabled.json',
                        interpretation='Baseline diagnostic; enabling CPU accounting does not prove complete host/overlap accuracy'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--status',action='store_true')
    p.add_argument('--reuse-from',type=Path)
    a=p.parse_args()
    if a.status:
        f=a.out/'simulation-progress.json';print(f.read_text() if f.exists() else 'Not started');return
    try:run(a.out,a.reuse_from)
    except BaseException:
        import traceback
        write(a.out/'simulation-progress.json',dict(stage='failed',error=traceback.format_exc(),passed=False));raise


if __name__=='__main__':main()
