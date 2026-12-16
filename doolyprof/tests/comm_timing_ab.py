"""Compare existing communication timers on the actual Qwen TP2 collective shapes."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from doolyprof.tests.sim_attention_ab_common import write


def measure_worker(worker,plan,root):
    import torch
    from vllm.distributed.parallel_state import get_tp_group
    from doolyprof.run.comm_profiler import _payload_tensors,_build_call,_time_collective
    from doolyprof.profiler.utils import cpu_pin
    group=get_tp_group();rank=group.rank_in_group;comm=group.device_communicator
    limit=cpu_pin.limit_comm_rank(group.cpu_group,rank)
    rows=[];correctness=[]
    try:
        cases=[(entry,count) for entry in plan.values() for count in
               ([1,2,4,8,16,32,128,512,2048,8192] if entry['operation']=='all_reduce' else [1,2,4,8,16,32])]
        for index,(entry,count) in enumerate(cases):
            op=entry['operation'];dim=entry['dim_param']
            write(Path(root)/f'rank-{rank}-progress.json',dict(stage='testing',case=index+1,cases=len(cases),operation=op,workload=count))
            tensors=_payload_tensors(entry,count,torch.bfloat16,torch.device('cuda'))
            if len(tensors)!=1:raise RuntimeError('Expected one recorded input tensor')
            value=tensors[0]
            def call():
                return comm.all_reduce(value) if op=='all_reduce' else comm.all_gather(value,dim=dim)
            for _ in range(5):call()
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with group.graph_capture() as ctx:
                with torch.cuda.graph(graph,stream=ctx.stream):output=call()
            for factor in (1,3):
                value.fill_(factor*(rank+1));graph.replay();torch.cuda.synchronize()
                if op=='all_reduce':expected=torch.full_like(output,factor*3)
                else:expected=torch.cat([torch.full_like(value,factor*(i+1)) for i in range(2)],dim=dim)
                if not torch.equal(output,expected):raise RuntimeError(f'{op}: replay did not consume changed rank inputs')
            correctness.append(dict(operation=op,workload=count,changed_input_replays=2,passed=True))
            del graph,output,tensors,value,expected,call
            torch.cuda.empty_cache()
            for block in range(3):
                modes=['isolated','amortized','graph'];modes=modes[block:]+modes[:block]
                for mode in modes:
                    fn,size=_build_call(entry,count,comm,rank,torch.bfloat16,torch.device('cuda'))
                    latency=_time_collective(fn,10,20,mode,group.graph_capture)
                    rows.append(dict(operation=op,dim=dim,workload=count,size_bytes=size,block=block,timer=mode,latency_ms=latency,valid=math.isfinite(latency) and latency>0))
                    del fn
                    torch.cuda.empty_cache()
        write(Path(root)/f'rank-{rank}-progress.json',dict(stage='complete',cases=len(cases)))
        return dict(rank=rank,correctness=correctness,measurements=rows)
    finally:
        if limit is not None:limit.restore()


def run(a):
    os.environ.update(CUDA_VISIBLE_DEVICES='0,1',VLLM_ENABLE_V1_MULTIPROCESSING='0',TOKENIZERS_PARALLELISM='false')
    for key in ('VLLM_FAKE_TP','VLLM_FAKE_DP','VLLM_FAKE_EP','PYTHONPATH','DOOLY_ATTENTION_AB_CONFIG'):os.environ.pop(key,None)
    import torch,vllm
    from types import SimpleNamespace
    from doolyprof.profiler.parser import HierarchicalTraceParser
    from doolyprof.profiler.finput import extract_inputs_from_taint
    from doolyprof.run.comm_profiler import CommProfiler,CommProfilingConfig
    from doolyprof.profiler.utils.topology import group_topology
    from vllm import LLM
    if vllm.__version__!='0.17.1':raise RuntimeError('Use the reference vLLM 0.17.1 runtime')
    parser=HierarchicalTraceParser(trace_path=str(a.trace));parser.parse();ops=[]
    for event in parser.comm_ops:
        inputs=extract_inputs_from_taint(taint_string=event.params,trace_input_dims=event.get_dims_from_taint_string(event.params),trace_input_dtypes=[],concrete_inputs=[])
        ops.append(SimpleNamespace(operation_name=event.name,inputs=inputs,hierarchy=SimpleNamespace(anchor=event)))
    planner=CommProfiler(CommProfilingConfig(),str(a.out/'scratch.db'));planner.plan(ops)
    if {e['operation'] for e in planner.plan_info.values()}!={'all_reduce','all_gather'}:raise RuntimeError('Unexpected Qwen collective set')
    write(a.out/'manifest.json',dict(model='Qwen/Qwen3-32B',tp=2,dtype='bfloat16',vllm=vllm.__version__,topology=group_topology(2),plan=planner.plan_info,timers=['isolated','amortized','graph'],warmup=10,measurements=20,blocks=3,production_database_modified=False))
    write(a.out/'progress.json',dict(stage='loading real TP2 workers'))
    llm=LLM(model='Qwen/Qwen3-32B',dtype='bfloat16',attention_backend='FLASHINFER',tensor_parallel_size=2,load_format='dummy',enforce_eager=True,async_scheduling=False,gpu_memory_utilization=.5,max_model_len=2048,skip_tokenizer_init=True)
    write(a.out/'progress.json',dict(stage='comparing timers and checking changed-input replay'))
    ranks=llm.llm_engine.collective_rpc(method=measure_worker,args=(planner.plan_info,str(a.out)),timeout=None)
    write(a.out/'results.json',ranks)
    summary=[]
    for entry in planner.plan_info.values():
        op=entry['operation'];counts=sorted({v['workload'] for r in ranks for v in r['measurements'] if v['operation']==op})
        for count in counts:
            values={mode:statistics.median(v['latency_ms'] for r in ranks for v in r['measurements'] if v['operation']==op and v['workload']==count and v['timer']==mode and v['valid']) for mode in ('isolated','amortized','graph')}
            summary.append(dict(operation=op,workload=count,median_ms=values,isolated_over_graph=values['isolated']/values['graph']))
    valid=all(v['valid'] for r in ranks for v in r['measurements'])
    write(a.out/'summary.json',dict(passed=valid,comparisons=summary,interpretation='Timer comparison with graph replay correctness; full-model prediction improvement requires a separate comparison'))
    write(a.out/'progress.json',dict(stage='complete',passed=valid,result='summary.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--trace',type=Path);p.add_argument('--status',action='store_true');a=p.parse_args()
    if a.status:
        print('Results:',a.out)
        for name in ('progress.json','rank-0-progress.json','rank-1-progress.json'):
            f=a.out/name
            if f.exists():print(name+':',f.read_text().strip())
        return
    if not a.trace:p.error('--trace required')
    a.out.mkdir(parents=True,exist_ok=False)
    try:run(a)
    except BaseException:
        import traceback
        write(a.out/'progress.json',dict(stage='failed',error=traceback.format_exc()));raise


if __name__=='__main__':main()
