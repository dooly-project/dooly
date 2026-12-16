"""Communication-only intervention using matched isolated/graph measurements."""
import argparse
import bisect
import csv
import hashlib
import json
import math
from pathlib import Path
import runpy
import shutil
import statistics
import subprocess
import sys
REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from doolyprof.tests.sim_attention_ab_common import write


def interpolate(points,x):
    keys=sorted(points)
    if not keys or x<keys[0] or x>keys[-1]:raise ValueError('Communication size outside measured coverage')
    if x in points:return points[x]
    hi=bisect.bisect_right(keys,x);lo=hi-1
    return points[keys[lo]]+(points[keys[hi]]-points[keys[lo]])*(x-keys[lo])/(keys[hi]-keys[lo])


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(root,mode):
    cfg=json.loads((root/'manifest.json').read_text())
    sys.path.insert(0,cfg['source_code'])
    # Preserve stock emulator import ordering.
    from doolysim.core.dooly_sim import DoolySim
    from doolysim.core.simulation_predictor import SimulationPredictor
    class InvalidCommunication(BaseException):pass
    original=SimulationPredictor._estimate_collective_latency
    seen={}
    def checked(self,op,dim,ndims,size):
        table=cfg['tables'][mode][op];points={int(k):v for k,v in table.items()}
        try:expected=interpolate(points,size)
        except ValueError as exc:raise InvalidCommunication(str(exc))
        measured=original(self,op,dim,ndims,size)
        if not math.isfinite(measured) or measured<=0 or abs(measured-expected)>1e-8:
            raise InvalidCommunication('Communication cache did not use the intervention table')
        seen[op]=seen.get(op,0)+1
        return measured
    SimulationPredictor._estimate_collective_latency=checked
    estimate=SimulationPredictor.estimate_step_latency;steps=[0]
    def tracked(self,*args,**kwargs):
        result=estimate(self,*args,**kwargs);steps[0]+=1
        if steps[0]%100==0:write(root/'progress.json',dict(stage='simulating',timer=mode,steps=steps[0]))
        return result
    SimulationPredictor.estimate_step_latency=tracked
    sys.argv=['doolysim.cli',*cfg['common_args'],'--cache-dir',str(root/mode/'cache'),'--json-output',str(root/mode/'simulation.json')]
    runpy.run_module('doolysim.cli',run_name='__main__')
    if set(seen)!={'all_reduce','all_gather'}:raise InvalidCommunication('Not all communications were exercised')
    write(root/mode/'coverage.json',dict(passed=True,calls=seen,steps=steps[0],extrapolation=False))


def metrics(d):
    return dict(ttft_ms=statistics.mean(d['ttfts'])*1000,
        tpot_ms=statistics.mean(statistics.mean(v)*1000 for v in d['itls'] if v),
        e2e_ms=statistics.mean(d['latencies'])*1000 if 'latencies' in d else d['mean_e2el_ms'])


def run(a):
    a.out.mkdir(parents=True,exist_ok=False)
    source=a.source;cache=source/'cache-full-defaults'
    raw=json.loads((a.comm/'results.json').read_text())
    if not json.loads((a.comm/'summary.json').read_text())['passed']:raise ValueError('Communication correctness/timing test failed')
    tables={mode:{} for mode in ('isolated','graph')}
    for mode in tables:
        for op in ('all_reduce','all_gather'):
            sizes=sorted({v['workload'] for rank in raw for v in rank['measurements'] if v['operation']==op})
            tables[mode][op]={size:statistics.median(v['latency_ms'] for rank in raw for v in rank['measurements'] if v['operation']==op and v['timer']==mode and v['workload']==size and v['valid']) for size in sizes}
    original_hashes={p.name:digest(p) for p in cache.iterdir() if p.is_file() and not p.name.startswith(('all_reduce_','all_gather_'))}
    for mode in tables:
        dest=a.out/mode/'cache';shutil.copytree(cache,dest)
        for op,name in [('all_reduce','all_reduce_dimNone_ndims2_predictions.csv'),('all_gather','all_gather_dim-1_ndims2_predictions.csv')]:
            points=tables[mode][op]
            with (dest/name).open('w') as f:
                writer=csv.writer(f);writer.writerow(['num_tokens','prediction_ms'])
                for size in range(min(points),max(points)+1):writer.writerow([size,interpolate(points,size)])
        if any(digest(dest/name)!=expected for name,expected in original_hashes.items()):raise ValueError('Noncommunication cache changed')
    common=['--model','Qwen/Qwen3-32B','--backend','FLASHINFER','--tp','2','--load-dataset',str(source/'workload.jsonl'),'--arrival-rate','0.5','--max-num-batched-tokens','8192','--max-model-len','16384','--max-num-seqs','256','--dtype','bfloat16','--kv-cache-dtype','auto','--db-path','/home/tchauhan/dooly-paper-baseline/current.db']
    write(a.out/'manifest.json',dict(source=str(source),source_code=str(source/'source'),comm_source=str(a.comm),tables=tables,common_args=common,noncommunication_sha256=original_hashes,changed='Only communication prediction CSVs; both arms use identical interpolation of matched measurements',actual_reference_reused=True,training_reused=True))
    for mode in tables:
        write(a.out/'progress.json',dict(stage='starting simulation',timer=mode))
        with (a.out/mode/'simulation.log').open('w') as log:
            subprocess.run([sys.executable,'-u',__file__,'--out',str(a.out),'--worker',mode],stdout=log,stderr=subprocess.STDOUT,check=True)
    actual=[json.loads((source/f'actual-{i}.json').read_text()) for i in range(3)]
    reference={k:statistics.median(metrics(d)[k] for d in actual) for k in metrics(actual[0])}
    results={}
    for mode in tables:
        d=json.loads((a.out/mode/'simulation.json').read_text())
        if any(d['input_lens']!=v['input_lens'] or d['output_lens']!=v['output_lens'] for v in actual):raise ValueError('Workloads or output counts differ')
        pred=metrics(d)
        results[mode]={k:dict(predicted=pred[k],actual=reference[k],relative_error=abs(pred[k]/reference[k]-1)) for k in pred}
    results['original_stock']=json.loads((source/'comparison-summary.json').read_text())
    write(a.out/'comparison.json',results)
    write(a.out/'progress.json',dict(stage='complete',result='comparison.json',requests_per_arm=100))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--source',type=Path);p.add_argument('--comm',type=Path);p.add_argument('--worker',choices=['isolated','graph']);p.add_argument('--status',action='store_true');a=p.parse_args()
    if a.status:
        f=a.out/'progress.json';print(f.read_text() if f.exists() else 'Not started');return
    try:
        if a.worker:worker(a.out,a.worker)
        else:run(a)
    except BaseException:
        import traceback
        write(a.out/'progress.json',dict(stage='failed',error=traceback.format_exc()));raise


if __name__=='__main__':main()
