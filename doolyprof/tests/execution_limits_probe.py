"""GPU calibration: a fingerprint sees internal copies, not CPU submission gaps.

An explicit start-event synchronization makes the injected CPU gap unambiguous.
This is a synthetic mechanism control, not a reproduction of historical Attention.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0);p.add_argument('--tokens',type=int,nargs='+',default=[128,512])
    a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    sys.path.insert(0,str(a.repo))
    import torch
    from doolyprof.profiler.execution import from_chrome_trace
    from doolyprof.profiler.module import ModuleInfo, ModuleComparator
    from doolyprof.profiler.finput import ProfileInput
    from doolyprof.profiler.taint import DimensionType as D
    checks=[]
    for tokens in a.tokens:
        torch.manual_seed(42)
        x=torch.randn(tokens,896,device='cuda',dtype=torch.bfloat16)
        expected=torch.nn.functional.silu(x)
        records=[]
        for stage,copied,gap in [('baseline',False,0),('cpu-gap',False,.0002),
                                 ('copy',True,0),('copy-repeat',True,0),('restored',False,0)]:
            def call():
                end=time.perf_counter()+gap
                while time.perf_counter()<end:pass
                return torch.nn.functional.silu(x.clone() if copied else x)
            with torch.inference_mode():
                for _ in range(10):call()
                torch.cuda.synchronize()
                torch.testing.assert_close(call(),expected)
                samples=[]
                for _ in range(30):
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    start.record();start.synchronize()
                    call();end.record();end.synchronize()
                    samples.append(start.elapsed_time(end))
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as prof:
                    with torch.profiler.record_function('LIMIT_CONTROL'):call()
                    torch.cuda.synchronize()
                path=a.out/f't{tokens}-{stage}.json';prof.export_chrome_trace(str(path))
                fp=from_chrome_trace(json.loads(path.read_text()),'LIMIT_CONTROL',
                    dict(inputs=[dict(shape=list(x.shape),dtype=str(x.dtype),stride=list(x.stride()))]))
            records.append(dict(stage=stage,fingerprint=fp,samples_ms=samples,median_ms=statistics.median(samples)))
        baseline=records[0]['fingerprint']['sha256']
        for r in records:
            should_equal=r['stage'] in ('baseline','cpu-gap','restored')
            if (r['fingerprint']['sha256']==baseline)!=should_equal:
                raise AssertionError('Fingerprint failed to distinguish device work from CPU gap')
        gap_effect=records[1]['median_ms']-records[0]['median_ms']
        if gap_effect<.1:raise AssertionError('Injected 200-us gap was not observable in event interval')
        for strict in (False,True):
            path=a.out/f't{tokens}-strict{int(strict)}.db'
            with sqlite3.connect(path) as db:
                db.execute('CREATE TABLE results(signature_hash TEXT,device TEXT,engine TEXT)')
            for r in records:
                os.environ['DOOLY_EXECUTION_FINGERPRINT']='1' if strict else '0'
                info=ModuleInfo('limits-control','diagnostic::silu',[
                    ProfileInput('Tensor','bfloat16',[D.MODEL_CONFIG,D.MODEL_CONFIG],[tokens,896])],dtype='bfloat16')
                if strict:info.execution_fingerprint=r['fingerprint']
                selected,all_ops=ModuleComparator().prune_overlaps([[(info,None)]],['control'],str(path),
                    device='same-gpu',engine='same-engine')
                wanted=r['stage']=='baseline' or (strict and r['stage']=='copy')
                if bool(selected['control'])!=wanted:raise AssertionError('Wrong production reuse decision')
                if selected['control']:
                    with sqlite3.connect(path) as db:db.execute('INSERT INTO results VALUES (?,?,?)',
                        (all_ops['control'][0][2],'same-gpu','same-engine'))
                checks.append(dict(tokens=tokens,stage=r['stage'],strict=strict,scheduled=wanted,passed=True,
                    median_us=r['median_ms']*1000,fingerprint=r['fingerprint']['sha256']))
        (a.out/f't{tokens}-samples.json').write_text(json.dumps(records,indent=2))
    (a.out/'limits-report.json').write_text(json.dumps(dict(passed=True,checks=checks,
        scope='Synthetic same-input GPU calibration; output checked. Production comparator with diagnostic DB. '
              'The CPU gap is deliberately inside an event interval whose start has executed. '
              'Demonstrates a possible timer effect, not the cause of historical Attention outliers.'),indent=2))


if __name__=='__main__':main()
