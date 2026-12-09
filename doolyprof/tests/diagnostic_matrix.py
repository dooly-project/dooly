#!/usr/bin/env python3
"""Focused historical Attention audit, actual-callable timer matrix and GPU guard test.

No serving database or campaign state is modified. CUDA collection runs on mew;
the coordinator and audit need only Python's standard library.
"""
import argparse
import collections
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
import time
import signal

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parents[1]
ATTENTION = ('native-a8f20b7a9ae1d93b', 'native-a12ea8d1efe44c8c', 'native-333a11452f5ffe54')
MOE = 'factorial-581e4ed4414b688b4fc562b2'
QUANT = ('factorial-5c5e79fa933972fe4836e9cd',
         'factorial-b8e2c03573bba3ca4d6fb1ce', 'factorial-3bc1c4c3331ce32b9adc66c5')
METHODS = ('busy', 'event', 'queued', 'graph')


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


def read_db(path):
    con = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    return con


def job(campaign, jid):
    with read_db(campaign / 'campaign.db') as db:
        row = db.execute('SELECT * FROM jobs WHERE id=?', (jid,)).fetchone()
    if row is None:
        raise RuntimeError('Job not found: ' + jid)
    row = dict(row); row['spec'] = json.loads(row['spec']); row['folder'] = Path(row['folder'])
    if row['status'] != 'done' or not row['folder'].is_dir():
        raise RuntimeError('Need accessible completed original job: ' + jid)
    return row


def command_option(command, flag, value):
    command = list(command)
    if flag in command:
        i = command.index(flag)
        if i+1 >= len(command) or command[i+1].startswith('--'):
            raise ValueError('Missing option value: ' + flag)
        command[i+1] = str(value)
    else:
        command += [flag, str(value)]
    return command


def timer_cells(processes, warmups, panels):
    for panel in panels:
        for warmup in warmups:
            for process in range(processes):
                yield dict(panel=panel, warmup=warmup, process=process,
                           tokens=[128, 512] if panel == 'attention' else [1, 128, 512])


def audit(campaign, out):
    records = []
    for jid in ATTENTION:
        j = job(campaign, jid); folder = j['folder']
        with read_db(folder / 'native.db') as db:
            rows = [dict(r) for r in db.execute('''SELECT r.*,s.operation_name FROM results r
                JOIN signatures s USING(signature_hash) WHERE s.operation_name='Attention'
                AND r.num_tokens IN (128,512) AND r.num_requests=1 AND r.is_prefill=1
                AND r.kv_cache_size=0''')]
        linked = folder / 'raw_samples.jsonl.linked'
        candidates = []
        if linked.is_file():
            with linked.open() as f:
                for line in f:
                    r = json.loads(line); w = r.get('workload') or {}
                    if r.get('operation_name') == 'Attention' and w.get('num_tokens') in (128,512):
                        candidates.append(r)
        entry = dict(id=jid, folder=str(folder), rows=rows, linked_candidates=candidates,
            linked_match_note='Candidates retain the full recorded workload. Inspect KV/prefill fields before equating them.',
            source_files={n: hashlib.sha256((folder/n).read_bytes()).hexdigest()
                for n in ('raw_samples.jsonl','raw_samples.jsonl.linked','engine_memory.jsonl','runtime_source_identity.json')
                if (folder/n).is_file()},
            missing_files=[n for n in ('raw_samples.jsonl','raw_samples.jsonl.linked','engine_memory.jsonl')
                           if not (folder/n).is_file()])
        if not rows:
            raise RuntimeError('No exact historical Attention points: ' + jid)
        records.append(entry)
    # Check exact stored points; equal scalar medians are not sample equality.
    pairs = []
    for tokens in (128,512):
        groups = [[r for r in rec['rows'] if r['num_tokens']==tokens] for rec in records]
        if any(len(x)!=1 for x in groups):
            pairs.append(dict(tokens=tokens,status='ambiguous stored workload',counts=list(map(len,groups))))
            continue
        rows = [g[0] for g in groups]
        pairs.append(dict(tokens=tokens,median_us=[r['median_latency_ms']*1000 for r in rows],
            repeat_medians_equal=rows[1]['median_latency_ms']==rows[2]['median_latency_ms'],
            run_ids=[r.get('run_id') for r in rows],created_at=[r.get('created_at') for r in rows],
            conclusion='Raw samples and provenance must be inspected; equal medians do not establish copied measurements.'))
    result = dict(completed=True, jobs=records, exact_comparisons=pairs,
                  scope='Existing evidence only; no GPU collection and no causal verdict.')
    write(out/'audit.json',result)
    print('Historical audit:',out/'audit.json',flush=True)
    return result


def gpu_snapshot(gpu):
    r = subprocess.run(['nvidia-smi','-i',str(gpu),
        '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,clocks.sm,clocks.mem,power.draw,temperature.gpu',
        '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    return r.stdout.strip()


def require_idle(gpu):
    # Utilization is a recent-window statistic and can remain high briefly
    # after our preceding child has exited. Allow it to settle without
    # accepting occupied memory or changing any other process.
    for attempt in range(20):
        raw = gpu_snapshot(gpu); fields = [x.strip() for x in raw.split(',')]
        if len(fields)<5 or float(fields[3])>1024:
            break
        if float(fields[2])<=5:
            return raw
        time.sleep(.5)
    raise RuntimeError('Timing matrix needs an idle GPU; no jobs were stopped. Snapshot: '+raw)


def run_child(command, env, folder, cwd, timeout_seconds=1800, cancel_event=None):
    write(folder/'command.json',command)
    with (folder/'process.log').open('w',buffering=1) as log:
        process = subprocess.Popen(command,env=env,cwd=str(cwd),stdout=log,stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            if cancel_event is None:
                code=process.wait(timeout=timeout_seconds)
            else:
                deadline=time.monotonic()+timeout_seconds
                while True:
                    if cancel_event.is_set():
                        raise KeyboardInterrupt('Matrix cancelled')
                    remaining=deadline-time.monotonic()
                    if remaining<=0:
                        raise subprocess.TimeoutExpired(command,timeout_seconds)
                    try:
                        code=process.wait(timeout=min(.5,remaining))
                        break
                    except subprocess.TimeoutExpired:
                        pass
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            # Own process group only, including spawned profiler children.
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
            raise
    if code:
        tail = '\n'.join((folder/'process.log').read_text(errors='replace').splitlines()[-25:])
        raise RuntimeError(f'Child exited {code}; {folder / "process.log"}\n{tail}')


def timers(a, out):
    require_idle(a.gpu)
    panels = ('attention','moe') if a.panel=='both' else (a.panel,)
    all_rows=[]
    for cell in timer_cells(a.processes, a.warmups, panels):
        original=job(a.campaign,ATTENTION[0] if cell['panel']=='attention' else MOE)
        folder=out/f"{cell['panel']}-w{cell['warmup']}-p{cell['process']}"
        folder.mkdir()
        runner=a.runner.resolve(); target_repo=Path(original['spec']['repo'])
        command=json.loads((original['folder']/'profiler_command.json').read_text())
        if len(command)<2 or not Path(command[1]).is_file():
            raise RuntimeError('Historical profiler command is unavailable')
        for flag,value in [('--db-path',folder/'private-native.db'),('--profile-output',folder/'profile.csv'),
                           ('--max-batch-size',1),('--max-seq-len',512),('--gpu',a.gpu)]:
            command=command_option(command,flag,value)
        if '--overwrite' not in command:command.append('--overwrite')
        cfg=dict(cell,out=str(folder),runner=str(runner),diagnostic_tests=str(TESTS),
                 execution_source=str(REPO/'doolyprof/profiler/execution.py'),
                 samples=a.samples,blocks=a.blocks,seed=42)
        write(folder/'config.json',cfg)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),VLLM_ENABLE_V1_MULTIPROCESSING='0',
            DOOLY_DIAGNOSTIC_CONFIG=str(folder/'config.json'),DOOLY_TIMING_PROTOCOL='native',
            DOOLY_EXECUTION_FINGERPRINT='0',DOOLY_ROPE_THETA_REUSE='0',
            QWEN_PROFILE_RUNS='0',DOOLY_MEMORY_GB=str(original['spec'].get('budget_gb',68)),
            DOOLY_MAX_CONTEXT=str(original['spec'].get('context',4096)),
            DOOLY_MEMORY_AUDIT=str(folder/'engine_memory.jsonl'),DOOLY_MEMORY_PHASE='diagnostic')
        # Never inherit a write target from another campaign/test shell.
        for name in ('QWEN_TIMING_LOG','DOOLY_TRACE_TARGET','DOOLY_TRACE_DIR',
                     'DOOLY_OPERATION_OBSERVER','DOOLY_MODULE_AUDIT','DOOLY_FA_IDENTITY_DIR'):
            env.pop(name,None)
        env['PYTHONPATH']=os.pathsep.join(map(str,[TESTS/'diagnostic_bootstrap',target_repo,runner]))
        write(folder/'gpu_before.json',dict(snapshot=require_idle(a.gpu)))
        print('Collecting',folder.name,flush=True)
        run_child(command,env,folder,target_repo)
        write(folder/'gpu_after.json',dict(snapshot=gpu_snapshot(a.gpu)))
        path=folder/'timings.jsonl'
        rows=[json.loads(l) for l in path.read_text().splitlines()] if path.is_file() else []
        expected=len(cell['tokens'])*len(METHODS)*a.blocks
        keys=[(r['context']['workload']['num_tokens'],r['method'],r['block']) for r in rows]
        if len(rows)!=expected or len(set(keys))!=expected:
            raise RuntimeError(f'Incomplete/duplicate conditions in {folder}: {len(rows)} != {expected}')
        for r in rows:
            if r['context']['operation']!=('Attention' if cell['panel']=='attention' else 'MoERunner'):
                raise RuntimeError('Wrong actual production callable')
        all_rows.extend(rows)
        write(out/'timer-report.json',summarize_timers(all_rows,complete=False))
    result=summarize_timers(all_rows,complete=True)
    write(out/'timer-report.json',result)
    print('Timer report:',out/'timer-report.json',flush=True)
    return result


def summarize_timers(rows,complete):
    groups=collections.defaultdict(list)
    for r in rows:
        k=(r['panel'],r['context']['workload']['num_tokens'],r['warmup'],r['method'],r['actual_method'])
        groups[k].append(r['median_ms']*1000)
    return dict(completed=complete,conditions=len(rows),summaries=[dict(panel=k[0],tokens=k[1],
        warmup=k[2],requested_method=k[3],actual_method=k[4],blocks=len(v),median_us=statistics.median(v),
        min_block_us=min(v),max_block_us=max(v)) for k,v in sorted(groups.items())],
        interpretation='Diagnostics, not an equivalence verdict. Raw samples stay in each process directory. '
            'Compare process/block stability and actual fallback paths; eager probes do not prove graph-replay identity.')


def quant(a,out):
    from model_variants import build_variant, require_same_loaded_quantization
    require_idle(a.gpu)
    source_jobs=[job(a.campaign,jid) for jid in QUANT]
    paths=[json.loads((j['folder']/'model.json').read_text())['path'] if n==0 else str(j['folder']/'variant-model')
           for n,j in enumerate(source_jobs)]
    if any(not Path(p).is_dir() for p in paths):
        raise RuntimeError('Need historical original/theta/table model directories')
    repaired = []
    for variant in ('theta_x2', 'table_x2'):
        destination = out / ('preserved-' + variant)
        build_variant(paths[0], destination, variant)
        repaired.append(str(destination))
    envs=[('0.20.2',a.python_old),('current',a.python_current)]
    records=[]
    for label,py in envs:
        for stage,source in [('baseline',paths[0]),('repeat',paths[0]),
            ('dense',paths[0]),('dense-repeat',paths[0]),('restored',paths[0]),
            ('historical-theta',paths[1]),('historical-table',paths[2]),
            ('preserved-theta',repaired[0]),('preserved-table',repaired[1])]:
            folder=out/(label+'-'+stage);folder.mkdir()
            command=[str(py),str(TESTS/'quantization_guard_probe.py'),'--model',source,
                '--out',str(folder),'--gpu',str(a.gpu),'--repo',str(REPO),
                '--tokens',*map(str,a.tokens)]
            if stage in ('dense','dense-repeat'):command.append('--force-dense')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),VLLM_ENABLE_V1_MULTIPROCESSING='0')
            env.pop('PYTHONPATH',None)
            for key in list(env):
                if key.startswith(('DOOLY_','QWEN_')):env.pop(key,None)
            print('Quantization probe',label,stage,flush=True)
            require_idle(a.gpu)
            run_child(command,env,folder,REPO)
            r=json.loads((folder/'probe.json').read_text());r.update(environment=label,stage=stage)
            if stage=='baseline' and not any(t in r['quant_method'].lower() for t in ('gptq','marlin')):
                raise RuntimeError('Baseline is not genuinely quantized; cannot validate a quantization switch: '+label)
            if stage.startswith('preserved-'):
                baseline = next(record for record in records
                                if record['environment']==label and record['stage']=='baseline')
                require_same_loaded_quantization(baseline, r)
            records.append(r)
    result=quant_decisions(records,out)
    write(out/'quant-report.json',result)
    if not result['passed']:raise RuntimeError('Quantization guard contract failed; inspect '+str(out/'quant-report.json'))
    print('Quantization guard:',out/'quant-report.json',flush=True)
    return result


def quant_decisions(records,out):
    # Run under current interpreter with the PR checkout. Torch/vLLM may not
    # be installed in the coordinator's Python, so use a subprocess below.
    write(out/'quant-probes.json',records)
    command=[str(Path(sys.executable)),str(TESTS/'quantization_guard_probe.py'),
             '--decide',str(out/'quant-probes.json'),'--out',str(out),'--repo',str(REPO)]
    # Caller sets this interpreter explicitly before entering quant().
    command[0]=os.environ['DOOLY_DIAGNOSTIC_DECISION_PYTHON']
    env=dict(os.environ);env.pop('PYTHONPATH',None)
    run_child(command,env,out,REPO)
    return json.loads((out/'quant-report.json').read_text())


def limits(a,out):
    require_idle(a.gpu)
    folder=out/'limits';folder.mkdir()
    command=[str(a.python_current),str(TESTS/'execution_limits_probe.py'),'--repo',str(REPO),
             '--out',str(folder),'--gpu',str(a.gpu),'--tokens',*map(str,a.tokens)]
    env=dict(os.environ);env.pop('PYTHONPATH',None)
    for key in list(env):
        if key.startswith(('DOOLY_','QWEN_')):env.pop(key,None)
    print('Collecting fingerprint CPU-gap/copy calibration',flush=True)
    run_child(command,env,folder,REPO)
    return json.loads((folder/'limits-report.json').read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=['audit','attention','moe','timers','quant','limits','all'])
    p.add_argument('--campaign',type=Path,default=Path('/mnt/nfs/tchauhan/dooly-v3-factorial'))
    p.add_argument('--runner',type=Path,default=Path('/mnt/nfs/tchauhan/Dooly_V3_Staged'))
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--out',type=Path)
    p.add_argument('--processes',type=int,default=4)
    p.add_argument('--warmups',type=int,nargs='+',default=[5,100])
    p.add_argument('--samples',type=int,default=100,
                   help='Production profile_runs budget; graph returns budget/10 batch samples')
    p.add_argument('--blocks',type=int,default=3)
    p.add_argument('--tokens',type=int,nargs='+',default=[128,512])
    p.add_argument('--python-old',type=Path,default=Path.home()/'.venvs/dooly-vllm-0.20.2/bin/python')
    p.add_argument('--python-current',type=Path,default=Path.home()/'.venvs/dooly-vllm-0310/bin/python')
    a=p.parse_args()
    if min(a.processes,a.samples,a.blocks,*a.tokens)<1 or min(a.warmups)<0:p.error('Invalid matrix dimensions')
    if a.samples<10 or a.samples%10:p.error('--samples must be a positive multiple of 10')
    root=(a.out or Path.home()/('dooly-diagnostic-matrix-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))).resolve()
    root.mkdir(parents=True,exist_ok=False)
    write(root/'plan.json',dict(arguments=vars(a),repo=str(REPO),
        timer_processes=a.processes*len(a.warmups)*(2 if a.panel in ('timers','all') else
            1 if a.panel in ('attention','moe') else 0),
        note='No historical serving/campaign database writes; timers use the original profiler checkout.'))
    completed={}
    try:
        if a.panel in ('audit','all'):completed['audit']=audit(a.campaign,root)
        if a.panel in ('limits','all'):completed['limits']=limits(a,root)
        if a.panel in ('attention','moe','timers','all'):
            requested=a.panel;a.panel='both' if requested in ('timers','all') else requested
            completed['timers']=timers(a,root);a.panel=requested
        if a.panel in ('quant','all'):
            os.environ['DOOLY_DIAGNOSTIC_DECISION_PYTHON']=str(a.python_current)
            completed['quant']=quant(a,root)
        write(root/'report.json',dict(completed=True,panels=completed))
    except Exception as exc:
        import traceback
        write(root/'report.json',dict(completed=False,error=repr(exc),traceback=traceback.format_exc(),panels=completed))
        print('FAIL:',exc,'\nReport:',root/'report.json',flush=True)
        raise SystemExit(1)
    print('COMPLETE:',root/'report.json',flush=True)


if __name__=='__main__':main()

