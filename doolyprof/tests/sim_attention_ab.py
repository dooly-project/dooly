"""Controlled DoolySim A/B: change only Attention latencies, score against actual vLLM.

Independent single-GPU experiments run concurrently. All data is private to a
new output directory. No existing database, serving timer, or cache is changed.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import traceback

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from doolyprof.tests.sim_attention_ab_common import (write,audit_db,make_graph_db,assert_attention_only,
    assert_cache_only,compare,compare_practice,workloads)
from doolyprof.tests.pr_attention_matrix import run_gpu_queue


def identity():
    digest=hashlib.sha256()
    for folder in ('doolyprof','doolysim'):
        for p in sorted((REPO/folder).rglob('*.py')):
            digest.update(str(p.relative_to(REPO)).encode());digest.update(p.read_bytes())
    return digest.hexdigest()


def child(command,env,folder,cancel=None):
    from doolyprof.tests.diagnostic_matrix import run_child
    folder.mkdir(parents=True,exist_ok=False)
    run_child(list(map(str,command)),env,folder,REPO,timeout_seconds=86400,cancel_event=cancel)


def run_case(config):
    from doolyprof.tests.diagnostic_matrix import require_idle
    c=json.loads(Path(config).read_text());out=Path(c['out']);py=sys.executable
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(c['gpu']),CUDA_DEVICE_ORDER='PCI_BUS_ID',
             VLLM_ENABLE_V1_MULTIPROCESSING='0',TOKENIZERS_PARALLELISM='false',
             VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=str(1024**3))
    for key in ('DOOLY_DIAGNOSTIC_CONFIG','DOOLY_ATTENTION_AB_CONFIG','PYTHONPATH',
                'VLLM_FAKE_TP','VLLM_FAKE_DP','VLLM_FAKE_EP','DOOLY_DEVICE','DOOLY_ENGINE','DOOLY_EXECUTION_FINGERPRINT','DOOLY_ROPE_THETA_REUSE'):
        env.pop(key,None)
    try:
        write(out/'status.json',dict(stage='profiling',passed=False))
        profile=out/'profile'
        reuse=c.get('reuse_profile')
        if reuse:
            import sqlite3
            prior=Path(reuse['output'])
            shutil.copytree(prior/'profile',profile)
            with sqlite3.connect(prior/'current.db') as source,sqlite3.connect(out/'current.db') as target:
                source.backup(target)
            write(out/'profile-reuse.json',reuse)
        else:
            write(out/'gpu-before-profile.json',dict(snapshot=require_idle(c['gpu'])))
            profile.mkdir()
        hook=dict(c,out=str(profile),repo=str(REPO));hookfile=out/'hook-config.json';write(hookfile,hook)
        profile_env=dict(env,DOOLY_ATTENTION_AB_CONFIG=str(hookfile),
                         PYTHONPATH=str(REPO/'doolyprof/tests/sim_ab_bootstrap'))
        cmd=[py,'-m','doolyprof.cli','run','--model',c['model'],'--out',str(profile),
             '--db',str(out/'current.db'),'--attention-backend',c['backend'],'--dtype','bfloat16',
             '--tp','1','--max-batch-size',str(c['profile_num_seqs']),'--max-seq-len',str(c['profile_context']),
             '--max-num-batched-tokens',str(c['token_budget']),'--gpu-memory-cap','.8',
             '--tracer-args=--batch-size 3 --max-model-len '+str(c['profile_context'])]
        if c['backend']=='FLASH_ATTN':cmd += ['--flash-attn-version','2']
        if not reuse:child(cmd,profile_env,out/'logs-profile')
        if (profile/'attention-pair-failures.jsonl').exists():raise RuntimeError('Paired Attention failures recorded')
        inventory=audit_db(out/'current.db')
        intervention=make_graph_db(out/'current.db',out/'graph.db',profile/'attention-pairs.jsonl')
        if intervention['changed_attention_rows']==0:raise RuntimeError('No Attention timing contrast')
        write(out/'database-audit.json',dict(inventory=inventory,intervention=intervention))
        write(out/'workloads.json',workloads(c['requests'],42))
        worker=REPO/'doolyprof/tests/sim_attention_ab_worker.py'
        # Measure first, before training, so an incompatible actual runtime blocks long training.
        write(out/'status.json',dict(stage='actual-vllm',passed=False))
        write(out/'gpu-before-actual.json',dict(snapshot=require_idle(c['gpu'])))
        child([py,worker,'actual','--config',config],env,out/'logs-actual')
        runtime=json.loads((out/'actual-runtime.json').read_text())
        import sqlite3
        with sqlite3.connect(out/'current.db') as db:
            labels=db.execute('SELECT DISTINCT device,engine FROM results').fetchall()
        if labels!=[(runtime['device'],'vllm-'+runtime['vllm'])]:
            raise RuntimeError('Actual and profiling GPU/engine labels differ: '+str(labels))
        write(out/'status.json',dict(stage='emulator-preflight',passed=False))
        child([py,worker,'preflight','--config',config],env,out/'logs-emulator-preflight')
        for arm in ('current','graph'):
            write(out/'status.json',dict(stage='train-'+arm,passed=False))
            if arm=='graph':
                shutil.copytree(out/'cache-current',out/'cache-graph')
                for p in (out/'cache-graph').rglob('Attention_*'):
                    if p.is_file():p.unlink()
            child([py,worker,'train','--config',config,'--arm',arm],env,out/('logs-train-'+arm))
        cache_audit=assert_cache_only(out/'cache-current',out/'cache-graph')
        for arm in ('current','graph'):
            write(out/'status.json',dict(stage='simulate-'+arm,passed=False))
            child([py,worker,'simulate','--config',config,'--arm',arm],env,out/('logs-simulate-'+arm))
        assert_attention_only(out/'current.db',out/'graph.db')
        assert_cache_only(out/'cache-current',out/'cache-graph')
        configs=[json.loads((out/('simulation-config-'+arm+'.json')).read_text()) for arm in ('current','graph')]
        if configs[0]!=configs[1]:raise RuntimeError('Simulation settings differ between arms')
        results=compare(json.loads((out/'actual.json').read_text()),
                        json.loads((out/'predictions-current.json').read_text()),
                        json.loads((out/'predictions-graph.json').read_text()))
        practice=compare_practice(json.loads((out/'actual-practice.json').read_text()),
            json.loads((out/'practice-predictions-current.json').read_text()),
            json.loads((out/'practice-predictions-graph.json').read_text()))
        write(out/'comparison.json',dict(model=c['model'],backend=c['backend'],physical_gpu=c['gpu'],
            serving_mode=c['serving_mode'],training_grid=c['training_grid'],workloads=results,practice_runs=practice,
            database_audit=intervention,cache_audit=cache_audit,
            interpretation='Smaller prediction is not a win; compare errors against measured vLLM per workload/metric.'))
        write(out/'report.json',dict(passed=True,source_digest=c['source_digest'],config=c,
            attention_only=True,workloads=len(results),production_timer_approved=False))
        write(out/'status.json',dict(stage='complete',passed=True))
    except BaseException:
        write(out/'report.json',dict(passed=False,source_digest=c['source_digest'],config=c,error=traceback.format_exc()))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus',type=int,nargs='+',default=[0,1])
    p.add_argument('--models',nargs='+',choices=['Qwen/Qwen2.5-0.5B-Instruct','Qwen/Qwen2.5-7B-Instruct'],
                   default=['Qwen/Qwen2.5-0.5B-Instruct'])
    p.add_argument('--backends',nargs='+',choices=['FLASH_ATTN','FLASHINFER'],default=['FLASH_ATTN','FLASHINFER'])
    p.add_argument('--serving-modes',nargs='+',choices=['graph','eager'],default=['graph'])
    p.add_argument('--requests',type=int,default=16)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--training-grid',choices=['compact','production'],default='production',
                   help='Shared estimator grid in both arms; production uses the full existing estimator defaults')
    p.add_argument('--load-format',choices=['auto','dummy'],default='auto',help='Real vLLM weights; default actual checkpoints')
    p.add_argument('--out',type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--resume-latest',action='store_true')
    p.add_argument('--reuse-profile-results',type=Path,help='Retain completed paired profiles from a prior collection')
    p.add_argument('--reuse-profile-revision',help='Git revision matching the prior collection source digest')
    p.add_argument('--status',action='store_true',help='Show the latest comparison without starting work')
    p.add_argument('--case-config',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.case_config:
        import signal
        def terminate(*_):raise KeyboardInterrupt('Experiment cancelled')
        signal.signal(signal.SIGTERM,terminate)
        run_case(str(a.case_config));return
    if a.status:
        from doolyprof.tests.pack_diagnostics import latest_run
        root=latest_run('dooly-sim-attention-')
        report=json.loads((root/'report.json').read_text());print('Results:',root)
        print('Complete:',report['collection_complete'],'Passed:',report['passed'])
        for label,task in report['tasks'].items():
            stage=Path(task.get('output',''))/'status.json'
            state=json.loads(stage.read_text()).get('stage') if stage.is_file() else task['status']
            print(label,task['status'],state,task.get('config',{}).get('gpu'))
        return
    if a.resume_latest:
        if a.resume or a.out:p.error('--resume-latest cannot be combined with --out/--resume')
        from doolyprof.tests.pack_diagnostics import latest_run
        a.resume=latest_run('dooly-sim-attention-')
    if bool(a.reuse_profile_results)!=bool(a.reuse_profile_revision):
        p.error('Profile reuse requires both --reuse-profile-results and --reuse-profile-revision')
    profiles=[]
    if a.reuse_profile_results:
        from doolyprof.tests.sim_attention_ab_reuse import validated_profiles
        profiles=validated_profiles(REPO,a.reuse_profile_results,a.reuse_profile_revision)
    if min(a.gpus)<0 or a.requests<2 or a.repeats<1 or (a.out and a.resume):p.error('Invalid dimensions/output options')
    for xs in (a.gpus,a.models,a.backends,a.serving_modes):
        if len(xs)!=len(set(xs)):p.error('Duplicate matrix dimensions')
    # Fail before GPU work if simulator dependencies are absent; do not upgrade the CUDA stack.
    import importlib.util
    for module in ('numpy','pandas','sklearn','attr','vllm','torch'):
        if importlib.util.find_spec(module) is None:raise RuntimeError('Missing dependency: '+module+'; install requirements-sim-test.txt')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    root=(a.resume or a.out or Path.home()/('dooly-sim-attention-'+stamp)).resolve()
    params={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()
            if k not in ('out','resume','case_config','resume_latest','status')}
    source=identity();tasks={}
    if a.resume:
        prior=json.loads((root/'plan.json').read_text())
        if prior['arguments']!=params or prior['source_digest']!=source:raise RuntimeError('Resume source/settings differ')
        tasks=json.loads((root/'report.json').read_text())['tasks']
    else:
        root.mkdir(parents=True,exist_ok=False)
        write(root/'plan.json',dict(arguments=params,source_digest=source,
            common_settings=dict(dtype='bfloat16',tp=1,max_num_seqs=4,token_budget=512,profile_context=4096,
                                 live_context=2048,trace_num_seqs=32,profile_num_seqs=8,kv_bytes=2*1024**3,cpu_overhead_policy='fixed zero'),
            scope='Full DoolySim serving predictions vs actual in-process vLLM. Only Attention DB/cache values differ.'))
    print('Results:',root,flush=True)
    lock=threading.RLock();cancel=threading.Event()
    py=sys.executable
    def report(final=False):
        with lock:
            write(root/'report.json',dict(collection_complete=final,passed=final and all(t['passed'] for t in tasks.values()),
                                         tasks=tasks,source_digest=source,production_timer_approved=False))
    cells=list(itertools.product(a.models,a.backends,a.serving_modes,a.gpus))
    by_label={}
    for i,(model,backend,mode,gpu) in enumerate(cells):
        label='case-'+str(i)
        by_label[label]=dict(model=model,backend=backend,serving_mode=mode,gpu=gpu,requests=a.requests,
            repeats=a.repeats,training_grid=a.training_grid,load_format=a.load_format,source_digest=source,
            live_context=2048,profile_context=4096,max_num_seqs=4,trace_num_seqs=32,profile_num_seqs=8,token_budget=512,kv_bytes=2*1024**3)
        from doolyprof.tests.sim_attention_ab_reuse import compatible_profile
        matches=[p for p in profiles if compatible_profile(p['config'],by_label[label])]
        if matches:by_label[label]['reuse_profile']=matches[0]
    def run(label,unused,gpu_id):
        previous=tasks.get(label)
        if previous and previous.get('passed'):
            r=json.loads((Path(previous['output'])/'report.json').read_text())
            if r.get('passed') and r.get('source_digest')==source:
                print('Keeping completed',label,flush=True);return
        output=root/label/('attempt-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f'))
        output.mkdir(parents=True)
        cfg=dict(by_label[label],out=str(output));config=output/'config.json';write(config,cfg)
        with lock:tasks[label]=dict(passed=False,status='running',output=str(output),config=cfg)
        report();print('Running',label,cfg['model'],cfg['backend'],cfg['serving_mode'],'on GPU',gpu_id,flush=True)
        try:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu_id),CUDA_DEVICE_ORDER='PCI_BUS_ID')
            child([py,Path(__file__).resolve(),'--case-config',config],env,output/'logs-case',cancel)
            result=json.loads((output/'report.json').read_text())
            if result.get('passed') is not True:raise RuntimeError('Case lacks an acceptance pass')
            with lock:tasks[label].update(passed=True,status='passed')
        except Exception:
            with lock:tasks[label].update(status='failed',error=traceback.format_exc())
            print('Failed',label,'— see',output/'report.json',flush=True)
        finally:report()
    # Exercise the full pipeline on the smaller model before starting expensive larger cases.
    canaries={}
    first=a.models[0]
    for backend in a.backends:
        for mode in a.serving_modes:
            label=next(k for k,c in by_label.items() if c['model']==first and c['backend']==backend and c['serving_mode']==mode)
            canaries[(backend,mode)]=label
    # Spread canary assignments over GPUs as well; don't pin every canary to GPU 0.
    first_jobs=[]
    for i,(key,label) in enumerate(list(canaries.items())):
        gpu=a.gpus[i%len(a.gpus)]
        label=next(k for k,c in by_label.items() if c['model']==first and c['backend']==key[0]
                   and c['serving_mode']==key[1] and c['gpu']==gpu)
        canaries[key]=label;first_jobs.append((label,[],gpu))
    run_gpu_queue(first_jobs,a.gpus,run,cancel)
    rest=[]
    for label,c in by_label.items():
        if label in canaries.values():continue
        if tasks[canaries[(c['backend'],c['serving_mode'])]]['passed']:rest.append((label,[],c['gpu']))
        else:
            tasks[label]=dict(passed=False,status='blocked',config=c,error='Matching backend/mode full-pipeline canary failed')
    report();run_gpu_queue(rest,a.gpus,run,cancel)
    results=[]
    for task in tasks.values():
        if task['passed']:
            results.append(json.loads((Path(task['output'])/'comparison.json').read_text()))
    write(root/'comparison-summary.json',results)
    report(True)
    print('Report:',root/'report.json',flush=True)
    print('Comparison:',root/'comparison-summary.json',flush=True)
    if not all(t['passed'] for t in tasks.values()):raise SystemExit(1)


if __name__=='__main__':main()
