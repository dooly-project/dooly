"""Controlled released-settings rerun, with unchanged workload and saved models."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from doolyprof.tests.sim_attention_ab_common import write
from doolyprof.tests.sim_paper_baseline import settings


def prepare(source,root):
    if source.resolve()==root.resolve() or any(root.iterdir()):
        raise ValueError('Use a new, empty output directory to preserve earlier evidence')
    required=['workload.json','runtime.json','actual.json','current.db','cache-cpu-enabled-fast']
    for name in required:
        if not (source/name).exists():raise FileNotFoundError(source/name)
    write(root/'experiment-overrides.json',dict(load_format='dummy',async_scheduling=False))
    previous=json.loads((source/'runtime.json').read_text())
    expected=dict(previous['settings']);expected.update(load_format='dummy',async_scheduling=False)
    if settings(root)!=expected:raise ValueError('Additional engine settings differ from source')
    payload=(source/'workload.json').read_bytes()
    (root/'workload.json').write_bytes(payload)
    write(root/'experiment.json',dict(source=str(source.resolve()),changes=dict(load_format='dummy',async_scheduling=False),
        workload_sha256=hashlib.sha256(payload).hexdigest(),reuse_trained_models=True,
        cache=str(source/'cache-cpu-enabled-fast'),database=str(source/'current.db'),
        cpu_accounting='unchanged native measured input/output',reference_repetitions=3,
        interpretation='Released-code settings check; exact published workload unavailable'))


def run(source,root,override_busy_gpus=False):
    prepare(source,root)
    progress=root/'queue-progress.json'
    if override_busy_gpus:
        snapshot=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],check=True,text=True,capture_output=True).stdout.strip()
        manifest=json.loads((root/'experiment.json').read_text())
        manifest.update(idle_check_overridden=True,foreign_gpu_processes_at_start=snapshot.splitlines(),
                        timing_contention_possible=True)
        write(root/'experiment.json',manifest)
    # Any foreign CUDA process can resume mid-measurement, even when currently idle.
    # Require both physical GPUs to have no compute processes before TP2 timing.
    clear_since=None
    while not override_busy_gpus:
        state=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],
                             check=True,text=True,capture_output=True).stdout.strip()
        if state:clear_since=None
        elif clear_since is None:clear_since=time.monotonic()
        write(progress,dict(stage='waiting for both GPUs' if state else 'checking idle GPUs',
                            active_processes=state.splitlines(),updated_unix=time.time()))
        if clear_since is not None and time.monotonic()-clear_since>=30:break
        time.sleep(10)
    stages=[('actual vLLM reference','sim_paper_baseline.py',['reference','--out',str(root)]),
            ('DoolySim prediction','sim_paper_predict.py',['--out',str(root),'--reuse-from',str(source)])]
    for label,script,args in stages:
        write(progress,dict(stage=label,updated_unix=time.time()))
        with (root/(script+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-u',str(Path(__file__).parent/script),*args],
                           cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True)
        if script=='sim_paper_baseline.py':
            old=json.loads((source/'runtime.json').read_text());new=json.loads((root/'runtime.json').read_text())
            for key in ('num_blocks','block_size'):
                if old[key]!=new[key]:raise RuntimeError('Cache geometry changed: '+key)
            if new['async_scheduling'] is not False:raise RuntimeError('Async scheduling was not disabled')
    write(progress,dict(stage='complete',result='simulation-cpu-enabled.json',updated_unix=time.time()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--status',action='store_true')
    p.add_argument('--override-busy-gpus',action='store_true',help='Start immediately and record possible GPU contention')
    a=p.parse_args()
    if a.status:
        print('Results:',a.out)
        for name in ('queue-progress.json','reference-progress.json','simulation-progress.json'):
            f=a.out/name
            if f.exists():
                try:
                    value=json.loads(f.read_text())
                    print(name.removesuffix('-progress.json')+':',value.get('stage'))
                    if value.get('active_processes'):print('Other GPU processes:',len(value['active_processes']))
                    for key in ('repeat','repeats','completed','requests','elapsed_s','steps','result'):
                        if key in value:print(' ',key+':',value[key])
                    if value.get('error'):print(value['error'][-1500:])
                except json.JSONDecodeError:print(name+': updating')
        return
    if a.source is None:p.error('--source is required to run')
    a.out.mkdir(parents=True,exist_ok=True)
    try:run(a.source,a.out,a.override_busy_gpus)
    except BaseException:
        import traceback
        write(a.out/'queue-progress.json',dict(stage='failed',error=traceback.format_exc()));raise


if __name__=='__main__':main()
