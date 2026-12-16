"""Two-GPU MoE replay matrix; one isolated process per GPU at a time."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import traceback

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from doolyprof.tests.pr_attention_matrix import run_gpu_queue, source_digest, write
from doolyprof.tests.moe_replay_probe import REVISIONS

DEFAULT_MODELS = ['allenai/OLMoE-1B-7B-0924', 'Qwen/Qwen1.5-MoE-A2.7B']


def expected_blocks(tokens, blocks, methods, batches, gaps):
    candidates = sum(len(batches) if m == 'graph' else 1 for m in methods)
    return len(tokens) * 2 * 3 * 2 * blocks * len(gaps) * candidates


def summarize(rows):
    groups = defaultdict(list)
    keys = ('model', 'dtype', 'physical_gpu', 'tokens', 'mode', 'pattern', 'gap_us',
            'warmup', 'method', 'graph_batch')
    for row in rows: groups[tuple(row[k] for k in keys)].append(row)
    return [dict(condition=dict(zip(keys, key)), blocks=len(values),
                 processes=len({r['process'] for r in values}),
                 median_us=statistics.median(r['measured_us'] for r in values),
                 min_us=min(r['measured_us'] for r in values), max_us=max(r['measured_us'] for r in values),
                 median_graph_relative_error=statistics.median(r['graph_relative_error'] for r in values),
                 median_eager_relative_error=statistics.median(r['eager_event_relative_error'] for r in values))
            for key, values in sorted(groups.items())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    p.add_argument('--processes', type=int, default=6, help='Total independent repeats per model/dtype')
    p.add_argument('--models', nargs='+', default=DEFAULT_MODELS)
    p.add_argument('--dtypes', nargs='+', choices=['bfloat16', 'float16'], default=['bfloat16', 'float16'])
    p.add_argument('--tokens', type=int, nargs='+', default=[1, 8, 128, 512])
    p.add_argument('--blocks', type=int, default=3)
    p.add_argument('--graph-batches', type=int, nargs='+', default=[1, 10, 100])
    p.add_argument('--methods', nargs='+', choices=['graph', 'event', 'busy'], default=['graph', 'event'])
    p.add_argument('--gap-us', type=int, nargs='+', default=[0])
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if min(a.tokens+a.graph_batches+[a.blocks,a.processes]) < 1 or min(a.gap_us+a.gpus) < 0:
        p.error('Invalid matrix dimension')
    for values in (a.gpus,a.tokens,a.models,a.dtypes,a.graph_batches,a.methods,a.gap_us):
        if len(values)!=len(set(values)):p.error('Duplicate matrix dimensions')
    from doolyprof.tests.diagnostic_matrix import require_idle, gpu_snapshot, run_child
    root = (a.out or Path.home()/('dooly-moe-replay-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))).resolve()
    root.mkdir(parents=True, exist_ok=False)
    total_jobs = len(a.models)*len(a.dtypes)*a.processes
    per_job = expected_blocks(a.tokens,a.blocks,a.methods,a.graph_batches,a.gap_us)
    write(root/'plan.json',dict(arguments=vars(a),source_digest=source_digest(),gpu_jobs=total_jobs,
        timing_blocks=total_jobs*per_job,correctness_checks_per_process=len(a.tokens)*2*len(REVISIONS),
        scope='Actual loaded single-GPU unquantized MoE layer; no EP, quantized experts or full-model claims.'))
    tasks, lock, cancel = {}, threading.RLock(), threading.Event()
    def report():
        with lock:write(root/'report.json',dict(collection_complete=False,tasks=tasks))
    def run(label, command, gpu_id=None):
        logs=root/('logs-'+label);logs.mkdir()
        output=root/label
        command=[str(output) if x=='{OUT}' else str(x) for x in command]
        if gpu_id is not None:command[command.index('--gpu')+1]=str(gpu_id)
        with lock:tasks[label]=dict(status='running',passed=False,command=command,output=str(output),physical_gpu=gpu_id)
        report();print('Running',label,'on GPU '+str(gpu_id) if gpu_id is not None else '(CPU)',flush=True)
        try:
            if gpu_id is not None:write(logs/'gpu-before.json',dict(snapshot=require_idle(gpu_id)))
            env=dict(os.environ,VLLM_ENABLE_V1_MULTIPROCESSING='0');env.pop('PYTHONPATH',None)
            run_child(command,env,logs,REPO,timeout_seconds=43200,cancel_event=cancel)
            if gpu_id is not None:
                result=json.loads((output/'report.json').read_text())
                if (result.get('passed') is not True
                        or len(result.get('correctness_checks',[]))!=len(a.tokens)*2*len(REVISIONS)
                        or not all(c.get('passed') is True for c in result['correctness_checks'])):
                    raise RuntimeError('Missing MoE correctness acceptance')
                expected=0 if '--canary' in command else per_job
                if result.get('timing_blocks')!=expected:raise RuntimeError('Incomplete MoE timing collection')
                write(logs/'gpu-after.json',dict(snapshot=gpu_snapshot(gpu_id)))
            with lock:tasks[label].update(status='passed',passed=True)
        except Exception:
            with lock:tasks[label].update(status='failed',passed=False,error=traceback.format_exc())
        finally:report()
    py=sys.executable
    run('cpu',[py,'-m','pytest',str(Path(__file__).with_name('moe_routing_test.py')),
               str(Path(__file__).with_name('moe_replay_test.py')),'-q'])
    cells=list(itertools.product(a.models,a.dtypes))
    def command(model,dtype,process,canary=False):
        cmd=[py,Path(__file__).with_name('moe_replay_probe.py'),'--model',model,'--dtype',dtype,
             '--gpu',0,'--process',process,'--tokens',*a.tokens,'--blocks',a.blocks,
             '--graph-batches',*a.graph_batches,'--methods',*a.methods,'--gap-us',*a.gap_us,'--out','{OUT}']
        return cmd+(['--canary'] if canary else [])
    run_gpu_queue([('canary-'+str(i),command(m,d,i,True),a.gpus[i%len(a.gpus)])
                   for i,(m,d) in enumerate(cells)],a.gpus,run,cancel)
    jobs=[]
    for i,(m,d) in enumerate(cells):
        for process in range(a.processes):
            label=f'moe-{i}-{process}'
            if tasks['canary-'+str(i)]['passed']:
                jobs.append((label,command(m,d,process),a.gpus[process%len(a.gpus)]))
            else:
                tasks[label]=dict(status='blocked',passed=False,error='This model/dtype MoE canary failed')
    run_gpu_queue(jobs,a.gpus,run,cancel)
    rows=[]
    for file in root.glob('moe-*/timings.jsonl'):
        rows.extend(json.loads(line) for line in file.read_text().splitlines())
    write(root/'moe-summary.json',summarize(rows))
    passed=all(t['passed'] for t in tasks.values()) and len(rows)==total_jobs*per_job
    write(root/'report.json',dict(collection_complete=True,passed=passed,tasks=tasks,
        timing_blocks=len(rows),expected_timing_blocks=total_jobs*per_job,production_timer_approved=False,
        scope='Fixed-shape, dynamically changed routing values; independent single-GPU jobs. No expert parallelism.'))
    print('Report:',root/'report.json',flush=True)
    print('MoE timings:',root/'moe-summary.json',flush=True)
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
