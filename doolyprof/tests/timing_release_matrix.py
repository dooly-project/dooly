"""Timing release gate: production timers, replay correctness and native reuse.

The candidate is TEST ONLY: graph-preferred, with fallback rejected. Production
timing defaults and execution fingerprints are never edited. Each policy uses
its own private database; this is not a production cache-format migration.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys
import traceback

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OPS = ('linear', 'layer_norm', 'silu', 'softmax', 'sum', 'cat', 'gather', 'copy', 'cast')
METHODS = ('busy', 'event', 'queued', 'graph')


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + '\n')


def cells():
    return itertools.product(OPS, ('bfloat16', 'float32'), (1, 128, 512),
                             ('contiguous', 'strided'), ('baseline', 'copy'))


def validate_samples(samples):
    if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise AssertionError('Empty, nonfinite or nonpositive timer samples')


def validate_completed(root, label, processes, blocks, samples):
    """Resume only independently validated successful artifacts, never a log line."""
    outputs = {'historical-and-vllm': 'diagnostic', 'broad-fingerprint': 'broad',
               'theta-native': 'theta'}
    folder = root / outputs.get(label, label)
    report = json.loads((folder/'report.json').read_text())
    if not any(report.get(key) is True for key in ('passed', 'pass', 'completed')):
        raise ValueError('Completed panel lacks a successful report: '+label)
    if label.startswith('raw-'):
        process = int(label.split('-')[1])
        if not 0 <= process < processes:
            raise ValueError('Resume process count differs from saved run')
        expected = {tuple(case)+(method, block) for case in cells()
                    for method in METHODS for block in range(blocks)}
        seen = set()
        for line in (folder/'timings.jsonl').read_text().splitlines():
            row = json.loads(line)
            key = tuple(row[k] for k in ('op','dtype','tokens','layout','variant','method','block'))
            if key not in expected or key in seen or row['process'] != process:
                raise ValueError('Duplicate or unexpected saved raw condition: '+label)
            validate_samples(row['samples_ms'])
            count = samples//10 if row['method']=='graph' else samples
            if len(row['samples_ms']) != count or row.get('replay_value_checks') != 3:
                raise ValueError('Saved sample/replay budget differs: '+label)
            seen.add(key)
        if seen != expected:
            raise ValueError('Incomplete saved raw panel: '+label)
        if report.get('conditions') != sum(1 for _ in cells()) or report.get('blocks') != len(expected):
            raise ValueError('Saved raw report disagrees with actual rows: '+label)


def raw_worker(a):
    import inspect
    import torch
    import torch.nn.functional as F
    from doolyprof.profiler.profiler import Profiler
    from doolyprof.profiler.execution import from_chrome_trace
    torch.manual_seed(100 + a.worker)
    torch.cuda.set_device(0)
    timer = object.__new__(Profiler)
    # Reject rather than silently relabel failed capture as graph timing.
    def reject_fallback(*args, **kwargs):
        raise RuntimeError('Graph capture fell back to ordinary events')
    timer._profile_standard = reject_fallback
    originals = {k: inspect.unwrap(getattr(Profiler, name)) for k, name in (
        ('busy', '_profile_gpu_busy'), ('event', '_profile_standard'),
        ('graph', '_profile_with_batched_cuda_graph'))}
    write(a.out/'runtime.json', dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
        source_sha256=hashlib.sha256(Path(inspect.getsourcefile(Profiler)).read_bytes()).hexdigest(),
        methods={k: inspect.getsource(v) for k, v in originals.items()}, fingerprint_enabled=True))
    rows = []
    for op, dtype_name, tokens, layout, variant in cells():
        dtype = getattr(torch, dtype_name)
        storage = torch.randn(tokens, 256 if layout == 'strided' else 128, device='cuda', dtype=dtype)
        x = storage[:, ::2] if layout == 'strided' else storage
        w = torch.randn(128, 128, device='cuda', dtype=dtype)
        index = torch.arange(128, device='cuda').expand(tokens, -1)
        functions = dict(linear=lambda z: F.linear(z, w), layer_norm=lambda z: F.layer_norm(z, (128,)),
            silu=F.silu, softmax=lambda z: torch.softmax(z, -1), sum=lambda z: z.sum(-1),
            cat=lambda z: torch.cat((z, z), -1), gather=lambda z: torch.gather(z, 1, index),
            copy=lambda z: z.clone(), cast=lambda z: z.to(torch.float64))
        fn = functions[op]
        def call():
            if variant == 'copy':
                z = torch.empty_strided(x.shape, x.stride(), device='cuda', dtype=dtype)
                z.copy_(x)
            else:
                z = x
            return fn(z)
        descriptor = dict(op=op, dtype=dtype_name, tokens=tokens, layout=layout,
                          variant=variant, stride=list(x.stride()))
        with torch.inference_mode():
            for _ in range(100):
                call()
            torch.cuda.synchronize()
            # Capture persistent outputs, then change values IN PLACE at the
            # same addresses. A replay that retains stale values must fail.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = call()
            for revision in range(3):
                x.copy_(torch.randn_like(x))
                expected = call().clone()
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(output, expected)
            del graph, output
            # Fingerprint is measured once for this callable, independently of
            # timer choice. It is not a fingerprint of captured graph replay.
            marker = 'RELEASE_MATRIX_PROBE'
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                with torch.profiler.record_function(marker):
                    call()
                torch.cuda.synchronize()
            tracepath = a.out/'probe.json'
            prof.export_chrome_trace(str(tracepath))
            fingerprint = from_chrome_trace(json.loads(tracepath.read_text()), marker, descriptor)
            with (a.out/'fingerprints.jsonl').open('a') as f:
                f.write(json.dumps(dict(condition=descriptor, record=fingerprint))+'\n')
            for block in range(a.blocks):
                offset = (a.worker + block) % len(METHODS)
                order = METHODS[offset:] + METHODS[:offset]
                for method in order:
                    if method == 'queued':
                        for _ in range(100):
                            call()
                        torch.cuda.synchronize()
                        starts = [torch.cuda.Event(enable_timing=True) for _ in range(a.samples)]
                        ends = [torch.cuda.Event(enable_timing=True) for _ in range(a.samples)]
                        for start, end in zip(starts, ends):
                            start.record(); call(); end.record()
                        torch.cuda.synchronize()
                        samples = [s.elapsed_time(e) for s, e in zip(starts, ends)]
                    elif method == 'graph':
                        samples = originals[method](timer, call, warmup_runs=100,
                            profile_runs=a.samples, iterations_per_graph=10)
                    else:
                        samples = originals[method](timer, call, warmup_runs=100, profile_runs=a.samples)
                    samples = list(map(float, samples))
                    validate_samples(samples)
                    row = dict(**descriptor, process=a.worker, block=block, method=method,
                        samples_ms=samples, median_us=statistics.median(samples)*1000,
                        fingerprint=fingerprint['sha256'], replay_value_checks=3,
                        operations_per_sample=10 if method == 'graph' else 1)
                    rows.append(row)
                    with (a.out/'timings.jsonl').open('a') as f:
                        f.write(json.dumps(row)+'\n')
        print('Completed', descriptor, flush=True)
    write(a.out/'report.json', dict(passed=True, blocks=len(rows), conditions=sum(1 for _ in cells()),
        scope='Controlled PyTorch callables; production timer functions; changed-input graph replay. '
              'Not stateful vLLM Attention/MoE replay correctness.'))


def native_after(a):
    """Use the native integration's real writer, not fabricated result rows."""
    from doolyprof.profiler.profiler import Profiler
    from doolyprof.tests import native_execution_integration as native
    graph = Profiler._profile_with_batched_cuda_graph
    def reject(*args, **kwargs):
        raise RuntimeError('Candidate graph policy attempted an event fallback')
    Profiler._profile_standard = reject
    Profiler._profile_gpu_busy = graph
    sys.argv = [str(Path(native.__file__)), '--gpu', str(a.gpu), '--trace', str(a.trace), '--out', str(a.out)]
    native.main()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--out', type=Path)
    p.add_argument('--resume', type=Path, help='Existing run; validate and skip completed panels')
    p.add_argument('--processes', type=int, default=3)
    p.add_argument('--blocks', type=int, default=3)
    p.add_argument('--samples', type=int, default=100)
    p.add_argument('--worker', type=int)
    p.add_argument('--native-after', action='store_true')
    p.add_argument('--trace', type=Path)
    a = p.parse_args()
    if a.resume and (a.out or a.worker is not None or a.native_after):
        p.error('--resume cannot be combined with --out or worker modes')
    if min(a.processes, a.blocks, a.samples) < 1 or a.samples % 10:
        p.error('Positive dimensions required; samples must be a multiple of 10')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu), DOOLY_EXECUTION_FINGERPRINT='1')
    if a.worker is not None:
        a.out.mkdir(parents=True, exist_ok=False)
        raw_worker(a)
        return
    if a.native_after:
        native_after(a)
        return
    from doolyprof.tests.diagnostic_matrix import require_idle, run_child, gpu_snapshot
    root = (a.resume or a.out or Path.home()/('dooly-release-matrix-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))).resolve()
    if not a.resume:
        root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    completed, failures = [], []
    if a.resume:
        previous = json.loads((root/'report.json').read_text())
        completed = list(previous['completed'])
        for label in completed:
            validate_completed(root, label, a.processes, a.blocks, a.samples)
        write(root/('prior-report-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')+'.json'), previous)
    else:
        write(root/'plan.json', dict(raw_conditions_per_process=sum(1 for _ in cells()),
        raw_timing_blocks=sum(1 for _ in cells())*4*a.blocks*a.processes,
        fingerprint_enabled_in_both=True, candidate='TEST ONLY graph preferred; fallback rejected',
        policy_storage='Separate private DBs. No production policy-key migration implemented.',
            warning='Collection success is not approval to switch production timers.'))
    def run(label, command):
        if label in completed:
            print('Reusing validated completed panel', label, flush=True)
            return True
        folder = root/('logs-'+label)
        if folder.exists():
            folder = root/('logs-'+label+'-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f'))
        folder.mkdir()
        print('Running', label, flush=True)
        try:
            before = require_idle(a.gpu)
            write(folder/'gpu-before.json', dict(snapshot=before))
            run_child(command, env, folder, REPO, timeout_seconds=43200)
            write(folder/'gpu-after.json', dict(snapshot=gpu_snapshot(a.gpu)))
            completed.append(label)
            return True
        except Exception:
            failures.append(dict(panel=label, error=traceback.format_exc()))
            return False
        finally:
            write(root/'report.json', dict(collection_complete=False, completed=completed, failures=failures))
    py, tests = sys.executable, REPO/'doolyprof/tests'
    for process in range(a.processes):
        run('raw-'+str(process), [py, str(Path(__file__)), '--worker', str(process), '--gpu', str(a.gpu),
            '--out', str(root/('raw-'+str(process))), '--blocks', str(a.blocks), '--samples', str(a.samples)])
    # Includes actual Attention/MoE callables at warmups 5/100, plus the old and
    # current quantized/dense guard and CPU-gap controls. Original job paths
    # remain read-only; the runner makes private profiler DBs.
    run('historical-and-vllm', [py, str(tests/'diagnostic_matrix.py'), 'all', '--gpu', str(a.gpu),
        '--out', str(root/'diagnostic')])
    before_ok = run('native-before', [py, str(tests/'native_execution_integration.py'),
        '--gpu', str(a.gpu), '--out', str(root/'native-before')])
    if before_ok:
        traces = list((root/'native-before/model-trace').glob('*_dooly_trace.json'))
        if len(traces) != 1:
            failures.append(dict(panel='native-after', error='Expected exactly one baseline trace'))
        else:
            run('native-after', [py, str(Path(__file__)), '--native-after', '--gpu', str(a.gpu),
                '--trace', str(traces[0]), '--out', str(root/'native-after')])
    run('broad-fingerprint', [py, str(tests/'execution_broad_check.py'), '--gpu', str(a.gpu),
        '--repeats', str(a.processes), '--out', str(root/'broad')])
    run('theta-native', [py, str(tests/'theta_reuse_integration.py'), '--gpu', str(a.gpu),
        '--out', str(root/'theta')])
    # Raw timing summaries keep independent processes and tails visible.
    groups = {}
    for file in root.glob('raw-*/timings.jsonl'):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            key = tuple(row[k] for k in ('op','dtype','tokens','layout','variant','method'))
            groups.setdefault(key, []).append(row)
    summaries = []
    expected_blocks = a.processes*a.blocks
    for key, rows in sorted(groups.items()):
        medians = [r['median_us'] for r in rows]
        identities = {(r['process'],r['block']) for r in rows}
        complete = len(rows)==expected_blocks and len(identities)==expected_blocks
        if not complete:
            failures.append(dict(panel='raw-summary', condition=key, error='Incomplete/duplicate blocks'))
        summaries.append(dict(condition=key, complete=complete, median_us=statistics.median(medians),
            min_block_us=min(medians), max_block_us=max(medians), blocks=len(rows)))
    if len(groups) != sum(1 for _ in cells())*4:
        failures.append(dict(panel='raw-summary', error='Missing condition groups'))
    write(root/'timing-summary.json', summaries)
    comparisons = []
    lookup = {tuple(row['condition']): row for row in summaries}
    for case in cells():
        graph = lookup.get(case+('graph',))
        if graph:
            comparisons.append(dict(condition=case, graph_us=graph['median_us'],
                other_to_graph_ratio={method: lookup[case+(method,)]['median_us']/graph['median_us']
                    for method in METHODS if method!='graph' and case+(method,) in lookup}))
    write(root/'method-comparisons.json', comparisons)
    report = dict(collection_complete=not failures, completed=completed, failures=failures,
        production_switch_approved=False,
        remaining_release_gates=['Stateful Attention/MoE graph replay equivalence with changed KV and routing',
            'Matched full-model prediction/serving validation',
            'Production measurement-policy cache compatibility and workload coverage'],
        interpretation='Compare method effects and process/block spread, not just pooled medians. '
            'Fingerprint checks protect observed execution, not CPU overhead, numerical correctness or timer-policy changes.')
    write(root/'report.json', report)
    print('Results:', root, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
