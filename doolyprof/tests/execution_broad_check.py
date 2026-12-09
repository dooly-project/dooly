"""Cross-process CUDA noninterference matrix. No model or existing DB required.

Seven ops x two dtypes x three token counts x two layouts x four variants x
three fresh processes = 1008 retained GPU traces. Tests scheduling, not timing
equivalence or completed native profiling. Native integration is separate.
"""
import argparse
from contextlib import redirect_stdout
from collections import defaultdict
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
OPS = ('linear', 'layer_norm', 'silu', 'softmax', 'sum', 'cat', 'gather')
DTYPES = ('bfloat16', 'float32')
TOKENS = (1, 32, 512)
LAYOUTS = ('contiguous', 'strided')
VARIANTS = ('baseline', 'outside_noise', 'extra_copy', 'extra_cast')


def wait_for_idle(gpu, check, pause=time.sleep, attempts=5):
    """Allow recent utilization to settle; never relax the GPU acceptance rule."""
    for attempt in range(attempts):
        available = check()
        if available is not None and gpu in available[0]:
            return
        reason = available[1].get(gpu, '') if available is not None else ''
        if not reason.startswith('running kernels') or attempt == attempts-1:
            raise RuntimeError(f'Need an idle GPU for reproducibility; availability: {available}')
        pause(1)


def prepare_output(out):
    # A previous preflight failure created an empty folder in older versions.
    # Accept that empty folder, but never overwrite partial GPU evidence.
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('Output already contains evidence: '+str(out))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def worker(out, repeat):
    import torch
    import torch.nn.functional as F
    from doolyprof.profiler.execution import from_chrome_trace
    from doolyprof.profiler.parser import HierarchicalTraceParser
    from doolyprof.profiler.execution import describe_execution
    torch.manual_seed(42 + repeat)  # Different values/allocations across processes.
    os.environ['DOOLY_EXECUTION_FINGERPRINT'] = '1'
    rows = []
    for op, dtype_name, tokens, layout in itertools.product(OPS, DTYPES, TOKENS, LAYOUTS):
        marker = (f'MODULE: BroadProbe IN:[[NUM_TOKS({tokens}), MODEL_CONFIG(128)]] '
                  f'DTYPES:[torch.{dtype_name}]')
        dtype = getattr(torch, dtype_name)
        storage = torch.randn(tokens, 256 if layout == 'strided' else 128,
                              device='cuda', dtype=dtype)
        x = storage[:, ::2] if layout == 'strided' else storage
        w = torch.randn(128, 128, device='cuda', dtype=dtype)
        index = torch.arange(128, device='cuda').expand(tokens, -1)
        functions = dict(linear=lambda z: F.linear(z, w),
                         layer_norm=lambda z: F.layer_norm(z, (128,)),
                         silu=F.silu, softmax=lambda z: torch.softmax(z, -1),
                         sum=lambda z: z.sum(-1), cat=lambda z: torch.cat((z, z), -1),
                         gather=lambda z: torch.gather(z, 1, index))
        fn = functions[op]
        for variant in VARIANTS:
            key = f'{op}-{dtype_name}-t{tokens}-{layout}-{variant}-r{repeat}'
            row = dict(key=key, op=op, dtype=dtype_name, tokens=tokens,
                       layout=layout, variant=variant, repeat=repeat, pass_=False,
                       torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
            try:
                def call():
                    if variant == 'extra_copy':
                        # Keep shape/stride and values; include copy in timed scope.
                        z = torch.empty_strided(x.shape, x.stride(), dtype=dtype, device='cuda')
                        z.copy_(x)
                    elif variant == 'extra_cast':
                        z = x.to(torch.float64).to(dtype)
                    else:
                        z = x
                    return fn(z)
                probe = dict(shape=list(x.shape), stride=list(x.stride()), dtype=str(dtype))
                with torch.inference_mode():
                    expected = fn(x)
                    before = x.clone()
                    for _ in range(15):
                        call()
                    torch.cuda.synchronize()
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
                        if variant == 'outside_noise':
                            x.clone().add_(1)
                        with torch.profiler.record_function(marker):
                            actual = call()
                        if variant == 'outside_noise':
                            x.clone().mul_(2)
                        torch.cuda.synchronize()
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(x, before, rtol=0, atol=0)
                tracefile = out / (key + '.trace.json')
                prof.export_chrome_trace(str(tracefile))
                trace = json.loads(tracefile.read_text())
                offline = from_chrome_trace(trace, marker, probe)
                # Independently exercise the production parser's External-id
                # attribution, not just the offline helper used in older panels.
                parser = HierarchicalTraceParser(events=trace['traceEvents'])
                parser.parse_from_events()
                anchors = [m for m in parser.modules if m.name == 'BroadProbe']
                if len(anchors) != 1:
                    raise AssertionError(f'Expected one production anchor, got {len(anchors)}')
                native = describe_execution(anchors[0], probe)
                if native != offline:
                    raise AssertionError('Production/offline device attribution disagrees')
                row.update(pass_=True, record=native)
            except Exception:
                row['error'] = traceback.format_exc()
            rows.append(row)
    write(out / f'worker-{repeat}.json', rows)
    if not all(r['pass_'] for r in rows):
        raise SystemExit(1)


def analyze(out, repeats):
    from doolyprof.tests.execution_matrix import reuse_count
    checks, groups = [], defaultdict(list)
    rows = []
    for repeat in range(repeats):
        file = out / f'worker-{repeat}.json'
        if not file.exists():
            checks.append(dict(name=f'worker {repeat} complete', passed=False))
            continue
        rows.extend(json.loads(file.read_text()))
    expected = len(OPS)*len(DTYPES)*len(TOKENS)*len(LAYOUTS)*len(VARIANTS)*repeats
    checks.append(dict(name='all expected cases succeeded', passed=len(rows) == expected
                       and all(r['pass_'] for r in rows), expected=expected, actual=len(rows)))
    for row in rows:
        if row['pass_']:
            groups[(row['op'], row['dtype'], row['tokens'], row['layout'], row['variant'])].append(row)
    for key, values in groups.items():
        checks.append(dict(name=f'cross-process stability {key}', passed=
                           sorted(r['repeat'] for r in values) == list(range(repeats))
                           and len({r['record']['sha256'] for r in values}) == 1))
    for case in itertools.product(OPS, DTYPES, TOKENS, LAYOUTS):
        base = groups.get(case + ('baseline',), [])
        for variant in VARIANTS:
            values = groups.get(case + (variant,), [])
            expected_schedule = int(variant in ('extra_copy', 'extra_cast'))
            passed = bool(base and values)
            if passed:
                # Every process checked, with engine/device held fixed. Also
                # demonstrate that feature-off retains legacy reuse behavior.
                passed = all(reuse_count(base[0]['record'], r['record'], True) == expected_schedule
                             and reuse_count(base[0]['record'], r['record'], False) == 0
                             for r in values)
            checks.append(dict(name=f'DB gate {case}/{variant}', passed=passed,
                               expected_schedule=expected_schedule))
    complete_groups = len(OPS)*len(DTYPES)*len(TOKENS)*len(LAYOUTS)*len(VARIANTS)
    checks.append(dict(name='all expected groups present', passed=len(groups) == complete_groups))
    report = dict(passed=all(c['passed'] for c in checks), checks=checks,
                  failed_cases=[r for r in rows if not r['pass_']],
                  scope='Eager CUDA observed paths, production/offline attribution agreement, '
                        'numerical/input preservation and DB scheduling; no timing equivalence, '
                        'native profiling completion, compile/CUDAGraph or model coverage claim.')
    write(out / 'report.json', report)
    print(f"PASS={report['passed']} | {sum(c['passed'] for c in checks)}/{len(checks)} checks; "
          f"{len(rows)}/{expected} cases. Report: {out / 'report.json'}")
    return report['passed']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--out', type=Path)
    p.add_argument('--analyze-only', action='store_true')
    p.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.repeats < 2:
        p.error('Use at least two independent processes')
    out = a.out or Path.home() / ('dooly-broad-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
    if a.worker is not None:
        worker(out, a.worker)
        return
    if not a.analyze_only:
        from doolyprof.profiler.utils.gpu_memory import free_gpus
        wait_for_idle(a.gpu, free_gpus)
        prepare_output(out)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
        for repeat in range(a.repeats):
            print(f'Process {repeat+1}/{a.repeats}: 336 cases', flush=True)
            with (out / f'worker-{repeat}.log').open('w') as log:
                result = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                    '--worker', str(repeat), '--out', str(out)], env=env, stdout=log, stderr=log)
            if result.returncode:
                print(f'Worker {repeat} failed; details: {out / f"worker-{repeat}.log"}', flush=True)
    with (out / 'analysis.log').open('w') as log, redirect_stdout(log):
        passed = analyze(out, a.repeats)
    report = json.loads((out / 'report.json').read_text())
    print(f"PASS={passed} | {sum(c['passed'] for c in report['checks'])}/{len(report['checks'])} checks. "
          f"Report: {out / 'report.json'}")
    if not passed:
        for check in [c for c in report['checks'] if not c['passed']][:10]:
            print('FAIL:', check['name'])
        raise SystemExit(1)


if __name__ == '__main__':
    main()
