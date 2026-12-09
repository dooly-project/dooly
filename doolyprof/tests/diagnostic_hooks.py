"""Test-only hooks around actual Dooly callables and timer implementations.

Loaded only through diagnostic_bootstrap. Never changes serving source files.
"""
import functools
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

METHODS = ('busy', 'event', 'queued', 'graph')


def append(path, record):
    with Path(path).open('a') as f:
        f.write(json.dumps(record, default=str) + '\n')


def context():
    frame = inspect.currentframe().f_back
    try:
        for _ in range(30):
            if frame is None:
                break
            loc = frame.f_locals
            if 'workload_params' in loc and 'module' in loc:
                return dict(operation=loc['module'].operation_name,
                            signature=loc.get('sig_hash'), workload=dict(loc['workload_params']),
                            inputs=[dict(shape=list(x.shape), dtype=str(x.dtype),
                                         stride=list(x.stride())) if hasattr(x, 'shape') else str(x)
                                    for x in loc.get('inputs', [])])
            frame = frame.f_back
    finally:
        del frame
    raise RuntimeError('No exact production workload context; refusing an unlabelled timer result')


def patch_module(mod, cfg):
    import torch
    from doolyprof.profiler.input_generator import InputGenerator
    from doolyprof.profiler.utils.generate_batch import AttentionBatchConfig
    P = mod.Profiler
    if getattr(P, '_diagnostic_installed', False):
        return
    P._diagnostic_installed = True
    torch.manual_seed(cfg['seed'])
    originals = {key: inspect.unwrap(getattr(P, name)) for key, name in (
        ('busy', '_profile_gpu_busy'), ('event', '_profile_standard'),
        ('graph', '_profile_with_batched_cuda_graph'))}
    source = inspect.getsourcefile(originals['busy'])
    append(Path(cfg['out']) / 'source_identity.jsonl', dict(pid=os.getpid(), source=source,
        sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        methods={k: inspect.getsource(v) for k, v in originals.items()}))
    prepare = InputGenerator.prepare_inputs

    @functools.wraps(prepare)
    def fixed_inputs(self, mode, *args, **kwargs):
        if cfg['panel'] == 'attention' and self.module.operation_name == 'Attention':
            return [AttentionBatchConfig(t, 0, 1, True) for t in cfg['tokens']]
        if cfg['panel'] == 'moe' and self.module.operation_name == 'MoERunner':
            # Natural routing of the existing dummy-weight layer. This panel
            # deliberately has no activated_experts intervention.
            return [dict(num_tokens=t, num_requests=1) for t in cfg['tokens']]
        return prepare(self, mode, *args, **kwargs)
    InputGenerator.prepare_inputs = fixed_inputs
    profile = P.profile

    @functools.wraps(profile)
    def only_target(self, models):
        wanted = 'Attention' if cfg['panel'] == 'attention' else 'MoERunner'
        count = 0
        for model in models:
            entries = [r for r in model.to_profile_resolved if r[0].operation_name == wanted]
            if len(entries) != 1:
                raise RuntimeError(f'Need exactly one resolved {wanted} signature, got {len(entries)}')
            model.to_profile_resolved = entries
            model.to_profile = [r[0] for r in entries]
            count += len(entries)
        if count != 1:
            raise RuntimeError('Need one model/target in each diagnostic process')
        return profile(self, models)
    P.profile = only_target

    def queued(self, run_fn, warmup_runs, profile_runs):
        for _ in range(warmup_runs):
            run_fn()
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(profile_runs)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(profile_runs)]
        for a, b in zip(starts, ends):
            a.record(); run_fn(); b.record()
        torch.cuda.synchronize()
        return [a.elapsed_time(b) for a, b in zip(starts, ends)]

    def invoke(self, label, run_fn, warmup, samples):
        self._diagnostic_fallback = []
        self._diagnostic_inside = True
        try:
            if label == 'queued':
                result = queued(self, run_fn, warmup, samples)
            elif label == 'graph':
                # Preserve the campaign's profile_runs budget. Graph replay
                # returns budget/10 normalized batch samples, while eager
                # methods return budget single-call samples. Record both.
                result = originals[label](self, run_fn, warmup_runs=warmup,
                    profile_runs=samples, iterations_per_graph=10)
            else:
                result = originals[label](self, run_fn, warmup_runs=warmup, profile_runs=samples)
            return [float(x) for x in result], list(self._diagnostic_fallback)
        finally:
            self._diagnostic_inside = False

    def probe(run_fn, ctx):
        # Instrument only AFTER all uninstrumented timing blocks. This eager
        # probe is not evidence of every kernel during graph replay.
        marker = 'DOOLY_DIAGNOSTIC_PROBE'
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
            with torch.profiler.record_function(marker):
                run_fn()
            torch.cuda.synchronize()
        path = Path(cfg['out']) / ('probe-' + str(os.getpid()) + '-' + str(ctx['workload']['num_tokens']) + '.json')
        prof.export_chrome_trace(str(path))
        # Use the PR's extractor with the active runtime's parser. Failure is
        # explicit; the timing results remain available for inspection.
        spec = importlib.util.spec_from_file_location('_diagnostic_execution', cfg['execution_source'])
        execution = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(execution)
        record = execution.from_chrome_trace(json.loads(path.read_text()), marker,
                                             dict(inputs=ctx['inputs']))
        append(Path(cfg['out']) / 'probes.jsonl', dict(context=ctx, fingerprint=record, trace=str(path)))

    def diagnostic(self, entry, run_fn, *args, **kwargs):
        if getattr(self, '_diagnostic_inside', False):
            # Record graph -> ordinary-event fallback without recursively
            # launching the diagnostic matrix.
            self._diagnostic_fallback.append(entry)
            return originals[entry](self, run_fn, *args, **kwargs)
        ctx = context()
        normal = 'busy' if cfg['panel'] == 'attention' else 'graph'
        normal_samples = None
        for block in range(cfg['blocks']):
            # Four processes balance which method is first. Rotate within
            # each process to reduce persistent order confounding.
            offset = (cfg['process'] + block) % len(METHODS)
            order = list(METHODS[offset:] + METHODS[:offset])
            for label in order:
                before = time.perf_counter()
                samples, fallback = invoke(self, label, run_fn, cfg['warmup'], cfg['samples'])
                if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
                    raise RuntimeError('Invalid actual GPU timings')
                row = dict(context=ctx, process=cfg['process'], warmup=cfg['warmup'],
                    block=block, order=order, method=label, fallback=fallback,
                    actual_method='event-fallback' if fallback else label,
                    samples_ms=samples, median_ms=statistics.median(samples),
                    min_ms=min(samples), max_ms=max(samples), sample_count=len(samples),
                    requested_profile_runs=cfg['samples'],
                    wall_seconds=time.perf_counter()-before,
                    operations_per_sample=10 if label == 'graph' and not fallback else 1,
                    pid=os.getpid(), panel=cfg['panel'])
                append(Path(cfg['out']) / 'timings.jsonl', row)
                if label == normal and normal_samples is None:
                    normal_samples = samples
        try:
            probe(run_fn, ctx)
        except Exception as exc:
            append(Path(cfg['out']) / 'probe_errors.jsonl', dict(context=ctx, error=repr(exc)))
        # The production profiler writes only this normal-method block into
        # its PRIVATE diagnostic DB. All methods stay in timings.jsonl.
        return normal_samples

    for label, name in [('busy', '_profile_gpu_busy'), ('event', '_profile_standard'),
                        ('graph', '_profile_with_batched_cuda_graph')]:
        def make(label):
            def wrapper(self, run_fn, *args, **kwargs):
                return diagnostic(self, label, run_fn, *args, **kwargs)
            return wrapper
        setattr(P, name, make(label))


def install(cfg):
    target = 'doolyprof.profiler.profiler'
    if target in sys.modules:
        patch_module(sys.modules[target], cfg)
        return
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target_module=None):
            if fullname != target:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(fullname)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            original = spec.loader.exec_module
            def execute(module):
                original(module)
                patch_module(module, cfg)
            spec.loader.exec_module = execute
            return spec
    sys.meta_path.insert(0, Finder())
