"""Explicit, held-out-tested host cost candidate for the diagnostic simulator.

CPU samples are measured independently. This policy is a hypothesis about
CPU/GPU overlap, not an assertion that all engine versions share this schedule.
It must pass a baseline before it can be used to judge an Attention timer.
"""
import bisect
import hashlib
import json
import math
import statistics


class HostPolicyError(BaseException):
    """Do not let simulator Exception fallbacks replace missing host measurements."""


def bucket(shape):
    prefills=len(shape['prefill']);decodes=len(shape['decode'])
    phase='mixed' if prefills and decodes else 'prefill' if prefills else 'decode'
    return phase,prefills+decodes


def fit_cpu_policy(calibration):
    groups={};drain=[];inputs=[];perturbations=[]
    for record in calibration['records']:
        reference=statistics.median(r['wall_ms'] for r in record['references'])
        instrumented=statistics.median(r['wall_ms'] for r in record['trials'])
        perturbations.append(abs(instrumented/reference-1))
        for trial in record['trials']:
            for row in trial['host_calls']:
                if 'processing_cpu_ms' not in row:raise HostPolicyError('CPU samples must explicitly exclude executor waiting')
                if row['component']=='request_input':inputs.append(row['processing_cpu_ms'])
                if row['component']!='engine_step':continue
                if len(row['scheduled'])>1:raise HostPolicyError('Unsupported multiple schedules per engine step')
                if not row['scheduled']:drain.append(row['processing_cpu_ms']);continue
                key=bucket(row['scheduled'][0]);groups.setdefault(key,[]).append(row['processing_cpu_ms'])
    if not inputs or not drain or not groups:raise HostPolicyError('Host calibration incomplete')
    if statistics.median(perturbations)>.05:
        raise HostPolicyError('CPU instrumentation changed median elapsed time by more than 5%')
    return dict(schema=2,source='Independent main-thread CPU processing, excluding executor queue waits',
        overlap='Per scheduled batch max(predicted GPU, measured CPU); input/drain additive',
        caveat='Candidate critical-path model; validate against held-out batches and a paper baseline',
        calibration_sha256=hashlib.sha256(json.dumps(calibration,sort_keys=True).encode()).hexdigest(),
        model=calibration['model'],vllm=calibration['vllm'],backend=calibration['backend'],
        input_cpu_ms=statistics.median(inputs),drain_cpu_ms=statistics.median(drain),
        median_instrumentation_relative_change=statistics.median(perturbations),
        buckets=[dict(phase=k[0],requests=k[1],cpu_ms=statistics.median(v),samples=len(v))
                 for k,v in sorted(groups.items())],
        cpu_accounting_validated=False,baseline_accuracy_passed=False)


def cpu_step_ms(policy,shape):
    phase,requests=bucket(shape)
    rows=sorted((r for r in policy['buckets'] if r['phase']==phase),key=lambda r:r['requests'])
    xs=[r['requests'] for r in rows]
    if not rows or not xs[0]<=requests<=xs[-1]:
        raise HostPolicyError(f'Outside calibrated host range: {phase}, {requests} requests')
    i=bisect.bisect_left(xs,requests)
    if xs[i]==requests:return rows[i]['cpu_ms']
    weight=(requests-xs[i-1])/(xs[i]-xs[i-1])
    return rows[i-1]['cpu_ms']*(1-weight)+rows[i]['cpu_ms']*weight


def step_ms(policy,gpu_ms,shape):
    if not math.isfinite(gpu_ms) or gpu_ms<=0:raise HostPolicyError('Invalid GPU estimate')
    cpu=cpu_step_ms(policy,shape)
    if not math.isfinite(cpu) or cpu<=0:raise HostPolicyError('Invalid measured CPU estimate')
    return max(gpu_ms,cpu)


def validate_cpu_policy(policy,audit,tolerance=.10):
    measured={};predicted={};errors=[]
    for record in audit['observations']:
        trials=record.get('cpu_validation_trials')
        if not trials:raise HostPolicyError('Held-out validation must use the same CPU probe as calibration')
        for row in [row for trial in trials for row in trial['host_calls']]:
            if row['component']!='engine_step' or not row['scheduled']:continue
            if len(row['scheduled'])!=1:raise HostPolicyError('Unsupported multi-schedule step')
            shape=row['scheduled'][0];key=bucket(shape)
            if 'processing_cpu_ms' not in row:raise HostPolicyError('Held-out samples do not exclude executor waiting')
            measured.setdefault(key,[]).append(row['processing_cpu_ms'])
            predicted.setdefault(key,[]).append(cpu_step_ms(policy,shape))
    for key,values in measured.items():
        actual=statistics.mean(values);estimate=statistics.mean(predicted[key])
        errors.append(dict(phase=key[0],requests=key[1],actual_cpu_ms=actual,
                           predicted_cpu_ms=estimate,relative_error=abs(estimate/actual-1)))
    passed=bool(errors) and all(e['relative_error']<=tolerance for e in errors)
    return dict(passed=passed,tolerance=tolerance,groups=errors,
                scope='Held-out main-thread CPU costs only; does not validate GPU/CPU overlap or serving accuracy')
