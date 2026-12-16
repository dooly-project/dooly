"""Real vLLM QKV execution probes plus an isolated production-comparator control.

This is not a full-model tracer/resolver or native DB-writer integration test.
The scheduling control deliberately fixes legacy semantic fields so execution
evidence is the only discriminator. Probe tensors and quantized kernels are real.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import sys


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,default=str)+'\n')


def make_dense(source,destination):
    shutil.copytree(source,destination,ignore=shutil.ignore_patterns(
        '*.safetensors','*.bin','*.pt','*.pth','*.onnx','*.gguf','quantize_config.json','quant_config.json'))
    path=destination/'config.json';config=json.loads(path.read_text())
    for key in ('quantization_config','compression_config','_name_or_path'):
        config.pop(key,None)
    write(path,config)
    return destination


def collect(a):
    os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
    sys.path.insert(0,str(a.repo))
    import torch
    import vllm
    from vllm import LLM
    from vllm.engine.arg_utils import EngineArgs
    from doolyprof.profiler.execution import from_chrome_trace
    source=Path(a.model)
    if a.force_dense:source=make_dense(source,a.out/'dense-model')
    kw=dict(model=str(source),dtype='bfloat16',load_format='dummy',skip_tokenizer_init=True,
        trust_remote_code=False,enforce_eager=True,tensor_parallel_size=1,seed=42,
        max_model_len=512,max_num_seqs=1,max_num_batched_tokens=512,
        gpu_memory_utilization=0.4,enable_prefix_caching=False,
        attention_backend='FLASH_ATTN',attention_config={'flash_attn_version':2})
    fields=getattr(EngineArgs,'__dataclass_fields__',{})
    if 'kv_cache_memory_bytes' in fields:kw['kv_cache_memory_bytes']=256*1024**2
    write(a.out/'engine_arguments.json',kw)
    engine=LLM(**kw)
    runner=engine.llm_engine.model_executor.driver_worker.model_runner
    model=runner.model
    candidates=[(n,m) for n,m in model.named_modules() if n.endswith('self_attn.qkv_proj')]
    if not candidates:raise RuntimeError('No actual QKV module discovered')
    name,layer=sorted(candidates,key=lambda x:x[0])[0]
    config=json.loads((source/'config.json').read_text())
    hidden=config.get('hidden_size',config.get('text_config',{}).get('hidden_size'))
    if not isinstance(hidden,int):raise RuntimeError('Missing concrete hidden_size')
    method=type(layer.quant_method).__module__+'.'+type(layer.quant_method).__qualname__
    parameters={n:dict(shape=list(p.shape),dtype=str(p.dtype),stride=list(p.stride()))
                for n,p in layer.named_parameters(recurse=False)}
    probes=[]
    for tokens in a.tokens:
        torch.manual_seed(12345)
        x=torch.randn(tokens,hidden,device='cuda',dtype=torch.bfloat16)
        descriptor=dict(inputs=[dict(shape=list(x.shape),dtype=str(x.dtype),stride=list(x.stride()))])
        def call():return layer(x)
        with torch.inference_mode():
            for _ in range(10):call()
            torch.cuda.synchronize()
            # Real timings kept as diagnostic measurements; comparison does
            # not claim quantized and dense outputs are equivalent.
            starts=[torch.cuda.Event(enable_timing=True) for _ in range(30)]
            ends=[torch.cuda.Event(enable_timing=True) for _ in range(30)]
            samples=[]
            for start,end in zip(starts,ends):
                start.record();call();end.record();torch.cuda.synchronize()
                samples.append(start.elapsed_time(end))
            if any(not math.isfinite(v) or v<=0 for v in samples):raise RuntimeError('Invalid QKV latency')
            records=[]
            for repeat in range(2):
                marker='REAL_QKV_EXECUTION'
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as prof:
                    with torch.profiler.record_function(marker):call()
                    torch.cuda.synchronize()
                path=a.out/f'probe-t{tokens}-r{repeat}.json'
                prof.export_chrome_trace(str(path))
                records.append(from_chrome_trace(json.loads(path.read_text()),marker,descriptor))
            if records[0]['sha256']!=records[1]['sha256']:
                raise RuntimeError('Unstable repeated actual QKV execution')
        probes.append(dict(tokens=tokens,hidden_size=hidden,descriptor=descriptor,
            fingerprint=records[0],samples_ms=samples,median_ms=statistics.median(samples)))
    write(a.out/'probe.json',dict(version=importlib.metadata.version('vllm'),model_path=str(source),
        module_path=name,quant_method=method,parameters=parameters,forced_dense=a.force_dense,probes=probes,
        scope='Actual loaded vLLM QKV layer and GPU execution; dummy weights; no numerical-equivalence claim.'))


def decisions(a):
    from model_variants import require_same_loaded_quantization
    sys.path.insert(0,str(a.repo))
    from doolyprof.profiler.module import ModuleInfo, ModuleComparator
    from doolyprof.profiler.finput import ProfileInput
    from doolyprof.profiler.taint import DimensionType as D
    records=json.loads(a.decide.read_text());checks=[];interventions=[]
    for env in sorted({r['environment'] for r in records}):
        group=[r for r in records if r['environment']==env]
        by_stage={r['stage']:r for r in group}
        baseline=by_stage['baseline'];dense=by_stage['dense']
        if not any(v in baseline['quant_method'].lower() for v in ('gptq','marlin')):
            raise RuntimeError('Baseline did not load a genuine GPTQ/Marlin implementation: '+env)
        if 'UnquantizedLinearMethod' not in dense['quant_method']:
            raise RuntimeError('Dense control did not load the expected unquantized method: '+env)
        for r in group:
            if r['stage'].startswith('preserved-'):
                require_same_loaded_quantization(baseline, r)
                checks.append(dict(environment=env, stage=r['stage'],
                                   name='loaded quantization preserved', passed=True))
            if r['stage'].startswith('historical-'):
                interventions.append(dict(environment=env,stage=r['stage'],before=baseline['quant_method'],
                    after=r['quant_method'],quantization_preserved=r['quant_method']==baseline['quant_method'],
                    parameter_schema_preserved=r['parameters']==baseline['parameters']))
        for token in [p['tokens'] for p in baseline['probes']]:
            def get(r):return next(p for p in r['probes'] if p['tokens']==token)
            original_fp=get(baseline)['fingerprint']['sha256']
            dense_fp=get(dense)['fingerprint']['sha256']
            if original_fp==dense_fp:raise RuntimeError('Real GPTQ/dense execution was not distinguished')
            for stage in ('repeat','restored'):
                if get(by_stage[stage])['fingerprint']['sha256']!=original_fp:
                    raise RuntimeError('Original QKV fingerprint did not repeat/restore')
            if get(by_stage['dense-repeat'])['fingerprint']['sha256']!=dense_fp:
                raise RuntimeError('Dense control fingerprint did not repeat')
            for strict in (False,True):
                path=a.out/f'control-{env}-t{token}-strict{int(strict)}.db'
                if path.exists():raise RuntimeError('Diagnostic DB already exists')
                with sqlite3.connect(path) as db:
                    db.execute('CREATE TABLE results(signature_hash TEXT,device TEXT,engine TEXT,latency_ms REAL)')
                observed=set()
                for r in group:
                    point=get(r); fp=point['fingerprint']['sha256']
                    os.environ['DOOLY_EXECUTION_FINGERPRINT']='1' if strict else '0'
                    os.environ['DOOLY_ROPE_THETA_REUSE']='0'
                    # Intentionally constant legacy descriptors isolate the
                    # execution guard. Not a claim about natural trace hashes.
                    info=ModuleInfo('quant-switch-control','diagnostic::linear',
                        [ProfileInput('Tensor','bfloat16',[D.MODEL_CONFIG,D.MODEL_CONFIG],
                                      [token,point['hidden_size']])],dtype='bfloat16')
                    if strict:info.execution_fingerprint=point['fingerprint']
                    selected,all_ops=ModuleComparator().prune_overlaps([[(info,None)]],['control'],
                        str(path),device='same-test-gpu',engine='vllm-'+r['version'])
                    scheduled=bool(selected['control'])
                    identity=fp if strict else 'constant-legacy'
                    expected=identity not in observed
                    if scheduled!=expected:raise AssertionError('Actual comparator decision disagrees with execution control')
                    if scheduled:
                        with sqlite3.connect(path) as db:
                            db.execute('INSERT INTO results VALUES (?,?,?,?)',
                                (all_ops['control'][0][2],'same-test-gpu','vllm-'+r['version'],point['median_ms']))
                    observed.add(identity)
                    checks.append(dict(environment=env,tokens=token,stage=r['stage'],strict=strict,
                        scheduled=scheduled,expected=expected,passed=True,fingerprint=fp))
    write(a.out/'quant-report.json',dict(passed=True,checks=checks,interventions=interventions,
        scope='Real quantized/dense GPU probes, production comparator, isolated diagnostic DB scheduling. '
              'Legacy semantic fields deliberately fixed. Direct event timings are inserted by this test, '
              'not native profiler writers. No full-model trace/resolver validation. '
              'Historical quantization changes are reported separately from guard success.'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model');p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--tokens',type=int,nargs='+',default=[128,512])
    p.add_argument('--force-dense',action='store_true');p.add_argument('--decide',type=Path)
    a=p.parse_args()
    if a.decide:decisions(a)
    else:collect(a)


if __name__=='__main__':main()

