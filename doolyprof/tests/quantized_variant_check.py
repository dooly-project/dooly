"""Audit the installed campaign variant builder, then load its actual variants.

The real worker.native executes up to its first subprocess launch, which is
intercepted. No campaign files, model caches or runner sources are modified.
Preservation failure is a failed check, not a passing execution-change control.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,default=str)+'\n')


def preservation(source,variant):
    """Require exactly the declared numeric intervention; keep every other field."""
    expected=copy.deepcopy(source)
    key={'theta_x2':'rope_theta','table_x2':'max_position_embeddings'}[variant]
    changes=[];seen=set()
    def visit(node,path=()):
        if not isinstance(node,dict):return
        if id(node) in seen:return
        seen.add(id(node))
        for k,value in list(node.items()):
            if k==key and isinstance(value,(float,int)) and not isinstance(value,bool):
                node[k]=value*2;changes.append(path+(k,))
            elif k in ('text_config','rope_parameters','rope_scaling') and isinstance(value,dict):
                visit(value,path+(k,))
                for child,nested in value.items():
                    if isinstance(nested,dict):visit(nested,path+(k,child))
    visit(expected)
    if not changes:raise ValueError('Requested field absent in source config')
    return expected,changes


def audit_builder(runner,source_job,out,builder='installed'):
    if builder=='installed':
        sys.path.insert(0,str(runner))
        spec=importlib.util.spec_from_file_location('_actual_variant_worker',runner/'worker.py')
        worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    meta=json.loads((source_job['folder']/'model.json').read_text())
    source=Path(meta['path'])
    source_config=json.loads((source/'config.json').read_text())
    if not source_config.get('quantization_config'):
        raise RuntimeError('Source config lacks embedded quantization metadata; choose an embedded-quantized job')
    class BeforeGPU(BaseException):pass
    records=[]
    for variant in ('theta_x2','table_x2'):
        folder=out/variant;folder.mkdir()
        run_spec=dict(source_job['spec'],config_variant=variant,repo=str(REPO),gpu=0,
            profile_runs=20,context=16384,budget_gb=30,batch=1,seq=512,timeout=1)
        run_spec.pop('copy_db',None);run_spec.pop('config_change',None)
        if builder=='installed':
            try:
                with patch.object(worker.subprocess,'run',side_effect=BeforeGPU):
                    worker.native(run_spec,folder,copy.deepcopy(meta))
            except BeforeGPU:pass
        else:
            from doolyprof.tests.model_variants import build_variant
            build_variant(source,folder/'variant-model',variant)
        generated=folder/'variant-model'
        actual=json.loads((generated/'config.json').read_text())
        expected,changes=preservation(source_config,variant)
        auxiliary={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*quant*.json')}
        actual_aux={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in generated.glob('*quant*.json')}
        records.append(dict(builder=builder,variant=variant,path=str(generated),config_preserved=actual==expected,
            quantization_preserved=actual.get('quantization_config')==source_config['quantization_config'],
            auxiliary_preserved=actual_aux==auxiliary,changed_paths=changes,
            source_quantization=source_config['quantization_config'],actual_quantization=actual.get('quantization_config'),
            metadata_quantization=meta['config'].get('quantization_config'),
            source_config_sha256=hashlib.sha256((source/'config.json').read_bytes()).hexdigest()))
    return source,records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--runner',type=Path,required=True)
    p.add_argument('--job',required=True)
    p.add_argument('--builder',choices=['pr','installed'],default='pr')
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    from doolyprof.tests.diagnostic_matrix import job,require_idle,run_child
    source_job=job(a.campaign,a.job)
    source,records=audit_builder(a.runner,source_job,a.out,a.builder)
    write(a.out/'builder-audit.json',dict(checks=records,source=str(source)))
    write(a.out/'report.json',dict(passed=False,status='loading_variants',checks=records))
    results=[]
    env=dict(os.environ,DOOLY_EXECUTION_FINGERPRINT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
    env.pop('PYTHONPATH',None)
    for label,model in [('original',str(source))]+[(r['variant'],r['path']) for r in records]:
        folder=a.out/('load-'+label);folder.mkdir()
        require_idle(a.gpu)
        cmd=[sys.executable,str(Path(__file__).with_name('quantization_guard_probe.py')),
             '--model',model,'--out',str(folder),'--gpu',str(a.gpu),'--repo',str(REPO),'--tokens','128','512']
        run_child(cmd,env,folder,REPO)
        result=json.loads((folder/'probe.json').read_text());results.append(result)
    baseline=results[0]
    if 'Unquantized' in baseline['quant_method']:
        raise RuntimeError('Source did not load a quantized implementation')
    for record,result in zip(records,results[1:]):
        record.update(loaded_method_preserved=result['quant_method']==baseline['quant_method'],
            loaded_module_preserved=result['module_path']==baseline['module_path'],
            loaded_version_preserved=result['version']==baseline['version'],
            loaded_parameters_preserved=result['parameters']==baseline['parameters'],
            qkv_execution_preserved=[r['fingerprint']['sha256'] for r in result['probes']]==
                                    [r['fingerprint']['sha256'] for r in baseline['probes']],
            before_method=baseline['quant_method'],after_method=result['quant_method'])
    flags=('config_preserved','quantization_preserved','auxiliary_preserved',
           'loaded_method_preserved','loaded_module_preserved','loaded_version_preserved',
           'loaded_parameters_preserved','qkv_execution_preserved')
    passed=all(all(r[k] for k in flags) for r in records)
    write(a.out/'report.json',dict(passed=passed,checks=records,
        builder=a.builder,worker_sha256=hashlib.sha256((a.runner/'worker.py').read_bytes()).hexdigest(),
        scope='Selected builder with original campaign metadata, exact config/auxiliary checks, '
              'actual loaded quantized QKV method/parameters/GPU probes; dummy weights. '
              'No full-model numerical equivalence claim.'))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
