import copy
import unittest
from pathlib import Path
import sys
import tempfile
import threading
import json
import hashlib
from unittest.mock import patch
from doolyprof.tests.pr_attention_matrix import attention_cells,summarize,run_gpu_queue,prior_pr_checks
from doolyprof.tests.quantized_variant_check import preservation
from doolyprof.tests.attention_accuracy_probe import relative_error,forward_options,replay_metadata


class PRAttentionMatrixTest(unittest.TestCase):
    def test_latest_packer_resolves_reports_without_shell_variables(self):
        from doolyprof.tests.pack_diagnostics import latest_run,pack
        with tempfile.TemporaryDirectory() as temp:
            home=Path(temp)
            for name in ('dooly-moe-replay-20261207-083607','dooly-moe-replay-20261207-093607'):
                folder=home/name;folder.mkdir();(folder/'report.json').write_text('{}')
            (home/'dooly-moe-replay-20261207-103607').mkdir()  # no report yet
            (home/'dooly-moe-replay-20261207-113607.zip').write_text('archive')
            self.assertEqual(latest_run('dooly-moe-replay-',home).name,'dooly-moe-replay-20261207-093607')
            with self.assertRaises(ValueError):latest_run('../',home)
            with self.assertRaises(ValueError):latest_run('missing-',home)
            with self.assertRaises(ValueError):pack(home/'missing',home/'empty.zip')
            self.assertFalse((home/'empty.zip').exists())

    def test_value_replay_never_replans_shared_backend_buffers(self):
        captured=object()
        def unsafe_build():
            raise AssertionError('A fresh plan would invalidate the captured graph')
        for _ in range(3):
            reference,recapture=replay_metadata(captured,unsafe_build,False)
            self.assertIs(reference,captured)
            self.assertFalse(recapture)
        rebuilt=object()
        reference,recapture=replay_metadata(captured,lambda:rebuilt,True)
        self.assertIs(reference,rebuilt)
        self.assertTrue(recapture)

    def test_failed_flashinfer_does_not_block_flashattention_timing(self):
        from doolyprof.tests.pr_attention_matrix import main
        seen=[]
        def child(command,env,logs,cwd,**kwargs):
            backend=command[command.index('--backend')+1]
            seen.append((backend,'--canary' in command))
            if backend=='FLASHINFER':raise RuntimeError('Replay output mismatch')
            out=Path(command[command.index('--out')+1]);out.mkdir()
            (out/'report.json').write_text('{"passed":true}')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'result'
            argv=['matrix','--phase','attention','--out',str(root),'--gpus','0','1',
                  '--processes','2','--models','small','--dtypes','bfloat16']
            with patch.object(sys,'argv',argv), \
                    patch('doolyprof.tests.diagnostic_matrix.run_child',side_effect=child), \
                    patch('doolyprof.tests.diagnostic_matrix.require_idle',return_value=[]), \
                    patch('doolyprof.tests.diagnostic_matrix.gpu_snapshot',return_value=[]):
                with self.assertRaises(SystemExit):main()
            report=json.loads((root/'report.json').read_text())
            timing=[(k,t) for k,t in report['tasks'].items() if k.startswith('attention-')]
            self.assertEqual(sum(t['status']=='passed' for _,t in timing),2)
            self.assertEqual(sum(t['status']=='blocked' for _,t in timing),2)
            self.assertEqual(seen.count(('FLASH_ATTN',False)),2)
            self.assertEqual(seen.count(('FLASHINFER',False)),0)
            self.assertFalse(report['attention_correctness_and_collection_passed'])

    def test_variant_keeps_quantization_and_unrelated_configuration(self):
        config={'rope_theta':10000,'max_position_embeddings':32768,'hidden_size':896,
                'quantization_config':{'quant_method':'gptq','bits':4,'group_size':128}}
        original=copy.deepcopy(config)
        for name,key in [('theta_x2','rope_theta'),('table_x2','max_position_embeddings')]:
            variant,changes=preservation(config,name)
            self.assertEqual(variant['quantization_config'],config['quantization_config'])
            self.assertEqual(variant[key],config[key]*2)
            self.assertEqual(len(changes),1)
        self.assertEqual(config,original)

    def test_accuracy_is_reference_specific(self):
        self.assertAlmostEqual(relative_error(10,10),0)
        self.assertAlmostEqual(relative_error(10,100),.9)
        self.assertAlmostEqual(relative_error(100,10),9)
        for reference in (0,-1,float('nan')):
            with self.assertRaises(ValueError):relative_error(10,reference)

    def test_independent_model_backend_dtype_process_cells(self):
        self.assertEqual(len(list(attention_cells(['small','large'],['fa','fi'],['bf16','fp16'],3))),24)

    def test_summary_keeps_target_gap_and_workload_separate(self):
        rows=[]
        for gap in (0,200):
            for method in ('busy','graph'):
                rows.append(dict(model='m',backend='fa',dtype='bf16',workload=0,gap_us=gap,warmup=100,
                    method=method,process=0,measured_us=10,eager_event_relative_error=.9,
                    eager_wall_relative_error=.9,graph_relative_error=None,graph_correctness_passed=False))
        result=summarize(rows)
        self.assertEqual(len(result),4)
        self.assertTrue(all(r['median_relative_errors']['graph_relative_error'] is None for r in result))
        self.assertTrue(all(not r['graph_correctness_passed'] for r in result))

    def test_gpu_queues_overlap_but_never_share_one_device(self):
        barrier=threading.Barrier(2)
        lock=threading.Lock()
        active={0:0,1:0}
        seen=[]
        def run(label,command,gpu_id):
            with lock:
                active[gpu_id]+=1
                self.assertEqual(active[gpu_id],1)
                seen.append((label,gpu_id))
            barrier.wait(timeout=5)
            with lock:active[gpu_id]-=1
        jobs=[('r0',[],0),('r1',[],1),('r2',[],0),('r3',[],1)]
        run_gpu_queue(jobs,[0,1],run,threading.Event())
        self.assertEqual(sorted(seen),[('r0',0),('r1',1),('r2',0),('r3',1)])

    def test_duplicate_gpu_ids_cannot_launch_overlapping_queues(self):
        with self.assertRaises(ValueError):
            run_gpu_queue([], [0,0], lambda *a,**k:None,threading.Event())

    def test_cancellation_stops_own_child_process(self):
        from doolyprof.tests.diagnostic_matrix import run_child
        cancel=threading.Event()
        trigger=threading.Timer(.1,cancel.set)
        with tempfile.TemporaryDirectory() as temp:
            trigger.start()
            try:
                with self.assertRaises(KeyboardInterrupt):
                    run_child([sys.executable,'-c','import time; time.sleep(30)'],{},Path(temp),
                              Path(temp),timeout_seconds=10,cancel_event=cancel)
            finally:trigger.cancel()

    def test_summaries_do_not_pool_devices(self):
        row=dict(model='m',backend='fa',dtype='bf16',workload=0,gap_us=0,warmup=100,method='graph',
                 process=0,measured_us=10,eager_event_relative_error=.9,eager_wall_relative_error=.9,
                 graph_relative_error=.01,graph_correctness_passed=True)
        result=summarize([dict(row,physical_gpu=0),dict(row,physical_gpu=1)])
        self.assertEqual(len(result),2)
        self.assertEqual({r['physical_gpu'] for r in result},{0,1})

    def test_forward_context_keeps_slots_without_obsolete_virtual_engine(self):
        def new_api(metadata,config,num_tokens=None,slot_mapping=None):pass
        slots={'layer':object()}
        result=forward_options(new_api,128,slots)
        self.assertEqual(set(result),{'num_tokens','slot_mapping'})
        self.assertIs(result['slot_mapping'],slots)
        def old_api(metadata,config,virtual_engine=0,num_tokens=None,slot_mapping=None):pass
        self.assertEqual(forward_options(old_api,1,slots)['virtual_engine'],0)
        def unsafe_api(metadata,config,num_tokens=None):pass
        with self.assertRaises(RuntimeError):forward_options(unsafe_api,1,slots)

    def test_pack_does_not_expand_checkpoint_links(self):
        import zipfile
        from doolyprof.tests.pack_diagnostics import pack
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);evidence=root/'evidence';evidence.mkdir()
            weights=root/'weights.safetensors';weights.write_bytes(b'payload')
            (evidence/'model.safetensors').symlink_to(weights)
            (evidence/'report.json').write_text('{"passed":true}')
            archive=pack(evidence,root/'evidence.zip')
            with zipfile.ZipFile(archive) as z:
                self.assertNotIn('model.safetensors',z.namelist())
                self.assertIn('report.json',z.namelist())
                self.assertEqual(len(json.loads(z.read('excluded-weight-references.json'))),1)

    def test_adoption_changes_only_recognized_native_branch(self):
        from doolyprof.tests.adopt_variant_builder import replacement
        source=("def native(spec,folder,meta):\n"
                "    path=meta['path']\n"
                "    if spec.get('config_variant','original')!='original':\n"
                "        from config_variants import transform\n"
                "        local=folder/'variant-model'\n"
                "        path=str(local)\n"
                "    print('unchanged tail')\n")
        updated=replacement(source,Path('/tmp/model_variants.py'))
        self.assertIn('_dooly_preserved_variant_builder',updated)
        self.assertTrue(updated.endswith("    print('unchanged tail')\n"))
        with self.assertRaises(ValueError):replacement(updated,Path('/tmp/model_variants.py'))
        with self.assertRaises(ValueError):replacement('def native():\n    pass\n',Path('/tmp/model_variants.py'))

    def test_prior_evidence_cannot_import_failed_or_incomplete_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            tasks={}
            for name in ('pr-native','pr-theta','pr-broad'):
                folder=root/name;folder.mkdir()
                checks=[dict(passed=True,actual=2016)]
                (folder/'report.json').write_text(json.dumps(dict(passed=True,checks=checks)))
                tasks[name]=dict(passed=True,output=str(folder),status='passed')
            (root/'plan.json').write_text(json.dumps(dict(arguments=dict(processes=6))))
            (root/'report.json').write_text(json.dumps(dict(tasks=tasks,source_digest='prior')))
            self.assertEqual(len(prior_pr_checks(root,6)),3)
            (root/'pr-native/report.json').write_text('{"passed":true,"checks":[]}')
            with self.assertRaises(ValueError):prior_pr_checks(root,6)

    def test_retry_evidence_retains_its_original_source_and_validates_lineage(self):
        with tempfile.TemporaryDirectory() as temp:
            original=Path(temp)/'original';original.mkdir()
            retry=Path(temp)/'retry';retry.mkdir()
            tasks={}
            for label in ('pr-native','pr-theta','pr-broad'):
                folder=original/label;folder.mkdir()
                (folder/'report.json').write_text(json.dumps(dict(passed=True,
                    checks=[dict(passed=True,actual=2016)])))
                tasks[label]=dict(passed=True,status='passed',output=str(folder))
            (original/'report.json').write_text(json.dumps(dict(tasks=tasks,source_digest='original-source')))
            (retry/'report.json').write_text(json.dumps(dict(source_digest='retry-source',tasks={
                k:dict(v,reused_prior_evidence=True,prior_source_digest='original-source')
                for k,v in tasks.items()})))
            (retry/'plan.json').write_text(json.dumps(dict(arguments=dict(processes=6))))
            reused=prior_pr_checks(retry,6)
            self.assertEqual({t['prior_source_digest'] for t in reused.values()},{'original-source'})
            (original/'report.json').write_text(json.dumps(dict(tasks=tasks,source_digest='wrong-source')))
            with self.assertRaisesRegex(ValueError,'provenance'):prior_pr_checks(retry,6)

    def test_reuse_quantization_requires_complete_checks_and_unchanged_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'result';root.mkdir()
            runner=Path(temp)/'runner';runner.mkdir()
            worker=runner/'worker.py';worker.write_text('# installed preserved builder')
            tasks={}
            for label in ('pr-native','pr-theta','pr-broad'):
                folder=root/label;folder.mkdir()
                (folder/'report.json').write_text(json.dumps(dict(passed=True,
                    checks=[dict(passed=True,actual=2016)])))
                tasks[label]=dict(passed=True,status='passed',output=str(folder))
            flags=('config_preserved','quantization_preserved','auxiliary_preserved',
                   'loaded_method_preserved','loaded_module_preserved','loaded_version_preserved',
                   'loaded_parameters_preserved','qkv_execution_preserved')
            for prefix,builder in (('pr-quant-variant-','pr'),('workflow-quant-variant-','installed')):
                label=prefix+'0';folder=root/label;folder.mkdir()
                checks=[dict(variant=v,**dict.fromkeys(flags,True)) for v in ('theta_x2','table_x2')]
                (folder/'report.json').write_text(json.dumps(dict(passed=True,builder=builder,
                    checks=checks,worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest())))
                tasks[label]=dict(passed=True,status='passed',output=str(folder))
            (root/'report.json').write_text(json.dumps(dict(tasks=tasks,source_digest='prior')))
            (root/'plan.json').write_text(json.dumps(dict(arguments=dict(processes=6,
                quant_jobs=['gptq-job'],runner=str(runner),campaign='campaign'))))
            self.assertEqual(len(prior_pr_checks(root,6,['gptq-job'],runner,'campaign')),5)
            worker.write_text('# worker changed; rerun preservation')
            self.assertEqual(len(prior_pr_checks(root,6,['gptq-job'],runner,'campaign')),3)
            file=root/'pr-quant-variant-0/report.json'
            incomplete=json.loads(file.read_text());incomplete['checks'][0]['qkv_execution_preserved']=False
            file.write_text(json.dumps(incomplete))
            with self.assertRaisesRegex(ValueError,'incomplete'):
                prior_pr_checks(root,6,['gptq-job'],runner,'campaign')


if __name__=='__main__':unittest.main()
