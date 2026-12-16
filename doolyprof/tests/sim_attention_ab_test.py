"""CPU integration guards for the controlled simulator timing comparison."""
import importlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
from types import SimpleNamespace,ModuleType
import unittest
from unittest.mock import patch

from doolyprof.tests.sim_attention_ab_common import (SHAPES,LATENCIES,stats,write,audit_db,make_graph_db,
    assert_attention_only,assert_cache_only,workloads,summarize_requests,compare,snapshot_batch,replay_scheduler_output,compare_practice)
from doolyprof.tests.sim_attention_ab_worker import strict_predictor,IncompletePrediction,engine_kwargs,practice_token_ids,observe_schedule


def fixture(root):
    db=root/'current.db';pairs=root/'pairs.jsonl'
    records=[]
    with sqlite3.connect(db) as con:
        con.execute('CREATE TABLE signatures(operation_id INTEGER PRIMARY KEY, signature_hash TEXT, operation_name TEXT)')
        con.execute('CREATE TABLE model_operations(model_id INTEGER, operation_id INTEGER, count INTEGER)')
        columns=['id INTEGER PRIMARY KEY','signature_hash TEXT']+[k+' REAL' for k in LATENCIES]+[k+' INTEGER' for k in SHAPES]+['device TEXT','engine TEXT','created_at TEXT']
        con.execute('CREATE TABLE results('+','.join(columns)+')')
        con.execute('CREATE TABLE metadata(key TEXT, value TEXT)');con.execute('INSERT INTO metadata VALUES ("immutable","yes")')
        for i,name in enumerate(('Attention','linear'),1):
            sig=('a' if i==1 else 'b')*16
            con.execute('INSERT INTO signatures VALUES (?,?,?)',(i,sig,name));con.execute('INSERT INTO model_operations VALUES (1,?,?)',(i,2 if i==1 else 3))
            for n in range(1,6):
                sample=[1+n*.1,1.2+n*.1]
                row=dict(signature_hash=sig,**stats(sample),num_tokens=n,num_requests=1,is_context=i==1,
                    is_prefill=False if i==1 else None,kv_cache_size=128 if i==1 else None,
                    prefill_chunk_size=0 if i==1 else None,activated_experts=None,local_pairs=None,
                    device='gpu',engine='vllm-test',created_at='same timestamp')
                con.execute('INSERT INTO results('+','.join(row)+') VALUES ('+','.join('?' for _ in row)+')',list(row.values()))
                if i==1:
                    records.append(dict(signature_hash=sig,workload={k:row[k] for k in SHAPES if k!='is_context'},
                        device='gpu',engine='vllm-test',current_samples_ms=sample,graph_samples_ms=[.1,.12],
                        correctness_passed=True,actual_method='graph'))
    pairs.write_text(''.join(json.dumps(r)+'\n' for r in records))
    return db,pairs,records


class SimAttentionABTest(unittest.TestCase):
    def test_collective_predictions_require_coverage_and_cannot_be_omitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            db,_,_=fixture(Path(tmp))
            latency=SimpleNamespace(predictions={'linear_bbbbbbbb':{(2,):1},'all_reduce_dimNone_ndims2':{(2,):1}},
                predict_simple=lambda operation_name,num_tokens=None:1.)
            p=SimpleNamespace(model_operations={('linear','b'*16):1},model_collectives=[('all_reduce',None,2,1)],
                context_split_ops=set(),latency_predictor=latency,db_path=str(db))
            p.estimate_step_latency=lambda scheduled:sum(p.latency_predictor.predict_simple(k,num_tokens=2)
                for k in ['linear_bbbbbbbb','all_reduce_dimNone_ndims2'])
            strict_predictor(p,collective_bounds={'all_reduce_dimNone_ndims2':{'num_tokens':(1,4)}})
            scheduled=replay_scheduler_output(dict(total_tokens=2,prefill=[],decode=[128,128]))
            self.assertEqual(p.estimate_step_latency(scheduled),2)
            original=latency.predict_simple
            def omit(operation_name,*a,**kw):
                return original(operation_name,*a,**kw) if operation_name.startswith('linear') else 1.
            latency.predict_simple=omit
            with self.assertRaises(IncompletePrediction):p.estimate_step_latency(scheduled)

    def test_profile_reuse_rejects_changed_measurements_and_capacity(self):
        from doolyprof.tests.sim_attention_ab_reuse import profiling_digest,source_digest,compatible_profile
        files={'doolyprof/profiler/profiler.py':b'timer',
               'doolyprof/tests/sim_attention_ab_hooks.py':b'pairing',
               'doolyprof/tests/sim_attention_ab_worker.py':b'actual adapter'}
        changed=dict(files);changed['doolyprof/tests/sim_attention_ab_worker.py']=b'fixed actual adapter'
        self.assertNotEqual(source_digest(files),source_digest(changed))
        self.assertEqual(profiling_digest(files),profiling_digest(changed))
        changed['doolyprof/tests/sim_attention_ab_hooks.py']=b'new timer'
        self.assertNotEqual(profiling_digest(files),profiling_digest(changed))
        self.assertTrue(compatible_profile(dict(profile_num_seqs=8),dict(profile_num_seqs=8)))
        self.assertFalse(compatible_profile(dict(profile_num_seqs=4),dict(profile_num_seqs=8)))

    def test_scheduler_observer_preserves_runtime_arguments(self):
        record=dict(total_tokens=512,prefill=[[512,0]],decode=[])
        output=replay_scheduler_output(record);seen=[];batches=[];observer=[0.]
        def schedule(throttle,**kwargs):
            seen.append((throttle,kwargs));return output
        capture=observe_schedule(schedule,batches,observer)
        self.assertIs(capture(True,custom_flag=1),output)
        self.assertEqual(seen,[(True,{'custom_flag':1})])
        self.assertEqual(batches,[record]);self.assertGreaterEqual(observer[0],0)

    def test_practice_tokenizer_mapping_is_not_used_as_token_ids(self):
        tokenizer=SimpleNamespace(chat_template='chat',apply_chat_template=lambda *a,**k:{'input_ids':[1,2,3],'attention_mask':[1,1,1]})
        self.assertEqual(practice_token_ids(tokenizer,'hello'),[1,2,3])
        tokenizer.apply_chat_template=lambda *a,**k:['input_ids','attention_mask']
        with self.assertRaises(ValueError):practice_token_ids(tokenizer,'hello')

    def test_synthetic_kv_blocks_cannot_alias_writes(self):
        import numpy as np
        from doolyprof.profiler.utils.kv_blocks import allocate_block_rows
        for capacity,batch,blocks in ((10922,1,140),(10922,4,257),(12,3,4)):
            rng=np.random.default_rng(42)
            for _ in range(30):
                rows=allocate_block_rows(rng,capacity,batch,blocks)
                self.assertEqual(len(rows),batch)
                self.assertTrue(all(len(row)==blocks for row in rows))
                flat=[b for row in rows for b in row]
                self.assertEqual(len(set(flat)),batch*blocks)
                self.assertTrue(all(0<=b<capacity for b in flat))
        with self.assertRaises(ValueError):allocate_block_rows(rng,11,3,4)

    def test_trace_capacity_is_separate_from_serving_capacity(self):
        from doolyprof.tests.sim_attention_ab_hooks import profile_engine_overrides
        import ast
        source=Path(__file__).resolve().parents[1]/'tracer'/'registry.py'
        tree=ast.parse(source.read_text())
        functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)
                   and n.name in ('choose_trace_batch_size','choose_trace_batch')]
        namespace={}
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),namespace)
        choose_trace_batch=namespace['choose_trace_batch']
        cfg=dict(kv_bytes=2*1024**3,max_num_seqs=4,trace_num_seqs=32,profile_num_seqs=8,token_budget=512)
        registry={2,4,14,16,20,21,24,64,128,512,896,4096,4864,10922,32768,151936}
        with self.assertRaises(ValueError):choose_trace_batch(3,47,4,512,registry)
        trace=profile_engine_overrides(cfg,'/repo/doolyprof/run/run-tracer.py')
        batch,length=choose_trace_batch(3,47,trace['max_num_seqs'],512,registry|{32})
        self.assertGreater(batch,4);self.assertLessEqual(batch*length,512)
        self.assertEqual(profile_engine_overrides(cfg,'run-profiler.py')['max_num_seqs'],8)
        self.assertEqual(profile_engine_overrides(cfg,'spawn_main')['max_num_seqs'],8)
        self.assertEqual(engine_kwargs(dict(cfg,model='model',live_context=2048,backend='FLASH_ATTN'))['max_num_seqs'],4)

    def test_request_axis_uses_scheduled_requests_in_both_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            db,_,_=fixture(Path(tmp))
            with sqlite3.connect(db) as con:
                con.execute('DELETE FROM model_operations WHERE operation_id=1')
                con.execute('UPDATE results SET num_requests=num_tokens WHERE signature_hash=?',('b'*16,))
            seen=[]
            def predict(operation_name,num_tokens=None):
                seen.append(num_tokens);return float(num_tokens)
            latency=SimpleNamespace(predictions={'linear_bbbbbbbb':{(i,):i for i in range(1,6)}},predict_simple=predict)
            p=SimpleNamespace(model_operations={('linear','b'*16):3},model_collectives=[],context_split_ops=set(),
                              latency_predictor=latency,db_path=str(db))
            p.estimate_step_latency=lambda scheduled:3*p.latency_predictor.predict_simple(
                'linear_bbbbbbbb',num_tokens=scheduled.total_num_scheduled_tokens)
            strict_predictor(p)
            self.assertEqual(p.estimate_step_latency(replay_scheduler_output(dict(total_tokens=512,prefill=[[512,0]],decode=[]))),3)
            self.assertEqual(seen,[1])
            self.assertEqual(p.ab_request_axis_operations,['linear_bbbbbbbb'])
            self.assertEqual(p.estimate_step_latency(replay_scheduler_output(dict(total_tokens=4,prefill=[],decode=[128]*4))),12)

    def test_compact_archive_preserves_predictions_and_db_but_omits_models(self):
        import zipfile
        from doolyprof.tests.pack_diagnostics import pack
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'run';root.mkdir()
            (root/'Attention_model.pkl').write_bytes(b'trained model')
            (root/'predictions.csv').write_text('prediction_ms\n1\n')
            (root/'current.db').write_bytes(b'database evidence')
            archive=pack(root,Path(temp)/'result.zip',omit_pickles=True)
            with zipfile.ZipFile(archive) as z:
                self.assertNotIn('Attention_model.pkl',z.namelist())
                self.assertIn('predictions.csv',z.namelist());self.assertIn('current.db',z.namelist())

    def test_graph_database_changes_only_attention_latency_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);db,pairs,_=fixture(root);graph=root/'graph.db'
            before=db.read_bytes();self.assertEqual(audit_db(db)['operations'],2)
            result=make_graph_db(db,graph,pairs)
            self.assertEqual(result['changed_attention_rows'],5)
            self.assertEqual(db.read_bytes(),before)
            self.assertTrue(assert_attention_only(db,graph)['attention_only'])
            with sqlite3.connect(graph) as con:con.execute('UPDATE results SET num_tokens=999 WHERE id=1')
            with self.assertRaisesRegex(ValueError,'field'):assert_attention_only(db,graph)

    def test_non_attention_data_and_counts_cannot_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);db,pairs,_=fixture(root);graph=root/'graph.db';make_graph_db(db,graph,pairs)
            with sqlite3.connect(graph) as con:con.execute('UPDATE model_operations SET count=99 WHERE operation_id=2')
            with self.assertRaises(ValueError):assert_attention_only(db,graph)
            with sqlite3.connect(graph) as con:
                con.execute('UPDATE model_operations SET count=3 WHERE operation_id=2')
                con.execute('UPDATE results SET median_latency_ms=99 WHERE signature_hash=?',('b'*16,))
            with self.assertRaises(ValueError):assert_attention_only(db,graph)

    def test_pair_coverage_fallback_and_baseline_must_match(self):
        for mutation in ('missing','fallback','wrong-baseline'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);db,pairs,records=fixture(root)
                if mutation=='missing':records.pop()
                elif mutation=='fallback':records[0]['actual_method']='event-fallback'
                else:records[0]['current_samples_ms']=[99]
                pairs.write_text(''.join(json.dumps(r)+'\n' for r in records))
                with self.assertRaises(ValueError):make_graph_db(db,root/'graph.db',pairs)

    def test_missing_model_measurements_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);db,_,_=fixture(root)
            with sqlite3.connect(db) as con:con.execute('DELETE FROM results WHERE signature_hash=?',('b'*16,))
            with self.assertRaisesRegex(ValueError,'coverage'):audit_db(db)

    def test_non_attention_cache_files_must_be_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'a';b=Path(tmp)/'b';a.mkdir();b.mkdir()
            for root in (a,b):
                (root/'linear_bbbbbbbb_predictions.csv').write_text('same')
                (root/'linear_bbbbbbbb_12345678.pkl').write_bytes(b'unchanged model')
            (a/'Attention_decode_aaaaaaaa_predictions.csv').write_text('current')
            (b/'Attention_decode_aaaaaaaa_predictions.csv').write_text('graph')
            self.assertEqual(assert_cache_only(a,b)['identical_non_attention_files'],2)
            (b/'linear_bbbbbbbb_predictions.csv').write_text('changed')
            with self.assertRaises(ValueError):assert_cache_only(a,b)

    def test_request_metrics_require_identical_ids_and_fixed_lengths(self):
        requests=[dict(request_id='r',arrival_time=0,output_len=3)]
        observed={'r':dict(token_times_s=[.01,.02,.03],finish_time_s=.03)}
        m=summarize_requests(requests,observed)
        self.assertAlmostEqual(m['mean_ttft_ms'],10)
        self.assertAlmostEqual(m['mean_tpot_ms'],10)
        self.assertAlmostEqual(m['output_tokens_per_s'],100)
        with self.assertRaises(ValueError):summarize_requests(requests,{})
        with self.assertRaises(ValueError):summarize_requests(requests,{'r':dict(token_times_s=[.01,.02],finish_time_s=.03)})

    def test_smaller_predictions_are_not_automatically_better(self):
        fields=dict(mean_ttft_ms=10,mean_tpot_ms=10,mean_e2e_ms=10,duration_s=10,output_tokens_per_s=10)
        actual={'w':[dict(metrics=fields),dict(metrics=fields)]}
        current={'w':dict(metrics={k:11 for k in fields})};graph={'w':dict(metrics={k:1 for k in fields})}
        result=compare(actual,current,graph)[0]
        self.assertTrue(all(v=='current' for v in result['closer'].values()))
        self.assertEqual(result['actual_repeats'],2)
        with self.assertRaises(ValueError):compare(actual,{},graph)

    def test_workloads_reproducible_and_within_common_capacity(self):
        sets=workloads(16,42)
        self.assertEqual(sets,workloads(16,42));self.assertEqual(len(sets),9)
        for w in sets:
            self.assertEqual(len(w['requests']),16)
            self.assertEqual(len({r['request_id'] for r in w['requests']}),16)
            self.assertTrue(all(len(r['prompt_token_ids'])+r['output_len']<=2048 for r in w['requests']))
        kwargs=engine_kwargs(dict(model='m',live_context=2048,max_num_seqs=4,token_budget=512,
                                 kv_bytes=2*1024**3,backend='FLASH_ATTN'))
        self.assertEqual(kwargs['attention_config']['flash_attn_version'],2)
        self.assertFalse(kwargs['enable_prefix_caching'])

    def test_actual_batch_snapshot_replays_the_same_predictor_inputs(self):
        from types import SimpleNamespace as N
        source=N(scheduled_new_reqs=[N(req_id='new',num_computed_tokens=0)],
            scheduled_cached_reqs=N(req_ids=['chunk','decode'],num_output_tokens=[0,2],num_computed_tokens=[128,256]),
            num_scheduled_tokens={'new':32,'chunk':16,'decode':1},total_num_scheduled_tokens=49)
        recorded=snapshot_batch(source)
        source.scheduled_cached_reqs.num_computed_tokens[1]=999
        self.assertEqual(recorded,dict(total_tokens=49,prefill=[[32,0],[16,128]],decode=[256]))
        reconstructed=replay_scheduler_output(recorded)
        self.assertEqual(snapshot_batch(reconstructed),recorded)
        source.num_scheduled_tokens['decode']=2
        with self.assertRaises(ValueError):snapshot_batch(source)

    def test_practice_predictions_are_scored_against_actual_complete_generation(self):
        real={'chat':[dict(repeat=0,wall_ms=10,batches=[{},{}],output_tokens=8)]}
        current={'chat':[dict(repeat=0,predicted_ms=11,steps=2,output_tokens=8)]}
        graph={'chat':[dict(repeat=0,predicted_ms=1,steps=2,output_tokens=8)]}
        self.assertEqual(compare_practice(real,current,graph)[0]['closer'],'current')
        graph['chat'][0]['steps']=1
        with self.assertRaises(ValueError):compare_practice(real,current,graph)

    def test_pipeline_canary_isolates_backend_and_resume_keeps_completed_cases(self):
        from doolyprof.tests.sim_attention_ab import main
        launched=[]
        def child(command,env,folder,cancel=None):
            cfg=json.loads(Path(command[-1]).read_text())
            launched.append((cfg['model'],cfg['backend'],cfg['gpu']))
            if cfg['backend']=='FLASHINFER':raise RuntimeError('Simulator runtime incompatibility')
            out=Path(cfg['out'])
            write(out/'report.json',dict(passed=True,source_digest=cfg['source_digest']))
            write(out/'comparison.json',dict(model=cfg['model'],backend=cfg['backend'],physical_gpu=cfg['gpu']))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'out'
            flags=['matrix','--gpus','0','1','--requests','2','--repeats','1','--models',
                   'Qwen/Qwen2.5-0.5B-Instruct','Qwen/Qwen2.5-7B-Instruct']
            with patch('importlib.util.find_spec',return_value=object()), \
                    patch('doolyprof.tests.sim_attention_ab.child',side_effect=child):
                with patch.object(sys,'argv',flags+['--out',str(root)]):
                    with self.assertRaises(SystemExit):main()
                report=json.loads((root/'report.json').read_text())
                self.assertEqual(sum(t['status']=='passed' for t in report['tasks'].values()),4)
                self.assertEqual(sum(t['status']=='blocked' for t in report['tasks'].values()),3)
                before=len([x for x in launched if x[1]=='FLASH_ATTN'])
                with patch.object(sys,'argv',flags+['--resume',str(root)]):
                    with self.assertRaises(SystemExit):main()
                self.assertEqual(len([x for x in launched if x[1]=='FLASH_ATTN']),before)
                self.assertFalse(json.loads((root/'report.json').read_text())['passed'])
            self.assertFalse(any(model.endswith('7B-Instruct') and backend=='FLASHINFER'
                                 for model,backend,_ in launched))

    def test_real_doolysim_predictor_responds_only_to_attention_delta_and_rejects_fallback(self):
        # The production predictor is exercised; only the vLLM scheduler container is a CPU fixture.
        request_module=ModuleType('doolysim.request')
        import ast
        tree=ast.parse((Path(__file__).resolve().parents[2]/'doolysim/request.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BatchConfig')
        namespace={'List':list}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'production-BatchConfig','exec'),namespace)
        request_module.BatchConfig=namespace['BatchConfig']
        scheduled=replay_scheduler_output(dict(total_tokens=2,prefill=[],decode=[128,128]))
        cli=ModuleType('doolysim.cli');cli.VERBOSE=False
        with patch.dict(sys.modules,{'doolysim.request':request_module,'doolysim.cli':cli}):
            mod=importlib.import_module('doolysim.core.simulation_predictor')
            from doolysim.operation_time_predictor import OperationTimePredictor
            predictor=mod.SimulationPredictor.__new__(mod.SimulationPredictor)
            predictor.model_operations={('Attention','a'*16):2,('linear','b'*16):3}
            predictor.model_collectives=[];predictor.context_split_ops={('Attention','a'*16)}
            predictor.fallback_duration_ms=0
            predictor.latency_predictor=OperationTimePredictor(models={},predictions={
                'Attention_prefill_aaaaaaaa':{(0,64):.2},'Attention_decode_aaaaaaaa':{(2,128):.3},
                'linear_bbbbbbbb':{(8,):.5}},operation_is_context={'Attention':True,'linear':False})
            baseline=predictor.estimate_step_latency(scheduled)
            predictor.latency_predictor.predictions['Attention_decode_aaaaaaaa'][(2,128)]=.1
            graph=predictor.estimate_step_latency(scheduled)
            self.assertAlmostEqual(baseline-graph,2*(.3-.1)*1.1)  # existing batching correction unchanged
            self.assertAlmostEqual(baseline-2*.3*1.1,3*.5)
            self.assertAlmostEqual(graph-2*.1*1.1,3*.5)
            with tempfile.TemporaryDirectory() as tmp:
                db,_,_=fixture(Path(tmp));predictor.db_path=str(db)
                with sqlite3.connect(db) as con:
                    con.execute('UPDATE results SET is_prefill=1,kv_cache_size=0,prefill_chunk_size=8 WHERE id=1')
                strict_predictor(predictor)
                # Fixture DB's decode batch bound is 1, whereas the query has batch 2.
                with self.assertRaises(IncompletePrediction):predictor.estimate_step_latency(scheduled)


if __name__=='__main__':unittest.main()
