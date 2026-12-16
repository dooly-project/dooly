"""CPU contracts for diagnostic scope, evidence matching and timer reporting."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('matrix_under_test',Path(__file__).with_name('diagnostic_matrix.py'))
matrix=importlib.util.module_from_spec(spec);spec.loader.exec_module(matrix)


class DiagnosticMatrixTest(unittest.TestCase):
    def test_default_matrix_covers_both_panels_and_balanced_first_methods(self):
        cells=list(matrix.timer_cells(4,[5,100],['attention','moe']))
        self.assertEqual(len(cells),16)
        conditions=sum(len(c['tokens'])*4 for c in cells)
        self.assertEqual(conditions,160)
        for panel in ['attention','moe']:
            for warm in [5,100]:
                group=[c for c in cells if c['panel']==panel and c['warmup']==warm]
                self.assertEqual({c['process']%4 for c in group},{0,1,2,3})

    def test_private_paths_replace_original_command_targets(self):
        cmd=['python','run-profiler.py','--db-path','original.db','--gpu','1']
        new=matrix.command_option(cmd,'--db-path','private.db')
        self.assertEqual(cmd[3],'original.db')
        self.assertEqual(new[3],'private.db')
        self.assertEqual(new.count('--db-path'),1)
        with self.assertRaises(ValueError):matrix.command_option(['python','--db-path','--gpu'],'--db-path','x')

    def test_graph_fallback_is_not_reported_as_graph_success(self):
        def row(method,actual,value):
            return dict(panel='attention',context=dict(workload=dict(num_tokens=128)),
                        warmup=5,method=method,actual_method=actual,median_ms=value)
        report=matrix.summarize_timers([row('graph','event-fallback',.4),row('graph','graph',.02)],True)
        self.assertEqual(len(report['summaries']),2)
        self.assertEqual({r['actual_method'] for r in report['summaries']},{'graph','event-fallback'})

    def test_audit_equal_medians_do_not_claim_equal_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);out=root/'out';out.mkdir()
            db=sqlite3.connect(root/'campaign.db')
            db.execute('CREATE TABLE jobs(id TEXT,spec TEXT,status TEXT,folder TEXT)')
            for index,jid in enumerate(matrix.ATTENTION):
                folder=root/jid;folder.mkdir()
                db.execute('INSERT INTO jobs VALUES (?,?,?,?)',(jid,'{}','done',str(folder)))
                with sqlite3.connect(folder/'native.db') as native:
                    native.execute('CREATE TABLE signatures(signature_hash TEXT,operation_name TEXT)')
                    native.execute('CREATE TABLE results(signature_hash TEXT,num_tokens INT,num_requests INT,is_prefill INT,kv_cache_size INT,median_latency_ms REAL,run_id INT,created_at TEXT)')
                    native.execute("INSERT INTO signatures VALUES ('same','Attention')")
                    for tokens in [128,512]:
                        native.execute('INSERT INTO results VALUES (?,?,?,?,?,?,?,?)',
                            ('same',tokens,1,1,0,.481 if index==0 else .016,index,'time'+str(index)))
            db.commit();db.close()
            report=matrix.audit(root,out)
            self.assertTrue(report['exact_comparisons'][0]['repeat_medians_equal'])
            self.assertEqual(report['exact_comparisons'][0]['run_ids'],[0,1,2])
            self.assertIn('do not establish',report['exact_comparisons'][0]['conclusion'])
            self.assertTrue(all(r['missing_files'] for r in report['jobs']))


if __name__=='__main__':unittest.main()
