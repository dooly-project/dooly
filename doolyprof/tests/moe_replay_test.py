"""CPU guards for routing coverage, stale-replay detection and matrix accounting."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from doolyprof.tests.moe_replay_probe import routing_ids, check_result, REVISIONS, initialize_expert_weights, check_requested_experts
from doolyprof.tests.moe_replay_matrix import expected_blocks, summarize, main


class MoEReplayTest(unittest.TestCase):
    def test_requested_expert_sets_allow_native_int32_but_remain_exact(self):
        requested=torch.tensor([[0,1],[2,3]],dtype=torch.int64)
        native=requested.flip(-1).to(torch.int32)
        check_requested_experts(native,requested)
        check_requested_experts(requested,native)
        with self.assertRaises(AssertionError):check_requested_experts(native+4,requested)
        with self.assertRaises(AssertionError):check_requested_experts(native.float(),requested)
        with self.assertRaises(AssertionError):check_requested_experts(native[:1],requested)
        # Only the independent requested-set oracle ignores index width.
        # A graph changing the router's native dtype must still be rejected.
        output=[torch.ones(2,4)];weights=torch.full((2,2),.5)
        with self.assertRaises(AssertionError):
            check_result(output,output,native,requested.flip(-1),weights,weights,'bfloat16')

    def test_dummy_expert_initialization_handles_inference_parameters(self):
        layer=torch.nn.Module()
        with torch.inference_mode():
            for name in ('w13_weight','w2_weight'):
                layer.register_parameter(name,torch.nn.Parameter(torch.zeros(4,8,8),requires_grad=False))
        initialized=initialize_expert_weights(layer)
        self.assertEqual(len(initialized),2)
        self.assertTrue(all(torch.isfinite(p).all() and p.abs().max()>0 for p in layer.parameters()))
        layer.register_parameter('w2_weight',torch.nn.Parameter(torch.zeros(4,8),requires_grad=False))
        with self.assertRaisesRegex(RuntimeError,'packed'):initialize_expert_weights(layer)

    def test_routing_patterns_are_valid_and_cover_idle_and_loaded_experts(self):
        for n in (1,8,128,512):
            for pattern in ('balanced','hot','skewed'):
                rows=routing_ids(n,4,60,pattern)
                self.assertEqual(len(rows),n)
                self.assertTrue(all(len(set(row))==4 and min(row)>=0 and max(row)<60 for row in rows))
                count=len({e for row in rows for e in row})
                if pattern=='hot':self.assertEqual(count,4)
                if pattern=='balanced':self.assertEqual(count,min(60,n*4))
        baseline=routing_ids(1,4,60)
        changed=routing_ids(1,4,60,offset=4)
        self.assertFalse(set(baseline[0]) & set(changed[0]))
        for args in ((0,4,60),(1,64,60),(1,4,60,'unknown')):
            with self.assertRaises(ValueError):routing_ids(*args)

    def test_graph_cannot_pass_with_stale_ids_even_if_output_looks_equal(self):
        output=[torch.ones(2,4)]
        ids=torch.tensor([[0,1],[2,3]])
        weights=torch.full((2,2),.5)
        check_result(output,output,ids,ids,weights,weights,'bfloat16')
        with self.assertRaises(AssertionError):
            check_result(output,output,ids,ids+4,weights,weights,'bfloat16')
        with self.assertRaises(AssertionError):
            check_result(output,output,ids,ids,weights,weights*.5,'bfloat16')
        with self.assertRaises(AssertionError):
            check_result([output[0]*2],output,ids,ids,weights,weights,'bfloat16')
        with self.assertRaises(AssertionError):
            check_result([torch.full((2,4),float('nan'))],output,ids,ids,weights,weights,'bfloat16')

    def test_accounting_preserves_graph_batches_and_optional_busy(self):
        args=([1,8,128,512],3,['graph','event'],[1,10,100],[0])
        self.assertEqual(expected_blocks(*args),576)
        self.assertEqual(expected_blocks(*args)*2*2*6,13824)
        self.assertEqual(expected_blocks(args[0],3,['graph','event','busy'],args[3],[0]),720)
        self.assertEqual(len(REVISIONS)*4*2,64)

    def test_summary_does_not_pool_gpus_routes_or_graph_batch_sizes(self):
        row=dict(model='moe',dtype='bfloat16',physical_gpu=0,tokens=8,mode='native',pattern='hot',
                 gap_us=0,warmup=100,method='graph',graph_batch=10,process=0,measured_us=10,
                 graph_relative_error=.03,eager_event_relative_error=.9)
        result=summarize([row,dict(row,physical_gpu=1),dict(row,graph_batch=100),dict(row,pattern='balanced')])
        self.assertEqual(len(result),4)

    def test_failed_canary_blocks_only_its_model_and_dtype(self):
        launched=[]
        def child(command,env,logs,cwd,**kwargs):
            if '--model' not in command:return  # CPU child
            model=command[command.index('--model')+1]
            if model=='unsupported':raise RuntimeError('Unobservable router')
            launched.append((model,'--canary' in command))
            out=Path(command[command.index('--out')+1]);out.mkdir()
            canary='--canary' in command
            (out/'report.json').write_text(json.dumps(dict(passed=True,
                correctness_checks=[dict(passed=True)]*(2*len(REVISIONS)),timing_blocks=0 if canary else 24)))
            if not canary:
                row=dict(model=model,dtype='bfloat16',physical_gpu=0,tokens=1,mode='native',pattern='hot',
                         gap_us=0,warmup=5,method='graph',graph_batch=10,process=0,measured_us=10,
                         graph_relative_error=.01,eager_event_relative_error=.9)
                (out/'timings.jsonl').write_text((json.dumps(row)+'\n')*24)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'out'
            args=['matrix','--models','supported','unsupported','--dtypes','bfloat16','--processes','2',
                  '--tokens','1','--blocks','1','--graph-batches','10','--out',str(root)]
            with patch.object(sys,'argv',args), \
                    patch('doolyprof.tests.diagnostic_matrix.run_child',side_effect=child), \
                    patch('doolyprof.tests.diagnostic_matrix.require_idle',return_value=[]), \
                    patch('doolyprof.tests.diagnostic_matrix.gpu_snapshot',return_value=[]):
                with self.assertRaises(SystemExit):main()
            report=json.loads((root/'report.json').read_text())
            self.assertEqual(launched.count(('supported',False)),2)
            self.assertEqual(launched.count(('unsupported',False)),0)
            self.assertEqual(sum(t['status']=='blocked' for t in report['tasks'].values()),2)
            self.assertEqual(report['timing_blocks'],48)
            self.assertFalse(report['passed'])


if __name__=='__main__':unittest.main()
