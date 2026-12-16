"""Accounting guards: nested CPU work and waits must not be double counted."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from doolyprof.tests.sim_cpu_audit import HostRecorder


class HostRecorderTest(unittest.TestCase):
    def test_nested_exclusive_cpu_and_wall_time(self):
        r=HostRecorder()
        with patch('time.perf_counter_ns',side_effect=[0,10,40,100]), \
             patch('time.thread_time_ns',side_effect=[0,10,20,40]):
            with r.measure('outer'):
                with r.measure('inner'):pass
        inner,outer=r.rows
        self.assertEqual(inner['cpu_ms'],10/1e6)
        self.assertEqual(outer['cpu_ms'],40/1e6)
        self.assertEqual(outer['self_cpu_ms'],30/1e6)
        self.assertEqual(outer['self_wall_ms'],70/1e6)
        self.assertEqual(sum(x['self_cpu_ms'] for x in r.rows),outer['cpu_ms'])

    def test_wrappers_preserve_arguments_results_and_exceptions(self):
        def call(x,*,extra):return x+extra
        owner=SimpleNamespace(call=call);r=HostRecorder();r.wrap(owner,'call','component')
        self.assertEqual(owner.call(2,extra=3),5)
        with self.assertRaises(TypeError):owner.call(2)
        self.assertEqual(len(r.rows),2)
        r.restore();self.assertIs(owner.call,call);self.assertEqual(r.stack,[])

    def test_missing_component_cannot_be_replaced_by_zero(self):
        with self.assertRaises(AttributeError):HostRecorder().wrap(SimpleNamespace(),'missing','required')

    def test_busy_polling_is_excluded_but_response_processing_is_retained(self):
        from contextlib import contextmanager
        @contextmanager
        def acquire():yield 'response'
        queue=SimpleNamespace(acquire_read=acquire);r=HostRecorder()
        r.wrap_context_enter(queue,'acquire_read','worker_response_wait')
        with patch('time.perf_counter_ns',side_effect=[0,10,80,100]), \
             patch('time.thread_time_ns',side_effect=[0,10,70,90]):
            with r.measure('engine_step'):
                with queue.acquire_read() as response:self.assertEqual(response,'response')
        outer=r.rows[-1]
        self.assertEqual(outer['cpu_ms'],90/1e6)
        self.assertEqual(outer['response_wait_cpu_ms'],60/1e6)
        self.assertEqual(outer['processing_cpu_ms'],30/1e6)
        r.restore();self.assertIs(queue.acquire_read,acquire)

    def test_policy_uses_processing_cost_not_busy_wait_time(self):
        from doolyprof.tests.sim_host_policy import fit_cpu_policy,validate_cpu_policy,HostPolicyError
        shape=dict(prefill=[],decode=[128]*4,total_tokens=4)
        calls=[dict(component='request_input',cpu_ms=.1,processing_cpu_ms=.1),
               dict(component='engine_step',cpu_ms=70,processing_cpu_ms=.4,scheduled=[shape]),
               dict(component='engine_step',cpu_ms=20,processing_cpu_ms=.2,scheduled=[])]
        calibration=dict(model='test',vllm='test',backend='test',records=[dict(
            references=[dict(wall_ms=100)],trials=[dict(wall_ms=100,host_calls=calls)])])
        policy=fit_cpu_policy(calibration)
        self.assertEqual(policy['buckets'][0]['cpu_ms'],.4)
        held=dict(observations=[dict(cpu_validation_trials=[dict(host_calls=calls)])])
        self.assertTrue(validate_cpu_policy(policy,held)['passed'])
        del calls[1]['processing_cpu_ms']
        with self.assertRaises(HostPolicyError):validate_cpu_policy(policy,held)


if __name__=='__main__':unittest.main()
