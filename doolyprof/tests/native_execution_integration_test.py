"""CPU checks for the native integration runner's failure detection."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from doolyprof.tests.native_execution_integration import transition, wrapped_callable, profile_fixed_raw_ops


class NativeIntegrationChecks(unittest.TestCase):
    def test_fixed_probe_keeps_copy_controls_in_its_process_and_writes_native_results(self):
        op=SimpleNamespace(is_module=False)
        model=SimpleNamespace(to_profile=[op],to_profile_resolved=[(op,None,'hash','json')],
                              get_max_model_len=lambda:32)
        profiler=Mock(max_seq_len=128)
        profiler._profile_raw_ops.return_value=[{'median_latency_ms':.1}]
        profile_fixed_raw_ops(profiler,model)
        self.assertEqual(profiler.max_model_len,32)
        profiler._profile_raw_ops.assert_called_once_with(model,model.to_profile_resolved)
        profiler.write_to_models_db.assert_called_once_with([model])
        profiler.write_to_results_db.assert_called_once_with([{'median_latency_ms':.1}])
        op.bound_layer='layer.attn'
        with self.assertRaises(ValueError):profile_fixed_raw_ops(profiler,model)

    def test_reuse_requires_rows_to_remain_unchanged(self):
        before = {1: {"signature_hash": "old", "run_id": 1, "median_latency_ms": 0.1}}
        self.assertEqual(transition(before, dict(before), set()), 0)
        with self.assertRaises(AssertionError):
            transition(before, {1: {**before[1], "run_id": 2}}, set())

    def test_real_new_rows_required_for_scheduled_signature(self):
        row = {"signature_hash": "changed", "run_id": 2, "median_latency_ms": 0.2}
        self.assertEqual(transition({}, {1: row}, {"changed"}), 1)
        for altered in ({}, {1: {**row, "median_latency_ms": 0}},
                        {1: {**row, "run_id": None}}, {1: {**row, "signature_hash": "wrong"}}):
            with self.assertRaises(AssertionError):
                transition({}, altered, {"changed"})

    def test_copy_changes_storage_but_preserves_input_and_output(self):
        import torch
        storage = []
        def op(out, inp):
            storage.append(inp.data_ptr())
            out.copy_(inp * 2)
        x, out = torch.ones(3), torch.empty(3)
        wrapped_callable(op, False)(out, x)
        wrapped_callable(op, True)(out, x)
        self.assertEqual(storage[0], x.data_ptr())
        self.assertNotEqual(storage[1], x.data_ptr())
        self.assertTrue(torch.equal(x, torch.ones(3)))
        self.assertTrue(torch.equal(out, torch.full((3,), 2.0)))


if __name__ == "__main__":
    unittest.main()
