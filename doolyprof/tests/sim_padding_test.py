"""CPU contracts for physical rows through the real simulator prediction APIs."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy  # Load dependencies before the scoped sys.modules replacement.
import torch

from doolysim.core.padding_policy import PaddingPolicy, PaddingAwarePredictor


def predictor():
    # Only the vLLM scheduler adapter is replaced; execute the real predictor.
    request = ModuleType('doolysim.request')
    request.BatchConfig = lambda sched: sched
    path = Path(__file__).parents[2] / 'doolysim/core/simulation_predictor.py'
    spec = importlib.util.spec_from_file_location('doolysim.core._padding_test_predictor', path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'doolysim.request': request}):
        spec.loader.exec_module(module)
    module.is_verbose = lambda: False
    p = module.SimulationPredictor.__new__(module.SimulationPredictor)
    linear, norm, attention = 'aten::linear_abcdefgh', 'norm_12345678', 'Attention_prefill_aaaaaaaa'
    p.model_operations = {('aten::linear', 'abcdefgh'): 2, ('norm', '12345678'): 1,
                          ('Attention', 'aaaaaaaa'): 1}
    p.context_split_ops = {('Attention', 'aaaaaaaa')}
    p.model_collectives = [('all_reduce', None, 2, 1)]
    p.fallback_duration_ms = float('nan')
    calls = []
    def predict(key, **inputs):
        calls.append((key, inputs))
        return inputs['num_tokens'] / 100
    p.latency_predictor = SimpleNamespace(models={}, predictions={
        linear: {(16,): .16, (264,): 2.64, (272,): 2.72, (520,): 5.2},
        norm: {(264,): 2.64}, attention: {(0, 257): 1}}, predict_simple=predict)
    p._estimate_attention_latency = lambda batch, *args: calls.append(('attention', batch.total_tokens)) or 3.
    p._calculate_collective_size = lambda *args: args[-1].total_tokens
    p._estimate_collective_latency = lambda *args: calls.append(('collective', args[-1])) or 4.
    return p, calls, linear


def batch(n):
    return SimpleNamespace(total_tokens=n, total_num_scheduled_tokens=n,
                           batch_size=1, prefill_requests=[(n, 0)], decode_requests=[])


class PaddingTest(unittest.TestCase):
    def test_all_prediction_apis_use_physical_rows_only_for_selected_operations(self):
        p, calls, key = predictor()
        for name in ('estimate_step_latency', 'estimate_step_latency_log',
                     'estimate_step_latency_with_breakdown'):
            with self.subTest(api=name):
                calls.clear()
                result = getattr(p, name)(batch(257), execution_rows={key: 272})
                total = result if isinstance(result, float) else result[0] + result[1]
                self.assertAlmostEqual(total, 2 * 2.72 + 2.57 + 3 + 4)
                self.assertIn((key, {'num_tokens': 272}), calls)
                self.assertIn(('norm_12345678', {'num_tokens': 257}), calls)
                self.assertIn(('attention', 257), calls)
                self.assertIn(('collective', 257), calls)

    def test_automatic_rows_and_no_cross_step_state(self):
        p, calls, key = predictor()
        auto = PaddingAwarePredictor(p, PaddingPolicy((16, 272, 512), (key,)))
        for n, eligible, expected in ((257, True, 272), (9, True, 16),
                                      (257, False, 257), (513, True, 513)):
            calls.clear()
            auto.estimate_step_latency(batch(n), eligible=eligible)
            self.assertIn((key, {'num_tokens': expected}), calls)
        self.assertEqual(auto.estimate_step_latency(batch(0)), 0)

    def test_legacy_and_exact_bucket_controls(self):
        p, calls, key = predictor()
        legacy = p.estimate_step_latency(batch(257))
        self.assertIn((key, {'num_tokens': 257}), calls)
        self.assertAlmostEqual(legacy, 2 * 2.57 + 2.57 + 3 + 4)
        auto = PaddingAwarePredictor(p, PaddingPolicy((16, 272), (key,)))
        self.assertEqual(auto.estimate_step_latency(batch(272)),
                         p.estimate_step_latency(batch(272)))

    def test_invalid_rows_fail_before_fallback(self):
        p, _, key = predictor()
        for rows in ({key: True}, {key: 0}, {key: 2.5}, {key: 280},
                     {'missing': 272}, {'Attention_aaaaaaaa': 272}):
            for api in ('estimate_step_latency', 'estimate_step_latency_log',
                        'estimate_step_latency_with_breakdown'):
                with self.subTest(rows=rows, api=api), self.assertRaises(ValueError):
                    getattr(p, api)(batch(257), execution_rows=rows)
        with self.assertRaises(TypeError):
            p.estimate_step_latency(batch(257), execution_rows=[])
        with self.assertRaises(ValueError):
            PaddingAwarePredictor(p, PaddingPolicy((272,), ('missing',)))

    def test_policy_dispatch_boundaries_and_controls(self):
        for sizes in ((), (1,), (1, 2, 4, 8, 16, 32, 256, 272, 512)):
            policy = PaddingPolicy(sizes, ('verified',))
            disabled = PaddingPolicy(sizes, ('verified',), enabled=False)
            for n in range(1, 8193):
                self.assertEqual(policy.resolve(n), next((s for s in sizes if s >= n), n))
                self.assertEqual(policy.resolve(n, eligible=False), n)
                self.assertEqual(disabled.resolve(n), n)
        for sizes in ((0,), (-1,), (True,), (8.5,)):
            with self.assertRaises(ValueError):
                PaddingPolicy(sizes, ('verified',))
        with self.assertRaises(ValueError):
            PaddingPolicy((8,), ())


if __name__ == '__main__':
    unittest.main()
