"""Timing aliases preserve semantic identity and scope fallback."""
import base64
import copy
import hashlib
import json
import os
import sqlite3
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from doolyprof.profiler.execution import canonical_json
from doolyprof.profiler.finput import ProfileInput
from doolyprof.profiler.module import ModuleInfo, ModuleComparator, parent_state_hash
from doolyprof.profiler.parser import Event, OperationHierarchy, HierarchicalTraceParser
from doolyprof.profiler.taint import DimensionType as D
from doolyprof.profiler.theta_reuse import source_record, POLICY
from doolyprof.profiler.trace import TraceParser
from doolyprof.tests.execution_fingerprint_test import event, attach, signature
from doolyprof.tracer.hooks import _extract_module_state_hash


def signed(record):
    record = dict(record)
    record.pop('sha256', None)
    record['sha256'] = hashlib.sha256(canonical_json(record).encode()).hexdigest()
    return record


def sample(theta=10000.0, capacity=32768, copy_kernel=False):
    parent = event('RotaryEmbedding', 'module', state_hash='semantic-' + str(theta))
    record = signed(dict(policy=POLICY, theta=theta, engine='vllm-0.31.0',
                         cache_shape=[capacity, 128], cache_dtype='torch.bfloat16',
                         state_hash=parent.args['state_hash'], timing_state_hash='without-theta'))
    parent.args['theta_timing'] = record
    raw = attach(parent, event('_C::rotary_embedding'))
    raw.args['Input Strides'] = [[1], [3584, 1], [512, 1], [], [128, 1], []]
    attach(raw, event('rotary<bf16,bf16>', 'kernel', ts=100, stream=7))
    if copy_kernel:
        attach(raw, event('copy', 'kernel', ts=99, stream=7))
    def tensor(dtype, shape):
        return ProfileInput('Tensor', dtype, [D.MODEL_CONFIG]*len(shape), shape)
    inputs = [tensor('int64', [128]), tensor('bfloat16', [128, 3584]),
              tensor('bfloat16', [128, 512]), ProfileInput('Scalar', '', [], [], '128'),
              tensor('bfloat16', [capacity, 128]), ProfileInput('Scalar', '', [], [], 'True')]
    return ModuleInfo('rotary_embedding', '_C::rotary_embedding', inputs,
                      dtype='bfloat16', hierarchy=OperationHierarchy(raw, parent, parent))


class ThetaReuseTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, DOOLY_EXECUTION_FINGERPRINT='1', DOOLY_ROPE_THETA_REUSE='1')
        env.start()
        self.addCleanup(env.stop)

    def test_theta_alias_preserves_full_parent_state(self):
        a, b = sample(), sample(1000000.0)
        self.assertNotEqual(parent_state_hash(a), parent_state_hash(b))
        self.assertEqual(signature(a), signature(b))
        self.assertNotEqual(a.theta_timing_record['state_hash'], b.theta_timing_record['state_hash'])
        self.assertEqual(a.theta_timing_record['theta'], 10000.0)

    def test_flag_off_and_missing_evidence_keep_theta_separate(self):
        with patch.dict(os.environ, DOOLY_ROPE_THETA_REUSE='0'):
            self.assertNotEqual(signature(sample()), signature(sample(1000000.0)))
        a, b = sample(), sample(1000000.0)
        del a.nearest_module.args['theta_timing']
        del b.nearest_module.args['theta_timing']
        self.assertNotEqual(signature(a), signature(b))

    def test_layoutless_trace_falls_back_without_explicit_call_layout(self):
        a, b = sample(), sample(1000000.0)
        del a.anchor.args['Input Strides']
        del b.anchor.args['Input Strides']
        self.assertNotEqual(signature(a), signature(b))

    def test_explicit_module_call_layout_fallback(self):
        a, b = sample(), sample(1000000.0)
        for i in (a, b):
            del i.anchor.args['Input Strides']
            rec = i.nearest_module.args['theta_timing']
            rec['call_inputs'] = [dict(shape=t.actual_shape, strides=s, dtype='torch.' + t.dtype,
                                      device_type='cuda') for t, s in zip(i.inputs[:3], [[1], [3584, 1], [512, 1]])]
            i.nearest_module.args['theta_timing'] = signed(rec)
        self.assertEqual(signature(a), signature(b))

    def test_copy_capacity_and_other_config_still_split(self):
        a = signature(sample())
        self.assertNotEqual(a, signature(sample(1000000.0, copy_kernel=True)))
        self.assertNotEqual(a, signature(sample(1000000.0, capacity=131072)))
        b = sample(1000000.0)
        rec = b.nearest_module.args['theta_timing']
        rec['timing_state_hash'] = 'changed-other-config'
        b.nearest_module.args['theta_timing'] = signed(rec)
        self.assertNotEqual(a, signature(b))

    def test_unscoped_ops_modules_dtype_or_workload_never_alias(self):
        for field, value in (('operation_name', 'other::rotary_embedding'), ('is_module', True)):
            a, b = sample(), sample(1000000.0)
            for i in (a, b):
                setattr(i, field, value)
                if i.is_module:
                    i.state_hash = i.nearest_module.args['state_hash']
            self.assertNotEqual(signature(a), signature(b))
        for change in ('dtype', 'width', 'layout'):
            a, b = sample(), sample(1000000.0)
            for i in (a, b):
                if change == 'dtype':
                    i.inputs[4].dtype = 'float32'
                elif change == 'width':
                    i.inputs[1].actual_shape[1] = 4096
                else:
                    i.anchor.args['Input Strides'][1] = [7168, 2]
            self.assertNotEqual(signature(a), signature(b))

    def test_json_roundtrip_stays_guarded_and_corruption_fails(self):
        a = sample()
        expected = signature(a)
        loaded = ModuleInfo.from_dict(json.loads(json.dumps(a.to_dict())))
        with patch.dict(os.environ, DOOLY_ROPE_THETA_REUSE='0', DOOLY_EXECUTION_FINGERPRINT='0'):
            self.assertEqual(signature(loaded), expected)
        loaded.theta_timing_record['theta'] = 99
        with self.assertRaisesRegex(ValueError, 'Invalid theta'):
            signature(loaded)

    def test_serialized_out_of_scope_layout_keeps_semantic_discriminator(self):
        loaded = []
        for theta in (10000.0, 1000000.0):
            i = sample(theta)
            signature(i)
            i = ModuleInfo.from_dict(json.loads(json.dumps(i.to_dict())))
            i.execution_fingerprint['probe']['input_strides'][1] = [7168, 2]
            i.execution_fingerprint = signed(i.execution_fingerprint)
            loaded.append(i)
        self.assertNotEqual(signature(loaded[0]), signature(loaded[1]))

    def test_dedup_and_database_reuse_and_copy_remeasurement(self):
        grouped = TraceParser._deduplicate_module_infos([sample(), sample(1000000.0)])
        self.assertEqual(len(grouped), 1)
        self.assertEqual(grouped[0].count, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = tmp + '/reuse.db'
            with sqlite3.connect(path) as db:
                from doolyprof.profiler.db import init_schema
                init_schema(db)
                db.execute('INSERT INTO results(signature_hash, device, engine) VALUES (?, ?, ?)',
                           (signature(sample()), 'gpu', 'vllm-0.31.0'))
            selected, _ = ModuleComparator().prune_overlaps(
                [[(sample(1000000.0), None), (sample(1000000.0, copy_kernel=True), None)]],
                ['model'], path, device='gpu', engine='vllm-0.31.0')
            self.assertEqual(len(selected['model']), 1)

    def test_parser_retains_timing_metadata_and_full_state(self):
        rec = sample().nearest_module.args['theta_timing']
        encoded = base64.urlsafe_b64encode(json.dumps(rec).encode()).decode()
        raw = dict(cat='user_annotation', name=f'MODULE: RotaryEmbedding IN:[] DTYPES:[] TIMING:{encoded} STATE:full PATH:layer.rope',
                   ts=0, dur=2, pid=1, tid=1, args={})
        parser = HierarchicalTraceParser(events=[raw])
        parser._parse_events([raw])
        self.assertEqual(parser.modules[0].args['theta_timing'], rec)
        self.assertEqual(parser.modules[0].args['state_hash'], 'full')
        self.assertEqual(parser.modules[0].args['module_path'], 'layer.rope')

    def test_source_only_excludes_base_and_rejects_subclasses(self):
        cache = types.SimpleNamespace(shape=[32768, 128], dtype=torch.bfloat16,
                                      device=types.SimpleNamespace(type='cuda'), is_contiguous=lambda: True)
        cls = type('RotaryEmbedding', (), {'__module__': 'vllm.model_executor.layers.rotary_embedding.base'})
        def module(theta):
            m = cls()
            vars(m).update(base=theta, head_size=128, rotary_dim=128,
                           max_position_embeddings=32768, is_neox_style=True, cos_sin_cache=cache)
            return m
        with patch('importlib.metadata.version', return_value='0.31.0'):
            a, b = module(10000.0), module(1000000.0)
            ra, rb = source_record(a, _extract_module_state_hash), source_record(b, _extract_module_state_hash)
            self.assertNotEqual(ra['state_hash'], rb['state_hash'])
            self.assertEqual(ra['timing_state_hash'], rb['timing_state_hash'])
            b.max_position_embeddings = 131072
            self.assertNotEqual(ra['timing_state_hash'], source_record(b, _extract_module_state_hash)['timing_state_hash'])
            sub = type('ScaledRotaryEmbedding', (cls,), {})()
            vars(sub).update(vars(a))
            self.assertIsNone(source_record(sub, _extract_module_state_hash))
        with patch('importlib.metadata.version', return_value='0.20.2'):
            self.assertIsNone(source_record(a, _extract_module_state_hash))


if __name__ == '__main__':
    unittest.main()
