"""CPU regressions for config interventions and loaded-quantization checks."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('variants_under_test', Path(__file__).with_name('model_variants.py'))
variants = importlib.util.module_from_spec(spec)
spec.loader.exec_module(variants)


class ModelVariantsTest(unittest.TestCase):
    def test_safetensors_header_preserves_quantized_layer_discovery(self):
        import struct
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source';source.mkdir()
            config=dict(rope_theta=10000,quantization_config=dict(quant_method='gptq',modules_in_block_to_quantize=None))
            (source/'config.json').write_text(json.dumps(config))
            header=json.dumps({'model.layers.0.self_attn.q_proj.qweight':
                dict(dtype='I32',shape=[8,8],data_offsets=[0,256])}).encode()
            header+=b' '*((-len(header))%8)
            (source/'model.safetensors').write_bytes(struct.pack('<Q',len(header))+header+bytes(256))
            out=Path(temp)/'variant'
            manifest=variants.build_variant(source,out,'theta_x2')
            with (out/'model.safetensors').open('rb') as file:
                size=struct.unpack('<Q',file.read(8))[0]
                actual=json.loads(file.read(size))
            self.assertEqual(actual['model.layers.0.self_attn.q_proj.qweight']['dtype'],'I32')
            self.assertEqual(len(manifest['safetensors_references']),1)

    def test_only_requested_field_changes_and_sidecars_survive(self):
        for variant, field in [('theta_x2', 'rope_theta'), ('table_x2', 'max_position_embeddings')]:
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / 'source'
                source.mkdir()
                config = dict(rope_theta=10000, max_position_embeddings=4096,
                              quantization_config=dict(quant_method='gptq', bits=4, group_size=128),
                              compression_config=dict(format='packed'), unknown_vendor_metadata=[1, 2])
                (source / 'config.json').write_text(json.dumps(config))
                sidecar = b'{"bits":4,"quant_method":"gptq"}\n'
                for name in ('quantize_config.json', 'quant_config.json', 'tokenizer_config.json'):
                    (source / name).write_bytes(sidecar)
                (source / 'model.safetensors').write_bytes(b'weights')
                out = Path(tmp) / 'variant'
                manifest = variants.build_variant(source, out, variant)
                expected = copy.deepcopy(config)
                expected[field] *= 2
                self.assertEqual(json.loads((out / 'config.json').read_text()), expected)
                self.assertEqual(json.loads((source / 'config.json').read_text()), config)
                for name in ('quantize_config.json', 'quant_config.json', 'tokenizer_config.json'):
                    self.assertEqual((out / name).read_bytes(), sidecar)
                self.assertTrue((out / 'model.safetensors').is_symlink())
                self.assertEqual((out/'model.safetensors').resolve(),(source/'model.safetensors').resolve())
                self.assertEqual((out/'model.safetensors').read_bytes(),b'weights')
                self.assertEqual(manifest['changes'], [dict(path=[field], before=config[field], after=expected[field])])
                with self.assertRaises(FileExistsError):
                    variants.build_variant(source, out, variant)

    def test_nested_architecture_changes_never_touch_quantization_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source'
            source.mkdir()
            quant = dict(quant_method='gptq', rope_theta=123)
            config = dict(text_config=dict(rope_parameters=dict(rope_theta=10000),
                                           quantization_config=quant), quantization_config=quant)
            (source / 'config.json').write_text(json.dumps(config))
            out = Path(tmp) / 'variant'
            manifest = variants.build_variant(source, out, 'theta_x2')
            actual = json.loads((out / 'config.json').read_text())
            self.assertEqual(actual['text_config']['rope_parameters']['rope_theta'], 20000)
            self.assertEqual(actual['quantization_config'], quant)
            self.assertEqual(actual['text_config']['quantization_config'], quant)
            self.assertEqual(len(manifest['changes']), 1)

    def test_invalid_or_absent_fields_fail_before_creating_output(self):
        for config in ({}, {'rope_theta': True}, {'rope_theta': -1}, {'rope_theta': '10000'}):
            with self.subTest(config=config), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / 'source'
                source.mkdir()
                (source / 'config.json').write_text(json.dumps(config))
                out = Path(tmp) / 'variant'
                with self.assertRaises(ValueError):
                    variants.build_variant(source, out, 'theta_x2')
                self.assertFalse(out.exists())

    def test_source_and_nested_destinations_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            for destination in (source, source / 'variant'):
                with self.assertRaises(ValueError):
                    variants.build_variant(source, destination, 'theta_x2')

    def test_actual_loaded_method_and_parameter_schema_must_match(self):
        baseline = dict(version='0.31.0', module_path='model.layers.0.self_attn.qkv_proj',
                        quant_method='vllm.GPTQMarlinLinearMethod',
                        parameters=dict(qweight=dict(shape=[128, 256], dtype='torch.int32', stride=[256, 1])))
        self.assertTrue(variants.require_same_loaded_quantization(baseline, copy.deepcopy(baseline)))
        for key, value in [('quant_method', 'vllm.UnquantizedLinearMethod'), ('version', 'other'),
                           ('parameters', dict(weight=dict(shape=[1024, 256], dtype='torch.bfloat16'))),
                           ('module_path', 'another.layer')]:
            with self.subTest(field=key):
                candidate = copy.deepcopy(baseline)
                candidate[key] = value
                with self.assertRaisesRegex(RuntimeError, key):
                    variants.require_same_loaded_quantization(baseline, candidate)
        with self.assertRaises(RuntimeError):
            variants.require_same_loaded_quantization({}, {})

    def test_quant_panel_builds_and_checks_fresh_variants(self):
        matrix_spec = importlib.util.spec_from_file_location('variant_matrix', Path(__file__).with_name('diagnostic_matrix.py'))
        matrix = importlib.util.module_from_spec(matrix_spec)
        matrix_spec.loader.exec_module(matrix)
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / 'original'
                source.mkdir()
                (source / 'config.json').write_text(json.dumps(dict(rope_theta=10000,
                    max_position_embeddings=4096, quantization_config=dict(quant_method='gptq'))))
                jobs = []
                for index in range(3):
                    folder = root / str(index)
                    folder.mkdir()
                    (folder / 'model.json').write_text(json.dumps(dict(path=str(source))))
                    (folder / 'variant-model').mkdir()
                    jobs.append(dict(folder=folder))
                out = root / 'out'
                out.mkdir()
                args = types.SimpleNamespace(gpu=0, campaign=root, python_old='old', python_current='new', tokens=[128])

                def child(command, env, folder, cwd):
                    record = dict(version='same', module_path='qkv', quant_method='GPTQMarlin',
                                  parameters=dict(qweight=dict(shape=[8, 8], dtype='int32')))
                    if corrupt and folder.name.endswith('preserved-theta'):
                        record['quant_method'] = 'UnquantizedLinearMethod'
                    (folder / 'probe.json').write_text(json.dumps(record))

                with mock.patch.dict('sys.modules', {'model_variants': variants}), \
                     mock.patch.object(matrix, 'require_idle'), \
                     mock.patch.object(matrix, 'job', side_effect=jobs), \
                     mock.patch.object(matrix, 'run_child', side_effect=child), \
                     mock.patch.object(matrix, 'quant_decisions', return_value=dict(passed=True)) as decide:
                    if corrupt:
                        with self.assertRaisesRegex(RuntimeError, 'quant_method'):
                            matrix.quant(args, out)
                        decide.assert_not_called()
                    else:
                        matrix.quant(args, out)
                        self.assertEqual(len(decide.call_args[0][0]), 18)
                        for name in ('theta_x2', 'table_x2'):
                            config = json.loads((out / ('preserved-' + name) / 'config.json').read_text())
                            self.assertEqual(config['quantization_config'], dict(quant_method='gptq'))


if __name__ == '__main__':
    unittest.main()
