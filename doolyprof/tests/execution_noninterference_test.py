"""CPU contracts for unaffected operations and compatibility boundaries."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from doolyprof.tests.execution_fingerprint_test import info, signature, event, attach
from doolyprof.profiler.finput import ProfileInput
from doolyprof.profiler.module import ModuleComparator, ModuleInfo
from doolyprof.profiler.trace import TraceParser


class NoninterferenceTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"DOOLY_EXECUTION_FINGERPRINT": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_disabled_matches_explicit_legacy_signature(self):
        cmp = ModuleComparator()
        with patch.dict(os.environ, {"DOOLY_EXECUTION_FINGERPRINT": "0"}):
            for op in ("aten::mm", "aten::sum", "aten::softmax", "custom::attention",
                       "aten::linear", "aten::layer_norm", "aten::silu", "aten::cat",
                       "aten::gather", "aten::add", "custom::rope", "custom::rms_norm"):
                for dtype in ("float16", "bfloat16", "float32"):
                    for tokens in (1, 32, 512):
                        with self.subTest(op=op, dtype=dtype, tokens=tokens):
                            i = info(tokens=tokens)
                            i.operation_name, i.dtype = op, dtype
                            i.inputs[0].dtype = dtype
                            legacy = (op, (("input0_dim1", 128),), "same-config",
                                      dtype, i.input_dtypes())
                            expected = hashlib.sha256(json.dumps(legacy, sort_keys=True,
                                                                  default=str).encode()).hexdigest()
                            self.assertEqual(signature(i), expected)
                            self.assertEqual(cmp._module_signature(i), legacy)
                            self.assertIsNone(i.execution_fingerprint)

    def test_disabled_dedup_does_not_inspect_device_work(self):
        with patch.dict(os.environ, {"DOOLY_EXECUTION_FINGERPRINT": "0"}):
            a, b = info(()), info(("completely different",))
            grouped = TraceParser._deduplicate_module_infos([a, b])
            self.assertEqual([i.count for i in grouped], [2])
            self.assertIsNone(grouped[0].execution_fingerprint)

    def test_collectives_are_exempt_from_device_guard(self):
        i = info(())
        i.is_collective_op = True
        self.assertEqual(i.execution_key(), ())
        self.assertEqual(len(ModuleComparator()._module_signature(i)), 5)

    def test_existing_semantic_fields_still_split_identical_execution(self):
        base = info()
        baseline = signature(base)
        for field, value in (("operation_name", "other_op"), ("dtype", "float32"),
                             ("state_hash", "different-config")):
            changed = copy.deepcopy(base)
            setattr(changed, field, value)
            self.assertNotEqual(baseline, signature(changed))
        changed = copy.deepcopy(base)
        changed.inputs[0].actual_shape[1] = 256
        self.assertNotEqual(baseline, signature(changed))

    def test_record_survives_json_and_environment_change(self):
        i = info()
        expected = signature(i)
        restored = ModuleInfo.from_dict(json.loads(json.dumps(i.to_dict())))
        # An already recorded guard is sticky, even in a resolver whose env
        # wasn't inherited. Disabling must not silently downgrade its identity.
        with patch.dict(os.environ, {"DOOLY_EXECUTION_FINGERPRINT": "0"}):
            self.assertEqual(signature(restored), expected)

    def test_transfer_sizes_split_but_noise_metadata_does_not(self):
        def transferred(size):
            i = info()
            attach(i.anchor, event("Memcpy DtoD", "gpu_memcpy", bytes=size))
            return i
        a, b = transferred(4096), transferred(8192)
        self.assertNotEqual(signature(a), signature(b))
        c = transferred(4096)
        c.anchor.children[1].args.update(correlation=999, address="0x123", duration=90)
        self.assertEqual(signature(a), signature(c))

    def test_input_strides_and_tensorlist_elements_are_recorded(self):
        a, b = info(), info()
        a.anchor.args["Input Strides"] = [[128, 1]]
        b.anchor.args["Input Strides"] = [[256, 2]]
        self.assertNotEqual(signature(a), signature(b))
        a, b = info(), info()
        for i in (a, b):
            i.inputs = [ProfileInput("TensorList", "bfloat16", [], [],
                                     elements=[i.inputs[0]])]
        b.inputs[0].elements[0].dtype = "float32"
        self.assertNotEqual(signature(a), signature(b))

    def test_missing_or_corrupt_evidence_fails_instead_of_reusing(self):
        i = info()
        signature(i)
        for mutate in (lambda r: r.update(schema_version=2),
                       lambda r: r.pop("sha256"),
                       lambda r: r["probe"].update(inputs=[])):
            changed = copy.deepcopy(i)
            mutate(changed.execution_fingerprint)
            with self.assertRaises(ValueError):
                signature(changed)
        cyclic = info()
        attach(next(iter(cyclic.anchor.children.values())), cyclic.anchor)
        with self.assertRaises(ValueError):
            signature(cyclic)

    def test_database_device_engine_overwrite_and_unaffected_control(self):
        cmp = ModuleComparator()
        with tempfile.TemporaryDirectory() as folder:
            path = folder + "/reuse.db"
            base, control = info(), info()
            control.operation_name = "unaffected_control"
            with sqlite3.connect(path) as db:
                from doolyprof.profiler.db import init_schema
                init_schema(db)
                db.executemany("INSERT INTO results(signature_hash, device, engine) VALUES (?, 'gpu-a', 'engine-a')",
                               [(signature(base),), (signature(control),)])
            original = Path(path).read_bytes()
            for device, engine, overwrite, expected in (
                ("gpu-a", "engine-a", False, 0),
                ("gpu-b", "engine-a", False, 2),
                ("gpu-a", "engine-b", False, 2),
                ("gpu-a", "engine-a", True, 2),
            ):
                selected, _ = cmp.prune_overlaps([[(base, None), (control, None)]],
                    ["model"], path, device=device, engine=engine, overwrite=overwrite)
                self.assertEqual(len(selected["model"]), expected)
            changed = info(("copy", "compute<bf16>"))
            selected, _ = cmp.prune_overlaps([[(changed, None), (control, None)]],
                ["model"], path, device="gpu-a", engine="engine-a")
            self.assertEqual([m.operation_name for m, *_ in selected["model"]], ["operation"])
            self.assertEqual(Path(path).read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
