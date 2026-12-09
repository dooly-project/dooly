"""CPU regression tests: attribution, copies, noise, dedup and DB reuse.

Run: python -m unittest doolyprof.tests.execution_fingerprint_test -v
"""
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from doolyprof.profiler.execution import describe_execution, from_chrome_trace
from doolyprof.profiler.finput import ProfileInput
from doolyprof.profiler.module import ModuleInfo, ModuleComparator
from doolyprof.profiler.parser import Event, OperationHierarchy, HierarchicalTraceParser
from doolyprof.profiler.taint import DimensionType
from doolyprof.profiler.trace import TraceParser


def event(name, cat="cpu_op", ts=0, **args):
    return Event(cat=cat, name=name, ts=ts, dur=1, ev_idx=None,
                 external_id=None, python_id=None, python_parent_id=None, args=args)


def attach(parent, child):
    child.parent = parent
    parent.children[len(parent.children)] = child
    return child


def info(symbols=("compute<bf16>",), tokens=512):
    anchor = event("parent", cat="module")
    launcher = attach(anchor, event("aten::op"))
    for i, symbol in enumerate(symbols):
        attach(launcher, event(symbol, "kernel", ts=100 + i, stream=7))
    inp = ProfileInput("Tensor", "bfloat16",
                       [DimensionType.NUM_TOKENS, DimensionType.MODEL_CONFIG], [tokens, 128])
    return ModuleInfo("layer", "operation", [inp], is_module=True,
                      dtype="bfloat16", state_hash="same-config",
                      hierarchy=OperationHierarchy(anchor, anchor, anchor))


def signature(i):
    cmp = ModuleComparator()
    return cmp._hash_signature(cmp._module_signature(i))


class ExecutionFingerprintTest(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"DOOLY_EXECUTION_FINGERPRINT": "1"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_copy_before_or_after_compute_changes_identity(self):
        base = signature(info())
        self.assertNotEqual(base, signature(info(("copy_cast", "compute<bf16>"))))
        self.assertNotEqual(base, signature(info(("compute<bf16>", "copy_cast"))))

    def test_precision_specialization_changes_identity(self):
        self.assertNotEqual(signature(info()), signature(info(("compute<fp32>",))))

    def test_order_and_multiplicity_preserved(self):
        self.assertNotEqual(signature(info(("a", "b"))), signature(info(("b", "a"))))
        self.assertNotEqual(signature(info(("a",))), signature(info(("a", "a"))))

    def test_cpu_noise_names_ids_and_time_do_not_split(self):
        a, b = info(), info()
        b.module_name = "another-layer"
        b.anchor.name = "random-enclosing-name"
        b.anchor.ts = 100000
        launcher = next(iter(b.anchor.children.values()))
        launcher.name = "PythonSubclass"
        attach(b.anchor, event("unrelated CPU bookkeeping"))
        for child in launcher.children.values():
            child.ts += 100000
            child.dur = 999
            child.pid, child.tid = 400, 900
            child.external_id = 876
            child.args.update(stream=123, device=5, grid=[100, 1, 1])
        self.assertEqual(signature(a), signature(b))

    def test_probe_workload_is_scoped(self):
        self.assertNotEqual(signature(info(tokens=1)), signature(info(tokens=512)))

    def test_stream_ids_and_cross_stream_interleaving_are_not_identity(self):
        a, b = info(("a", "b")), info(("a", "b"))
        aa = list(next(iter(a.anchor.children.values())).children.values())
        bb = list(next(iter(b.anchor.children.values())).children.values())
        aa[1].args["stream"] = 8
        bb[0].args["stream"], bb[1].args["stream"] = 30, 40
        bb[0].ts, bb[1].ts = 500, 100
        self.assertEqual(signature(a), signature(b))

    def test_memcpy_and_memset_are_device_work(self):
        baseline = signature(info())
        for kind in ("gpu_memcpy", "gpu_memset"):
            i = info()
            attach(i.anchor, event("copy", "kernel", execution_kind=kind, bytes=4096))
            self.assertNotEqual(baseline, signature(i))

    def test_missing_device_evidence_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "No attributed"):
            signature(info(()))

    def test_json_roundtrip_and_record_validation(self):
        i = info()
        before = signature(i)
        loaded = ModuleInfo.from_dict(json.loads(json.dumps(i.to_dict())))
        self.assertEqual(before, signature(loaded))
        loaded.execution_fingerprint["streams"][0][0]["name"] = "tampered"
        with self.assertRaisesRegex(ValueError, "Invalid execution"):
            signature(loaded)

    def test_legacy_signatures_unchanged_when_disabled(self):
        with patch.dict(os.environ, {"DOOLY_EXECUTION_FINGERPRINT": "0"}):
            a, b = info(), info(("extra copy", "another kernel"))
            self.assertEqual(signature(a), signature(b))
            self.assertEqual(len(ModuleComparator()._module_signature(a)), 5)

    def test_dedup_splits_execution_and_preserves_record(self):
        a, b, c = info(), info(("copy_cast", "compute<bf16>")), info()
        grouped = TraceParser._deduplicate_module_infos([a, b, c])
        self.assertEqual(sorted(i.count for i in grouped), [1, 2])
        self.assertTrue(all(i.execution_fingerprint for i in grouped))

    def test_database_skips_same_execution_but_profiles_changed_and_legacy(self):
        old, same, changed = info(), info(), info(("copy_cast", "compute<bf16>"))
        with tempfile.TemporaryDirectory() as folder:
            path = folder + "/test.db"
            with sqlite3.connect(path) as db:
                from doolyprof.profiler.db import init_schema
                init_schema(db)
                db.execute("INSERT INTO results(signature_hash, device, engine) VALUES (?, 'gpu', 'same-engine')", (signature(old),))
            selected, _ = ModuleComparator().prune_overlaps(
                [[(same, None), (changed, None)]], ["model"], path,
                device="gpu", engine="same-engine")
            self.assertEqual(len(selected["model"]), 1)
            self.assertIs(selected["model"][0][0], changed)
            # Legacy measurements cannot authorize strict reuse, even when the
            # device/engine are equal. No dependency on a version mismatch.
            with patch.dict(os.environ, {"DOOLY_EXECUTION_FINGERPRINT": "0"}):
                legacy = signature(info())
            with sqlite3.connect(path) as db:
                db.execute("DELETE FROM results")
                db.execute("INSERT INTO results(signature_hash, device, engine) VALUES (?, 'gpu', 'same-engine')", (legacy,))
            selected, _ = ModuleComparator().prune_overlaps(
                [[(info(), None)]], ["model"], path, device="gpu", engine="same-engine")
            self.assertEqual(len(selected["model"]), 1)

    def test_execution_identity_and_missing_shapes_both_gate_reuse(self):
        from doolyprof.profiler.db import init_schema
        from doolyprof.profiler.shapes import shape_key
        old, same, changed = info(), info(), info(('copy_cast', 'compute<bf16>'))
        have = shape_key(dict(num_tokens=8, num_requests=1))
        missing = shape_key(dict(num_tokens=16, num_requests=1))
        for module in (same, changed):
            module.planned_shapes = frozenset({have, missing})
        with tempfile.TemporaryDirectory() as folder:
            path = folder + '/shapes.db'
            with sqlite3.connect(path) as db:
                init_schema(db)
                db.execute('INSERT INTO results(signature_hash,device,engine,num_tokens,num_requests,is_context) '
                           'VALUES (?, ?, ?, 8, 1, 0)', (signature(old), 'gpu', 'engine'))
            selected, all_ops = ModuleComparator().prune_overlaps(
                [[(same, None), (changed, None)]], ['model'], path, device='gpu', engine='engine')
            self.assertEqual(len(selected['model']), 2)
            self.assertEqual(same.allowed_shapes, {missing})
            self.assertEqual(changed.allowed_shapes, {have, missing})
            self.assertIn('execution', json.loads(all_ops['model'][0][3])[-1])

    def test_chrome_async_attribution_excludes_unrelated_work(self):
        def raw(cat, name, ts, dur=1, pid=1, tid=2, **args):
            return dict(cat=cat, name=name, ts=ts, dur=dur, pid=pid, tid=tid, args=args)
        trace = {"traceEvents": [
            raw("user_annotation", "TARGET", 10, 10),
            raw("cpu_op", "aten::copy_", 11, **{"External id": 42}),
            raw("kernel", "copy_cast", 100, pid=0, tid=7, **{"External id": 42}),
            raw("kernel", "unrelated", 12, pid=0, tid=7, **{"External id": 99}),
        ]}
        result = from_chrome_trace(trace, "TARGET", {"shape": [512]})
        self.assertEqual(result["streams"], [[{"kind": "kernel", "name": "copy_cast"}]])
        # Only the correlated external ID matters, not a GPU timestamp inside
        # the CPU marker. A CPU cast with no independent taint is included.
        trace["traceEvents"][2]["cat"] = "gpu_memcpy"
        result = from_chrome_trace(trace, "TARGET", {"shape": [512]})
        self.assertEqual(result["streams"][0][0]["kind"], "gpu_memcpy")

    def test_parser_keeps_transfers_only_in_strict_mode(self):
        data = [dict(cat="gpu_memcpy", name="Memcpy DtoD", ts=100, dur=1,
                     pid=0, tid=7, args={"External id": 42, "bytes": 4096})]
        parser = HierarchicalTraceParser(events=data)
        parser._parse_events(data)
        self.assertEqual(parser.kernels[0].args["execution_kind"], "gpu_memcpy")

    def test_compiled_replay_includes_sibling_copy_inside_module(self):
        i = info()
        module = i.anchor
        compiled = attach(module, event("compiled_function", "compile"))
        i.hierarchy.anchor = compiled
        i.hierarchy.nearest_module = module
        # The compute launcher is a sibling of the compiled annotation here;
        # the timed MODULE boundary must still include it.
        before = signature(i)
        i.execution_fingerprint = None
        attach(module, event("copy_after_compiled_region", "kernel", ts=200))
        self.assertNotEqual(before, signature(i))

    def test_sibling_work_outside_timed_anchor_is_excluded(self):
        i = info()
        before = signature(i)
        outer = event("whole_model", "module")
        attach(outer, i.anchor)
        attach(outer, event("unrelated kernel", "kernel"))
        i.execution_fingerprint = None
        self.assertEqual(before, signature(i))

    def test_native_parser_attributes_untainted_copy_and_async_kernel(self):
        def raw(cat, name, ts, dur=1, pid=1, tid=2, **args):
            return dict(cat=cat, name=name, ts=ts, dur=dur, pid=pid, tid=tid, args=args)
        events = [
            raw("user_annotation", "MODULE: Layer IN:[[NUM_TOKS(512), MODEL_CONFIG(128)]] DTYPES:[torch.bfloat16]", 10, 20),
            raw("cpu_op", "aten::_to_copy", 11, 3, **{"External id": 42}),
            raw("kernel", "conversion", 100, pid=0, tid=7, **{"External id": 42}),
            raw("cpu_op", "custom_compute", 15, 3, **{"External id": 43}),
            raw("kernel", "compute<fp32>", 101, pid=0, tid=7, **{"External id": 43}),
            raw("cpu_op", "unrelated", 40, 3, **{"External id": 44}),
            raw("kernel", "outside", 102, pid=0, tid=7, **{"External id": 44}),
        ]
        parser = HierarchicalTraceParser(events=events)
        parser.parse_from_events()
        record = describe_execution(parser.modules[0], {"shape": [512, 128]})
        self.assertEqual([e["name"] for e in record["streams"][0]], ["conversion", "compute<fp32>"])

    def test_runtime_correlation_fallback(self):
        def raw(cat, name, ts, dur=1, **args):
            return dict(cat=cat, name=name, ts=ts, dur=dur, pid=1, tid=2, args=args)
        trace = {"traceEvents": [
            raw("user_annotation", "TARGET", 10, 10),
            raw("cpu_op", "aten::copy_", 11, **{"External id": 42}),
            raw("cuda_runtime", "cudaLaunchKernel", 11, correlation=90, **{"External id": 42}),
            raw("kernel", "copy", 100, correlation=90),
        ]}
        record = from_chrome_trace(trace, "TARGET", {})
        self.assertEqual(record["streams"][0][0]["name"], "copy")


if __name__ == "__main__":
    unittest.main()
