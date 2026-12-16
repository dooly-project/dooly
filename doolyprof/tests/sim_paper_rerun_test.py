import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from doolyprof.tests.sim_paper_baseline import settings
from doolyprof.tests.sim_paper_rerun import prepare

class RerunTest(unittest.TestCase):
    def test_only_two_settings_change_and_workload_is_identical(self):
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/'before';root=Path(tmp)/'after';source.mkdir();root.mkdir()
            before=settings(source)
            (source/'runtime.json').write_text(json.dumps(dict(settings=before)))
            for name in ('actual.json','current.db'):(source/name).touch()
            (source/'cache-cpu-enabled-fast').mkdir()
            payload=b'[{"arrival_time":1,"output_len":16}]\n'
            (source/'workload.json').write_bytes(payload)
            prepare(source,root)
            expected=dict(before,load_format='dummy',async_scheduling=False)
            self.assertEqual(settings(root),expected)
            self.assertEqual((root/'workload.json').read_bytes(),payload)
            self.assertTrue(settings(source)['async_scheduling'])
            with self.assertRaises(ValueError):prepare(source,root)

    def test_extra_overrides_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'experiment-overrides.json').write_text(json.dumps(dict(load_format='dummy',async_scheduling=False,seed=0)))
            with self.assertRaises(ValueError):settings(root)
