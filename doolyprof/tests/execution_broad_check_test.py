"""Report completeness tests, independent of CUDA availability."""
from contextlib import redirect_stdout
import io
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from doolyprof.tests import execution_broad_check as broad


class BroadReportTest(unittest.TestCase):
    def fixture(self, folder):
        for repeat in range(3):
            rows = []
            for op, dtype, tokens, layout, variant in itertools.product(
                    broad.OPS, broad.DTYPES, broad.TOKENS, broad.LAYOUTS, broad.VARIANTS):
                rows.append(dict(op=op, dtype=dtype, tokens=tokens, layout=layout,
                    variant=variant, repeat=repeat, pass_=True,
                    record={'sha256': 'same' if variant in ('baseline', 'outside_noise') else variant}))
            broad.write(folder / f'worker-{repeat}.json', rows)

    @patch('doolyprof.tests.execution_matrix.reuse_count',
           side_effect=lambda old, new, strict: int(strict and old != new))
    def test_complete_report_and_missing_process(self, _):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            self.fixture(folder)
            self.assertTrue(broad.analyze(folder, 3))
            (folder / 'worker-2.json').unlink()
            self.assertFalse(broad.analyze(folder, 3))

    @patch('doolyprof.tests.execution_matrix.reuse_count', return_value=0)
    def test_changed_execution_cannot_silently_reuse(self, _):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            self.fixture(folder)
            self.assertFalse(broad.analyze(folder, 3))


class BroadPreflightTest(unittest.TestCase):
    def test_transient_utilization_can_settle(self):
        check = unittest.mock.Mock(side_effect=[([0], {1: 'running kernels (7% utilization)'}),
                                                ([0, 1], {})])
        pause = unittest.mock.Mock()
        broad.wait_for_idle(1, check, pause=pause)
        self.assertEqual(check.call_count, 2)
        pause.assert_called_once_with(1)

    def test_persistent_utilization_is_rejected(self):
        check = unittest.mock.Mock(return_value=([], {1: 'running kernels (7% utilization)'}))
        with self.assertRaisesRegex(RuntimeError, 'idle GPU'):
            broad.wait_for_idle(1, check, pause=lambda _: None, attempts=2)
        self.assertEqual(check.call_count, 2)

    def test_memory_or_other_user_refusal_is_not_retried(self):
        for reason in ('6.4 GiB in use', 'processes of other users (pid 42)'):
            check = unittest.mock.Mock(return_value=([], {1: reason}))
            with self.assertRaises(RuntimeError):
                broad.wait_for_idle(1, check, pause=lambda _: None)
            self.assertEqual(check.call_count, 1)

    def test_empty_preflight_directory_can_be_reused_but_evidence_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/'broad'
            out.mkdir()
            broad.prepare_output(out)
            (out/'worker-0.json').write_text('evidence')
            with self.assertRaises(FileExistsError):
                broad.prepare_output(out)
            self.assertEqual((out/'worker-0.json').read_text(), 'evidence')


if __name__ == '__main__':
    unittest.main()
