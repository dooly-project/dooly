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


if __name__ == '__main__':
    unittest.main()
