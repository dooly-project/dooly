import unittest
import json
from pathlib import Path
import tempfile
from doolyprof.tests.timing_release_matrix import cells, validate_samples, validate_completed


class TimingReleaseMatrixTest(unittest.TestCase):
    def test_full_unique_matrix_includes_transfers_and_both_layouts(self):
        planned = list(cells())
        self.assertEqual(len(planned), 216)
        self.assertEqual(len(set(planned)), 216)
        for op in ('linear', 'copy', 'cast'):
            self.assertIn((op, 'bfloat16', 512, 'strided', 'copy'), planned)
        self.assertEqual(len(planned)*4*3*3, 7776)

    def test_invalid_timings_cannot_be_reported_as_success(self):
        for samples in ([], [0], [-1], [float('nan')], [float('inf')]):
            with self.subTest(samples=samples), self.assertRaises(AssertionError):
                validate_samples(samples)
        validate_samples([.001, .004])

    def test_resume_rejects_success_flag_without_complete_raw_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/'raw-0'
            folder.mkdir()
            (folder/'report.json').write_text(json.dumps(dict(passed=True)))
            (folder/'timings.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                validate_completed(root, 'raw-0', 3, 3, 100)

    def test_resume_rejects_unsuccessful_panel(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/'native-before'
            folder.mkdir()
            (folder/'report.json').write_text(json.dumps(dict(pass_=False)))
            with self.assertRaisesRegex(ValueError, 'successful report'):
                validate_completed(root, 'native-before', 3, 3, 100)


if __name__ == '__main__':
    unittest.main()
