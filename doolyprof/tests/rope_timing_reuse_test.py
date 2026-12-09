"""CPU checks for conservative RoPE latency-sharing screening."""
import unittest
import json
from pathlib import Path
import tempfile
from doolyprof.tests.rope_timing_reuse import assess, result_files, read_results


def rows(times, kernel="rope"):
    return [dict(median_us=t, device_work=[[dict(kind="kernel", name=kernel)]],
                 module_state_hash="state", output_sample=[0.5]) for t in times]


class ReuseScreenTest(unittest.TestCase):
    def test_reader_excludes_trace_and_metadata_objects(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = dict(version="0.31.0", theta=10000, capacity=32768, tokens=1, repeat=0, status="ok")
            (root / "v0.31.0-r0.json").write_text(json.dumps([row]))
            (root / "v0.31.0-r0-theta10000-cap32768-t1.trace.json").write_text('{"traceEvents": []}')
            (root / "run_metadata.json").write_text('{"clean_start": true}')
            self.assertEqual([p.name for p in result_files(root)], ["v0.31.0-r0.json"])
            self.assertEqual(read_results(root), ([row], []))

    def test_invalid_process_result_is_reported_without_string_iteration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "v0.31.0-r0.json").write_text('{"unexpected": "object"}')
            values, errors = read_results(root)
            self.assertEqual(values, [])
            self.assertEqual(len(errors), 1)

    def test_same_time_and_device_work_is_candidate(self):
        self.assertTrue(assess(rows([10, 10.1, 10.2]), rows([10.1, 10.2, 10.3]))["candidate"])

    def test_same_kernel_but_large_table_cost_is_rejected(self):
        self.assertFalse(assess(rows([30, 30.1, 30.2]), rows([100, 100.1, 100.2]))["candidate"])

    def test_noise_or_missing_repeats_rejected(self):
        self.assertFalse(assess(rows([10, 14, 10]), rows([10, 10, 10]))["candidate"])
        self.assertFalse(assess(rows([10, 10]), rows([10, 10, 10]))["candidate"])

    def test_changed_execution_rejected_even_with_same_time(self):
        self.assertFalse(assess(rows([10, 10, 10]), rows([10, 10, 10], "different"))["candidate"])


if __name__ == "__main__":
    unittest.main()
