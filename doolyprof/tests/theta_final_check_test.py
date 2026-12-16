import unittest
from doolyprof.tests.theta_final_check import summarize


class PairedDecisionTest(unittest.TestCase):
    def test_small_stable_paired_difference_passes(self):
        self.assertTrue(summarize([0.1, -0.1, 0.2, 0.0, 0.1, -0.2] * 10, 5)["pass"])

    def test_real_effect_fails(self):
        self.assertFalse(summarize([2.0] * 60, 5)["pass"])

    def test_zero_median_does_not_hide_large_noise(self):
        self.assertFalse(summarize([-3, 3] * 30, 5)["pass"])

    def test_missing_or_nonfinite_samples_fail(self):
        self.assertFalse(summarize([0.0] * 59, 5)["pass"])
        self.assertFalse(summarize([float("nan")] * 60, 5)["pass"])


if __name__ == "__main__":
    unittest.main()
