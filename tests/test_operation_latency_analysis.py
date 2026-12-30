"""Synthetic call-order diagnostics only; no benchmark execution."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from analyze_operation_latency import describe, quantile


class CallOrderDiagnosticsTests(unittest.TestCase):
    def test_unequal_bins_retain_every_call(self):
        values = list(range(1, 24))
        result = describe(values)
        self.assertEqual(sum(b['call_count'] for b in result['bins']), len(values))
        self.assertEqual(result['bins'][0]['first_call'], 1)
        self.assertEqual(result['bins'][-1]['last_call'], 23)
        weighted = sum(b['mean_us'] * b['call_count'] for b in result['bins']) / len(values)
        self.assertAlmostEqual(weighted, result['mean_us'])

    def test_late_cluster_not_described_as_initial_warmup(self):
        result = describe([1000] * 90 + [10000] * 10)
        self.assertEqual(result['first_decile_mean_us'], 1)
        self.assertEqual(result['last_decile_mean_us'], 10)
        self.assertEqual(result['slow_percent'], 10)
        self.assertEqual(result['longest_slow_call_streak'], 10)
        self.assertEqual(result['mean_us'], 1.9)

    def test_stable_but_shifted_repeat_is_not_outlier_filtered(self):
        slow = describe([3000] * 20)
        fast = describe([1000] * 20)
        self.assertEqual(slow['slow_percent'], 0)
        self.assertEqual(slow['mean_us'] / fast['mean_us'], 3)

    def test_interpolation_and_invalid_samples(self):
        self.assertEqual(quantile([1, 3], .5), 2)
        for values in ([1] * 9, [0] * 10, [True] * 10):
            with self.assertRaises(ValueError):
                describe(values)
