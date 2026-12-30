"""Pure synthetic bridge comparisons; no acquisition or model execution."""
from copy import deepcopy
import math
import unittest

from energy_benchmark.benchmark.bridge_comparison import (
    MODELS, TARGETS, describe, conditions_from_runs, compare_conditions,
)


def runs(scale=1.0, prefix='old'):
    return [{'model': model, 'batch_size': batch, 'repeat_index': repeat,
             'run_id': f'{prefix}-{model}-{batch}-{repeat}', 'checkpoint_sha256': model,
             'measured_images': 300, 'estimated_energy_per_image_j': scale * 100.,
             'wall_clock_measured_duration_s': scale * 30.}
            for model in MODELS for batch in (1, 2, 4) for repeat in (1, 2, 3)]


class BridgeComparisonTests(unittest.TestCase):
    def test_three_repeat_mean_sample_sd_and_cv(self):
        result = describe([1., 2., 3.])
        self.assertEqual(result['mean'], 2.)
        self.assertEqual(result['sample_stddev'], 1.)
        self.assertEqual(result['cv_percent'], 50.)

    def test_invalid_repeat_values_are_not_imputed(self):
        for values in ([1., 2.], [0, 1, 2], [-1, 1, 2], [True, 1, 2], [math.nan, 1, 2], [math.inf, 1, 2]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                describe(values)

    def test_wall_time_is_divided_before_averaging(self):
        source = runs()
        for row in source:
            row['wall_clock_measured_duration_s'] = 3. * row['repeat_index']
        condition = conditions_from_runs(source)[0]
        self.assertEqual(condition[TARGETS[1]]['values'], [10., 20., 30.])
        self.assertEqual(condition[TARGETS[1]]['mean'], 20.)

    def test_all_nine_conditions_keep_original_repeat_ids(self):
        rows = conditions_from_runs(runs())
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(row['repeat_count'] == 3 for row in rows))
        self.assertEqual(len({v for row in rows for v in row['run_ids']}), 27)

    def test_missing_duplicate_or_changed_workload_fails(self):
        sources = [runs()[:-1], runs()]
        sources[1][-1] = deepcopy(sources[1][0])
        a = runs(); a[0]['measured_images'] = 100; sources.append(a)
        b = runs(); b[0]['checkpoint_sha256'] = 'changed'; sources.append(b)
        c = runs(); c[0]['batch_size'] = True; sources.append(c)
        for source in sources:
            with self.subTest(source=source[0]), self.assertRaises(ValueError):
                conditions_from_runs(source)

    def test_exact_positive_and_negative_ten_percent_trigger(self):
        old = conditions_from_runs(runs())
        for value in (90., 110.):
            new = deepcopy(old)
            for row in new:
                row[TARGETS[0]] = describe([value] * 3)
            compared = compare_conditions(old, new)
            self.assertEqual(compared['status'], 'review_required')
            flagged = [r for r in compared['comparisons'] if r['review_flag']]
            self.assertEqual(len(flagged), 9)
            self.assertTrue(all(r['target'] == TARGETS[0] for r in flagged))
            self.assertTrue(all(r['absolute_relative_difference'] == .1 for r in flagged))

    def test_below_threshold_does_not_authorize_pooling(self):
        result = compare_conditions(conditions_from_runs(runs()), conditions_from_runs(runs(1.09, 'new')))
        self.assertEqual(result['status'], 'no_threshold_flag')
        self.assertFalse(result['automatic_pooling_authorized'])
        self.assertFalse(result['correction_or_rescaling_performed'])

    def test_pipeline_flag_is_independent_of_energy_flag(self):
        old = conditions_from_runs(runs()); new = deepcopy(old)
        new[0][TARGETS[1]] = describe([110.] * 3)
        result = compare_conditions(old, new)
        self.assertEqual(sum(r['review_flag'] for r in result['comparisons']), 1)
        self.assertEqual(next(r['target'] for r in result['comparisons'] if r['review_flag']), TARGETS[1])

    def test_published_mean_cannot_hide_repeat_values(self):
        old = conditions_from_runs(runs()); new = deepcopy(old)
        new[0][TARGETS[0]]['mean'] = 90.
        with self.assertRaisesRegex(ValueError, 'repeat values'):
            compare_conditions(old, new)

    def test_checkpoint_or_incomplete_comparison_rejected(self):
        old = conditions_from_runs(runs()); new = deepcopy(old)
        new[0]['checkpoint_sha256'] = 'different'
        with self.assertRaises(ValueError): compare_conditions(old, new)
        with self.assertRaises(ValueError): compare_conditions(old, old[:-1])


if __name__ == '__main__':
    unittest.main()
