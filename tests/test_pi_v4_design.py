"""Design tests use only dictionaries/files; no models, sensors or cost outcomes."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
with patch.object(sys, 'path', [str(SCRIPTS), *sys.path]):
    import prepare_pi_v4_design as design_module


class V4DesignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.design = yaml.safe_load((SCRIPTS.parent / design_module.CONFIG).read_text())

    def test_architecture_counts_do_not_count_controls_as_new_data(self) -> None:
        counts = design_module.build_plan(self.design)['counts']
        self.assertEqual(counts['distinct_architectures'], 20)
        self.assertEqual(counts['development_condition_means'], 51)
        self.assertEqual(counts['prospective_test_condition_means'], 9)
        self.assertEqual(counts['historical_cost_runs'], 99)
        self.assertEqual(counts['new_architecture_cost_runs'], 81)
        self.assertEqual(counts['bridge_diagnostic_runs'], 27)
        self.assertEqual(counts['all_retained_cost_recordings'], 207)

    def test_all_batches_and_relatives_stay_in_outer_group(self) -> None:
        plan = design_module.build_plan(self.design)
        rows = {r['condition_id']: r for r in plan['development_conditions']}
        for fold in plan['development_outer_folds']:
            train, held = set(fold['training_condition_ids']), set(fold['held_out_condition_ids'])
            self.assertFalse(train & held)
            self.assertEqual(train | held, set(rows))
            self.assertTrue(all(rows[x]['family_group'] == fold['held_out_family'] for x in held))
            self.assertTrue(all(rows[x]['family_group'] != fold['held_out_family'] for x in train))

    def test_inner_folds_never_see_outer_or_prospective_test(self) -> None:
        plan = design_module.build_plan(self.design)
        prospective = {r['condition_id'] for r in plan['prospective_test_conditions']}
        self.assertEqual(len(plan['development_outer_folds']), 6)
        for fold in plan['development_outer_folds']:
            outer_train = set(fold['training_condition_ids'])
            self.assertEqual(len(fold['inner_folds']), 5)
            for inner in fold['inner_folds']:
                train, held = set(inner['training_condition_ids']), set(inner['held_out_condition_ids'])
                self.assertFalse(train & held)
                self.assertEqual(train | held, outer_train)
                self.assertFalse((train | held) & prospective)

    def test_family_overlap_rejected(self) -> None:
        self.design['new_models'][-1]['family_group'] = 'residual'
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            design_module.build_plan(self.design)

    def test_smallest_inner_training_pool_reported_explicitly(self) -> None:
        plan = design_module.build_plan(self.design)
        inner = [i for fold in plan['development_outer_folds'] for i in fold['inner_folds']]
        smallest = min(inner, key=lambda f: f['training_architecture_count'])
        self.assertEqual(smallest['training_architecture_count'], 5)
        self.assertEqual(smallest['training_condition_count'], 15)
        self.assertEqual(smallest['training_family_count'], 4)

    def test_duplicate_model_rejected(self) -> None:
        self.design['new_models'][0]['model'] = 'resnet18'
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            design_module.build_plan(self.design)

    def test_execution_cannot_be_enabled(self) -> None:
        self.design['execution_enabled'] = True
        with self.assertRaisesRegex(ValueError, 'cannot enable'):
            design_module.build_plan(self.design)

    def test_test_costs_cannot_precede_lock(self) -> None:
        order = self.design['stage_order']
        order[3], order[6] = order[6], order[3]
        with self.assertRaisesRegex(ValueError, 'lock must precede'):
            design_module.build_plan(self.design)

    def test_default_weight_alias_and_grid_expansion_rejected(self) -> None:
        original = copy.deepcopy(self.design)
        self.design['new_models'][0]['weights'] = 'MobileNet_V2_Weights.DEFAULT'
        with self.assertRaisesRegex(ValueError, 'explicit official'):
            design_module.build_plan(self.design)
        original['evaluation']['alpha_grid'].append(1000)
        with self.assertRaisesRegex(ValueError, 'bounded alpha'):
            design_module.build_plan(original)

    def test_plan_is_deterministic_and_has_no_execution_order(self) -> None:
        first = design_module.build_plan(self.design)
        self.assertEqual(first, design_module.build_plan(copy.deepcopy(self.design)))
        self.assertIsNone(first['execution_order'])
        self.assertFalse(first['execution_enabled'])
        self.assertNotIn('metrics', first)

    def test_equal_size_feature_replacement_and_target_transform_rejected(self) -> None:
        for kind in ('feature', 'scale'):
            with self.subTest(kind=kind):
                changed = copy.deepcopy(self.design)
                candidate = changed['evaluation']['candidates'][1]
                if kind == 'feature':
                    candidate['features'][0] = 'same_window_latency'
                else:
                    candidate['target_scale'] = 'original'
                with self.assertRaisesRegex(ValueError, 'Exact descriptors'):
                    design_module.build_plan(changed)

    def test_nested_selection_rules_cannot_silently_change(self) -> None:
        for key, value in [('inner', 'random_row_split'), ('selection_metric', 'r2'),
                           ('tie_break', 'smallest_alpha')]:
            with self.subTest(key=key):
                changed = copy.deepcopy(self.design)
                changed['evaluation'][key] = value
                with self.assertRaisesRegex(ValueError, 'evaluation rules'):
                    design_module.build_plan(changed)

    def test_thermal_timing_changes_rejected(self) -> None:
        for key, value in [('start_temp_max_c', 65), ('observer_startup_seconds', 1),
                           ('settling_seconds', 5), ('timing_mode', 'unqualified')]:
            with self.subTest(key=key):
                changed = copy.deepcopy(self.design)
                changed['workload'][key] = value
                with self.assertRaisesRegex(ValueError, 'details changed'):
                    design_module.build_plan(changed)

    def test_relatives_cannot_move_to_another_existing_family(self) -> None:
        self.design['new_models'][3]['family_group'] = 'mbconv_mobile'
        with self.assertRaisesRegex(ValueError, 'family membership changed'):
            design_module.build_plan(self.design)

    def test_registered_plan_cannot_be_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'plan.json'
            value = design_module.build_plan(self.design)
            design_module.write_new_or_identical(path, value)
            before = path.read_bytes()
            design_module.write_new_or_identical(path, value)
            self.assertEqual(before, path.read_bytes())
            value['counts']['distinct_architectures'] = 21
            with self.assertRaisesRegex(ValueError, 'Registered plan differs'):
                design_module.write_new_or_identical(path, value)
            self.assertEqual(before, path.read_bytes())

    def test_protected_v3_hash_tampering_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'frozen.json'
            source.write_text('{"frozen": true}')
            expected = design_module.digest(source)
            for relative in design_module.PROTECTED:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({'source_hashes': {'frozen.json': expected}}))
            verified = design_module.verify_protected_v3(root)
            self.assertEqual(verified['frozen.json'], expected)
            source.write_text('{"frozen": false}')
            with self.assertRaisesRegex(ValueError, 'Protected V3 source changed'):
                design_module.verify_protected_v3(root)


if __name__ == '__main__':
    unittest.main()
