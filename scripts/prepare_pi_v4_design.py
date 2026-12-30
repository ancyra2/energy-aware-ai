"""Validate/export the V4 design only; never train, sample sensors or run models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path('configs/pi_prediction_v4_design.yaml')
OUTPUT = Path('docs/analysis/pi5-v4-design-20261013/plan.json')
SPEC = Path('docs/PI5_PREDICTION_V4_DESIGN.md')
LITERATURE = Path('docs/analysis/pi5-prediction-literature-20261012/sources.json')
PROTECTED = (
    Path('docs/analysis/pi5-final-predictor-lock-20261012/seal.json'),
    Path('docs/analysis/pi5-final-predictor-lock-20261012/lock.json'),
    Path('docs/analysis/pi5-unseen-predictions-20261012/predictions.json'),
)
SOURCE_PATHS = (
    SPEC, CONFIG, LITERATURE, Path('scripts/prepare_pi_v4_design.py'),
    Path('configs/energy_campaign.yaml'), Path('configs/energy_run.yaml'),
    Path('configs/unseen_energy_campaign.yaml'), Path('configs/unseen_energy_run.yaml'),
    Path('configs/image_pilot.yaml'), Path('configs/unseen_image_pilot.yaml'),
    Path('configs/powerjoular.lock.json'),
    Path('notebooks/eurosat_unseen_families_colab_v1.ipynb'),
    Path('docs/analysis/colab-binding-20260921.json'),
)

# Intentionally pin this design version: changing the YAML alone must not expand
# the search or silently change acquisition. A revision needs a new specification.
CORE_FEATURES = ['ln_macs', 'ln_conv_linear_io', 'batch_is_2', 'batch_is_4']
FROZEN_CANDIDATES = [
    {'name': 'expanded_v3_reference', 'target_scale': 'original',
     'features': ['ln_macs', 'ln_conv_linear_io', 'ln_batch']},
    {'name': 'positive_core', 'target_scale': 'log', 'features': CORE_FEATURES},
    {'name': 'positive_operation_proxy', 'target_scale': 'log',
     'features': CORE_FEATURES + ['depthwise_mac_fraction', 'other_grouped_mac_fraction',
                                  'ln1p_other_tensor_visits']},
]
FROZEN_WORKLOAD = {
    'batch_sizes': [1, 2, 4], 'repeats': 3, 'warmup_images': 40,
    'panel_images': 100, 'panel_cycles': 3, 'image_size': [224, 224],
    'dtype': 'float32', 'device': 'cpu', 'threads': 4,
    'start_temp_max_c': 58, 'cooldown_seconds': 10, 'cooldown_poll_seconds': 5,
    'cooldown_timeout_seconds': 600, 'settling_seconds': 10,
    'observer_startup_seconds': 10, 'observer_stop_seconds': 3,
    'post_settling_policy': 'bounded_wait', 'post_measurement_seconds': 2,
    'max_clock_disagreement_s': 0.05, 'max_sample_gap_s': 2,
    'timing_mode': 'nominal_write_time', 'allow_approximate_alignment': True,
}
FROZEN_GROUPS = {
    'residual': {'resnet18', 'resnet50', 'regnet_y_400mf', 'regnet_x_400mf', 'resnext50_32x4d'},
    'mbconv_mobile': {'mobilenet_v2', 'mobilenet_v3_small', 'mobilenet_v3_large',
                      'mnasnet1_0', 'efficientnet_b0', 'efficientnet_b2', 'efficientnet_v2_s'},
    'densenet': {'densenet121', 'densenet169'}, 'shufflenet': {'shufflenet_v2_x1_0'},
    'convnext': {'convnext_tiny'}, 'squeezenet': {'squeezenet1_1'},
    'alexnet': {'alexnet'}, 'vgg': {'vgg11_bn'}, 'inception': {'googlenet'},
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def validate_design(design: dict[str, Any]) -> None:
    """Catch overlap/pseudoreplication and unsafe changes before registering."""
    require(design['schema_version'] == '1.0', 'Unknown design schema')
    require(design['status'] == 'design_only' and design['execution_enabled'] is False,
            'This register cannot enable execution')
    old, new = design['existing_models'], design['new_models']
    require(len(old) == 11 and len(new) == 9, 'Expected eleven existing and nine new architectures')
    names = [row['model'] for row in old + new]
    require(len(set(names)) == 20, 'Duplicate architecture across roles')
    require(all(row['family_group'] and row['subgroup'] for row in old + new),
            'Missing family assignment')
    require(all(row['role'] in {'development', 'prospective_test'} for row in new),
            'Unknown new-model role')
    development = old + [row for row in new if row['role'] == 'development']
    test = [row for row in new if row['role'] == 'prospective_test']
    require(len(development) == 17 and len(test) == 3, 'Expected 17 development / 3 test architectures')
    groups = {row['family_group'] for row in development}
    test_groups = {row['family_group'] for row in test}
    require(len(groups) == 6 and len(test_groups) == 3, 'Expected six development / three test groups')
    require(groups.isdisjoint(test_groups), 'Prospective family overlaps development')
    require({group: {r['model'] for r in old + new if r['family_group'] == group}
             for group in groups | test_groups} == FROZEN_GROUPS, 'Registered family membership changed')
    require({r['model'] for r in test} == {'alexnet', 'vgg11_bn', 'googlenet'},
            'Registered prospective architectures changed')
    require(all('.IMAGENET1K_V' in row['weights'] and 'DEFAULT' not in row['weights']
                for row in new), 'Pin explicit official weight enums')
    workload = design['workload']
    require(workload['batch_sizes'] == [1, 2, 4] and workload['repeats'] == 3,
            'Batch/repeat protocol changed')
    require((workload['warmup_images'], workload['panel_images'], workload['panel_cycles'])
            == (40, 100, 3), 'Matched-work protocol changed')
    require(workload['device'] == 'cpu' and workload['dtype'] == 'float32'
            and workload['threads'] == 4 and workload['image_size'] == [224, 224],
            'CPU inference contract changed')
    require(workload == FROZEN_WORKLOAD, 'Thermal/timing/workload details changed')
    bridge = design['bridge']
    require(bridge['models'] == ['resnet18', 'mobilenet_v3_small', 'convnext_tiny'],
            'Bridge controls changed')
    require(set(bridge['models']).issubset(row['model'] for row in old),
            'Bridge must use existing fixed checkpoints')
    require(bridge['purpose'] == 'diagnostic_only_not_additional_training_rows',
            'Controls cannot increase independent training rows')
    require(bridge['placement'] == 'before_new_development_cost_collection'
            and bridge['absolute_relative_mean_difference_review_trigger'] == 0.10,
            'Bridge review policy changed')
    evaluation = design['evaluation']
    require(evaluation['group_key'] == 'family_group'
            and evaluation['alpha_grid'] == [0.1, 1, 10, 100],
            'Grouping or bounded alpha grid changed')
    candidates = evaluation['candidates']
    require([row['name'] for row in candidates] ==
            ['expanded_v3_reference', 'positive_core', 'positive_operation_proxy'],
            'Unregistered candidate search')
    require([len(row['features']) for row in candidates] == [3, 4, 7],
            'Candidate complexity changed')
    require(candidates == FROZEN_CANDIDATES, 'Exact descriptors or target scales changed')
    require(evaluation == {
        'group_key': 'family_group', 'outer': 'leave_one_development_family_out',
        'inner': 'leave_one_training_family_out', 'alpha_grid': [0.1, 1, 10, 100],
        'selection_metric': 'equal_family_mae_original_units',
        'tie_break': 'fewer_features_then_larger_alpha',
        'primary_target': 'conditional_estimated_energy_j_per_image',
        'secondary_target': 'pipeline_ms_per_image', 'candidates': FROZEN_CANDIDATES,
        'final_selection_candidates': ['positive_core', 'positive_operation_proxy']},
        'Registered evaluation rules changed')
    require(evaluation['final_selection_candidates'] ==
            ['positive_core', 'positive_operation_proxy'], 'Final selection procedure changed')
    require(design['stage_order'] == [
        'checkpoint_and_static_feature_audit', 'local_accuracy', 'environment_bridge',
        'development_cost_collection', 'development_evaluation_and_final_v4_lock',
        'seal_prospective_predictions', 'prospective_test_cost_collection',
        'single_preserved_test_evaluation'], 'Prospective lock must precede test costs')


def condition_rows(models: list[dict[str, Any]], batches: list[int]) -> list[dict[str, Any]]:
    return [{'condition_id': f"{row['model']}:batch={batch}", 'model': row['model'],
             'family_group': row['family_group'], 'batch_size': batch}
            for row in models for batch in batches]


def partition(rows: list[dict[str, Any]], group: str) -> dict[str, Any]:
    training = [r for r in rows if r['family_group'] != group]
    held = [r for r in rows if r['family_group'] == group]
    return {'held_out_family': group,
            'training_architecture_count': len({r['model'] for r in training}),
            'training_family_count': len({r['family_group'] for r in training}),
            'training_condition_count': len(training),
            'training_condition_ids': [r['condition_id'] for r in training],
            'held_out_condition_ids': [r['condition_id'] for r in held]}


def build_plan(design: dict[str, Any]) -> dict[str, Any]:
    """Pure planning. No access to checkpoints, cost labels, clocks or hardware."""
    validate_design(design)
    old, new = design['existing_models'], design['new_models']
    dev = old + [r for r in new if r['role'] == 'development']
    test = [r for r in new if r['role'] == 'prospective_test']
    batches, repeats = design['workload']['batch_sizes'], design['workload']['repeats']
    rows = condition_rows(dev, batches)
    groups = sorted({r['family_group'] for r in rows})
    outer = []
    for group in groups:
        fold = partition(rows, group)
        training = [r for r in rows if r['family_group'] != group]
        fold['inner_folds'] = [partition(training, other) for other in groups if other != group]
        outer.append(fold)
    per_model = len(batches) * repeats
    bridge_runs = len(design['bridge']['models']) * per_model
    return {
        'schema_version': '1.0', 'result_type': 'pi_prediction_v4_design',
        'status': 'design_only', 'execution_enabled': False,
        'config': design,
        'counts': {
            'distinct_architectures': len(old) + len(new),
            'development_architectures': len(dev), 'prospective_test_architectures': len(test),
            'development_family_groups': len(groups), 'prospective_test_family_groups': len(test),
            'development_condition_means': len(rows),
            'prospective_test_condition_means': len(test) * len(batches),
            'main_condition_means': (len(old) + len(new)) * len(batches),
            'historical_cost_runs': len(old) * per_model,
            'new_development_cost_runs': (len(dev) - len(old)) * per_model,
            'new_prospective_test_cost_runs': len(test) * per_model,
            'new_architecture_cost_runs': len(new) * per_model,
            'bridge_diagnostic_runs': bridge_runs,
            'new_cost_and_bridge_runs': len(new) * per_model + bridge_runs,
            'main_architecture_cost_runs': (len(old) + len(new)) * per_model,
            'all_retained_cost_recordings': (len(old) + len(new)) * per_model + bridge_runs,
            'new_local_accuracy_images': len(new) * 4050,
        },
        'development_conditions': rows,
        'prospective_test_conditions': condition_rows(test, batches),
        'development_outer_folds': outer,
        'final_selection_folds': [partition(rows, group) for group in groups],
        'execution_order': None,
        'execution_order_reason': 'Future runtime integration must register exact rotated interleaved schedules.',
        'blockers': [
            'Separate common-recipe Colab notebook and training feasibility audit pending.',
            'Nine fixed checkpoints, exact split/metadata/head and static feature audits pending.',
            'Nine full-test local accuracy evaluations pending; not selection criteria.',
            'Current environment signature, bridge schedule and diagnostic review pending.',
            'Stage-specific runtime registration and acquisition integration pending.',
            'V4 development fitting and locked prospective forecasts not yet produced.',
        ],
        'source_kind': 'conditional_software_estimate', 'local_physical_validation': False,
        'note': 'Plan counts are not measurements. Repeats/batches/controls are not independent architectures.',
    }


def verify_protected_v3(root: Path) -> dict[str, str]:
    """Verify existing seals, including their listed sources, without importing torch."""
    checked: dict[str, str] = {}
    for relative in PROTECTED:
        document = json.loads((root / relative).read_text())
        hashes = document.get('files') or document.get('source_hashes')
        require(isinstance(hashes, dict) and bool(hashes), f'Missing protected hashes: {relative}')
        for filename, expected in hashes.items():
            source = root / filename
            require(source.resolve().is_relative_to(root.resolve()), 'Protected path outside repository')
            actual = digest(source)
            require(actual == expected, f'Protected V3 source changed: {filename}')
            checked[filename] = actual
        checked[str(relative)] = digest(root / relative)
    return dict(sorted(checked.items()))


def write_new_or_identical(path: Path, value: dict[str, Any]) -> None:
    """Preserve registered outputs rather than silently replacing a changed plan."""
    if path.exists():
        require(json.loads(path.read_text()) == value, 'Registered plan differs; use a new output/version')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / OUTPUT,
                        help='New or identical JSON plan; never an acquisition command')
    args = parser.parse_args()
    design = yaml.safe_load((ROOT / CONFIG).read_text())
    plan = build_plan(design)
    plan['protected_v3_source_hashes'] = verify_protected_v3(ROOT)
    plan['source_hashes'] = {str(p): digest(ROOT / p) for p in SOURCE_PATHS}
    plan['official_model_sources'] = [
        {'model': r['model'], 'documentation':
         f"https://docs.pytorch.org/vision/0.29/models/generated/torchvision.models.{r['model']}.html",
         'local_enum_check_version': '0.29.0+cpu'} for r in design['new_models']]
    write_new_or_identical(args.output, plan)
    print(json.dumps({'plan_file': str(args.output.resolve()), 'status': plan['status'],
                      'execution_enabled': False, 'counts': plan['counts']}, indent=2))


if __name__ == '__main__':
    main()
