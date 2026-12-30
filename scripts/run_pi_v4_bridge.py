"""Register/check, or explicitly launch the separate 27-run V4 environment bridge.

Default mode is read-only. Registration performs only hashes and passive stable
environment/preflight reads; it never imports torch or starts models/observers.
Only --run with a fresh operator application acknowledgement launches workers.
"""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import logging
import math
from pathlib import Path
import statistics
from typing import Any, Callable

import yaml

from energy_benchmark.benchmark.energy_campaign import prepare, campaign
from energy_benchmark.benchmark.batch_pilot import MultiModelBatchScenario
from energy_benchmark.benchmark.image_pilot import ImagePilotOptions
from energy_benchmark.benchmark.observer_pilot import launch_worker, save
from energy_benchmark.measurement.observer import digest, preflight

from prepare_pi_v4_design import validate_design, verify_protected_v3

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('docs/analysis/pi5-v4-bridge-plan-20261014')
CONFIG = Path('configs/v4_bridge_energy_campaign.yaml')
BASE_CONFIG = Path('configs/v4_bridge_energy_run.yaml')
SOURCE_CONFIG = Path('configs/v4_bridge_image_pilot.yaml')
SPEC = Path('docs/PI5_V4_ENVIRONMENT_BRIDGE.md')
MANUAL_CONTEXT = Path('docs/environment/pi5-v4-bridge-context-20261014.json')
BASELINE = OUTPUT / 'baseline_reference.json'
REGISTRATION = OUTPUT / 'registration.json'
ENVIRONMENT = OUTPUT / 'environment.json'
STATIC_AUDIT = Path('docs/analysis/pi5-v4-static-features-20261013/audit.json')
ACCURACY = Path('docs/analysis/pi5-v4-local-accuracy-20261013/analysis.json')
DESIGN = Path('configs/pi_prediction_v4_design.yaml')
DESIGN_PLAN = Path('docs/analysis/pi5-v4-design-20261013/plan.json')
MODELS = ('resnet18', 'mobilenet_v3_small', 'convnext_tiny')
PROTOCOL = 'pi5-v4-environment-bridge-v1'
TARGETS = ('conditional_estimated_energy_j_per_image', 'pipeline_ms_per_image')
FROZEN_CAMPAIGN = {'protocol_id': PROTOCOL, 'base_config': BASE_CONFIG.name,
    'environment_label': PROTOCOL, 'models': list(MODELS), 'batch_sizes': [1, 2, 4],
    'repeats': 3, 'worker_timeout_seconds': 1800}
FROZEN_RUN = {'protocol_id': PROTOCOL, 'source_config': SOURCE_CONFIG.name,
    'observer_lock': 'powerjoular.lock.json', 'model': MODELS[0], 'environment_label': PROTOCOL,
    'batch_size': 1, 'warmup_images': 40, 'panel_images': 100, 'panel_cycles': 3, 'threads': 4,
    'start_temp_max': 58, 'cooldown_seconds': 10, 'cooldown_poll_seconds': 5, 'cooldown_timeout_seconds': 600,
    'settling_seconds': 10, 'observer_startup_seconds': 10, 'observer_stop_seconds': 3,
    'post_settling_policy': 'bounded_wait', 'post_measurement_seconds': 2,
    'max_clock_disagreement_s': .05, 'max_sample_gap_s': 2, 'allow_approximate_alignment': True,
    'timing_mode': 'nominal_write_time'}
FROZEN_SOURCE = {'checkpoint_root': '../artifacts/eurosat_thesis_models',
    'checkpoint_audit': '../docs/analysis/colab-checkpoints-20260921.json',
    'manifest': '../artifacts/data-manifests/20260921T110537572387_colab_bound_manifest_ad8f873ad29140aea89ae103b4bb4114.json',
    'binding': '../docs/analysis/colab-binding-20260921.json',
    'dataset_root': '../artifacts/datasets/eurosat-v2/extracted/EuroSAT_RGB',
    'output_directory': '../artifacts/results/v4-environment-bridge-v1',
    'batch_size': 1, 'warmup': 40, 'threads': 4, 'device': 'cpu', 'environment_label': PROTOCOL,
    'models': list(MODELS), 'repeats': 3, 'panel_images': 100, 'panel_cycles': 3,
    'order_strategy': 'rotate', 'order_seed': 42, 'start_temp_max': 58,
    'cooldown_seconds': 10, 'cooldown_poll_seconds': 5, 'cooldown_timeout_seconds': 600}


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def read_json(path: Path) -> Any:
    def invalid(token: str) -> None:
        raise ValueError(f'Nonfinite JSON {token}: {path}')
    return json.loads(path.read_text(), parse_constant=invalid)


def exact(actual: Any, expected: Any, label: str) -> None:
    require(json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False),
            'Registered value differs: ' + label)


def verify_hashes(root: Path, hashes: dict[str, str]) -> None:
    require(isinstance(hashes, dict) and bool(hashes), 'Missing pinned input hashes')
    for name, expected in hashes.items():
        path = (root / name).resolve(strict=True)
        require(path.is_relative_to(root.resolve()) and digest(path) == expected, 'Pinned input changed or unsafe: ' + name)


def normalized_hashes(root: Path, *collections: dict[str, str]) -> dict[str, str]:
    """Pin each unique transitive input once; aliases cannot overwrite a seal."""
    root = root.resolve()
    result = {}
    for collection in collections:
        require(isinstance(collection, dict), 'Missing transitive hash collection')
        for name, expected in collection.items():
            path = (root / name).resolve(strict=True)
            require(path.is_relative_to(root), 'Transitive input is outside the repository: ' + name)
            require(isinstance(expected, str) and len(expected) == 64 and
                    set(expected) <= set('0123456789abcdef'), 'Invalid transitive input hash: ' + name)
            key = str(path.relative_to(root))
            require(key not in result or result[key] == expected, 'Conflicting input hash aliases: ' + key)
            result[key] = expected
    return dict(sorted(result.items()))


def write_new_or_identical(path: Path, value: Any) -> None:
    if path.exists():
        exact(read_json(path), value, str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def validate_plan(plan: dict, root: Path) -> None:
    exact(plan['config'], FROZEN_CAMPAIGN, 'bridge campaign config')
    exact(plan['base_plan']['config'], FROZEN_RUN, 'bridge worker config')
    exact(yaml.safe_load((root / SOURCE_CONFIG).read_text()), FROZEN_SOURCE, 'bridge source config')
    require(type(plan['attempt_count']) is int and plan['attempt_count'] == len(plan['schedule']) == 27,
            'Expected exactly 27 bridge attempts')
    expected_schedule = MultiModelBatchScenario((1, 2, 4), 40).plan(
        ImagePilotOptions(models=MODELS, repeats=3, panel_images=100, panel_cycles=3))
    exact(plan['schedule'], expected_schedule, 'existing rotated interleaved waves')
    expected = {(model, batch, round_) for model in MODELS for batch in (1, 2, 4) for round_ in (1, 2, 3)}
    require({(row['model'], row['batch_size'], row['round']) for row in plan['schedule']} == expected,
            'Bridge condition/repeat coverage differs')
    for position, row in enumerate(plan['schedule'], 1):
        require(row['sequence_index'] == position and row['repeat_index'] == row['round']
                and row['warmup'] == 40 // row['batch_size'] and row['iterations'] == 300 // row['batch_size'],
                'Bridge schedule or matched-work denominators differ')
    paths = plan['base_plan']['paths']
    for key, raw in FROZEN_SOURCE.items():
        if key in ('checkpoint_root', 'checkpoint_audit', 'manifest', 'binding', 'dataset_root', 'output_directory'):
            require(Path(paths[key]).resolve() == (root / SOURCE_CONFIG.parent / raw).resolve(),
                    'Bridge input/output path differs: ' + key)
    require(digest(Path(plan['base_plan']['binary'])) == plan['base_plan']['lock']['binary_sha256'],
            'Observer binary differs from accepted lock')
    require(plan['base_plan']['lock']['local_physical_validation'] is False,
            'Do not turn conditional estimates into physically validated measurements')


def validate_baseline(document: dict, checkpoints: dict[str, str]) -> None:
    require(document['schema_version'] == '1.0' and document['result_type'] == 'pi_v4_environment_bridge_baseline'
            and document['status'] == 'verified', 'Historical bridge baseline is not verified')
    require(document['source_kind'] == 'model_estimate' and document['timing_mode'] == 'nominal_write_time'
            and document['local_physical_validation'] is False and document['new_cost_acquisition_performed'] is False,
            'Historical conditional estimation boundary differs')
    exact(document['models'], list(MODELS), 'fixed baseline controls')
    conditions = document['conditions']
    require(len(conditions) == 9 and {(row['model'], row['batch_size']) for row in conditions} ==
            {(model, batch) for model in MODELS for batch in (1, 2, 4)}, 'Expected nine matched historical conditions')
    run_ids = []
    for row in conditions:
        require(type(row['batch_size']) is int and row['batch_size'] in (1, 2, 4) and
                row['condition_id'] == f"{row['model']}:batch={row['batch_size']}" and
                row['checkpoint_sha256'] == checkpoints[row['model']] and type(row['repeat_count']) is int and row['repeat_count'] == 3,
                'Historical condition/checkpoint/repeat differs')
        require(len(row['run_ids']) == len(set(row['run_ids'])) == 3 and
                all(isinstance(value, str) and len(value) == 32 and set(value) <= set('0123456789abcdef')
                    for value in row['run_ids']), 'Historical repeat identities differ')
        run_ids.extend(row['run_ids'])
        for target in TARGETS:
            stats = row[target]
            values = stats['values']
            require(len(values) == 3 and all(type(value) in (int, float) and math.isfinite(value) and value > 0
                                           for value in values), 'Historical target must have three positive repeats')
            mean, std = statistics.mean(values), statistics.stdev(values)
            require(math.isclose(stats['mean'], mean, rel_tol=0, abs_tol=1e-12) and
                    math.isclose(stats['sample_stddev'], std, rel_tol=0, abs_tol=1e-12) and
                    math.isclose(stats['cv_percent'], 100 * std / mean, rel_tol=0, abs_tol=1e-12),
                    'Historical target mean/sample variability differs')
    require(len(run_ids) == len(set(run_ids)) == 27, 'Expected twenty-seven unique historical control runs')


def readiness(root: Path = ROOT) -> tuple[dict, dict, dict, dict]:
    """Read-only source/checkpoint/feature/accuracy/baseline verification."""
    root = root.resolve()
    design, design_plan = yaml.safe_load((root / DESIGN).read_text()), read_json(root / DESIGN_PLAN)
    validate_design(design)
    exact(design_plan['config'], design, 'original V4 design')
    require(tuple(design['bridge']['models']) == MODELS, 'Declared bridge models differ')
    verify_hashes(root, design_plan['source_hashes'])
    protected = verify_protected_v3(root)
    exact(protected, design_plan['protected_v3_source_hashes'], 'protected V3 sources')
    static, accuracy = read_json(root / STATIC_AUDIT), read_json(root / ACCURACY)
    require(static['status'] == 'verified' and static['feature_readiness'] == 'complete' and
            static['counts']['architectures'] == static['counts']['verified_architectures'] == 20 and
            static['counts']['condition_rows'] == 60 and all(row['status'] == 'verified' for row in static['models']),
            'All twenty static checkpoint features must be verified')
    require(accuracy['status'] == 'verified' and accuracy['counts']['models'] == 9 and
            accuracy['counts']['image_classifications'] == 36450 and accuracy['cost_targets_collected'] is False and
            all(row['pi_evaluated_images'] == 4050 and row['all_saved_metrics_verified'] and
                row['ordered_predictions_and_manifest_targets_verified'] for row in accuracy['models']),
            'All nine full-test local accuracy records must be verified')
    verify_hashes(root, static['source_hashes'])
    verify_hashes(root, accuracy['source_hashes'])
    graph = Path(static['graph_artifact']['path']).resolve(strict=True)
    require(graph.is_relative_to(root) and digest(graph) == static['graph_artifact']['sha256'], 'Full static graph artifact changed')
    plan = prepare(root / CONFIG)
    validate_plan(plan, root)
    checksums = {row['model']: row['checkpoint_sha256'] for row in static['models'] if row['model'] in MODELS}
    for model in MODELS:
        path = Path(plan['base_plan']['paths']['checkpoint_root']) / model / 'best_checkpoint.pt'
        require(digest(path) == checksums[model], 'Bridge fixed checkpoint differs from V4 static audit')
    baseline, context = read_json(root / BASELINE), read_json(root / MANUAL_CONTEXT)
    validate_baseline(baseline, checksums)
    verify_hashes(root, baseline['source_hashes'])
    require(digest(Path(baseline['source_campaign_summary'])) == baseline['source_summary_sha256'],
            'Historical baseline source campaign changed')
    exact(baseline['protected_v3_source_hashes'], protected, 'baseline protected V3 sources')
    require(context['schema_version'] == '1.0', 'Unsupported owner-reported bridge context')
    return plan, baseline, context, protected


def capture_snapshot(plan: dict, *, capture: Callable | None = None,
                     validate: Callable | None = None, preflight_check: Callable = preflight) -> tuple[dict, dict]:
    if capture is None or validate is None:
        from energy_benchmark.benchmark.environment import capture_environment, validate_environment
        capture = capture or capture_environment
        validate = validate or validate_environment
    base = plan['base_plan']
    checked = preflight_check(Path(base['binary']), base['lock'])  # no executable/process launch
    lock_path = Path(next(name for name in base['input_hashes'] if Path(name).name == 'powerjoular.lock.json'))
    snapshot = capture(observer_binary_sha256=digest(Path(base['binary'])), observer_lock_sha256=digest(lock_path))
    validate(snapshot, require_pi=True)
    return snapshot, checked


def register(root: Path = ROOT) -> dict:
    root = root.resolve()
    plan, baseline, context, protected = readiness(root)
    snapshot, checked = capture_snapshot(plan)
    write_new_or_identical(root / ENVIRONMENT, snapshot)
    write_new_or_identical(root / OUTPUT / 'execution_order.json', plan['schedule'])
    paths = [SPEC, DESIGN, DESIGN_PLAN, STATIC_AUDIT, ACCURACY, CONFIG, BASE_CONFIG, SOURCE_CONFIG,
             MANUAL_CONTEXT, BASELINE, ENVIRONMENT, OUTPUT / 'execution_order.json', Path('pyproject.toml'),
             Path('scripts/run_pi_v4_bridge.py'), Path('tests/test_pi_v4_bridge.py'),
             Path('tests/test_v4_environment.py'), Path('tests/test_v4_bridge_comparison.py')]
    paths += [path.relative_to(root) for path in sorted((root / 'src/energy_benchmark').rglob('*.py'))]
    static = read_json(root / STATIC_AUDIT)
    accuracy = read_json(root / ACCURACY)
    design_plan = read_json(root / DESIGN_PLAN)
    graph = static['graph_artifact']
    outputs = {str(STATIC_AUDIT.parent / name): expected for name, expected in static['output_hashes'].items()}
    hashes = normalized_hashes(root, {str(path): digest(root / path) for path in paths},
        plan['base_plan']['input_hashes'], baseline['source_hashes'], protected,
        static['source_hashes'], accuracy['source_hashes'], design_plan['source_hashes'],
        {graph['path']: graph['sha256']}, outputs)
    verify_hashes(root, hashes)
    record = {'schema_version': '1.0', 'result_type': 'pi_v4_environment_bridge_registration',
        'status': 'registered_before_bridge_execution', 'execution_performed': False,
        'protocol_id': PROTOCOL, 'purpose': 'diagnostic_controls_not_additional_training_rows',
        'campaign_plan': plan, 'environment': snapshot, 'observer_preflight': checked,
        'owner_reported_hardware_context': context, 'manual_context_sha256': digest(root / MANUAL_CONTEXT),
        'baseline_reference_sha256': digest(root / BASELINE), 'protected_v3_source_hashes': protected,
        'input_hashes': hashes, 'applications_closed_at_registration': None,
        'application_state_policy': 'Fresh --applications-closed acknowledgement required for every --run invocation; not process-verified.',
        'review_trigger': {'absolute_relative_mean_difference': .10, 'targets': list(TARGETS),
                           'automatic_correction': False, 'automatic_exclusion': False},
        'development_execution_enabled': False, 'prospective_execution_enabled': False, 'fitting_enabled': False,
        'notice': 'Conditional nominal-write-time software estimates only. Bridge collection does not authorize development costs, fitting or prospective costs.'}
    write_new_or_identical(root / REGISTRATION, record)
    return record


def check(root: Path = ROOT, *, check_environment: bool = True) -> dict:
    root = root.resolve()
    record = read_json(root / REGISTRATION)
    require(record['schema_version'] == '1.0' and record['result_type'] == 'pi_v4_environment_bridge_registration'
            and record['status'] == 'registered_before_bridge_execution' and record['execution_performed'] is False,
            'Bridge registration incomplete')
    require(record['development_execution_enabled'] is False and record['prospective_execution_enabled'] is False
            and record['fitting_enabled'] is False, 'Registration cannot authorize another stage')
    verify_hashes(root, record['input_hashes'])
    exact(read_json(root / ENVIRONMENT), record['environment'], 'pinned expected environment document')
    plan, baseline, context, protected = readiness(root)
    exact(plan, record['campaign_plan'], 'registered execution order and inputs')
    exact(context, record['owner_reported_hardware_context'], 'owner-reported hardware context')
    exact(protected, record['protected_v3_source_hashes'], 'V3 sources')
    require(digest(root / BASELINE) == record['baseline_reference_sha256'] and
            digest(root / MANUAL_CONTEXT) == record['manual_context_sha256'], 'Bridge baseline/context changed')
    if check_environment:
        from energy_benchmark.benchmark.environment import assert_environment_unchanged
        snapshot, checked = capture_snapshot(plan)
        assert_environment_unchanged(record['environment'], snapshot)
        exact(checked, record['observer_preflight'], 'observer host preflight')
    return record


def check_worker_inputs(root: Path, *, check_environment: bool = False) -> dict:
    """Check the complete registered closure once, without repeated readiness IO.

    Full semantic readiness is checked at registration and before the campaign.
    All validated files/code remain sealed; stable host observations follow in
    the guarded launcher, outside measured inference.
    """
    require(check_environment is False, 'Worker environment capture is performed separately')
    record = read_json(root / REGISTRATION)
    verify_hashes(root, record['input_hashes'])
    return record


def guarded_launch(record: dict, root: Path, *, applications_closed: bool,
                   actual_launch: Callable = launch_worker, checker: Callable = check_worker_inputs,
                   snapshot_capture: Callable = capture_snapshot, compare: Callable | None = None) -> Callable:
    require(applications_closed is True, 'A fresh --applications-closed acknowledgement is required')
    if compare is None:
        from energy_benchmark.benchmark.environment import compare_environments
        compare = compare_environments
    registration_hash = digest(root / REGISTRATION)
    def launch(job_file: Path, timeout: float, *, module: str) -> Any:
        sidecar = {'schema_version': '1.0', 'result_type': 'v4_bridge_pre_worker_environment',
            'status': 'blocked', 'checked_at_utc': datetime.now(UTC).isoformat(),
            'registration_sha256': registration_hash, 'outside_measured_interval': True,
            'applications_closed_operator_acknowledgement': True, 'application_process_state_verified': False,
            'manual_context_sha256': record['manual_context_sha256'],
            'owner_reported_hardware_context': record['owner_reported_hardware_context'],
            'current_environment': None, 'environment_comparison': None, 'reason': None}
        try:
            require(digest(root / REGISTRATION) == registration_hash, 'Registration bytes changed before worker')
            fresh = checker(root, check_environment=False)
            exact(fresh, record, 'registration before worker')
            snapshot, checked = snapshot_capture(record['campaign_plan'])
            sidecar['current_environment'] = snapshot
            sidecar['observer_preflight'] = checked
            comparison = compare(record['environment'], snapshot)
            sidecar['environment_comparison'] = comparison
            require(comparison['matches'] is True, 'Stable environment changed: ' + json.dumps(comparison['differences']))
            exact(checked, record['observer_preflight'], 'observer preflight before worker')
            sidecar['status'] = 'verified_before_worker'
        except (Exception, KeyboardInterrupt) as error:
            sidecar['reason'] = f'{type(error).__name__}: {error}'
            save(job_file.parent / 'bridge_environment.json', sidecar)
            raise
        save(job_file.parent / 'bridge_environment.json', sidecar)
        return actual_launch(job_file, timeout, module=module)
    return launch


def run_bridge(root: Path = ROOT, *, applications_closed: bool = False,
               actual_campaign: Callable = campaign, actual_launch: Callable = launch_worker) -> dict:
    require(applications_closed is True, 'Use --run with a fresh --applications-closed acknowledgement')
    # Source checks occur again inside each engine-owned attempt. Environment
    # failure at the first gate therefore preserves one aborted/26 not-run rows.
    record = check(root, check_environment=False)
    launch = guarded_launch(record, root, applications_closed=True, actual_launch=actual_launch)
    return actual_campaign(record['campaign_plan'], launch=launch)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--register', action='store_true', help='Register files/stable environment only; no campaign')
    modes.add_argument('--run', action='store_true', help='Explicit operator-only 27-run bridge')
    parser.add_argument('--applications-closed', action='store_true', help='Fresh manual acknowledgement for this --run invocation')
    args = parser.parse_args(argv)
    if args.applications_closed and not args.run:
        parser.error('--applications-closed applies only to --run')
    if args.run and not args.applications_closed:
        parser.error('--run requires a fresh --applications-closed acknowledgement')
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    try:
        if args.register:
            register()
        if args.run:
            result = run_bridge(applications_closed=True)
        else:
            record = check()
            result = {'status': 'verified_plan_only', 'registration': str(ROOT / REGISTRATION),
                'attempt_count': 27, 'execution_order': record['campaign_plan']['schedule'],
                'purpose': record['purpose'], 'environment_signature_sha256': record['environment']['signature_sha256'],
                'baseline_reference_sha256': record['baseline_reference_sha256'], 'execution_performed': False,
                'development_execution_enabled': False, 'prospective_execution_enabled': False, 'fitting_enabled': False}
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.exit(1, f'V4 environment bridge stopped: {error}\n')
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['status'] in ('verified_plan_only', 'completed') else 2


if __name__ == '__main__':
    raise SystemExit(main())
