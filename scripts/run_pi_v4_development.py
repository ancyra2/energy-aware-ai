"""Register/check, or explicitly launch only the 54 V4 development cost runs.

Preparation is read-only except new registration artifacts. Reuses the existing
campaign/worker and environment helpers without changing their sealed sources.
No training, fitting, new backend, system change or prospective-cost mode.
"""
from __future__ import annotations

import argparse
import copy
from datetime import UTC, datetime
import json
import logging
from pathlib import Path
from typing import Callable

import yaml

from energy_benchmark.benchmark.bridge_comparison import compare_conditions, conditions_from_runs
from energy_benchmark.benchmark.environment import assert_environment_unchanged, compare_environments
from energy_benchmark.benchmark.observer_pilot import save, launch_worker

import run_pi_v4_bridge as bridge

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('mobilenet_v2', 'mnasnet1_0', 'efficientnet_v2_s', 'resnext50_32x4d', 'regnet_x_400mf', 'densenet169')
PROTOCOL = 'pi5-v4-development-cost-v1'
OUTPUT = Path('docs/analysis/pi5-v4-development-plan-20261014')
REGISTRATION = OUTPUT / 'registration.json'
DECISION = OUTPUT / 'acquisition_decision.json'
ENVIRONMENT = OUTPUT / 'environment.json'
SPEC = Path('docs/PI5_V4_DEVELOPMENT_ACQUISITION.md')
REVIEW_DIR = Path('docs/analysis/pi5-v4-bridge-20261014')
REVIEW = REVIEW_DIR / 'analysis.json'
REVIEW_PROOF = REVIEW_DIR / 'verification.json'
CONFIG = Path('configs/v4_development_energy_campaign.yaml')
BASE_CONFIG = Path('configs/v4_development_energy_run.yaml')
SOURCE_CONFIG = Path('configs/v4_development_image_pilot.yaml')
CHECKPOINT_REFERENCE = Path('docs/analysis/pi5-v4-runtime-20261013/checkpoint_reference.json')
FROZEN_CAMPAIGN = {**bridge.FROZEN_CAMPAIGN, 'protocol_id': PROTOCOL, 'base_config': BASE_CONFIG.name,
                  'environment_label': PROTOCOL, 'models': list(MODELS)}
FROZEN_RUN = {**bridge.FROZEN_RUN, 'protocol_id': PROTOCOL, 'source_config': SOURCE_CONFIG.name,
              'model': MODELS[0], 'environment_label': PROTOCOL}
FROZEN_SOURCE = {**bridge.FROZEN_SOURCE, 'checkpoint_root': '../artifacts/eurosat_thesis_v4_models',
    'checkpoint_audit': '../' + CHECKPOINT_REFERENCE.as_posix(), 'output_directory': '../artifacts/results/v4-development-cost-v1',
    'environment_label': PROTOCOL, 'models': list(MODELS)}


def validate_plan(plan: dict, root: Path) -> None:
    bridge.exact(plan['config'], FROZEN_CAMPAIGN, 'development campaign config')
    bridge.exact(plan['base_plan']['config'], FROZEN_RUN, 'retained development worker config')
    bridge.exact(yaml.safe_load((root / SOURCE_CONFIG).read_text()), FROZEN_SOURCE, 'development source config')
    expected = bridge.MultiModelBatchScenario((1, 2, 4), 40).plan(
        bridge.ImagePilotOptions(models=MODELS, repeats=3, panel_images=100, panel_cycles=3))
    bridge.exact(plan['schedule'], expected, '54 rotated interleaved attempts')
    bridge.require(type(plan['attempt_count']) is int and plan['attempt_count'] == len(plan['schedule']) == 54,
                   'Exactly 54 development attempts are required')
    bridge.require({(r['model'], r['batch_size'], r['round']) for r in plan['schedule']} ==
                   {(m, b, r) for m in MODELS for b in (1, 2, 4) for r in (1, 2, 3)}, 'Development condition coverage differs')
    paths = plan['base_plan']['paths']
    for key in ('checkpoint_root', 'checkpoint_audit', 'manifest', 'binding', 'dataset_root', 'output_directory'):
        bridge.require(Path(paths[key]).resolve() == (root / SOURCE_CONFIG.parent / FROZEN_SOURCE[key]).resolve(),
                       'Development path differs: ' + key)
    bridge.require(plan['base_plan']['lock']['local_physical_validation'] is False,
                   'Estimates must remain physically unvalidated')


def validate_review(analysis: dict, proof: dict, baseline: dict, bridge_record: dict) -> list[dict]:
    """Do not turn a threshold flag into automatic equivalence or correction."""
    bridge.require(analysis['schema_version'] == '1.0' and analysis['result_type'] == 'pi_v4_environment_bridge_analysis',
                   'Missing verified bridge review')
    bridge.exact(analysis['historical_conditions'], baseline['conditions'], 'preserved historical controls')
    bridge.exact(analysis['conditions'], conditions_from_runs(analysis['runs']), 'bridge repeat means')
    compared = compare_conditions(analysis['historical_conditions'], analysis['conditions'])
    bridge.exact(analysis['comparison'], compared, 'predeclared drift comparison')
    flagged = [row for row in compared['comparisons'] if row['review_flag']]
    ids = sorted({row['condition_id'] for row in flagged})
    bridge.exact(analysis['flagged_condition_ids'], ids, 'documented flags')
    bridge.exact(analysis['counts'], {'runs': 27, 'conditions': 9, 'architectures': 3,
        'flagged_conditions': len(ids), 'flagged_target_comparisons': len(flagged)}, 'bridge counts')
    bridge.require(analysis['status'] == ('verified_review_required' if flagged else 'verified_no_threshold_flag'),
                   'Bridge review status differs')
    for key in ('local_physical_validation', 'fitting_performed', 'new_collection_performed', 'correction_performed',
                'automatic_pooling_authorized', 'development_execution_enabled', 'prospective_execution_enabled'):
        bridge.require(analysis[key] is False, 'Bridge cannot silently authorize/correct another stage: ' + key)
    bridge.exact(analysis['environment'], bridge_record['environment'], 'bridge reviewed environment')
    bridge.require(proof['result_type'] == 'pi_v4_bridge_analysis_verification' and
                   proof['status'] == 'verified_with_documented_review_flags' and proof['tests']['status'] == 'passed',
                   'Missing bridge independent verification')
    return [{key: row[key] for key in ('condition_id', 'target', 'unit', 'historical', 'current',
             'signed_difference', 'absolute_relative_difference', 'review_flag')} for row in flagged]


def decision_record(analysis: dict, flagged: list[dict], analysis_hash: str, proof_hash: str) -> dict:
    return {'schema_version': '1.0', 'result_type': 'pi_v4_development_acquisition_decision',
        'decision': 'proceed_unchanged_protocol_with_documented_mixed_campaign_drift',
        'reported_on': '2026-10-14', 'owner_instruction_verbatim': 'Tamam sıradakine geçelim',
        'authorization_context': 'Owner requested the next stage after the two-condition/three-target bridge review was reported.',
        'bridge_analysis_path': str(REVIEW), 'bridge_analysis_sha256': analysis_hash,
        'bridge_verification_path': str(REVIEW_PROOF), 'bridge_verification_sha256': proof_hash,
        'acknowledged_flagged_comparisons': flagged, 'historical_kernel': analysis['historical_kernel'],
        'bridge_kernel': analysis['environment']['signature']['system']['kernel'],
        'collection_scope': {'models': list(MODELS), 'batch_sizes': [1, 2, 4], 'repeats': 3, 'attempts': 54},
        'interpretation': 'exploratory mixed-campaign development; environment equivalence and causal kernel effect are not established',
        'development_definition': {'architectures': 17, 'condition_means': 51, 'unchanged': True},
        'historical_runs_preserved': 99, 'bridge_training_rows': False, 'correction_performed': False,
        'repeat_exclusion_performed': False, 'campaign_kernel_predictor_added': False,
        'fitting_enabled': False, 'prospective_execution_enabled': False, 'local_physical_validation': False,
        'limitations': ['Date/kernel/model family remain partly confounded; controls do not identify a drift mechanism.',
            'All old/current repeats and SD/CV remain; no replacement of means or learned rescaling.',
            'Targets remain conditional nominal-write-time software estimates and measured pipeline wall time.',
            'Boundary telemetry is not interval-average telemetry; ambient/fan policy and physical calibration remain unknown.']}


def readiness(root: Path = ROOT) -> tuple[dict, dict, dict, dict]:
    """Verify prior gates/files only; no live environment or checkpoint loading."""
    root = root.resolve()
    bridge_record = bridge.check(root, check_environment=False)
    analysis, proof = bridge.read_json(root / REVIEW), bridge.read_json(root / REVIEW_PROOF)
    bridge.require(bridge.digest(root / REVIEW) == proof['analysis_sha256'], 'Bridge analysis changed')
    bridge.verify_hashes(root, analysis['source_hashes'])
    bridge.verify_hashes(root, {str(REVIEW_DIR / name): value for name, value in proof['derived_output_hashes'].items()})
    baseline = bridge.read_json(root / bridge.BASELINE)
    flagged = validate_review(analysis, proof, baseline, bridge_record)
    bridge.require(analysis['registration_sha256'] == bridge.digest(root / bridge.REGISTRATION), 'Bridge registration identity differs')
    design = yaml.safe_load((root / bridge.DESIGN).read_text())
    roles = {row['model']: row['role'] for row in design['new_models']}
    bridge.require(tuple(row['model'] for row in design['new_models'] if row['role'] == 'development') == MODELS,
                   'Registered development roles/order differ; no prospective model is allowed')
    static = bridge.read_json(root / bridge.STATIC_AUDIT)
    records = {row['model']: row for row in static['models']}
    reference = bridge.read_json(root / CHECKPOINT_REFERENCE)
    checkpoints = {row['training_metadata']['model_name']: row for row in reference['checkpoints']}
    plan = bridge.prepare(root / CONFIG)
    validate_plan(plan, root)
    for model in MODELS:
        checkpoint = Path(plan['base_plan']['paths']['checkpoint_root']) / model / 'best_checkpoint.pt'
        row = records[model]
        bridge.require(roles[model] == row['prediction_role'] == checkpoints[model]['training_metadata']['prediction_role'] == 'development'
                       and row['status'] == 'verified' and bridge.digest(checkpoint) == row['checkpoint_sha256'] == checkpoints[model]['sha256'],
                       'Development checkpoint/role/static gate differs: ' + model)
    decision = decision_record(analysis, flagged, bridge.digest(root / REVIEW), bridge.digest(root / REVIEW_PROOF))
    return plan, bridge_record, analysis, decision


def register(root: Path = ROOT) -> dict:
    root = root.resolve()
    plan, bridge_record, analysis, decision = readiness(root)
    snapshot, preflight = bridge.capture_snapshot(plan)
    assert_environment_unchanged(bridge_record['environment'], snapshot)
    bridge.exact(preflight, bridge_record['observer_preflight'], 'bridge/development read-only preflight')
    bridge.write_new_or_identical(root / DECISION, decision)
    bridge.write_new_or_identical(root / ENVIRONMENT, snapshot)
    bridge.write_new_or_identical(root / OUTPUT / 'execution_order.json', plan['schedule'])
    paths = [SPEC, CONFIG, BASE_CONFIG, SOURCE_CONFIG, CHECKPOINT_REFERENCE, REVIEW, REVIEW_PROOF, DECISION,
             ENVIRONMENT, OUTPUT / 'execution_order.json', Path('scripts/run_pi_v4_development.py'),
             Path('tests/test_pi_v4_development.py')]
    proof = bridge.read_json(root / REVIEW_PROOF)
    hashes = bridge.normalized_hashes(root, bridge_record['input_hashes'], analysis['source_hashes'],
        plan['base_plan']['input_hashes'], {str(path): bridge.digest(root / path) for path in paths},
        {str(REVIEW_DIR / name): value for name, value in proof['derived_output_hashes'].items()})
    bridge.verify_hashes(root, hashes)
    record = {'schema_version': '1.0', 'result_type': 'pi_v4_development_cost_registration',
        'status': 'registered_before_development_costs', 'execution_performed': False,
        'protocol_id': PROTOCOL, 'campaign_plan': plan, 'environment': snapshot, 'observer_preflight': preflight,
        'input_hashes': hashes, 'acquisition_decision': decision, 'acquisition_decision_sha256': bridge.digest(root / DECISION),
        'bridge_analysis_sha256': decision['bridge_analysis_sha256'],
        'owner_reported_hardware_context': bridge_record['owner_reported_hardware_context'],
        'manual_context_sha256': bridge_record['manual_context_sha256'],
        'protected_v3_source_hashes': bridge_record['protected_v3_source_hashes'],
        'development_execution_enabled': True, 'prospective_execution_enabled': False, 'fitting_enabled': False,
        'applications_closed_at_registration': None,
        'application_state_policy': 'Fresh --applications-closed required at every explicit --run; manual acknowledgement only.',
        'notice': 'Only the six fixed new development models. Conditional software estimates; mixed-campaign drift retained without correction.'}
    bridge.write_new_or_identical(root / REGISTRATION, record)
    return record


def validate_registration(record: dict) -> None:
    bridge.require(record['schema_version'] == '1.0' and record['result_type'] == 'pi_v4_development_cost_registration'
                   and record['protocol_id'] == PROTOCOL
                   and record['status'] == 'registered_before_development_costs' and record['execution_performed'] is False
                   and record['development_execution_enabled'] is True and record['prospective_execution_enabled'] is False
                   and record['fitting_enabled'] is False, 'Development registration is incomplete or authorizes an invalid stage')


def check(root: Path = ROOT, *, check_environment: bool = True) -> dict:
    root = root.resolve()
    record = bridge.read_json(root / REGISTRATION)
    validate_registration(record)
    bridge.verify_hashes(root, record['input_hashes'])
    plan, bridge_record, _, decision = readiness(root)
    bridge.exact(record['campaign_plan'], plan, 'registered development plan')
    bridge.exact(record['acquisition_decision'], decision, 'recorded drift acquisition decision')
    bridge.exact(bridge.read_json(root / DECISION), decision, 'sealed acquisition decision')
    bridge.require(bridge.digest(root / DECISION) == record['acquisition_decision_sha256'], 'Acquisition decision bytes changed')
    bridge.exact(record['environment'], bridge.read_json(root / ENVIRONMENT), 'development environment file')
    assert_environment_unchanged(bridge_record['environment'], record['environment'])
    if check_environment:
        snapshot, preflight = bridge.capture_snapshot(plan)
        assert_environment_unchanged(record['environment'], snapshot)
        bridge.exact(record['observer_preflight'], preflight, 'current read-only preflight')
    return record


def validate_job(job_file: Path, record: dict) -> None:
    index = int(job_file.parent.name.removeprefix('attempt_'))
    bridge.require(1 <= index <= 54 and job_file.parent.name == f'attempt_{index:03d}', 'Invalid scheduled attempt path')
    entry = record['campaign_plan']['schedule'][index - 1]
    bridge.require(entry['model'] in MODELS, 'Prospective/old model cannot launch in this stage')
    expected = copy.deepcopy(record['campaign_plan']['base_plan'])
    expected['config'].update(model=entry['model'], batch_size=entry['batch_size'])
    expected['paths'].update(checkpoint=str(Path(expected['paths']['checkpoint_root']) / entry['model'] / 'best_checkpoint.pt'),
                              output_directory=str(job_file.parent))
    bridge.exact(bridge.read_json(job_file), {'plan': expected, 'first_attempt': index == 1}, 'actual scheduled worker job')


def worker_inputs(root: Path) -> dict:
    record = bridge.read_json(root / REGISTRATION)
    validate_registration(record)
    bridge.verify_hashes(root, record['input_hashes'])
    return record


def guarded_launch(record: dict, root: Path, *, applications_closed: bool, actual_launch: Callable = launch_worker,
                   checker: Callable = worker_inputs, snapshot_capture: Callable = bridge.capture_snapshot) -> Callable:
    bridge.require(applications_closed is True, 'Fresh --applications-closed acknowledgement is required')
    registration_hash = bridge.digest(root / REGISTRATION)
    def launch(job_file: Path, timeout: float, *, module: str):
        sidecar = {'schema_version': '1.0', 'result_type': 'v4_development_pre_worker_environment',
            'status': 'blocked', 'checked_at_utc': datetime.now(UTC).isoformat(),
            'registration_sha256': registration_hash, 'acquisition_decision_sha256': record['acquisition_decision_sha256'],
            'outside_measured_interval': True, 'applications_closed_operator_acknowledgement': True,
            'application_process_state_verified': False, 'owner_reported_hardware_context': record['owner_reported_hardware_context'],
            'manual_context_sha256': record['manual_context_sha256'], 'current_environment': None,
            'environment_comparison': None, 'reason': None}
        try:
            bridge.require(bridge.digest(root / REGISTRATION) == registration_hash, 'Registration bytes changed before worker')
            bridge.exact(checker(root), record, 'development registration before worker')
            validate_job(job_file, record)
            snapshot, preflight = snapshot_capture(record['campaign_plan'])
            sidecar['current_environment'] = snapshot
            sidecar['observer_preflight'] = preflight
            sidecar['environment_comparison'] = compare_environments(record['environment'], snapshot)
            assert_environment_unchanged(record['environment'], snapshot)
            bridge.exact(preflight, record['observer_preflight'], 'worker observer preflight')
            sidecar['status'] = 'verified_before_worker'
        except (Exception, KeyboardInterrupt) as error:
            sidecar['reason'] = f'{type(error).__name__}: {error}'
            save(job_file.parent / 'development_environment.json', sidecar)
            raise
        save(job_file.parent / 'development_environment.json', sidecar)
        return actual_launch(job_file, timeout, module=module)
    return launch


def run_development(root: Path = ROOT, *, applications_closed: bool = False,
                    actual_campaign: Callable = bridge.campaign, actual_launch: Callable = launch_worker) -> dict:
    bridge.require(applications_closed is True, 'Use --run with a fresh --applications-closed acknowledgement')
    root = root.resolve()
    record = check(root, check_environment=False)
    launch = guarded_launch(record, root, applications_closed=True, actual_launch=actual_launch)
    return actual_campaign(record['campaign_plan'], launch=launch)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--register', action='store_true', help='Register only; no observer/CNN execution')
    modes.add_argument('--run', action='store_true', help='Explicit operator-only 54 development runs')
    parser.add_argument('--applications-closed', action='store_true', help='Fresh manual acknowledgement for this --run')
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
            result = run_development(applications_closed=True)
        else:
            record = check()
            result = {'status': 'verified_plan_only', 'registration': str(ROOT / REGISTRATION), 'attempt_count': 54,
                'models': list(MODELS), 'execution_order': record['campaign_plan']['schedule'], 'execution_performed': False,
                'development_execution_requires_explicit_run': True, 'prospective_execution_enabled': False, 'fitting_enabled': False}
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.exit(1, f'V4 development stage stopped: {error}\n')
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['status'] in ('completed', 'verified_plan_only') else 2


if __name__ == '__main__':
    raise SystemExit(main())
