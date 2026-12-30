"""Register/check, or operator-launch the single 27-run frozen V4 cost test.

No fitting, forecast regeneration, training, new backend or system change.
Existing campaign and environment engines are reused without changing seals.
"""
from __future__ import annotations

import argparse
import copy
from datetime import UTC, datetime
import json
import logging
import math
from pathlib import Path
from typing import Callable

import yaml

from energy_benchmark.benchmark.environment import assert_environment_unchanged, compare_environments
from energy_benchmark.benchmark.observer_pilot import save, launch_worker
import run_pi_v4_bridge as bridge
import run_pi_v4_development as development

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('alexnet', 'vgg11_bn', 'googlenet')
PROTOCOL = 'pi5-v4-prospective-cost-v1'
OUTPUT = Path('docs/analysis/pi5-v4-prospective-plan-20261014')
REGISTRATION, ENVIRONMENT = OUTPUT / 'registration.json', OUTPUT / 'environment.json'
SPEC = Path('docs/PI5_V4_PROSPECTIVE_ACQUISITION.md')
CONFIG = Path('configs/v4_prospective_energy_campaign.yaml')
BASE_CONFIG = Path('configs/v4_prospective_energy_run.yaml')
SOURCE_CONFIG = Path('configs/v4_prospective_image_pilot.yaml')
PREDICTION = Path('docs/analysis/pi5-prediction-v4-20261014')
SEAL, PROOF = PREDICTION / 'seal.json', PREDICTION / 'verification.json'
FINAL, FORECAST = PREDICTION / 'final_model.json', PREDICTION / 'prospective_predictions.json'
SEAL_SHA256 = 'dd4e9ea14cafd5bfde4777cd0a9e60d1e833dd643eb688c38d064535806afd9e'
PROOF_SHA256 = 'bf153cac0f67a0959d225a6802ee0d0328095b4b346241319e4566f97a91d5a3'
RESULT_ROOT = Path('artifacts/results/v4-prospective-cost-v1')
CLAIM, RECEIPT = RESULT_ROOT / 'execution_claim.json', RESULT_ROOT / 'execution_outcome.json'
TARGETS = bridge.TARGETS
METHODS = ('v4_joint_selection', 'expanded_v3_reference', 'training_median', 'frozen_old_data_v3')
FROZEN_CAMPAIGN = {**bridge.FROZEN_CAMPAIGN, 'protocol_id': PROTOCOL, 'base_config': BASE_CONFIG.name,
    'environment_label': PROTOCOL, 'models': list(MODELS)}
FROZEN_RUN = {**bridge.FROZEN_RUN, 'protocol_id': PROTOCOL, 'source_config': SOURCE_CONFIG.name,
    'model': MODELS[0], 'environment_label': PROTOCOL}
FROZEN_SOURCE = {**development.FROZEN_SOURCE, 'output_directory': '../' + RESULT_ROOT.as_posix(),
    'environment_label': PROTOCOL, 'models': list(MODELS)}


def validate_plan(plan: dict, root: Path) -> None:
    bridge.exact(plan['config'], FROZEN_CAMPAIGN, 'prospective campaign config')
    bridge.exact(plan['base_plan']['config'], FROZEN_RUN, 'retained prospective worker config')
    bridge.exact(yaml.safe_load((root / SOURCE_CONFIG).read_text()), FROZEN_SOURCE, 'prospective source config')
    schedule = bridge.MultiModelBatchScenario((1, 2, 4), 40).plan(
        bridge.ImagePilotOptions(models=MODELS, repeats=3, panel_images=100, panel_cycles=3))
    bridge.exact(plan['schedule'], schedule, '27 rotated interleaved attempts')
    bridge.require(type(plan['attempt_count']) is int and plan['attempt_count'] == len(schedule) == 27, 'Exactly 27 prospective attempts required')
    for key in ('checkpoint_root', 'checkpoint_audit', 'manifest', 'binding', 'dataset_root', 'output_directory'):
        bridge.require(Path(plan['base_plan']['paths'][key]).resolve() == (root / SOURCE_CONFIG.parent / FROZEN_SOURCE[key]).resolve(), 'Prospective path differs: ' + key)
    bridge.require(plan['base_plan']['lock']['local_physical_validation'] is False, 'Estimates remain physically unvalidated')


def validate_predictions(seal: dict, final: dict, forecast: dict, proof: dict, static: dict) -> None:
    bridge.require(seal['schema_version'] == '4.0' and seal['status'] == 'locked_before_cost_tests'
        and proof['status'] == 'verified' and proof['prediction_seal_sha256'] == SEAL_SHA256
        and proof['tests']['status'] == 'passed', 'Verified V4 seal is required before costs')
    bridge.require(final['schema_version'] == '4.0' and final['status'] == 'locked'
        and final['prospective_cost_labels_loaded'] is False and final['local_physical_validation'] is False, 'Final V4 model is not frozen')
    bridge.require(len(final['training_context']['training_condition_ids']) == 51 and
        len(set(final['training_run_ids'])) == len(final['training_run_ids']) == 153 and
        set(final['training_context']['training_model_names']).isdisjoint(MODELS), 'Prospective architecture leaked into fitting')
    bridge.require(forecast['schema_version'] == '4.0' and forecast['status'] == 'sealed_before_prospective_cost_collection'
        and forecast['actual_cost_labels_loaded'] is False and forecast['numeric_cnn_inference_performed'] is False
        and forecast['cost_collection_enabled'] is False and forecast['local_physical_validation'] is False, 'Forecasts must precede actual labels')
    bridge.require(forecast['final_model_sha256'] == seal['files'][str(FINAL)], 'Final-model forecast linkage differs')
    rows = forecast['predictions']
    expected = {(m, b, t, method) for m in MODELS for b in (1, 2, 4) for t in TARGETS for method in METHODS}
    bridge.require(len(rows) == 72 and {(r['model'], r['batch_size'], r['target'], r['method']) for r in rows} == expected, 'Exactly 72 sealed comparison forecasts required')
    identities = {r['model']: r for r in static['models'] if r['model'] in MODELS}
    for row in rows:
        bridge.require(row['actual'] is None and type(row['batch_size']) is int and
            type(row['predicted']) in (int, float) and math.isfinite(row['predicted']) and
            row['nonpositive_prediction'] is (row['predicted'] <= 0), 'Invalid/mutated forecast or actual label')
        bridge.require(row['condition_id'] == f"{row['model']}:batch={row['batch_size']}" and
            row['checkpoint_sha256'] == identities[row['model']]['checkpoint_sha256'] and
            row['family_group'] == identities[row['model']]['family_group'], 'Forecast/checkpoint identity differs')
        if row['method'] == 'v4_joint_selection': bridge.require(row['predicted'] > 0, 'Positive V4 forecast invalid')


def readiness(root: Path = ROOT) -> tuple[dict, dict, dict, dict]:
    """Check existing sources and forecast records only; never regenerate fits."""
    root = root.resolve()
    bridge.require(bridge.digest(root / SEAL) == SEAL_SHA256 and bridge.digest(root / PROOF) == PROOF_SHA256, 'Accepted V4 seal/verification bytes changed')
    seal, proof = bridge.read_json(root / SEAL), bridge.read_json(root / PROOF)
    bridge.verify_hashes(root, seal['source_hashes'])
    bridge.verify_hashes(root, seal['files'])
    static = bridge.read_json(root / bridge.STATIC_AUDIT)
    final, forecast = bridge.read_json(root / FINAL), bridge.read_json(root / FORECAST)
    validate_predictions(seal, final, forecast, proof, static)
    bridge.require(bridge.digest(root / PREDICTION / 'prospective_predictions.csv') == forecast['predictions_csv_sha256'], 'Sealed forecast CSV changed')
    configuration = yaml.safe_load((root / bridge.DESIGN).read_text())
    bridge.validate_design(configuration)
    bridge.require(tuple(r['model'] for r in configuration['new_models'] if r['role'] == 'prospective_test') == MODELS, 'Prospective roles/order changed')
    plan = bridge.prepare(root / CONFIG)
    validate_plan(plan, root)
    prior = bridge.read_json(root / development.REGISTRATION)
    bridge.verify_hashes(root, prior['input_hashes'])
    reference = bridge.read_json(root / development.CHECKPOINT_REFERENCE)
    checkpoints = {r['training_metadata']['model_name']: r for r in reference['checkpoints']}
    for row in (r for r in static['models'] if r['model'] in MODELS):
        checkpoint = Path(plan['base_plan']['paths']['checkpoint_root']) / row['model'] / 'best_checkpoint.pt'
        bound = checkpoints[row['model']]
        bridge.require(row['status'] == 'verified' and row['prediction_role'] == bound['training_metadata']['prediction_role'] == 'prospective_test'
            and bridge.digest(checkpoint) == row['checkpoint_sha256'] == bound['sha256'], 'Fixed prospective checkpoint/role differs')
    protected = bridge.verify_protected_v3(root)
    bridge.exact(protected, prior['protected_v3_source_hashes'], 'preserved V3 sources')
    return plan, prior, seal, proof


def register(root: Path = ROOT) -> dict:
    root = root.resolve()
    if (root / REGISTRATION).exists(): return check(root)
    require_unclaimed(root)
    plan, prior, seal, proof = readiness(root)
    snapshot, preflight = bridge.capture_snapshot(plan)
    assert_environment_unchanged(prior['environment'], snapshot)
    bridge.exact(preflight, prior['observer_preflight'], 'accepted prospective read-only preflight')
    bridge.write_new_or_identical(root / ENVIRONMENT, snapshot)
    bridge.write_new_or_identical(root / OUTPUT / 'execution_order.json', plan['schedule'])
    paths = [SPEC, CONFIG, BASE_CONFIG, SOURCE_CONFIG, ENVIRONMENT, OUTPUT / 'execution_order.json',
        SEAL, PROOF, development.REGISTRATION, development.ENVIRONMENT,
        Path('scripts/run_pi_v4_prospective.py'), Path('tests/test_pi_v4_prospective.py')]
    hashes = bridge.normalized_hashes(root, seal['source_hashes'], seal['files'], prior['input_hashes'],
        plan['base_plan']['input_hashes'], {str(p): bridge.digest(root / p) for p in paths})
    bridge.verify_hashes(root, hashes)
    record = {'schema_version': '1.0', 'result_type': 'pi_v4_prospective_cost_registration',
        'status': 'registered_before_prospective_costs', 'protocol_id': PROTOCOL, 'execution_performed': False,
        'campaign_plan': plan, 'environment': snapshot, 'observer_preflight': preflight, 'input_hashes': hashes,
        'prediction_seal_sha256': SEAL_SHA256, 'prediction_verification_sha256': PROOF_SHA256,
        'final_model_sha256': seal['files'][str(FINAL)], 'prospective_predictions_sha256': seal['files'][str(FORECAST)],
        'owner_reported_hardware_context': prior['owner_reported_hardware_context'], 'manual_context_sha256': prior['manual_context_sha256'],
        'protected_v3_source_hashes': prior['protected_v3_source_hashes'],
        'prospective_execution_enabled': True, 'development_execution_enabled': False, 'fitting_enabled': False,
        'applications_closed_at_registration': None, 'local_physical_validation': False,
        'launch_policy': 'one exclusive claim; stop on first abort/unavailable; no automatic retry/resume or reset',
        'notice': 'Untouched architecture-cost test against immutable forecasts. Conditional software estimates; no refitting.'}
    bridge.write_new_or_identical(root / REGISTRATION, record)
    return record


def validate_registration(record: dict) -> None:
    bridge.require(record['schema_version'] == '1.0' and record['result_type'] == 'pi_v4_prospective_cost_registration'
        and record['status'] == 'registered_before_prospective_costs' and record['protocol_id'] == PROTOCOL
        and record['execution_performed'] is False and record['prospective_execution_enabled'] is True
        and record['development_execution_enabled'] is False and record['fitting_enabled'] is False
        and record['local_physical_validation'] is False and record['prediction_seal_sha256'] == SEAL_SHA256
        and record['prediction_verification_sha256'] == PROOF_SHA256, 'Invalid prospective-only registration')


def worker_inputs(root: Path) -> dict:
    record = bridge.read_json(root / REGISTRATION)
    validate_registration(record)
    bridge.verify_hashes(root, record['input_hashes'])
    return record


def check(root: Path = ROOT, *, check_environment: bool = True) -> dict:
    root = root.resolve()
    record = worker_inputs(root)
    plan, prior, seal, proof = readiness(root)
    bridge.exact(record['campaign_plan'], plan, 'registered prospective plan')
    bridge.exact(record['environment'], bridge.read_json(root / ENVIRONMENT), 'pinned environment document')
    assert_environment_unchanged(prior['environment'], record['environment'])
    bridge.exact(record['final_model_sha256'], seal['files'][str(FINAL)], 'registered final model')
    bridge.exact(record['prospective_predictions_sha256'], seal['files'][str(FORECAST)], 'registered forecast file')
    bridge.exact(record['owner_reported_hardware_context'], prior['owner_reported_hardware_context'], 'dated owner context')
    if check_environment:
        snapshot, preflight = bridge.capture_snapshot(plan)
        assert_environment_unchanged(record['environment'], snapshot)
        bridge.exact(record['observer_preflight'], preflight, 'current read-only preflight')
    return record


def require_unclaimed(root: Path) -> None:
    folder = root / RESULT_ROOT
    bridge.require(not folder.exists() or folder.is_dir() and not any(folder.iterdir()),
        'This test version already has a launch claim or raw output; preserve it. Retry requires a reviewed new version.')


def claim_launch(root: Path, record: dict) -> str:
    require_unclaimed(root)
    path = root / CLAIM
    path.parent.mkdir(parents=True, exist_ok=True)
    claim = {'schema_version': '1.0', 'result_type': 'v4_prospective_exclusive_launch_claim',
        'status': 'claimed_once', 'claimed_at_utc': datetime.now(UTC).isoformat(), 'protocol_id': PROTOCOL,
        'registration_sha256': bridge.digest(root / REGISTRATION),
        'prediction_seal_sha256': record['prediction_seal_sha256'], 'prospective_predictions_sha256': record['prospective_predictions_sha256'],
        'applications_closed_operator_acknowledgement': True, 'application_process_state_verified': False}
    with path.open('x') as stream: stream.write(json.dumps(claim, indent=2) + '\n')
    return bridge.digest(path)


def validate_job(job_file: Path, record: dict) -> None:
    index = int(job_file.parent.name.removeprefix('attempt_'))
    bridge.require(1 <= index <= 27 and job_file.parent.name == f'attempt_{index:03d}', 'Invalid prospective attempt path')
    entry = record['campaign_plan']['schedule'][index - 1]
    bridge.require(entry['model'] in MODELS, 'Development model cannot run in this cost test')
    expected = copy.deepcopy(record['campaign_plan']['base_plan'])
    expected['config'].update(model=entry['model'], batch_size=entry['batch_size'])
    expected['paths'].update(checkpoint=str(Path(expected['paths']['checkpoint_root']) / entry['model'] / 'best_checkpoint.pt'), output_directory=str(job_file.parent))
    bridge.exact(bridge.read_json(job_file), {'plan': expected, 'first_attempt': index == 1}, 'actual scheduled prospective job')


def guarded_launch(record: dict, root: Path, *, claim_sha256: str, actual_launch: Callable = launch_worker,
                   checker: Callable = worker_inputs, snapshot_capture: Callable = bridge.capture_snapshot) -> Callable:
    registration_hash = bridge.digest(root / REGISTRATION)
    def launch(job_file: Path, timeout: float, *, module: str):
        sidecar = {'schema_version': '1.0', 'result_type': 'v4_prospective_pre_worker_environment',
            'status': 'blocked', 'checked_at_utc': datetime.now(UTC).isoformat(), 'registration_sha256': registration_hash,
            'prediction_seal_sha256': record['prediction_seal_sha256'], 'final_model_sha256': record['final_model_sha256'],
            'prospective_predictions_sha256': record['prospective_predictions_sha256'], 'launch_claim_sha256': claim_sha256,
            'outside_measured_interval': True, 'applications_closed_operator_acknowledgement': True,
            'application_process_state_verified': False, 'owner_reported_hardware_context': record['owner_reported_hardware_context'],
            'manual_context_sha256': record['manual_context_sha256'], 'current_environment': None, 'environment_comparison': None, 'reason': None}
        try:
            bridge.require(bridge.digest(root / REGISTRATION) == registration_hash and bridge.digest(root / CLAIM) == claim_sha256, 'Registration/launch claim changed before worker')
            bridge.exact(checker(root), record, 'prospective registration before worker')
            validate_job(job_file, record)
            snapshot, preflight = snapshot_capture(record['campaign_plan'])
            sidecar.update(current_environment=snapshot, observer_preflight=preflight,
                environment_comparison=compare_environments(record['environment'], snapshot))
            assert_environment_unchanged(record['environment'], snapshot)
            bridge.exact(preflight, record['observer_preflight'], 'worker observer preflight')
            sidecar['status'] = 'verified_before_worker'
        except (Exception, KeyboardInterrupt) as error:
            sidecar['reason'] = f'{type(error).__name__}: {error}'
            save(job_file.parent / 'prospective_environment.json', sidecar)
            raise
        save(job_file.parent / 'prospective_environment.json', sidecar)
        return actual_launch(job_file, timeout, module=module)
    return launch


def run_prospective(root: Path = ROOT, *, applications_closed: bool = False,
                    actual_campaign: Callable = bridge.campaign, actual_launch: Callable = launch_worker) -> dict:
    bridge.require(applications_closed is True, 'Use --run with a fresh --applications-closed acknowledgement')
    root = root.resolve()
    require_unclaimed(root)
    record = check(root, check_environment=False)
    claim = claim_launch(root, record)
    registration_hash = bridge.read_json(root / CLAIM)['registration_sha256']
    try:
        result = actual_campaign(record['campaign_plan'], launch=guarded_launch(record, root, claim_sha256=claim, actual_launch=actual_launch))
    except (Exception, KeyboardInterrupt) as error:
        save(root / RECEIPT, {'status': 'aborted', 'reason': f'{type(error).__name__}: {error}', 'launch_claim_sha256': claim})
        raise
    save(root / RECEIPT, {**result, 'launch_claim_sha256': claim, 'registration_sha256': registration_hash})
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--register', action='store_true', help='Register only; no observer/CNN launch')
    modes.add_argument('--run', action='store_true', help='Operator-only single 27-run cost test')
    parser.add_argument('--applications-closed', action='store_true', help='Fresh manual acknowledgement for --run')
    args = parser.parse_args(argv)
    if args.applications_closed and not args.run: parser.error('--applications-closed applies only to --run')
    if args.run and not args.applications_closed: parser.error('--run requires a fresh --applications-closed acknowledgement')
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    try:
        if args.register: register()
        if args.run:
            result = run_prospective(applications_closed=True)
        else:
            record = check()
            result = {'status': 'verified_plan_only', 'registration': str(ROOT / REGISTRATION), 'attempt_count': 27,
                'models': list(MODELS), 'execution_order': record['campaign_plan']['schedule'], 'execution_performed': False,
                'prediction_seal_sha256': SEAL_SHA256, 'fitting_enabled': False,
                'launch_requires_explicit_run_and_manual_application_ack': True, 'launch_claim_exists': (ROOT / CLAIM).exists()}
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.exit(1, f'V4 prospective stage stopped: {error}\n')
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['status'] in ('completed', 'verified_plan_only') else 2


if __name__ == '__main__':
    raise SystemExit(main())
