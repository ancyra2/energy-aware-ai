"""Separate 32-DEV small-batch dataset; hardware launch is owner-terminal only."""
from copy import deepcopy
from pathlib import Path
import argparse
import importlib.util
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASE = ROOT/'research/v8-40cnn-expansion-v1-20261106'
sys.path[:0] = [str(BASE), str(ROOT/'src'), str(ROOT/'scripts')]
import campaign as expansion
from common import BRIDGE, DEV, HOLD, PREP, read, save, sha, require, verify_files
from prospective_v6_input_adapter_v2 import bind

VERSION = HERE.name
MODULE = 'research.'+VERSION+'.experiment'
DATASET = 'g_smallbatch_12000_dev32'
REG = ROOT/'artifacts/registrations'/VERSION
RESULTS = ROOT/'artifacts/results'/VERSION
OUT = ROOT/'artifacts/analysis'/VERSION
MODEL_PLAN = ROOT/'artifacts/analysis/v8-40cnn-expansion-v1-20261106/modeling32-plan.json'
STATIC = ROOT/'artifacts/analysis/v8-static-coverage-v2-20261107'
CONFIRM_VERSION = 'v8-40cnn-g-short-window12000-confirm-v1-20261107'
CONFIRM = ROOT/'artifacts/analysis'/CONFIRM_VERSION
CONFIRM_REG = ROOT/'artifacts/registrations'/CONFIRM_VERSION
SOURCE_DIR = ROOT/'research/v8-40cnn-g-short-duration-v1-20261106'

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

source = load('small32_frozen_owner_controller', SOURCE_DIR/'experiment.py')
scheduler = load('small32_frozen_scheduler', BASE/'prepare.py')

def models():
    p = read(MODEL_PLAN)
    names = p['development_models']
    require(len(names) == len(set(names)) == 32 and not set(names)&set(HOLD),
            'Exactly the existing 32 DEV architectures; independent eight forbidden')
    require(p['holdout_models'] == list(HOLD), 'Holdout role drift')
    return tuple(names)

def fixed_prerequisites():
    return dict(target_binding_sha256=PREP/'bindings/g_short.json',
                source_bridge_receipt_sha256=PREP/'receipts/g_short-bridge.json',
                runtime_readiness_receipt_sha256=PREP/'receipts/g_short-readiness.json',
                confirmation_sha256=CONFIRM/'confirmation-review.json',
                confirmation_seal_sha256=CONFIRM/'confirmation-seal.json',
                model_plan_sha256=MODEL_PLAN)

def prerequisite_paths(round_no):
    require(type(round_no) is int and round_no in (1, 2, 3), 'Round must be 1/2/3')
    paths = fixed_prerequisites()
    if round_no > 1:
        paths['previous_round_review_sha256'] = OUT/f'round{round_no-1}'/'audit.json'
        paths['previous_round_seal_sha256'] = OUT/f'round{round_no-1}'/'seal.json'
    return paths

def check_gates(round_no=1):
    require(read(PREP/'receipts/g_short-bridge.json')['status'] == 'review_required',
            'Original 300-image bridge must stay flagged')
    require(not (PREP/'claims/g_short-main.json').exists(), 'Original SHORT main stays blocked')
    r = read(CONFIRM/'confirmation-review.json')
    require(r['status'] == 'reviewed_confirmation_and_retained_repeats_only'
            and not r['review_flags'] and r['main_accepted'] is False,
            'Complete, reviewed separate 12000-image confirmation required')
    if round_no > 1:
        prev = OUT/f'round{round_no-1}'
        r = read(prev/'audit.json')
        require(r['version'] == VERSION and r['round'] == round_no-1
                and r['status'] == 'verified_round_for_separate_12000_dataset'
                and r['completed_runs'] == 96 and not r['review_flags'],
                'Previous round must pass saved-file and control-cohort review')
        verify_files(read(prev/'seal.json')['files'])

def checkpoint_map():
    old = read(ROOT/'artifacts/registrations/nvidia-large-batch-device-campaign-v1/plan.json')['checkpoints']
    six = read(ROOT/'artifacts/registrations/v6-prospective-hardware-v1-20261104/plans/gpu_short.json')['checkpoints']
    new = expansion.check('g_short', 'main')['checkpoints']
    cps = {name: deepcopy((new if name in DEV else six if name in six else old)[name])
           for name in models()}
    features = {r['model']: r for r in read(STATIC/'development-architectures.json')}
    require(set(cps) == set(features) == set(models()), 'Static/loader coverage differs')
    for name, cp in cps.items():
        require(cp['sha256'] == features[name]['checkpoint_sha256']
                and sha(ROOT/cp['path']) == cp['sha256'], 'Checkpoint identity drift: '+name)
    return {m: dict(path=cp['path'], sha256=cp['sha256']) for m, cp in cps.items()}

def acquisition_plan(checkpoints):
    p = deepcopy(expansion.check('g_short', 'bridge'))
    p.update(models=list(models()), stage='main', checkpoints=checkpoints)
    p.update(schedule=[], bridge_references=[], result_directory=str(RESULTS.relative_to(ROOT)))
    p['runtime']['checkpoint_audit'] = str((REG/'checkpoint-reference.json').relative_to(ROOT))
    p['workload'].update(models=list(models()), batch_sizes=[1, 2, 4],
                         measured_images=12000, panel_cycles=120, repeats=3)
    # Internal dataset g_short retains the existing identity binding. The outer
    # dataset ID and VERSION record the distinct acquisition target explicitly.
    return p

def schedule(base):
    rows = scheduler.schedule(models(), [1, 2, 4], base['workload'], 3)
    for e in rows:
        e.update(global_sequence_index=e['sequence_index'],
                 id=f"small32-{e['sequence_index']:03d}", measured_images=12000,
                 checkpoint_sha256=base['checkpoints'][e['model']]['sha256'])
    return rows

def round_schedule(base, round_no):
    rows = deepcopy([e for e in schedule(base) if e['repeat_index'] == round_no])
    for i, e in enumerate(rows, 1):
        e['sequence_index'] = i
    return rows

def validate_schedule(rows, base, round_no):
    require(rows == round_schedule(base, round_no), 'Exact original rotated round schedule required')
    require(len(rows) == 96 and {(e['model'], e['batch_size']) for e in rows}
            == {(m, b) for m in models() for b in (1, 2, 4)}, 'Full 32-by-3 grid required')
    require(all(e['repeat_index'] == round_no and e['warmup']*e['batch_size'] == 40
                and e['iterations']*e['batch_size'] == e['processed_images'] == e['measured_images'] == 12000
                for e in rows), 'Wrong work/repeat denominator')

def register_design():
    require(not REG.exists(), 'Preserve existing design registration')
    expansion.check(); check_gates()
    cps = checkpoint_map(); base = acquisition_plan(cps); rows = schedule(base)
    require(len(rows) == 288, 'Full acquisition must have 288 new jobs')
    for n in (1, 2, 3):
        validate_schedule(round_schedule(base, n), base, n)
    inputs = dict(read(CONFIRM_REG/'inputs.json'))
    protection = dict(read(CONFIRM_REG/'protection.json'))
    for directory in [CONFIRM, ROOT/'artifacts/analysis/v8-40cnn-g-long-main-review-v1-20261107', STATIC]:
        seal = directory/('confirmation-seal.json' if directory == CONFIRM else 'seal.json')
        f = read(seal)['files']; verify_files(f); protection.update(f)
        inputs[str(seal.relative_to(ROOT))] = sha(seal)
    # Protect the complete confirmation raw seal as well as its report seal.
    f = read(CONFIRM/'seal.json')['files']; verify_files(f); protection.update(f)
    for cp in cps.values():
        inputs[cp['path']] = cp['sha256']
    paths = [*fixed_prerequisites().values(), MODEL_PLAN, STATIC/'development-architectures.json',
             ROOT/'docs/NVIDIA_G_COLLECTOR.md',
             ROOT/'docs/analysis/literature-revisit-20261031/REPORT.md',
             ROOT/'artifacts/registrations/nvidia-large-batch-device-campaign-v1/plan.json',
             ROOT/'artifacts/registrations/v6-prospective-hardware-v1-20261104/plans/gpu_short.json',
             SOURCE_DIR/'experiment.py', BASE/'prepare.py', BASE/'runtime.py',
             ROOT/'src/energy_benchmark/models/checkpoint.py',
             ROOT/'src/energy_benchmark/models/prospective_v6.py',
             ROOT/'research/v8-40cnn-g-long-main-review-v1-20261107/audit.py',
             ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py',
             ROOT/'research/v8-40cnn-local-review-v1-20261106/review_g_short_bridge.py',
             *HERE.glob('*.py'), *HERE.glob('*.md')]
    inputs.update({str(p.relative_to(ROOT)): sha(p) for p in paths})
    refs = read(CONFIRM/'confirmation-review.json')['balanced_six_repeat_conditions']
    require(len(refs) == 9 and all(r['repeats'] == 6 for r in refs), 'All 54 retained control references required')
    reference = deepcopy(read(PREP/'checkpoint-reference.json'))
    reference['checkpoints'] = [dict(sha256=cp['sha256'], training_metadata=dict(model_name=m)) for m, cp in cps.items()]
    design = dict(version=VERSION, dataset=DATASET, development_models=list(models()), holdout_models=list(HOLD),
                  acquisition_plan=base, global_schedule=rows, rounds=3, jobs_per_round=96,
                  total_jobs=288, measured_image_occurrences=3456000, control_reference=refs,
                  original_short_bridge_status_preserved='review_required', owner_terminal_only=True,
                  automatic_fit=False, holdout_execution_allowed=False, physical_validation=False,
                  round_review_rule='Raw checks and serial counter continuity; nine-control median energy ratio [2/3,1.5] and median pipeline ratio [0.9,1.1]. Individual control shifts reported; one repeat does not supply a within-cell CV.',
                  final_review_rule='All 96 cells retain three new repeats; energy sample CV>10% flags review, as does control energy shift >max(10% reference mean,3*sqrt(reference SD^2/6+new SD^2/3)) or time mean shift>10%. No exclusions or replacement repeats.',
                  scope='Separate small-batch 12000-image DEV acquisition. No 300-image, LONG, Intel or Pi target pooling; no eight-holdout numerical execution or predictor fitting.')
    verify_files(inputs); verify_files(protection)
    REG.mkdir(parents=True)
    save(REG/'design.json', design); save(REG/'checkpoint-reference.json', reference)
    save(REG/'inputs.json', inputs); save(REG/'protection.json', protection)
    save(REG/'design-seal.json', dict(version=VERSION, files={str(p.relative_to(REG)): sha(p) for p in REG.iterdir() if p.is_file()}))
    return check_design()

def check_design():
    expansion.check(); check_gates()
    seal = read(REG/'design-seal.json')
    require(seal['version'] == VERSION, 'Wrong design version')
    for n, h in seal['files'].items():
        require(sha(REG/n) == h, 'Design changed: '+n)
    verify_files(read(REG/'inputs.json')); verify_files(read(REG/'protection.json'))
    d = read(REG/'design.json'); base = d['acquisition_plan']
    require(d['version'] == VERSION and d['dataset'] == DATASET
            and d['development_models'] == list(models()) and d['global_schedule'] == schedule(base), 'Design/grid drift')
    require(base == acquisition_plan(base['checkpoints']), 'Acquisition plan drift')
    for n in (1, 2, 3):
        validate_schedule(round_schedule(base, n), base, n)
    return d

def register_round(round_no):
    d = check_design(); check_gates(round_no)
    reg = REG/f'round{round_no}'; require(not reg.exists(), 'Preserve existing round registration')
    p = dict(version=VERSION, dataset=DATASET, stage=f'round{round_no}', round=round_no,
             models=d['development_models'], workload=d['acquisition_plan']['workload'],
             expansion_acquisition_plan=d['acquisition_plan'], schedule=round_schedule(d['acquisition_plan'], round_no),
             design_seal_sha256=sha(REG/'design-seal.json'),
             **{k: sha(v) for k, v in prerequisite_paths(round_no).items()})
    reg.mkdir(); save(reg/'plan.json', p)
    save(reg/'seal.json', dict(version=VERSION, files={'plan.json': sha(reg/'plan.json')}))
    return check(round_no)

def check(round_no):
    d = check_design(); check_gates(round_no); reg = REG/f'round{round_no}'
    seal = read(reg/'seal.json'); require(seal['version'] == VERSION, 'Wrong round seal')
    for n, h in seal['files'].items():
        require(sha(reg/n) == h, 'Round registration drift: '+n)
    p = read(reg/'plan.json')
    require(p['version'] == VERSION and p['dataset'] == DATASET and p['stage'] == f'round{round_no}'
            and p['round'] == round_no and p['design_seal_sha256'] == sha(REG/'design-seal.json'), 'Wrong round identity')
    require(p['expansion_acquisition_plan'] == d['acquisition_plan'] and p['workload'] == d['acquisition_plan']['workload'], 'Wrong acquisition work')
    validate_schedule(p['schedule'], d['acquisition_plan'], round_no)
    for k, v in prerequisite_paths(round_no).items():
        require(p[k] == sha(v), 'Prerequisite drift: '+k)
    return p

def source_plan(p, e):
    require(e in p['schedule'], 'Unregistered job')
    return deepcopy(p['expansion_acquisition_plan'])

def execute(p, e, folder, *, acquisition=None):
    if acquisition is None:
        acquisition = load('small32_strict_runtime', HERE/'runner.py').acquire
    outcome = acquisition(source_plan(p, e), e, folder, ROOT)
    require(outcome['entry'] == e, 'Wrong acquisition outcome')
    return {**outcome, 'acquisition_version': VERSION, 'dataset_id': DATASET,
            'round': p['round'], 'no_original_main_acceptance': True}

def controller(fn, round_no):
    # Reuse the same tested exclusive owner/worker/dispatch code objects.
    return bind(fn, ROOT=ROOT, HERE=HERE, REG=REG/f'round{round_no}',
                RESULTS=RESULTS/f'round{round_no}', VERSION=VERSION, MODULE=MODULE,
                check=lambda: check(round_no), execute=execute, source_plan=source_plan,
                prerequisite_paths=lambda: prerequisite_paths(round_no), expansion=expansion)

def run(round_no, **kwargs):
    return controller(source.run, round_no)(**kwargs)

def worker(path, **kwargs):
    path = Path(path).resolve()
    require(path.is_relative_to(RESULTS.resolve()), 'Worker outside dataset results')
    job = read(path)
    require(job['stage'] in ('round1', 'round2', 'round3'), 'Invalid worker stage')
    return controller(source.worker, int(job['stage'][-1]))(path, **kwargs)

def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--register-design', action='store_true')
    modes.add_argument('--register', action='store_true')
    modes.add_argument('--run', action='store_true')
    modes.add_argument('--audit', action='store_true')
    modes.add_argument('--finalize', action='store_true')
    modes.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--round', type=int, choices=(1, 2, 3), dest='round_no')
    parser.add_argument('--applications-closed', action='store_true')
    a = parser.parse_args(argv)
    if a.run != a.applications_closed:
        parser.error('--run requires --applications-closed; acknowledgement applies only to --run')
    if (a.run or a.register or a.audit) and a.round_no is None:
        parser.error('Select exactly one registered --round 1/2/3')
    if (a.worker or a.register_design or a.finalize) and a.round_no is not None:
        parser.error('--round is not used by this mode')
    if a.register_design:
        d = register_design(); r = dict(status='design_registered_files_only', jobs=d['total_jobs'], actual_device_jobs=0)
    elif a.register:
        p = register_round(a.round_no); r = dict(status='round_registered_files_only', round=a.round_no, jobs=len(p['schedule']), actual_device_jobs=0)
    elif a.run:
        r = run(a.round_no, applications_closed=True)
    elif a.worker:
        r = worker(a.worker)
    elif a.audit or a.finalize:
        auditor = load('small32_saved_auditor', HERE/'audit.py')
        r = auditor.finalize() if a.finalize else auditor.audit_round(a.round_no)
    else:
        p = check(a.round_no) if a.round_no else check_design()
        r = dict(status='verified_files_only', jobs=len(p['schedule']) if a.round_no else p['total_jobs'], actual_device_jobs=0)
    print(json.dumps(r, indent=2))
    return 1 if a.run and r['status'] != 'completed' else 0

if __name__ == '__main__':
    raise SystemExit(cli())
