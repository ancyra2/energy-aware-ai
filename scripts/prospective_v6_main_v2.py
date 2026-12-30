"""Registered input-adapter correction for the unchanged local V6 main plans."""
import argparse
import json
from pathlib import Path
import shutil

from energy_benchmark.benchmark import prospective_v6_campaign as base
from energy_benchmark.models.prospective_v6 import ROOT, PREDICTION_SEAL, digest, read, require
from prospective_v6_input_adapter_v2 import bind, real_data_adapter

VERSION = 'v6-main-adapter-v2-20261104'
REGISTRATION = Path('artifacts/registrations') / VERSION
MODULE = 'prospective_v6_main_v2'
DATASETS = ('intel', 'gpu_short', 'gpu_long', 'gpu_large')
RECEIPTS = {
    ds: Path('artifacts/results/v6-local-readiness-v2-20261104') / group / f'readiness-{ds}.json'
    for ds, group in [('intel', 'intel'), ('gpu_short', 'gpu_small'),
                      ('gpu_long', 'gpu_small'), ('gpu_large', 'gpu_large')]
}
SOURCES = (
    'scripts/prospective_v6_main_v2.py', 'scripts/prospective_v6_input_adapter_v2.py',
    'tests/test_prospective_v6_main_v2.py', 'docs/PROSPECTIVE_V6_MAIN_V2.md',
)


def prepare(root=ROOT):
    root = Path(root).resolve()
    base.check(root)
    inputs = list(SOURCES) + [str(base.REGISTRATION / 'seal.json')]
    for ds in DATASETS:
        plan = base.check(root, ds)
        binding = root / base.REGISTRATION / 'target_bindings' / f'{ds}.json'
        base.validate_readiness(plan, read(root/RECEIPTS[ds]), binding, root)
        inputs.extend([str(RECEIPTS[ds]), str(binding.relative_to(root)),
                       str(base.REGISTRATION / 'plans' / f'{ds}.json')])
    return {'version': VERSION, 'forecast_seal_sha256': PREDICTION_SEAL,
            'base_registration_seal_sha256': digest(root/base.REGISTRATION/'seal.json'),
            'input_hashes': {n: digest(root/n) for n in sorted(set(inputs))},
            'datasets': list(DATASETS), 'pi_enabled': False,
            'result_paths_and_exclusive_claims': 'unchanged base registration',
            'change': 'private input adapter binding and worker module only'}


def register(root=ROOT):
    root = Path(root).resolve(); folder = root/REGISTRATION
    if folder.exists():
        return check(root)
    plan = prepare(root)
    folder.mkdir(parents=True, exist_ok=False)
    base.save(folder/'adapter-plan.json', plan)
    for n in plan['input_hashes']:
        target = folder/'inputs'/n
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/n, target)
        require(digest(target) == plan['input_hashes'][n], 'Source drift during copy')
    base.save(folder/'seal.json', {'version': VERSION, 'files': {
        str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}})
    for p in folder.rglob('*'):
        if p.is_file(): p.chmod(0o444)
    for p in sorted(folder.rglob('*'), reverse=True):
        if p.is_dir(): p.chmod(0o555)
    folder.chmod(0o555)
    return check(root)


def check(root=ROOT, dataset=None):
    root = Path(root).resolve(); folder = root/REGISTRATION
    seal = read(folder/'seal.json')
    require(seal['version'] == VERSION, 'Adapter registration version differs')
    actual = {str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
    require(actual == set(seal['files']) | {'seal.json'}, 'Adapter inventory differs')
    for n, h in seal['files'].items():
        p = (folder/n).resolve()
        require(p.is_relative_to(folder) and digest(p) == h, 'Adapter snapshot differs: '+n)
    plan = prepare(root)
    require(read(folder/'adapter-plan.json') == plan, 'Adapter source/readiness changed')
    if dataset is not None:
        require(dataset in DATASETS, 'Local datasets only; Pi deferred')
        return base.check(root, dataset)
    return {'status': 'verified_main_adapter_registration_only',
            'seal_sha256': digest(folder/'seal.json'), 'execution_performed': False,
            'planned_runs': {ds: len(base.check(root, ds)['schedule']) for ds in DATASETS},
            'claims_present': {ds: (root/base.REGISTRATION/'claims'/f'{ds}.json').exists() for ds in DATASETS},
            'pi_enabled': False}


def runtime(root=ROOT):
    """Share original lifecycle code objects and original defaults privately."""
    root = Path(root).resolve()
    acquire_impl = bind(base.acquire, real_data_adapter=real_data_adapter)

    def acquisition(plan, entry, directory, project_root):
        # Called only after the original worker's environment/readiness/claim gates.
        base.save(Path(directory)/'input-adapter-registration.json', {
            'version': VERSION, 'adapter_registration_seal_sha256': digest(root/REGISTRATION/'seal.json'),
            'forecast_seal_sha256': PREDICTION_SEAL,
            'base_registration_seal_sha256': digest(root/base.REGISTRATION/'seal.json'),
            'outside_measured_interval': True})
        return acquire_impl(plan, entry, directory, project_root)

    dispatch = bind(base.dispatch, MODULE=MODULE)
    run = bind(base.run, check=check, dispatch=dispatch)
    worker = bind(base.worker, check=check)
    worker.__kwdefaults__['acquisition'] = acquisition
    return {'run': run, 'worker': worker, 'dispatch': dispatch, 'acquire': acquire_impl}


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--register', action='store_true')
    modes.add_argument('--run', action='store_true')
    modes.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--applications-closed', action='store_true')
    args = parser.parse_args(argv)
    if args.run and (not args.dataset or not args.applications_closed):
        parser.error('--run requires --dataset and --applications-closed')
    if args.applications_closed and not args.run:
        parser.error('Acknowledgement applies only to --run')
    if (args.register or args.worker) and args.dataset:
        parser.error('--dataset applies to check or --run')
    if args.register:
        result = register()
    elif args.worker:
        result = runtime()['worker'](args.worker)
    elif args.run:
        result = runtime()['run'](args.dataset, ROOT/RECEIPTS[args.dataset], applications_closed=True)
    else:
        result = check(dataset=args.dataset)
        if args.dataset:
            result = {'status': 'verified_main_adapter_plan', 'dataset': args.dataset,
                      'planned_runs': len(result['schedule']), 'execution_performed': False}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(cli())
