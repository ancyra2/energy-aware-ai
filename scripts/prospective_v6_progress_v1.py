"""Terminal progress outside workers; unchanged registered V6 acquisition."""
import argparse
import json
from pathlib import Path
import sys
import time

import prospective_v6_main_v2 as runner
from energy_benchmark.models.prospective_v6 import ROOT, digest, read, require

VERSION = 'v6-terminal-progress-v1-20261104'
REGISTRATION = Path('artifacts/registrations')/VERSION
SOURCES = ('scripts/prospective_v6_progress_v1.py',
           'tests/test_prospective_v6_progress_v1.py', 'docs/PROSPECTIVE_V6_PROGRESS_V1.md')


def manifest(root=ROOT):
    root=Path(root).resolve()
    runner.check(root)
    paths=[*SOURCES, str(runner.REGISTRATION/'seal.json')]
    return {'version':VERSION,'input_hashes':{n:digest(root/n) for n in paths},
            'change':'parent terminal messages before/after existing worker launch only',
            'worker_module':runner.MODULE,'measurement_code_changed':False}


def register(root=ROOT):
    root=Path(root).resolve();folder=root/REGISTRATION
    if folder.exists():return check(root)
    value=manifest(root);folder.mkdir(parents=True,exist_ok=False)
    runner.base.save(folder/'plan.json',value)
    # Retain the exact new presentation sources without touching older seals.
    for n in SOURCES:
        p=folder/'sources'/n;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes((root/n).read_bytes())
    runner.base.save(folder/'seal.json',{'version':VERSION,'files':{
        str(p.relative_to(folder)):digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}})
    for p in folder.rglob('*'):
        if p.is_file():p.chmod(0o444)
    for p in sorted(folder.rglob('*'),reverse=True):
        if p.is_dir():p.chmod(0o555)
    folder.chmod(0o555)
    return check(root)


def check(root=ROOT):
    root=Path(root).resolve();folder=root/REGISTRATION;seal=read(folder/'seal.json')
    require(seal['version']==VERSION,'Progress registration version changed')
    actual={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
    require(actual==set(seal['files'])|{'seal.json'},'Progress inventory changed')
    for n,h in seal['files'].items():
        p=(folder/n).resolve()
        require(p.is_relative_to(folder) and digest(p)==h,'Progress snapshot changed')
    require(read(folder/'plan.json')==manifest(root),'Progress source changed')
    return {'status':'verified_terminal_progress_only','seal_sha256':digest(folder/'seal.json'),
            'execution_performed':False}


def progress_launcher(plan, root=ROOT, *, launch=None, stream=None, clock=time.monotonic):
    if launch is None:
        from energy_benchmark.benchmark.observer_pilot import launch_worker
        launch=launch_worker
    if stream is None:stream=sys.stderr
    root=Path(root).resolve();total=len(plan['schedule']);completed=0;started=False

    def emit(message):print(message,file=stream,flush=True)

    def wrapped(job, timeout, *, module):
        nonlocal completed,started
        job=Path(job).resolve();entry=read(job)['entry'];index=entry['sequence_index']
        require(module==runner.MODULE,'Keep the registered worker module')
        require(1<=index<=total and entry==plan['schedule'][index-1],'Progress job differs from fixed schedule')
        require(job==root/plan['result_directory']/f'attempt_{index:03d}'/'job.json','Progress job path differs')
        if not started:
            runner.base.save(job.parent.parent/'terminal-progress.json',{
                'version':VERSION,'progress_registration_seal_sha256':digest(root/REGISTRATION/'seal.json'),
                'worker_module':module,'outside_measured_interval':True,
                'timing_scope':'worker process duration including preparation; not inference latency'})
            started=True
        label=f"{entry['model']} | batch={entry['batch_size']} | tekrar={entry['repeat_index']}/3"
        emit(f"[{index}/{total} | %{completed/total*100:.1f} tamamlandı] BAŞLADI: {label}")
        before=clock()
        try:
            launch(job,timeout,module=module)
            outcome=read(job.parent/'outcome.json')
            status=outcome['status']
        except BaseException:
            emit(f"[{index}/{total}] DURDU: {label} | iş süresi={clock()-before:.1f} s | ayrıntılar: {job.parent}")
            raise
        if status=='completed':
            completed+=1
            emit(f"[{index}/{total} | %{completed/total*100:.1f} tamamlandı] TAMAMLANDI: {label} | iş süresi={clock()-before:.1f} s")
        else:
            emit(f"[{index}/{total}] DURDU: {label} | durum={status} | ayrıntılar: {job.parent}")
        # The original dispatch validates outcome and preserves its stop policy.
    return wrapped


def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--register',action='store_true');modes.add_argument('--run',action='store_true')
    parser.add_argument('--dataset',choices=runner.DATASETS)
    parser.add_argument('--applications-closed',action='store_true')
    args=parser.parse_args(argv)
    if args.run and (not args.dataset or not args.applications_closed):
        parser.error('--run requires --dataset and --applications-closed')
    if not args.run and (args.dataset or args.applications_closed):parser.error('Launch options require --run')
    if args.register:result=register()
    elif args.run:
        check();plan=runner.check(ROOT,args.dataset)
        print(f"{args.dataset}: {len(plan['schedule'])} çalışma. Model/batch/tekrar durumu her işin başında ve sonunda gösterilecek.\n"
              'Ön kontroller yapılıyor; tek işin süresi model yükleme ve hazırlığı da içerir.',file=sys.stderr,flush=True)
        result=runner.runtime()['run'](args.dataset,ROOT/runner.RECEIPTS[args.dataset],applications_closed=True,
                                      launch=progress_launcher(plan))
        print(f"BİTTİ: durum={result['status']} | tamamlanan={result['completed_count']} | "
              f"başarısız={result['failed_count']} | başlanmayan={result['not_attempted_count']}",file=sys.stderr,flush=True)
    else:result=check()
    print(json.dumps(result,indent=2,allow_nan=False));return 0


if __name__=='__main__':raise SystemExit(cli())
