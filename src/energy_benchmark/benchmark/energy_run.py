"""One prospective CPU inference run with explicitly nominal software estimates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import time
from uuid import uuid4

import yaml

from energy_benchmark.benchmark.cooldown import CooldownPolicy, CooldownAborted
from energy_benchmark.benchmark.observer_pilot import Boundaries, save
from energy_benchmark.measurement.estimation import EstimationPolicy
from energy_benchmark.measurement.observer import Observer, digest, preflight
from energy_benchmark.measurement.powerjoular_adapter import adapt_estimate, capture_anchor, TimingQualification

ROOT=Path(__file__).resolve().parents[3]


def prepare(config_path: Path) -> dict:
    """Validate and hash inputs without model loading, sensors or subprocesses."""
    config_path=config_path.resolve()
    c=yaml.safe_load(config_path.read_text())
    keys={'protocol_id','source_config','observer_lock','model','environment_label','batch_size',
          'warmup_images','panel_images','panel_cycles','threads','start_temp_max','cooldown_seconds',
          'cooldown_poll_seconds','cooldown_timeout_seconds','settling_seconds','observer_startup_seconds',
          'observer_stop_seconds','post_settling_policy','post_measurement_seconds',
          'max_clock_disagreement_s','max_sample_gap_s','allow_approximate_alignment','timing_mode'}
    if not isinstance(c,dict) or set(c)!=keys:
        raise ValueError('Energy run YAML must contain exactly the documented keys')
    from energy_benchmark.models.checkpoint import CHECKPOINT_MODELS
    if c['model'] not in CHECKPOINT_MODELS:
        raise ValueError('unsupported checkpoint model')
    for key in ('protocol_id','source_config','observer_lock','environment_label'):
        if not isinstance(c[key],str) or not c[key].strip():raise ValueError(f'{key} must be nonempty')
    for key in ('batch_size','warmup_images','panel_images','panel_cycles','threads'):
        if type(c[key]) is not int or c[key]<=0:raise ValueError(f'{key} must be a positive integer')
    if c['warmup_images']>c['panel_images'] or any(c[k]%c['batch_size'] for k in ('warmup_images','panel_images')):
        raise ValueError('warm-up must fit panel and image counts must divide by batch size')
    if type(c['start_temp_max']) not in (int,float) or not math.isfinite(c['start_temp_max']):
        raise ValueError('this protocol requires a finite temperature threshold')
    CooldownPolicy(c['start_temp_max'],c['cooldown_poll_seconds'],c['cooldown_timeout_seconds'])
    for key in ('settling_seconds','observer_startup_seconds','observer_stop_seconds','post_measurement_seconds'):
        if type(c[key]) not in (int,float) or not math.isfinite(c[key]) or c[key]<=0:
            raise ValueError(f'{key} must be positive and finite')
    for key in ('cooldown_seconds','max_clock_disagreement_s'):
        if type(c[key]) not in (int,float) or not math.isfinite(c[key]) or c[key]<0:
            raise ValueError(f'{key} must be nonnegative and finite')
    if c['settling_seconds']<c['observer_startup_seconds'] or c['cooldown_seconds']>c['cooldown_timeout_seconds']:
        raise ValueError('incompatible settling/cooldown timeout')
    if c['post_settling_policy']!='bounded_wait':raise ValueError('this protocol requires bounded_wait')
    EstimationPolicy(c['max_sample_gap_s'],c['allow_approximate_alignment'],c['timing_mode'])
    source=(config_path.parent/c['source_config']).resolve()
    raw=yaml.safe_load(source.read_text())
    paths={key:str((source.parent/raw[key]).resolve()) for key in
           ('checkpoint_root','checkpoint_audit','manifest','binding','dataset_root','output_directory')}
    paths['checkpoint']=str(Path(paths['checkpoint_root'])/c['model']/'best_checkpoint.pt')
    for key in ('checkpoint_root','dataset_root'):
        if Path(paths['output_directory']).is_relative_to(Path(paths[key])):
            raise ValueError('output directory must be outside model/dataset roots')
    lock_path=(config_path.parent/c['observer_lock']).resolve()
    lock=json.loads(lock_path.read_text())
    binary=(lock_path.parent/lock['binary_path']).resolve()
    files=[config_path,source,lock_path,binary]+[Path(paths[k]) for k in ('checkpoint','checkpoint_audit','manifest','binding')]
    return {'schema_version':'1.0','result_type':'prospective_energy_run_plan','status':'planned_only',
            'config':c,'paths':paths,'lock':lock,'binary':str(binary),
            'input_hashes':{str(p):digest(p) for p in files},
            'notice':'Nominal write-time estimates; timing uncertainty and physical calibration remain unknown. No historical backfill.'}


def execute(plan: dict, *, run_once=None, provider=None, system=None, observer_factory=Observer,
            check=preflight, sleep=time.sleep, clock=time.monotonic, anchor=capture_anchor,
            adapt=adapt_estimate, first_attempt=True, isolated_session=True) -> dict:
    """One operator-invoked run; everything substantial is injectable for tests."""
    from energy_benchmark.benchmark.real_data import RealDataConfig
    from energy_benchmark.results.real_data import write_real_result
    from energy_benchmark.results.estimation import write_estimate
    c=plan['config'];paths={k:Path(v) for k,v in plan['paths'].items()}
    run_id=uuid4().hex
    folder=paths['output_directory']/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'_energy_run_'+run_id)
    folder.mkdir(parents=True,exist_ok=False)
    summary={'schema_version':'1.0','result_type':'prospective_energy_run','run_id':run_id,
             'status':'aborted','reason':None,'estimation_status':'unavailable','estimation_reason':'run did not finish',
             'config':c,'files':{},'metrics':None,
             'source_kind':'model_estimate','timing_mode':c['timing_mode'],
             'timing_uncertainty_s':None,'local_physical_validation':False}
    observer=None;boundary=None;result=None;contract=None;sidecar=None
    try:
        save(folder/'plan.json',plan)
        for filename,expected in plan['input_hashes'].items():
            if digest(Path(filename))!=expected:raise ValueError(f'Pinned input changed: {filename}')
        summary['preflight']=check(Path(plan['binary']),plan['lock'])
        observer=observer_factory(Path(plan['binary']),folder/'observer',startup_seconds=c['observer_startup_seconds'],
                                  stop_seconds=c['observer_stop_seconds'], isolated_session=isolated_session)
        boundary=Boundaries(observer,clock=clock,sleep=sleep)
        contract={'schema_version':'1.0','result_type':'prospective_model_energy_window','estimation_requested':True,
                  'run_id':run_id,'status':'running'}
        def before():
            observer.assert_alive()
            contract['start_anchor']=anchor()
        def after(start,end):
            contract['end_anchor']=anchor()
            contract.update(window_start_ns=start,window_end_ns=end)
            observer.assert_alive()
        if run_once is None:
            from energy_benchmark.benchmark.real_data import run_real_data
            run_once=run_real_data
        if provider is None:
            from energy_benchmark.telemetry.raspberry_pi import RaspberryPiTelemetryProvider
            provider=RaspberryPiTelemetryProvider()
        if system is None:
            from energy_benchmark.telemetry.system_info import SystemInfoCollector
            system=SystemInfoCollector().collect()
        logging.info('Prospective %s: %d warm-up images, %d measured images; %s',
                     c['model'],c['warmup_images'],c['panel_images']*c['panel_cycles'],c['timing_mode'])
        result=run_once(RealDataConfig(c['batch_size'],c['warmup_images']//c['batch_size'],
             c['panel_images']//c['batch_size']*c['panel_cycles'],c['threads'],'cpu',c['environment_label']),
             paths['checkpoint'],paths['checkpoint_audit'],paths['manifest'],paths['binding'],paths['dataset_root'],
             provider,system,before_warmup=lambda:boundary.gate(provider,c,first_attempt),panel_images=c['panel_images'],
             before_measured=before,after_measured=after)
        result['run_id']=run_id
        j,f=write_real_result(result,folder)
        summary['files'].update(inference_json=str(j),inference_csv=str(f))
        summary['statistics']=result['statistics']
        contract.update(status='completed',measured_images=result['statistics']['measured_images'],
                        measured_batches=result['statistics']['measured_batches'])
        # Tail collection is outside measured inference, to obtain a right-side bracket.
        sleep(c['post_measurement_seconds'])
        observer.assert_alive()
        observer.close()
        sidecar=observer.sidecar(run_id=run_id,purpose='prospective_model_energy_estimation')
        save(folder/'observer.json',sidecar)
        summary['files']['observer_json']=str(folder/'observer.json')
        if sidecar['status']!='completed':raise RuntimeError(sidecar['reason'])
        source={'run_id':run_id,'status':'completed','version':plan['lock']['version'],
                'binary_sha256':plan['lock']['binary_sha256'],'raw_csv_sha256':sidecar['raw_files']['raw.csv']['sha256'],
                'model_id':plan['lock']['model_id'],'timezone':'UTC'}
        estimate=adapt(observer.csv,run=contract,observer=source,
                       policy=EstimationPolicy(c['max_sample_gap_s'],c['allow_approximate_alignment'],c['timing_mode']),
                       timing=TimingQualification(None,None),max_clock_disagreement_s=c['max_clock_disagreement_s'])
        j,f=write_estimate(estimate,folder)
        summary['files'].update(estimate_json=str(j),estimate_csv=str(f))
        summary.update(status='completed' if estimate['status'].startswith('estimated') else 'completed_with_unavailable_estimate',
                       estimation_status=estimate['status'],estimation_reason=estimate['reason'],metrics=estimate['metrics'])
    except (Exception,KeyboardInterrupt) as error:
        summary['reason']=str(error) or type(error).__name__
        summary['estimation_reason']=summary['reason']
        if isinstance(error,CooldownAborted):
            from dataclasses import asdict
            summary['failed_cooldown']=asdict(error.outcome)
    finally:
        if observer is not None:
            try:
                observer.close()
                if sidecar is None:
                    sidecar=observer.sidecar(run_id=run_id,purpose='prospective_model_energy_estimation')
                    save(folder/'observer.json',sidecar)
                    summary['files']['observer_json']=str(folder/'observer.json')
            except (Exception,KeyboardInterrupt) as error:
                summary.update(status='aborted',reason=summary['reason'] or f'Observer cleanup failed: {error}',
                               estimation_status='unavailable',estimation_reason='Observer cleanup failed',metrics=None)
        if boundary is not None:
            summary.update(thermal_boundaries=boundary.events,cooldown_admission=boundary.cooldown,
                           settling_actual_s=boundary.settling_actual_s)
        if contract is not None:save(folder/'window.json',contract)
        summary['file_hashes']={k:digest(Path(v)) for k,v in summary['files'].items()}
        save(folder/'summary.json',summary)
    return {'summary_file':str(folder/'summary.json'),'run_id':run_id,
            **{k:summary[k] for k in ('status','reason','estimation_status','estimation_reason','metrics','source_kind','timing_mode','timing_uncertainty_s','local_physical_validation')}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/energy_run.yaml')
    parser.add_argument('--run',action='store_true',help='Explicitly run ONE prospective inference + nominal estimate')
    args=parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    try:
        plan=prepare(args.config)
        result=execute(plan) if args.run else plan
    except (OSError,ValueError,KeyError,yaml.YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(result,indent=2,allow_nan=False))
    return 1 if result['status']=='aborted' else 2 if result['status']=='completed_with_unavailable_estimate' else 0


if __name__=='__main__':
    raise SystemExit(main())
