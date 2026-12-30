"""Offline, registered GPU matched-300 V5; no inference/sensor runtime imports."""
import argparse
from datetime import UTC,datetime
import json
import math
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import yaml

from energy_benchmark.benchmark import nvidia_matched_static_v5 as model
from energy_benchmark.benchmark import static_prediction_v5 as pi
from energy_benchmark.results.reusable import write_csv
from evaluate_intel_v5 import save,verify,protected_hashes as protected_pi
from audit_intel_cpu_campaign import sha

ROOT=Path(__file__).resolve().parents[1]


def validate_config(config):
    expected=dict(protocol_id='nvidia-gpu-matched-300-static-compute-weights-v5-v1',
        status='exploratory_known_outcomes',hardware_execution_enabled=False,
        campaign_directory='artifacts/results/nvidia-gpu-matched-300-campaign/20261103T085921798763_d4273b1d47f94004a65f7bf9d9b69361',
        audit_path='artifacts/analysis/nvidia-gpu-matched-20261103/audit/audit.json',
        audit_proof='docs/analysis/nvidia-gpu-matched-20261103/verification.json',
        pi_v5_config='configs/pi_prediction_v5.yaml',training_targets=list(model.TARGETS),
        output_directory='artifacts/analysis/nvidia-matched-v5-20261103',
        methods=list(model.METHODS),alpha_grid=list(model.ALPHAS),processed_images_per_run=300,
        unique_images=100,panel_cycles=3,zero_shot_pi_intel_transfer=False,
        physical_energy_validation=False,matched_300_image_comparison='registered_separate_study')
    if config!=expected or any(type(config[k]) is not type(v) for k,v in expected.items()):
        raise ValueError('Unregistered GPU matched-300 V5 config')


def protected_hashes(root):
    result=protected_pi(root)
    directory=root/'artifacts/analysis/intel-v5-20261030'
    seal=json.loads((directory/'seal.json').read_text())
    for group in ('source_hashes','protected_hashes','files'):
        for name,expected in seal[group].items():
            if sha(root/name)!=expected:raise ValueError('Protected Intel/Pi source/output changed: '+name)
            result[name]=expected
    for p in directory.iterdir():
        if p.is_file():result[str(p.relative_to(root))]=sha(p)
    for seal_path in ('artifacts/analysis/nvidia-long-window-v5-20261101/seal.json',
                      'artifacts/analysis/nvidia-long-window-v5-20261101/interpretation_seal.json',
                      'artifacts/analysis/nvidia-gpu-matched-20261103/seal.json'):
        stored=json.loads((root/seal_path).read_text())
        for group in ('source_hashes','protected_hashes','files'):
            for name,expected in stored.get(group,{}).items():
                if sha(root/name)!=expected:raise ValueError('Protected GPU history changed: '+name)
                result[name]=expected
        result[seal_path]=sha(root/seal_path)
    return result


def load_evidence(root,config):
    audit_path=root/config['audit_path'];proof=json.loads((root/config['audit_proof']).read_text())
    if proof['status']!='verified_all_repeats_matched_work_comparison' or sha(audit_path)!=proof['input_hashes'][config['audit_path']]:
        raise ValueError('GPU full-audit proof changed/unavailable')
    audit=json.loads(audit_path.read_text());campaign=root/config['campaign_directory']
    if (audit['status']!='verified_registered_gpu_acquisition' or audit['completed_count']!=180
            or audit['failed_count']!=0 or audit['not_attempted_count']!=0):
        raise ValueError('Complete audited GPU campaign required')
    if sha(audit_path.parent/'verify.py')!=audit['analysis_source_sha256']:
        raise ValueError('GPU audit source changed')
    for name,expected in audit['source_hashes'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root.resolve()) or sha(p)!=expected:
            raise ValueError('Audited raw/source evidence changed: '+name)
    plan=json.loads((campaign/'plan.json').read_text())
    if plan['config']['measured_images']!=300 or plan['scope']['domain']!='nvml_device_energy':
        raise ValueError('GPU matched-300 work/domain differs')
    reg=root/'artifacts/registrations/nvidia-gpu-matched-300-campaign-v1'
    for name,expected in plan['input_hashes'].items():
        if sha(root/name)!=expected or sha(reg/'inputs'/name)!=expected:
            raise ValueError('GPU registered input/source differs: '+name)
    for cp in plan['checkpoints'].values():
        if sha(root/cp['path'])!=cp['sha256']:raise ValueError('GPU checkpoint bytes changed')
    runs=[]
    for r in audit['runs']:
        runs.append(dict(run_id=r['run_id'],model=r['model'],batch_size=r['batch_size'],round=r['round'],
            processed_images=r['processed_images'],unique_images=100,panel_cycles=r['panel_cycles'],
            domain='nvml_device_energy',source='nvidia_nvml_total_energy_consumption',
            energy_j=r['energy_j'],pipeline_s=r['pipeline_s'],
            gpu_device_counter_j_per_image=r['energy_j_per_image'],
            pipeline_ms_per_image=1000*r['pipeline_s']/r['processed_images']))
    if len(runs)!=180:raise ValueError('GPU retained-run count differs')
    return audit,plan,runs


def report(evaluation,final,rows):
    lines=['# GPU matched-300 V5 exploratory evaluation','',
        'Three-hundred-image GPU study, matched to the CPU measured workload; separate from the preserved 12000-image study.',
        'Twenty architectures, sixty equal-three-repeat means, 180 retained runs; all labels were already observed.',
        'Same six static V5 features/eight families/nested alpha grid as Pi/Intel; separate GPU refit, no coefficient transfer.',
        '', '## Pooled outer family-held-out results','',
        '| Target | Method | MAE | RMSE | MAPE (%) | R2 | Equal-family MAE |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in evaluation['metrics']:
        if r['scope']=='pooled':
            lines.append(f"| {r['target']} | {r['method']} | {r['mae']:.6f} | {r['rmse']:.6f} | {r['mape_percent']:.3f} | {r['r2']:.6f} | {r['equal_family_mae']:.6f} |")
    lines+=['','Energy errors use conditional NVML device-counter J/image; time errors use pipeline ms/image.',
        'The V4-feature reference is a new common-data refit, not the frozen V4 model. All methods remain reported.',
        '', '## V5 results by held-out family','', '| Target | Group | MAE | MAPE (%) | R2 |','| --- | --- | ---: | ---: | ---: |']
    for r in evaluation['metrics']:
        if r['scope']=='family' and r['method']=='v5_compute_weights':
            score='unavailable' if r['r2'] is None else f"{r['r2']:.6f}"
            lines.append(f"| {r['target']} | {r['group']} | {r['mae']:.6f} | {r['mape_percent']:.3f} | {score} |")
    lines+=['','Single-architecture groups have only three batch rows; interpret R2 with MAE/MAPE and all actual/predicted values.',
        'Range warnings and every inner/outer/final fitted state are preserved. No post-score search or regrouping.',
        '', '## Descriptive batch choices','', '| Target | Method | Matches / 20 |','| --- | --- | ---: |']
    for target in model.TARGETS:
        for method in model.METHODS:
            group=[r for r in evaluation['batch_selection'] if r['target']==target and r['method']==method]
            lines.append(f"| {target} | {method} | {sum(r['match'] for r in group)}/20 |")
        actual=[min([r for r in rows if r['model']==name],key=lambda r:(r[target],r['batch_size']))['batch_size'] for name in sorted({r['model'] for r in rows})]
        lines.append(f"| {target} | always batch four (descriptive context only) | {sum(b==4 for b in actual)}/20 |")
    lines+=['','Batch-match counts do not establish a new optimization rule or superiority to the dominant observed batch.',
        'Final all-known-label V5 alphas: '+json.dumps({t:final['targets'][t]['fits']['v5_compute_weights']['alpha'] for t in model.TARGETS}),
        'These all-data fits are exploratory; held-out metrics come only from outer-fold predictions.',
        '', '## Interpretation boundaries','',
        'Low predictive error against a counter label is not physical energy calibration. Sensor update latency,',
        'background activity, counter continuity and the wider-than-pipeline energy window remain qualified.',
        'Measured image count matches CPU work; NVML GPU-device and RAPL CPU-package energy domains differ.',
        'Separate acquisition dates/states prevent a causal duration claim. No pooling or blind prospective transfer is claimed.',
        'All repeat values/SD/CV are retained; no high-CV run is excluded or used as an input or fitting weight.',
        'No inference, CUDA/NVML/sensor execution, larger-batch acquisition, frozen-history mutation or Word editing occurred.',
        'See implementation_registration.json, rows.json, evaluation.json, final_model.json, CSV exports, verification.json and seals.']
    return '\n'.join(lines)+'\n'


def run(root=ROOT):
    if 'torch' in sys.modules or 'torchvision' in sys.modules:
        raise ValueError('Offline GPU V5 must not initialize inference runtime')
    config_path=root/'configs/nvidia_matched_v5.yaml';config=yaml.safe_load(config_path.read_text());validate_config(config)
    output=root/config['output_directory']
    if output.exists() or not output.resolve().is_relative_to(root.resolve()/'artifacts/analysis'):
        raise ValueError('Use a fresh artifact output path; existing results are never replaced')
    protected=protected_hashes(root);audit,plan,runs=load_evidence(root,config)
    pi_config_path=root/config['pi_v5_config'];pi_config=yaml.safe_load(pi_config_path.read_text())
    dataset_path=root/pi_config['dataset']['directory']/'dataset.json'
    templates=pi.build_rows(json.loads(dataset_path.read_text()),pi_config)
    rows=model.build_rows(templates,runs,plan['checkpoints'])
    folds=model.historical.split_manifest(rows)
    prior=root/'docs/analysis/pi5-prediction-v5-20261014/evaluation.json'
    intel=root/'artifacts/analysis/intel-v5-20261030/evaluation.json'
    if folds!=json.loads(prior.read_text())['folds'] or folds!=json.loads(intel.read_text())['folds']:
        raise ValueError('GPU folds differ from preserved Pi/Intel V5')
    paths=[config_path,pi_config_path,dataset_path,prior,intel,root/'docs/NVIDIA_MATCHED_V5_SPEC.md',
        root/'scripts/evaluate_nvidia_matched_v5.py',root/'src/energy_benchmark/benchmark/nvidia_matched_static_v5.py',
        root/'scripts/evaluate_intel_v5.py',root/'scripts/audit_intel_cpu_campaign.py',
        root/'scripts/verify_pi_prediction_v5.py',root/'src/energy_benchmark/benchmark/static_prediction_v5.py',
        root/'src/energy_benchmark/benchmark/static_prediction_v4.py',root/'tests/test_nvidia_matched_static_v5.py',
        root/config['audit_path'],root/config['audit_proof'],root/config['audit_path'].rsplit('/',1)[0]/'verify.py']
    sources={str(p.relative_to(root)):sha(p) for p in paths};sources.update(audit['source_hashes'])
    output.mkdir(parents=True,exist_ok=False);timestamp=datetime.now(UTC).isoformat()
    save(output/'implementation_registration.json',dict(schema_version='1.0',protocol_id=config['protocol_id'],
        created_at_utc=timestamp,status='known_outcomes_registered_before_gpu_fit',config=config,
        pi_procedure_config=pi_config,folds=folds,source_hashes=sources,protected_hashes=protected,
        python=platform.python_version(),numpy=np.__version__,all_gpu_outcomes_previously_observed=True,
        hardware_execution_enabled=False,workload_scope='gpu_matched_300',matched_300_image_study='completed_audited'))
    save(output/'rows.json',dict(schema_version='1.0',targets=list(model.TARGETS),rows=rows))
    write_csv(output/'features.csv',rows)
    for p in paths:
        target=output/'inputs'/p.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        if sha(target)!=sources[str(p.relative_to(root))]:raise ValueError('Source changed while snapshotting')
    try:
        evaluation=model.evaluate(rows);final=model.final_fit(rows)
        save(output/'evaluation.json',dict(schema_version='1.0',registered_at_utc=timestamp,
            completed_at_utc=datetime.now(UTC).isoformat(),status='exploratory_gpu_matched_300_group_held_out',
            energy_source_kind='hardware_reported_device_counter',workload_images_per_run=300,
            local_physical_validation=False,fresh_prospective_validation=False,**evaluation))
        save(output/'final_model.json',dict(schema_version='1.0',**final))
        for name in ('predictions','metrics','batch_selection'):write_csv(output/(name+'.csv'),evaluation[name])
        with (output/'REPORT.md').open('x') as f:f.write(report(evaluation,final,rows))
        save(output/'fit_seal.json',dict(schema_version='1.0',source_hashes=sources,protected_hashes=protected,
            files={str(p.relative_to(root)):sha(p) for p in output.rglob('*') if p.is_file()}))
        checked=verify(output,rows)
        checked.update(workload_scope='gpu_matched_300',gpu_runtime_initialized=False,
            historical_pi_intel_hashes_unchanged=True,matched_300_image_comparison=True)
        if protected_hashes(root)!=protected or any(sha(root/name)!=value for name,value in sources.items()):
            raise ValueError('Source/protected history changed during GPU fitting')
        if 'torch' in sys.modules or 'torchvision' in sys.modules:raise ValueError('Inference runtime imported during fitting')
        save(output/'verification.json',checked)
        save(output/'seal.json',dict(schema_version='1.0',status='verified_exploratory_gpu_matched_300_v5_preserved',
            source_hashes=sources,protected_hashes=protected,
            files={str(p.relative_to(root)):sha(p) for p in output.rglob('*') if p.is_file()}))
    except Exception as error:
        save(output/'failure.json',dict(status='failed_preserved_no_retuning',reason=f'{type(error).__name__}: {error}'))
        raise
    return dict(status='verified_exploratory_gpu_matched_300_v5_preserved',output_directory=str(output),
        verification=checked,pooled_metrics=[r for r in evaluation['metrics'] if r['scope']=='pooled'])


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(run(),indent=2,allow_nan=False))
