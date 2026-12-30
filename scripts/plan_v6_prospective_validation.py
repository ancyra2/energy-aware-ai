"""File-only prospective plan: schedules and exact historical protocol references.

There is intentionally no --run option, worker, device query or collector launch.
"""
from pathlib import Path
import hashlib
import json
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from energy_benchmark.benchmark.batch_pilot import MultiModelBatchScenario


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')


def main():
    out=ROOT/'artifacts/analysis/v6-prospective-preparation-v1-20261104'
    ids=read(out/'model-identities.json')['models']
    names=[r['model'] for r in ids]
    contract=read(ROOT/'artifacts/eurosat_thesis_v6_prospective_models/training_contract.json')['contract']
    binding_path=ROOT/'docs/analysis/colab-binding-20260921.json'
    binding=read(binding_path)
    manifest_path=ROOT/binding['manifest_path']
    assert sha(manifest_path)==binding['manifest_sha256']
    manifest=read(manifest_path)
    samples=sorted(manifest['samples'],key=lambda r:r['dataset_index'])
    enumeration=[[r['relative_path'],r['class_index']] for r in samples]
    enumeration_hash=hashlib.sha256(json.dumps(enumeration,separators=(',',':')).encode()).hexdigest()
    assert enumeration_hash==contract['enumeration_sha256']
    test=sorted((r for r in samples if r['split']=='test'),key=lambda r:r['split_position'])
    assert len(test)==4050 and len({r['sample_id'] for r in test})==4050
    image_root=ROOT/'artifacts/datasets/eurosat-v2/extracted/EuroSAT_RGB'
    panel=[]
    for row in test[:128]:
        path=image_root/row['relative_path']
        assert sha(path)==row['file_sha256']
        panel.append({k:row[k] for k in ('sample_id','dataset_index','split_position','relative_path','file_sha256','class_index')})
    save(out/'validation-image-panel.json',{'binding_sha256':sha(binding_path),'manifest_path':str(manifest_path.relative_to(ROOT)),
         'manifest_sha256':sha(manifest_path),'enumeration_sha256':enumeration_hash,
         'dataset_root':str(image_root.relative_to(ROOT)), 'ordered_first_128_test_images':panel,
         'files_hash_checked_without_decoding_or_inference':128,'colab_original_pixels_verified':False})
    plans={}
    reference_hashes={str(binding_path.relative_to(ROOT)):sha(binding_path),str(manifest_path.relative_to(ROOT)):sha(manifest_path)}
    mapping={'intel':'intel-cpu-package-campaign-v1','gpu_short':'nvidia-gpu-matched-300-campaign-v1',
             'gpu_long':'nvidia-gpu-device-campaign-v1','gpu_large':'nvidia-large-batch-device-campaign-v1'}
    pi_source=ROOT/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json'
    pi=read(pi_source)
    reference_hashes[str(pi_source.relative_to(ROOT))]=sha(pi_source)
    for dataset in ('pi','intel','gpu_short','gpu_long','gpu_large'):
        if dataset=='pi':
            cfg=pi['runs'][0]['config_json']
            config={k:cfg[k] for k in ('threads','warmup_images','panel_images','panel_cycles','start_temp_max',
                    'cooldown_seconds','cooldown_poll_seconds','cooldown_timeout_seconds','settling_seconds',
                    'observer_startup_seconds','observer_stop_seconds','post_settling_policy','post_measurement_seconds',
                    'max_clock_disagreement_s','max_sample_gap_s','allow_approximate_alignment','timing_mode')}
            config.update(batch_sizes=[1,2,4],repeats=3,measured_images=300,thermal_admission=True,worker_timeout_seconds=1800)
            old_env={'scope':'Mixed historical Pi campaigns; all distinct reference environments retained, not silently collapsed',
                     'variants':list({json.dumps(r['runtime_metadata_json']['system'],sort_keys=True):r['runtime_metadata_json']['system'] for r in pi['runs']}.values()),
                     'runtime':{k:pi['runs'][0]['runtime_metadata_json'][k] for k in ('torch_version','torchvision_version','pillow_version','torch_num_threads','dtype','autocast')}}
            old_protocol='Pi nominal estimation plus preserved V4 development/prospective extension'
        else:
            p=ROOT/'artifacts/registrations'/mapping[dataset]/'plan.json'
            old=read(p);reference_hashes[str(p.relative_to(ROOT))]=sha(p)
            config={k:v for k,v in old['config'].items() if k not in ('models','protocol_id','output_directory','overhead_models','overhead_pair_rounds')}
            config['measured_images']=config.get('measured_images',300)
            old_env=old['environment'];old_protocol=old['protocol_id']
        config['models']=names
        batches=config['batch_sizes']
        if dataset!='gpu_large':
            jobs=MultiModelBatchScenario(tuple(batches),config['warmup_images']).plan(
                SimpleNamespace(models=tuple(names),repeats=3,panel_images=config['panel_images'],
                                panel_cycles=config['panel_cycles'],order_strategy='rotate'))
        else:
            jobs=[]
            for r in range(3):
                for wave in range(4):
                    for pos in range(6):
                        i=(pos+4*r+wave)%6;b=batches[(i+r+wave)%4]
                        jobs.append(dict(sequence_index=len(jobs)+1,round=r+1,wave=wave+1,position_in_wave=pos+1,
                                         model=names[i],batch_size=b,repeat_index=r+1,warmup=256//b,iterations=12288//b))
        for j in jobs:
            j['checkpoint_sha256']=next(m['checkpoint_sha256'] for m in ids if m['model']==j['model'])
            j['processed_images']=config['measured_images']
            j['execution_status']='not_authorized_not_attempted'
            j['actual_forward_ms_per_image']=None;j['actual_pipeline_ms_per_image']=None;j['run_id']=None
        assert len(jobs)==6*len(batches)*3
        assert len({(j['model'],j['batch_size'],j['repeat_index']) for j in jobs})==len(jobs)
        plans[dataset]={'historical_protocol':old_protocol,'workload':config,'historical_environment_reference':old_env,
                        'schedule':jobs,'fresh_process_per_run':True,'launch_enabled':False,
                        'observer_policy':'Retain original PowerJoular lifecycle' if dataset=='pi' else
                                          'Retain package-0 RAPL endpoints' if dataset=='intel' else 'Retain NVML device endpoints',
                        'environment_compatibility_verified_on_target_now':False}
    save(out/'hardware-validation-plan.json',{
        'version':'v6-six-cnn-hardware-validation-plan-v1-20261104','status':'plan_only_no_launch',
        'model_order_source':'Uploaded training_contract.json.model_order; fixed before any new cost outcome',
        'scope':'Six new checkpoints; existing experiment files, registries and protocols are unchanged',
        'reference_source_hashes':reference_hashes, 'datasets':plans,
        'totals':{'conditions':96,'future_fresh_process_runs':288,'targets_per_run':2,
                  'measured_image_occurrences':sum(len(p['schedule'])*p['workload']['measured_images'] for p in plans.values()),
                  'warmup_image_occurrences':sum(len(p['schedule'])*p['workload']['warmup_images'] for p in plans.values())},
        'common_protocol':{'input':[3,224,224],'dtype':'float32','eager':True,'eval':True,'inference_mode':True,
             'intraop_threads':4,'autocast':False,'tf32':False,'cudnn_benchmark':False,
             'preprocessing':'Direct bilinear antialiased resize 224x224, RGB to float32, supplied ImageNet mean/std; no model-specific transform override',
             'forward_target':'1000*summed_inference_duration_s/actual_processed_images',
             'pipeline_target':'1000*wall_clock_measured_duration_s/actual_processed_images',
             'cuda':'Complete GPU work synchronized at original forward and pipeline boundaries',
             'model_topology':'No RepVGG/MobileOne fusion or reparameterization; no compilation/export/channels-last/precision fallback'},
        'prelaunch_gates':[
            'Owner separately authorizes hardware acquisition; this plan has no executable launch option.',
            'Verify external seal digest and all model/source/state/data hashes before each target registration.',
            'Install/verify exactly timm 1.0.30 in a separate target environment, preserving the historical torch stack; do not upgrade existing environments.',
            'Resolve supplied reference-notebook hash discrepancies or explicitly retain their unresolved provenance qualification; do not replace originals.',
            'Prepare a new six-model runtime loader and independent exclusive registration/worker claims; existing runners enumerate twenty known models and cannot launch these six unchanged.',
            'Compare actual Pi/Intel/GPU OS, packages, device, threads and runtime with retained references. Drift requires a documented new version/scope review, never a silent host or protocol adjustment.',
            'Separately authorize and record necessary accuracy/readiness/memory checks as diagnostics, without using their timings to edit forecasts or exclude CNNs. No such check ran here.',
            'Verify all128 panel image bytes on the execution target and retain the same saved order; small protocols use the first100 only.',
            'Check existing observer availability/capabilities outside measured intervals without changing the energy domain or collector lifecycle.',
            'Keep original Pi <=58 C admission/waits; Intel/GPU have no temperature gate or cooldown. No system setting writes.'
        ],
        'failure_policy':['Stop main dispatch on first unsupported runtime/OOM/invalid work/unavailable source/timeout/interruption; preserve completed, failed and unattempted records.',
             'No retry, batch reduction, alternative CNN, topology fusion, shorter work, selected repeats or high-CV exclusion.',
             'A feasibility diagnostic, if later authorized, is separate from main acquisition and cannot silently change the forecast grid.'],
        'evaluation_fixed_before_actuals':[
             'Keep five datasets and two targets separate; primary route is already fixed, alternatives and V5 references remain descriptive presealed comparators.',
             'Compute arithmetic mean of three per-run normalized targets, sample SD (n-1), CV and every repeat/status; failures are visible rather than filled.',
             'Report MAE, RMSE, MAPE, R2 if variance permits, per-model/family errors, equal-family MAE, pooled errors within each dataset-target, and all out-of-support warnings.',
             'Evaluate batch-choice regret against actual minimum within each dataset/model and fixed-largest batch baseline4 or64. Retain all ties/failures; no post-outcome model or batch-policy selection.',
             'Six architectures are six new cost-test cases; batch rows, images and repeats do not create independent architecture samples. Coarse family labels do not prove removal of structural overlap.',
             'Do not refit, rescale, recalibrate, change coefficients or include these labels in V6 training. Any future learning must use a separate version after this test is archived.',
             'No V6 energy prediction or physical energy validation. Existing Pi estimates, Intel package and NVIDIA device counters remain separate; large-GPU energy anomaly is unresolved.'
        ]})
    print('Prepared five separate protocol plans, 96 conditions, 288 future runs; no execution')


if __name__=='__main__':main()
