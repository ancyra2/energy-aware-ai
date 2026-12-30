"""Pure V6 target/feature joins. Source-specific energy never becomes one target."""
from collections import defaultdict
import math
import statistics as st
from energy_benchmark.models.static_v6 import BATCHES,FEATURE_SETS,representation
from energy_benchmark.benchmark.v6_reproduction import folds

ENERGY_TARGETS={'pi':'pi_conditional_estimated_energy_j_per_image','intel':'intel_package_counter_j_per_image',
 'gpu_short':'gpu_device_counter_j_per_image','gpu_long':'gpu_device_counter_j_per_image','gpu_large':'gpu_device_counter_j_per_image'}

DATASET_BATCHES={name:((8,16,32,64) if name=='gpu_large' else (1,2,4)) for name in ENERGY_TARGETS}

def describe(values):
    if len(values)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in values):
        raise ValueError('Exactly three positive finite per-run targets required')
    mean=st.mean(values);sd=st.stdev(values)
    return dict(values=values,mean=mean,sample_sd=sd,sample_cv_percent=100*sd/mean)


def build_conditions(dataset_id,runs,batch_rows,families,batches,expected_models=20):
    if dataset_id not in ENERGY_TARGETS:raise ValueError('Unknown dataset/source domain')
    if not batches or any(type(b) is not int or b not in BATCHES for b in batches):raise ValueError('Invalid dataset batches')
    if tuple(batches)!=DATASET_BATCHES[dataset_id]:raise ValueError('Batches differ from recorded dataset protocol')
    models=set(families)
    if len(models)!=expected_models:raise ValueError('Model registry count differs')
    if len(runs)!=expected_models*len(batches)*3:raise ValueError('Run count differs; no exclusions allowed')
    if len({r['run_id'] for r in runs})!=len(runs):raise ValueError('Duplicate run identity')
    grouped=defaultdict(list)
    for r in runs:
        if type(r['batch_size']) is not int or r['model'] not in models or r['batch_size'] not in batches:raise ValueError('Unexpected model/batch')
        if type(r['repeat_index']) is not int or r['repeat_index'] not in (1,2,3):raise ValueError('Invalid repeat identity')
        if type(r['processed_images']) is not int or r['processed_images']<=0 or r['processed_images']%r['batch_size']:
            raise ValueError('Invalid processed-image denominator')
        if r['energy_target_name']!=ENERGY_TARGETS[dataset_id]:raise ValueError('Energy source label differs')
        if not all(type(r[k]) in (int,float) and math.isfinite(r[k]) and r[k]>0 for k in ['pipeline_s','forward_s','energy_j_per_image']):raise ValueError('Invalid recorded target')
        if r['forward_s']>r['pipeline_s']:raise ValueError('Forward time exceeds pipeline')
        grouped[(r['model'],r['batch_size'])].append(r)
    expected={(m,b) for m in models for b in batches}
    if set(grouped)!=expected:raise ValueError('Incomplete model/batch coverage')
    result=[]
    for model,batch in sorted(expected):
        rows=sorted(grouped[(model,batch)],key=lambda r:r['repeat_index'])
        if len(rows)!=3 or {r['repeat_index'] for r in rows}!={1,2,3}:raise ValueError('Repeat identity/coverage differs')
        key=f'{model}:batch={batch}';static=batch_rows[key]
        if any(r['checkpoint_sha256']!=static['checkpoint_sha256'] for r in rows):raise ValueError('Checkpoint join mismatch')
        for name in FEATURE_SETS:representation(static['features'],name) # Enforce feature allowlists.
        targets={
         'forward_ms_per_image':describe([1000*r['forward_s']/r['processed_images'] for r in rows]),
         'pipeline_ms_per_image':describe([1000*r['pipeline_s']/r['processed_images'] for r in rows]),
         ENERGY_TARGETS[dataset_id]:describe([r['energy_j_per_image'] for r in rows])}
        result.append(dict(condition_id=f'{dataset_id}::{key}',source_condition_id=key,dataset_id=dataset_id,
         model=model,family_group=families[model],batch_size=batch,feature_key=key,
         checkpoint_sha256=static['checkpoint_sha256'],repeat_run_ids=[r['run_id'] for r in rows],
         processed_images_per_repeat=[r['processed_images'] for r in rows],targets=targets,
         energy_target_name=ENERGY_TARGETS[dataset_id],energy_fit_eligible=dataset_id!='gpu_large',
         energy_qualification='Ineligible: unresolved counter variation' if dataset_id=='gpu_large' else 'Source-label modelling only, no physical calibration',
         source_references=[r['source_reference'] for r in rows]))
    return result


def nested_manifests(rows):
    if len({r['condition_id'] for r in rows})!=len(rows):raise ValueError('Duplicate condition ID')
    families={}
    for row in rows:
        if row['model'] in families and families[row['model']]!=row['family_group']:raise ValueError('One model crosses family groups')
        families[row['model']]=row['family_group']
    if len(set(families.values()))<3:raise ValueError('Need at least three families')
    result=[]
    for group,train,test in folds(rows):
        inner=[]
        for subgroup,subtrain,subtest in folds(train):
            inner.append(dict(held_out_family=subgroup,training_condition_ids=[r['condition_id'] for r in subtrain],validation_condition_ids=[r['condition_id'] for r in subtest]))
        result.append(dict(held_out_family=group,training_condition_ids=[r['condition_id'] for r in train],held_out_condition_ids=[r['condition_id'] for r in test],inner=inner))
    return result
