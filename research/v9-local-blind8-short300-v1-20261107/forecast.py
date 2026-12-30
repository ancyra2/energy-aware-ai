"""Freeze80 local forecasts using existing states and technical metadata only."""
from datetime import datetime,UTC
from pathlib import Path
import hashlib,importlib.util,json,math,statistics as st,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;VERSION=HERE.name
REG=ROOT/'artifacts/registrations'/VERSION;OUT=ROOT/'artifacts/analysis'/VERSION
STATIC=ROOT/'artifacts/analysis/v8-static-coverage-v2-20261107'
MODEL_PLAN=ROOT/'artifacts/analysis/v8-40cnn-expansion-v1-20261106/modeling32-plan.json'
OLD=ROOT/'research/v9-dev32-intel-g-long-v1-20261107'
sys.path[:0]=[str(OLD),str(ROOT/'src'),str(ROOT/'scripts')]
import core as mathcore
from verify import replay

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(o,f,indent=2,allow_nan=False);f.write('\n')
def require(ok,why):
    if not ok:raise ValueError(why)
SHORT='g_short_300_latest26_plus6_dev32'
WORK={
 'intel':dict(model_dataset='intel',batch_sizes=[1,2,4],measured_images=300,warmup_images=40,panel_images=100,panel_cycles=3,repeats=3,source='RAPL package-0'),
 'g_short':dict(model_dataset=SHORT,batch_sizes=[1,2,4],measured_images=300,warmup_images=40,panel_images=100,panel_cycles=3,repeats=3,source='G NVML device counter'),
 'g_long':dict(model_dataset='g_long',batch_sizes=[8,16,32,64],measured_images=12288,warmup_images=256,panel_images=128,panel_cycles=96,repeats=3,source='G NVML device counter')}

def model_directory(ds):
    name='v9-g-short300-dev32-modeling-v1-20261107' if ds=='g_short' else 'v9-dev32-intel-g-long-v1-20261107'
    return ROOT/'artifacts/analysis'/name

def validate_grid(rows):
    names=read(MODEL_PLAN)['holdout_models']
    expected={(ds,m,b) for ds,w in WORK.items() for m in names for b in w['batch_sizes']}
    require(len(rows)==80 and len({(r['dataset'],r['model'],r['batch_size']) for r in rows})==80
            and {(r['dataset'],r['model'],r['batch_size']) for r in rows}==expected,'Exact80-condition local blind grid required')
    require(all(type(r['predicted_j_per_image']) in (int,float) and math.isfinite(r['predicted_j_per_image'])
                and r['predicted_j_per_image']>0 and r['actual_j_per_image'] is None for r in rows),'Complete positive finite blind forecasts required')

def route(protocol,key,rows,training,independent=False):
    states={(s['fit_role'],s['candidate']['id']):s for s in protocol['states']}
    if key=='median':return np.array([st.median(r['targets'][mathcore.ENERGY]['mean'] for r in training)]*len(rows)),[]
    if key=='median_product':
        state=states['time','time_physics_proxy_3'];q=st.median(r['targets'][mathcore.QUOTIENT]['mean'] for r in training)
        values=replay(state,rows) if independent else mathcore.timing.predict(state,rows)['values']
        return np.array(values)*q/1000,[state]
    role,candidate=key.split('::');role={'v8':'v8','direct':'direct','base':'base','product':'quotient'}[role]
    state=states[role,candidate]
    values=replay(state,rows) if independent else mathcore.v8.predict(state,rows) if role=='v8' else mathcore.timing.predict(state,rows)['values']
    if key.startswith('product::'):
        time=states['time','time_physics_proxy_3'];require(time['training_condition_ids']==state['training_condition_ids'],'Product context mismatch')
        timing=replay(time,rows) if independent else mathcore.timing.predict(time,rows)['values']
        return np.array(values)*np.array(timing)/1000,[state,time]
    return np.array(values),[state]

def methods(protocol):
    return {**{'preset_'+x['id']:'v8::'+x['id'] for x in mathcore.candidates()},**protocol['selected'],
        'Physics_max':'base::v7_physics_proxy_2','Physics_sum':'base::v7_physics_proxy_4','Training_median':'median','D_constant_quotient':'median_product',
        **{'D_preset_'+x['id']:'product::'+x['id'] for x in mathcore.references()[0]}}

def prediction_row(f,ds):
    return dict(model=f['model'],batch_size=f['batch_size'],family_group=f['family_group'],checkpoint_sha256=f['checkpoint_sha256'],
                features=f['v6_features'],v6_features=f['v6_features'],new_features=f['new_features'],
                condition_id=f"{ds}::{f['model']}:batch={f['batch_size']}")

def freeze():
    require(not REG.exists() and not OUT.exists(),'Preserve existing forecasts; no overwrite/relock')
    # The policy is written before any independent descriptor is read.
    REG.mkdir(parents=True);save(REG/'policy-lock.json',dict(version=VERSION,at_utc=datetime.now(UTC).isoformat(),spec_sha256=sha(HERE/'SPEC.md'),
        scope='80 local conditions;Pi deferred',primary='Existing full32 inner-selected V8_joint',workloads=WORK,holdout_costs_used=False,
        owner_decision='SHORT300 with three repeats;explicitly selected after development comparison',prior_static_and_forecast_exposure=True,original_bridge_status='review_required',
        prior_forecast_version='v9-local-blind8-v2-20261107',old_12000_forecast_preserved=True))
    plan=read(MODEL_PLAN);names=plan['holdout_models']
    features=read(STATIC/'holdout-static-model-batch.json')
    identities={r['model']:r for r in read(ROOT/'artifacts/analysis/v8-40cnn-expansion-v1-20261106/model-identities.json')['models'] if r['model'] in names}
    require(set(identities)==set(names) and len(names)==8,'Fixed eight identities required')
    hashes={str(p.relative_to(ROOT)):sha(p) for p in [MODEL_PLAN,STATIC/'holdout-static-model-batch.json',STATIC/'verification-seal.json',
        ROOT/'artifacts/analysis/v8-40cnn-expansion-v1-20261106/model-identities.json',*HERE.glob('*.py'),*HERE.glob('*.md'),
        OLD/'core.py',OLD/'verify.py',OLD/'study.py',ROOT/'research/v8-energy-v1-20261106/models.py',ROOT/'research/v8-operator-aware-v1-20261105/modeling.py',ROOT/'src/energy_benchmark/benchmark/v6_timing.py']}
    prior_reg=ROOT/'artifacts/registrations/v9-local-blind8-v2-20261107';prior_out=ROOT/'artifacts/analysis/v9-local-blind8-v2-20261107'
    for path in [prior_reg/'seal.json',prior_reg/'forecast-lock.json',prior_out/'predictions.json']:
        hashes[str(path.relative_to(ROOT))]=sha(path)
    rows=[];secondary_count=0
    for ds,w in WORK.items():
        directory=model_directory(ds);final=read(directory/'final-models.json');model_seal=read(directory/'model-seal.json')
        require(sha(directory/'final-models.json')==model_seal['final_models_sha256'],'Model seal differs')
        protocol=next(x for x in final['protocols'] if x['dataset_id']==w['model_dataset'])
        training=read(ROOT/'artifacts/registrations'/directory.name/'rows.json');training=[r for r in training if r['dataset_id']==w['model_dataset']]
        require({r['model'] for r in training}==set(plan['development_models']) and not {r['model'] for r in training}&set(names),'Exactly32 DEV training rows required')
        test=[]
        for model in names:
            for batch in w['batch_sizes']:
                f=next(r for r in features if r['model']==model and r['batch_size']==batch);cp=identities[model]
                require(f['checkpoint_sha256']==cp['checkpoint_sha256'] and sha(ROOT/cp['checkpoint_path'])==cp['checkpoint_sha256'],'Holdout checkpoint/static identity differs')
                hashes[cp['checkpoint_path']]=cp['checkpoint_sha256']
                test.append(prediction_row(f,ds))
        predictions={};unavailable={}
        for alias,key in methods(protocol).items():
            try:
                require(key is not None,'Unavailable full32 selection');values,states=route(protocol,key,test,training)
                independent,_=route(protocol,key,test,training,True);np.testing.assert_allclose(values,independent,rtol=2e-8,atol=2e-10)
                require(np.isfinite(values).all() and (values>0).all(),'Nonfinite/nonpositive forecast; no repair')
                predictions[alias]=values.tolist()
            except (ValueError,ArithmeticError) as error:unavailable[alias]=repr(error)
        require('V8_joint' in predictions,'Primary forecast unavailable; all acquisition stays blocked')
        primary_key=protocol['selected']['V8_joint'];_,states=route(protocol,primary_key,test,training)
        for i,r in enumerate(test):
            warnings=[]
            for state in states:
                x=mathcore.v8.design([r],state['candidate'])[0] if state['fit_role']=='v8' else np.array([r['features'][k] for k in state['columns']])
                outside=[k for k,v,lo,hi in zip(state['feature_order'],x,state['raw_min'],state['raw_max'],strict=True) if v<lo or v>hi]
                if outside:warnings.append(dict(fit_id=state['fit_id'],outside_training_feature_range=outside))
            rows.append(dict(dataset=ds,model=r['model'],batch_size=r['batch_size'],checkpoint_sha256=r['checkpoint_sha256'],
                condition_id=r['condition_id'],family_group=r['family_group'],workload=w,primary_procedure='V8_joint',primary_route=primary_key,
                predicted_j_per_image=predictions['V8_joint'][i],actual_j_per_image=None,actual_pipeline_ms_per_image=None,
                comparison_predictions={a:v[i] for a,v in predictions.items()},unavailable_comparisons=unavailable,ood_warnings=warnings,
                model_file=str((directory/'final-models.json').relative_to(ROOT)),model_sha256=sha(directory/'final-models.json'),physical_validation=False))
            secondary_count+=len(predictions)
        for path in [directory/'final-models.json',directory/'model-seal.json',directory/'seal.json',directory/'independent-verification.json',
                     ROOT/'artifacts/registrations'/directory.name/'rows.json']:
            hashes[str(path.relative_to(ROOT))]=sha(path)
    validate_grid(rows)
    previous={(r['dataset'],r['model'],r['batch_size']):r for r in read(prior_out/'predictions.json')}
    for row in rows:
        if row['dataset']!='g_short':require(row==previous[row['dataset'],row['model'],row['batch_size']],'Intel/LONG forecasts must remain exactly unchanged')
    OUT.mkdir(parents=True)
    save(OUT/'predictions.json',rows);save(OUT/'verification.json',dict(status='passed',primary_conditions=80,
        predictions_including_comparisons=secondary_count,independent_saved_coefficient_replay=True,holdout_numeric_runs=0,physical_validation=False))
    save(REG/'inputs.json',hashes)
    save(REG/'forecast-lock.json',dict(version=VERSION,at_utc=datetime.now(UTC).isoformat(),conditions=80,protocol_conditions=dict(intel=24,g_short=24,g_long=32),
        predictions_sha256=sha(OUT/'predictions.json'),verification_sha256=sha(OUT/'verification.json'),policy_sha256=sha(REG/'policy-lock.json'),
        holdout_costs_used=False,hardware_runs=0,pi_deferred=True,source_inputs_sha256=sha(REG/'inputs.json'),
        owner_selected_short_protocol='300 images;three repeats',prior_static_and_forecast_exposure=True,
        development_results_preceded_protocol_choice=True,original_short_bridge_status='review_required',prior_forecast_lock_sha256=sha(prior_reg/'forecast-lock.json'),
        planned_energy_jobs=dict(intel=72,g_short=72,g_long=96)))
    files={**hashes}
    for directory in (REG,OUT):files.update({str(p.relative_to(ROOT)):sha(p) for p in directory.iterdir() if p.is_file()})
    save(REG/'seal.json',dict(version=VERSION,files=files))
    return check()

def check():
    seal=read(REG/'seal.json');require(seal['version']==VERSION,'Wrong forecast version')
    for name,h in seal['files'].items():require(sha(ROOT/name)==h,'Frozen forecast/input drift:'+name)
    lock=read(REG/'forecast-lock.json');validate_grid(read(OUT/'predictions.json'))
    require(lock['predictions_sha256']==sha(OUT/'predictions.json') and lock['conditions']==80,'Forecast lock differs')
    return dict(status='all80_local_forecasts_locked_and_independently_replayed',conditions=80,holdout_numeric_runs=0,pi_deferred=True,
                forecast_lock_sha256=sha(REG/'forecast-lock.json'),forecast_seal_sha256=sha(REG/'seal.json'))

if __name__=='__main__':print(json.dumps(freeze(),indent=2))
