"""Independent Decimal metrics/raw means and immutable prediction/regret replay."""
from decimal import Decimal,localcontext
from datetime import datetime
import math,statistics as st
import evaluate as e
D=lambda x:Decimal(str(x))
def close(x,y):
    e.require(x is None and y is None or x is not None and y is not None and math.isclose(float(x),float(y),rel_tol=3e-10,abs_tol=2e-12),'Independent arithmetic mismatch')
def decimal_metrics(rows):
    with localcontext() as ctx:
        ctx.prec=50;n=D(len(rows));ys=[D(r['actual']) for r in rows];errors=[D(r['predicted'])-D(r['actual']) for r in rows];mu=sum(ys)/n
        ss=sum(x*x for x in errors);sst=sum((y-mu)**2 for y in ys);apes=[100*abs(x)/y for x,y in zip(errors,ys,strict=True)]
        model_errors=[sum(abs(D(r['predicted'])-D(r['actual'])) for r in rows if r['model']==m)/sum(r['model']==m for r in rows) for m in {r['model'] for r in rows}]
        family_errors=[sum(abs(D(r['predicted'])-D(r['actual'])) for r in rows if r['family_group']==f)/sum(r['family_group']==f for r in rows) for f in {r['family_group'] for r in rows}]
        return dict(n=len(rows),architectures=len(model_errors),families=len(family_errors),mae=sum(abs(x) for x in errors)/n,rmse=(ss/n).sqrt(),
            mape_percent=sum(apes)/n,median_ape_percent=st.median(apes),r2=1-ss/sst if sst else None,r2_sst=sst,
            architecture_balanced_mae=sum(model_errors)/len(model_errors),equal_family_mae=sum(family_errors)/len(family_errors),worst_model_mae=max(model_errors))

def audit():
    lock=e.check();e.require(not (e.OUT/'independent-verification.json').exists(),'Preserve independent verification')
    rows=e.read(e.REG/'rows.json');raw=e.read(e.REG/'raw-records.json');forecast=e.read(e.FOUT/'predictions.json');flock=e.read(e.FREG/'forecast-lock.json')
    frozen={(r['dataset'],r['model'],r['batch_size']):r for r in forecast};ids=set();rawmap={}
    for r in raw:
        e.require(r['run_id'] not in ids,'Duplicate raw ID');ids.add(r['run_id']);ds=r['dataset'];images=e.SETS[ds]['images']
        inf=e.read(e.ROOT/r['inference_json']);o=e.read(e.ROOT/r['energy_file']);energy=o['energy'];key,scale=('energy_uj',1000000) if ds=='intel' else ('energy_mj',1000)
        value=(D(energy['end'][key])-D(energy['start'][key]))/scale/images;tm=D(inf['statistics']['wall_clock_measured_duration_s'])*1000/images
        close(value,r['energy_j_per_image']);close(tm,r['pipeline_ms_per_image']);rawmap[r['run_id']]=dict(value=value,time=tm,repeat=r['repeat_index'])
        e.require(inf['run_id']==r['run_id'] and energy['processed_images']==images and datetime.fromisoformat(inf['started_at_utc'])>=datetime.fromisoformat(flock['at_utc']),'Raw ID/work/forecast chronology differs')
    for r in rows:
        f=frozen[r['dataset'],r['model'],r['batch_size']];e.require(r['predictions']==f['comparison_predictions'] and r['primary_prediction']==f['predicted_j_per_image'] and f['actual_j_per_image'] is None and r['primary_route']==f['primary_route'] and r['checkpoint_sha256']==f['checkpoint_sha256'],'Frozen forecast was changed')
        values=[rawmap[x]['value'] for x in r['run_ids']];mu=sum(values)/3;sd=(sum((x-mu)**2 for x in values)/2).sqrt()
        close(mu,r['actual']);close(sd,r['sample_sd']);close(100*sd/mu,r['cv_percent']);close(sum(rawmap[x]['time'] for x in r['run_ids'])/3,r['mean_pipeline_ms_per_image'])
        e.require(sorted(rawmap[x]['repeat'] for x in r['run_ids'])==[1,2,3],'Three raw process repeats differ')
    predictions=e.read(e.OUT/'predictions-vs-actuals.json');seen=set();byrow={(r['dataset'],r['model'],r['batch_size']):r for r in rows}
    for r in predictions:
        key=(r['dataset'],r['model'],r['batch_size'],r['method']);e.require(key not in seen,'Duplicate comparison prediction');seen.add(key)
        source=byrow[key[:3]];e.require(r['predicted']==source['predictions'][r['method']] and r['actual']==source['actual'],'Comparison source mismatch')
    for cv in e.read(e.OUT/'coverage.json'):
        rr=[r for r in predictions if r['dataset']==cv['dataset'] and r['method']==cv['method']]
        e.require(cv['predictions']==len(rr)==cv['expected_conditions']==e.SETS[cv['dataset']]['n'] and cv['complete_coverage'] is True,'Incomplete comparison coverage')
    metrics=e.read(e.OUT/'metrics.json')
    for m in metrics:
        pp=[p for p in predictions if p['dataset']==m['dataset'] and p['method']==m['method']]
        if m['scope']!='pooled':key={'model':'model','family':'family_group','batch':'batch_size'}[m['scope']];pp=[p for p in pp if p[key]==m['group']]
        for key,value in decimal_metrics(pp).items():close(value,m[key])
        if m['scope']=='pooled':close(m['headline_r2'],m['r2']);e.require(m['complete_coverage'] is True,'Pooled coverage differs')
    policies={}
    for ds,(version,modelds) in e.MODELS.items():
        rr=[r for r in e.read(e.ROOT/'artifacts/registrations'/version/'rows.json') if r['dataset_id']==modelds];totals={b:Decimal(0) for b in e.SETS[ds]['batches']}
        names={r['model'] for r in rr};e.require(len(names)==32 and not names&set(e.read(e.PLAN)['holdout_models']),'Independent targets entered DEV policy')
        for name in names:
            subset=[r for r in rr if r['model']==name];minimum=min(D(r['targets']['energy_j_per_image']['mean']) for r in subset)
            for r in subset:totals[r['batch_size']]+=D(r['targets']['energy_j_per_image']['mean'])/minimum
        policies[ds]=min(totals,key=lambda b:(totals[b],-b))
    e.require(policies==e.read(e.REG/'training-policy.json'),'DEV-only baseline policy mismatch')
    regrets=e.read(e.OUT/'batch-regret.json')
    for record in regrets:
        rr=[r for r in predictions if r['dataset']==record['dataset'] and r['method']==record['method'] and r['model']==record['model']]
        minimum=min(r['predicted'] for r in rr);ties=[r['batch_size'] for r in rr if abs(r['predicted']-minimum)<=max(1e-12*max(abs(r['predicted']),abs(minimum)),1e-12)]
        choices=dict(predicted=max(ties),always_smallest=min(r['batch_size'] for r in rr),always_largest=max(r['batch_size'] for r in rr),training_policy=policies[record['dataset']]);e.require(choices==record['choices'],'Batch decision mismatch')
        actualmin=min(D(r['actual']) for r in rr)
        for choice,b in choices.items():close(next(D(r['actual']) for r in rr if r['batch_size']==b)/actualmin-1,record['regret'][choice])
    summary=e.read(e.OUT/'summary.json');primary=[r for r in metrics if r['method']=='V8_joint' and r['scope']=='pooled'];e.require(summary['primary']==primary,'Delivery primary differs')
    e.require(len(ids)==240 and len(rows)==80 and len(predictions)==2560 and len(regrets)==768,'Complete frozen test counts required');e.check()
    result=dict(status='passed',raw_runs_reconstructed=len(raw),condition_means_checked=len(rows),frozen_predictions_checked=len(predictions),metric_rows_decimal_checked=len(metrics),regret_rows_checked=len(regrets),
        forecast_chronology_verified=True,original_forecast_actuals_null=True,estimator_fits=0,hardware_runs=0,pi_deferred=True)
    e.save(e.OUT/'independent-verification.json',result);return result
