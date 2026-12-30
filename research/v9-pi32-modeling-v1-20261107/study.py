"""Exclusive protocol-separated nested-family fitting and complete OOF reporting."""
import argparse,csv,gzip,json,math,statistics as st,sys,traceback
from datetime import datetime,UTC
from pathlib import Path
import core as c
import data

def stamp():return datetime.now(UTC).isoformat()
def prepare():
    c.require((c.REG/'design-lock.json').exists() and not (c.REG/'seal.json').exists(),'Preserve registration')
    lock=c.read(c.REG/'design-lock.json');c.require(lock['spec_sha256']==c.sha(c.HERE/'SPEC.md'),'Design changed')
    rows,runs,sources=data.adapt()
    paths=[*c.HERE.glob('*.py'),*c.HERE.glob('*.md'),c.FEATURE/'development-model-batch.json',c.FEATURE/'verification-seal.json',c.PLAN,c.REG/'design-lock.json',
        c.ROOT/'src/energy_benchmark/benchmark/v6_timing.py',c.ROOT/'research/v8-energy-v1-20261106/models.py',c.ROOT/'research/v8-operator-aware-v1-20261105/modeling.py']
    hashes={**sources,**{str(p.relative_to(c.ROOT)):c.sha(p) for p in paths}}
    c.save(c.REG/'rows.json',rows);c.save(c.REG/'raw-normalization.json',runs);c.save(c.REG/'inputs.json',hashes)
    c.save(c.REG/'registration.json',dict(version=c.VERSION,at_utc=stamp(),design_lock_sha256=c.sha(c.REG/'design-lock.json'),rows_sha256=c.sha(c.REG/'rows.json'),
        raw_normalization_sha256=c.sha(c.REG/'raw-normalization.json'),candidate_grid=lock['v8_candidates'],references=lock['references'],candidate_groups=lock['selection_groups'],
        attempted_fit_budget=3956,datasets={c.DATASETS[0]:dict(models=32,conditions=96,runs=288,repeats_per_condition=3)},numpy=c.np.__version__,
        known_outcome_development=True,holdout_used=False,hardware_runs=0,sample_repeat_sd_cv_available=True))
    c.verify_hashes(hashes);c.save(c.REG/'seal.json',dict(version=c.VERSION,files={p.name:c.sha(p) for p in c.REG.iterdir() if p.is_file()}))
    return dict(status='registered_no_production_fits',conditions=96,raw_runs=288,attempted_fit_budget=3956)

def check():
    seal=c.read(c.REG/'seal.json');c.require(seal['version']==c.VERSION,'Wrong version')
    for n,h in seal['files'].items():c.require(c.sha(c.REG/n)==h,'Registration changed: '+n)
    c.verify_hashes(c.read(c.REG/'inputs.json'))
    r=c.read(c.REG/'registration.json');c.require(r['design_lock_sha256']==c.sha(c.REG/'design-lock.json') and r['rows_sha256']==c.sha(c.REG/'rows.json'),'Design/data lock changed')
    return r

class Engine:
    def __init__(self,stream):self.cache={};self.failures=[];self.stream=stream
    def obtain(self,train,role,candidate):
        train=sorted(train,key=lambda r:r['condition_id']);key=(role,candidate['id'],tuple(r['condition_id'] for r in train))
        if key in self.cache:return self.cache[key]
        fit_id=f"fit-{len(self.cache)+1:05d}";self.cache[key]=None
        try:
            if role=='v8':
                base=self.obtain(train,'base',next(x for x in c.references()[1] if x['id']==candidate['base_id'])) if candidate['kind']=='C' else None
                state=c.fit_v8(train,[r['targets'][c.ENERGY]['mean'] for r in train],candidate,base)
                state['feature_order']=c.feature_columns(candidate)
            else:
                target={'direct':c.ENERGY,'base':c.ENERGY,'quotient':c.QUOTIENT,'time':c.TIME}[role]
                c.train_guard(train,[r['targets'][target]['mean'] for r in train]);state=c.timing.fit(train,candidate,target)
                state['feature_order']=list(state['columns'])
            state.update(fit_id=fit_id,fit_role=role,dataset_id=train[0]['dataset_id'],training_families=sorted({r['family_group'] for r in train}))
            self.cache[key]=state
            self.stream.write(json.dumps(state,allow_nan=False)+'\n');return state
        except (ValueError,ArithmeticError,c.np.linalg.LinAlgError) as error:
            self.failures.append(dict(stage='fit',fit_id=fit_id,fit_role=role,candidate_id=candidate['id'],training_condition_ids=list(key[2]),error=repr(error)));return None
    def forecast(self,train,test,role,candidate):
        state=self.obtain(train,role,candidate)
        if state is None:return None,None
        try:
            values=c.v8.predict(state,test) if role=='v8' else c.timing.predict(state,test)['values']
            return values,state['fit_id']
        except (ValueError,ArithmeticError,c.np.linalg.LinAlgError) as error:
            self.failures.append(dict(stage='predict',fit_id=state['fit_id'],test_condition_ids=[r['condition_id'] for r in test],error=repr(error)));return None,state['fit_id']

def evaluate(engine,train,test):
    out={};c.split_guard(train,test);ridges,bases,time=c.references()
    for candidate in c.candidates():
        vals,fit_id=engine.forecast(train,test,'v8',candidate);out['v8::'+candidate['id']]=dict(values=vals,fit_id=fit_id)
    for role,candidates in [('direct',ridges),('base',bases)]:
        for candidate in candidates:
            vals,fit_id=engine.forecast(train,test,role,candidate);out[role+'::'+candidate['id']]=dict(values=vals,fit_id=fit_id)
    times,tid=engine.forecast(train,test,'time',time)
    for candidate in ridges:
        qs,qid=engine.forecast(train,test,'quotient',candidate)
        vals=[q*t/1000 for q,t in zip(qs,times,strict=True)] if qs is not None and times is not None else None
        if vals is not None and not all(math.isfinite(x) and x>0 for x in vals):
            engine.failures.append(dict(stage='product_predict',fit_id=qid,time_fit_id=tid,error='Nonfinite/nonpositive product; no correction'));vals=None
        out['product::'+candidate['id']]=dict(values=vals,fit_id=qid,time_fit_id=tid,quotient_values=qs,timing_ms_values=times)
    med=st.median(r['targets'][c.ENERGY]['mean'] for r in train);out['median']=dict(values=[med]*len(test),fit_id=None)
    mq=st.median(r['targets'][c.QUOTIENT]['mean'] for r in train)
    out['median_product']=dict(values=[mq*t/1000 for t in times] if times is not None else None,fit_id=None,time_fit_id=tid,quotient_values=[mq]*len(test),timing_ms_values=times)
    return out

def tune(engine,train):
    trials={};ridges,bases,_=c.references();coverage={}
    for family,tr,te in c.folds(train):
        values=evaluate(engine,tr,te)
        for key,record in values.items():
            trials.setdefault(key,[]).append(dict(family=family,validation_ids=[r['condition_id'] for r in te],**record))
    scores={};q_scores={};byid={r['condition_id']:r for r in train}
    for key,parts in trials.items():
        pred=[];qpred=[]
        for part in parts:
            if part['values'] is None:break
            for i,(cid,predicted) in enumerate(zip(part['validation_ids'],part['values'],strict=True)):
                r=byid[cid];pred.append(dict(model=r['model'],actual=r['targets'][c.ENERGY]['mean'],predicted=predicted))
                if key.startswith('product::'):qpred.append(dict(model=r['model'],actual=r['targets'][c.QUOTIENT]['mean'],predicted=part['quotient_values'][i]))
        scores[key]=c.architecture_mae(pred) if len(pred)==len(train) else None
        if key.startswith('product::'):q_scores[key]=c.architecture_mae(qpred) if len(qpred)==len(train) else None
    selected={}
    for alias,cs in c.v8.groups(c.candidates()).items():
        candidate=c.choose({x['id']:scores['v8::'+x['id']] for x in cs},cs);selected[alias]='v8::'+candidate['id'] if candidate else None
    for alias,prefix,cs,ss in [('Direct_Ridge','direct::',ridges,scores),('Physics_pair','base::',bases,scores),('D_Ridge_energy','product::',ridges,scores),('D_Ridge_quotient','product::',ridges,q_scores)]:
        candidate=c.choose({x['id']:ss[prefix+x['id']] for x in cs},cs);selected[alias]=prefix+candidate['id'] if candidate else None
    return dict(training_condition_ids=[r['condition_id'] for r in train],scores=scores,quotient_scores=q_scores,selected=selected,inner_trials=trials)

def scalar_metrics(records):
    y=[r['actual'] for r in records];e=[r['predicted']-r['actual'] for r in records];mean=st.mean(y);sst=math.fsum((x-mean)**2 for x in y)
    names=sorted({r['model'] for r in records});families=sorted({r['family_group'] for r in records})
    sse=math.fsum(x*x for x in e);finite_sse=math.isfinite(sse)
    return dict(n=len(y),architectures=len(names),families=len(families),mae=st.mean(abs(x) for x in e),architecture_balanced_mae=c.architecture_mae(records),
        rmse=math.sqrt(sse/len(e)) if finite_sse else None,r2=1-sse/sst if sst and finite_sse else None,r2_sst=sst,metric_overflow=not finite_sse,mape_percent=st.mean(100*abs(x)/v for x,v in zip(e,y,strict=True)),
        median_ape_percent=st.median(100*abs(x)/v for x,v in zip(e,y,strict=True)),equal_family_mae=st.mean(st.mean(abs(r['predicted']-r['actual']) for r in records if r['family_group']==f) for f in families),
        worst_family_mae=max(st.mean(abs(r['predicted']-r['actual']) for r in records if r['family_group']==f) for f in families))

def metrics(predictions,expected):
    out=[]
    for method in sorted({p['method'] for p in predictions}):
        rr=[r for r in predictions if r['method']==method];summary=scalar_metrics(rr);full=len(rr)==expected
        out.append(dict(method=method,scope='pooled',group='all',complete_coverage=full,expected_conditions=expected,**summary,headline_r2=summary['r2'] if full else None))
        for scope,key in [('family','family_group'),('model','model'),('batch','batch_size')]:
            for group in sorted({r[key] for r in rr}):
                subset=[r for r in rr if r[key]==group];out.append(dict(method=method,scope=scope,group=group,**scalar_metrics(subset)))
    return out

def regrets(predictions,rows):
    out=[]
    for method in sorted({p['method'] for p in predictions}):
        for model in sorted({r['model'] for r in rows}):
            rr=[p for p in predictions if p['method']==method and p['model']==model]
            expected=[r for r in rows if r['model']==model]
            if len(rr)!=len(expected):continue
            family=rr[0]['family_group'];train=[r for r in rows if r['family_group']!=family];batches=sorted({r['batch_size'] for r in rows})
            normalized={}
            for name in sorted({r['model'] for r in train}):
                tr=[r for r in train if r['model']==name];minimum=min(r['targets'][c.ENERGY]['mean'] for r in tr)
                normalized[name]={r['batch_size']:r['targets'][c.ENERGY]['mean']/minimum for r in tr}
            policy=min(batches,key=lambda b:(st.mean(x[b] for x in normalized.values()),-b))
            minimum=min(p['predicted'] for p in rr);chosen=max(p['batch_size'] for p in rr if math.isclose(p['predicted'],minimum,rel_tol=1e-12,abs_tol=1e-12))
            actualmin=min(p['actual'] for p in rr);choices=dict(predicted=chosen,always_smallest=min(batches),always_largest=max(batches),training_policy=policy)
            out.append(dict(method=method,model=model,family_group=family,choices=choices,regret={k:next(p['actual'] for p in rr if p['batch_size']==b)/actualmin-1 for k,b in choices.items()}))
    return out

def run():
    reg=check();c.require(not c.OUT.exists(),'Preserve existing numerical run; no repeat/resume');c.OUT.mkdir(parents=True)
    c.save(c.OUT/'run-claim.json',dict(at_utc=stamp(),registration_seal_sha256=c.sha(c.REG/'seal.json'),design_lock_sha256=c.sha(c.REG/'design-lock.json')))
    allrows=c.read(c.REG/'rows.json');selections=[];predictions=[];finals=[];attempts=0;failure_records=[]
    try:
        for dataset in c.DATASETS:
            rows=[r for r in allrows if r['dataset_id']==dataset];data.validate_rows(rows,dataset)
            with gzip.open(c.OUT/(dataset+'-fits.jsonl.gz'),'xt') as stream:
                engine=Engine(stream)
                for family,tr,te in c.folds(rows):
                    choice=tune(engine,tr);choice.update(dataset_id=dataset,outer_family=family);selections.append(choice)
                    result=evaluate(engine,tr,te);methods={**{'preset_'+x['id']:'v8::'+x['id'] for x in c.candidates()},**choice['selected'],
                        'Physics_max':'base::v7_physics_proxy_2','Physics_sum':'base::v7_physics_proxy_4','Training_median':'median','D_constant_quotient':'median_product',
                        **{'D_preset_'+x['id']:'product::'+x['id'] for x in c.references()[0]}}
                    for method,key in methods.items():
                        if key is None or result[key]['values'] is None:continue
                        rr=result[key]
                        for i,(r,value) in enumerate(zip(te,rr['values'],strict=True)):
                            predictions.append(dict(dataset_id=dataset,condition_id=r['condition_id'],model=r['model'],family_group=r['family_group'],batch_size=r['batch_size'],
                                method=method,route_key=key,fit_id=rr['fit_id'],time_fit_id=rr.get('time_fit_id'),actual=r['targets'][c.ENERGY]['mean'],predicted=value,
                                quotient_prediction=rr.get('quotient_values',[None]*len(te))[i],pipeline_ms_prediction=rr.get('timing_ms_values',[None]*len(te))[i]))
                    print(dataset,'outer',family,'complete;',len(engine.cache),'state attempts',flush=True)
                final=tune(engine,rows);final.update(dataset_id=dataset,outer_family=None);selections.append(final)
                for x in c.candidates():engine.obtain(rows,'v8',x)
                for role,cs in [('direct',c.references()[0]),('base',c.references()[1]),('quotient',c.references()[0]),('time',[c.references()[2]])]:
                    for x in cs:engine.obtain(rows,role,x)
                c.require(len(engine.cache)==3956,'Unexpected fit-context budget')
                states=[x for x in engine.cache.values() if x is not None and len(x['training_condition_ids'])==len(rows)]
                finals.append(dict(dataset_id=dataset,selected=final['selected'],states=states,training_condition_ids=[r['condition_id'] for r in rows]))
                attempts+=len(engine.cache);failure_records.extend(engine.failures)
        c.require(attempts==reg['attempted_fit_budget']==3956,'Frozen fit budget differs')
        c.save(c.OUT/'final-models.json',dict(version=c.VERSION,primary_procedure='V8_joint',protocols=finals,independent_test=False,feature_schema_seal_sha256=c.sha(c.FEATURE/'verification-seal.json'),supplementary_scope_predictors_used=False))
        c.save(c.OUT/'model-seal.json',dict(at_utc=stamp(),final_models_sha256=c.sha(c.OUT/'final-models.json'),registration_seal_sha256=c.sha(c.REG/'seal.json'),holdout_forecasts_generated=False))
        c.save(c.OUT/'predictions.json',predictions);c.save(c.OUT/'selections.json',selections);c.save(c.OUT/'failures.json',failure_records)
        mm=[];rr=[]
        for dataset in c.DATASETS:
            pp=[p for p in predictions if p['dataset_id']==dataset];rows=[r for r in allrows if r['dataset_id']==dataset]
            mm.extend(dict(dataset_id=dataset,**m) for m in metrics(pp,len(rows)));rr.extend(dict(dataset_id=dataset,**r) for r in regrets(pp,rows))
        c.save(c.OUT/'metrics.json',mm);c.save(c.OUT/'regrets.json',rr)
        all_methods=[*c.v8.groups(c.candidates()),'Direct_Ridge','Physics_pair','D_Ridge_energy','D_Ridge_quotient',*['preset_'+x['id'] for x in c.candidates()],
            'Physics_max','Physics_sum','Training_median','D_constant_quotient',*['D_preset_'+x['id'] for x in c.references()[0]]]
        c.save(c.OUT/'coverage.json',[dict(dataset_id=ds,method=m,predictions=sum(p['dataset_id']==ds and p['method']==m for p in predictions),expected_conditions=sum(r['dataset_id']==ds for r in allrows)) for ds in c.DATASETS for m in all_methods])
        check();c.require(not {'torch','torchvision','timm','pynvml'}&set(sys.modules),'Framework/device import forbidden')
        c.save(c.OUT/'completion.json',dict(status='numerical_run_complete_verification_pending',attempted_states=attempts,successful_states=sum(1 for ds in c.DATASETS for _ in gzip.open(c.OUT/(ds+'-fits.jsonl.gz'),'rt')),failure_records=len(failure_records),predictions=len(predictions),selections=len(selections),model_fits_authorized=True,hardware_jobs=0,holdout_used=False))
        return c.read(c.OUT/'completion.json')
    except BaseException:
        c.save(c.OUT/'failure.json',dict(at_utc=stamp(),traceback=traceback.format_exc()));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','check']);a=p.parse_args()
    print(json.dumps(prepare() if a.action=='prepare' else run() if a.action=='run' else check(),indent=2))
