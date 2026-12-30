"""Independent coefficient/physics/prediction/selection/metric/raw replay."""
import gzip,itertools,math,statistics as st
import core as c
import study

def close(x,y,rtol=2e-8,atol=2e-10):c.np.testing.assert_allclose(x,y,rtol=rtol,atol=atol)
def physics_matrix(state,rows,rate=None):
    p=state['physics'];x=c.np.array([[math.exp(r['features'][k]) for k in ('ln_total_macs','ln_amortized_proxy_bytes')] for r in rows])/p['medians']
    rate=p['rate'] if rate is None else rate
    cost=c.np.maximum(rate*x[:,0],x[:,1]) if p['shape']=='max' else rate*x[:,0]+x[:,1]
    return c.np.column_stack(([1.]*len(rows),cost,[1/r['batch_size'] for r in rows])) if p['inverse_overhead'] else c.np.column_stack(([1.]*len(rows),cost))
def replay(state,rows):
    if state['fit_role']=='v8':
        x=c.v8.design(rows,state['candidate'])
        if state['candidate']['kind']=='B':return c.np.column_stack(([1.]*len(rows),x/state['scale']))@state['beta']
        result=c.np.exp(state['intercept']+(x-state['mean'])/state['scale']@state['beta'])
        return result*replay(state['base'],rows) if state['candidate']['kind']=='C' else result
    if state['candidate']['method']=='physics_proxy':return physics_matrix(state,rows)@state['physics']['coefficients']
    x=c.np.array([[r['features'][k] for k in state['columns']] for r in rows]);return c.np.exp(state['intercept']+(x-state['means'])/state['scales']@state['coefficients'])
def kkt(a,y,b):
    b=c.np.asarray(b);grad=a.T@(a@b-y);norm=c.np.maximum(1.,c.np.linalg.norm(a,axis=0)*c.np.linalg.norm(y))
    c.require((b>=0).all() and max(c.np.maximum(-grad,0)/norm)<=1e-8,'NNLS normalized dual feasibility failed')
    c.require(max(abs(b*grad))<=1e-7*max(1.,float(y@y)),'NNLS complementarity failed')
def audit_state(s,train,index):
    target=c.ENERGY if s['fit_role'] in ('v8','direct','base') else c.TIME if s['fit_role']=='time' else c.QUOTIENT
    y=c.np.array([r['targets'][target]['mean'] for r in train]);candidate=s['candidate'];c.train_guard(train,y)
    if s['fit_role']=='v8':
        x=c.v8.design(train,candidate);close(s['raw_min'],x.min(0));close(s['raw_max'],x.max(0));c.require(s['feature_order']==c.feature_columns(candidate),'V8 feature order mismatch')
        if candidate['kind']=='B':
            scale=c.np.median(x,axis=0);scale[scale==0]=1;close(scale,s['scale']);z=c.np.column_stack(([1.]*len(train),x/scale))
            a=c.np.vstack((z,c.np.diag([0.]+[math.sqrt(candidate['alpha'])]*7)));rhs=c.np.r_[y,c.np.zeros(8)]
            kkt(a,rhs,s['beta']);close(s['objective'],float(c.np.linalg.norm(a@s['beta']-rhs)**2));return
        mean=x.mean(0);sd=x.std(0);sd[sd==0]=1;close(mean,s['mean']);close(sd,s['scale']);z=(x-mean)/sd
        if candidate['kind']=='C':
            base=index[s['dataset_id'],'base',candidate['base_id'],tuple(s['training_condition_ids'])]
            c.require(s['base']==base,'C does not use the exact same-context newly fit base');logs=c.np.log(y/replay(base,train));intercept=0.
        else:logs=c.np.log(y);intercept=float(logs.mean())
        a=c.np.vstack((z,math.sqrt(candidate['alpha'])*c.np.eye(z.shape[1])));rhs=c.np.r_[logs-intercept,c.np.zeros(z.shape[1])]
        coef=c.np.linalg.lstsq(a,rhs,rcond=None)[0];close(coef,s['beta'],rtol=2e-7);close(intercept,s['intercept']);return
    x=c.np.array([[r['features'][k] for k in s['columns']] for r in train]);close(s['raw_min'],x.min(0));close(s['raw_max'],x.max(0));c.require(s['feature_order']==s['columns'],'Reference feature order differs')
    if candidate['method']=='physics_proxy':
        p=s['physics'];close(p['medians'],c.np.median(c.np.exp(x[:,:2]),axis=0));c.require([t['rate'] for t in p['rate_trials']]==list(c.timing.RATES),'Physics rate grid changed')
        for trial in p['rate_trials']:
            z=physics_matrix(s,train,trial['rate']);kkt(z,y,trial['coefficients']);close(float(c.np.linalg.norm(z@trial['coefficients']-y)**2),trial['sse'])
        winner=min(p['rate_trials'],key=lambda t:t['sse']);c.require(winner['rate']==p['rate'],'Physics training-SSE rate choice differs');close(winner['coefficients'],p['coefficients']);return
    mean=x.mean(0);sd=x.std(0);sd[sd==0]=1;close(mean,s['means']);close(sd,s['scales']);z=(x-mean)/sd;logs=c.np.log(y);center=float(logs.mean())
    a=c.np.vstack((z,math.sqrt(candidate['parameters']['alpha'])*c.np.eye(z.shape[1])));rhs=c.np.r_[logs-center,c.np.zeros(z.shape[1])]
    close(c.np.linalg.lstsq(a,rhs,rcond=None)[0],s['coefficients'],rtol=2e-7);close(center,s['intercept'])

def independent_scores(pp):
    y=[p['actual'] for p in pp];err=[p['predicted']-p['actual'] for p in pp];mu=math.fsum(y)/len(y);sse=math.fsum(e*e for e in err);sst=math.fsum((x-mu)**2 for x in y)
    model_maes=[st.mean(abs(p['predicted']-p['actual']) for p in pp if p['model']==m) for m in sorted({p['model'] for p in pp})]
    family_maes=[st.mean(abs(p['predicted']-p['actual']) for p in pp if p['family_group']==f) for f in sorted({p['family_group'] for p in pp})]
    return dict(n=len(pp),mae=math.fsum(abs(e) for e in err)/len(err),architecture_balanced_mae=st.mean(model_maes),rmse=math.sqrt(sse/len(pp)) if math.isfinite(sse) else None,
        r2=1-sse/sst if sst and math.isfinite(sse) else None,r2_sst=sst,mape_percent=st.mean(100*abs(e)/x for e,x in zip(err,y,strict=True)),median_ape_percent=st.median(100*abs(e)/x for e,x in zip(err,y,strict=True)),equal_family_mae=st.mean(family_maes),worst_family_mae=max(family_maes))

def audit():
    study.check();c.require(not (c.OUT/'independent-verification.json').exists(),'Preserve existing verification')
    rows=c.read(c.REG/'rows.json');byid={r['condition_id']:r for r in rows};states={};index={}
    for ds in c.DATASETS:
        with gzip.open(c.OUT/(ds+'-fits.jsonl.gz'),'rt') as stream:
            for line in stream:
                s=c.json.loads(line);key=(ds,s['fit_id']);c.require(key not in states,'Duplicate state ID');states[key]=s
                train=[byid[x] for x in s['training_condition_ids']];c.require({r['dataset_id'] for r in train}=={ds},'State protocol pooling')
                k=(ds,s['fit_role'],s['candidate']['id'],tuple(s['training_condition_ids']));c.require(k not in index,'Duplicate fit context');index[k]=s
    for s in states.values():audit_state(s,[byid[x] for x in s['training_condition_ids']],index)
    raw=c.read(c.REG/'raw-normalization.json');lookup={}
    for r in raw:
        o=c.read(c.ROOT/r['energy_file']);inf=c.read(c.ROOT/r['inference_file']);e=o['energy'];n=300
        key,scale='energy_mj',1000
        value=(e['end'][key]-e['start'][key])/scale/n;close(value,r[c.ENERGY]);close(inf['statistics']['wall_clock_measured_duration_s']*1000/n,r[c.TIME])
        c.require(inf['run_id']==r['run_id'] and inf['runtime_metadata']['checkpoint_sha256']==r['checkpoint_sha256'] and e['processed_images']==n,'Raw identity/denominator mismatch')
        lookup[r['run_id']]=r
    for row in rows:
        for target in (c.ENERGY,c.TIME):
            values=[lookup[i][target] for i in row['repeat_run_ids']];close(values,row['targets'][target]['values']);close(st.mean(values),row['targets'][target]['mean']);close(st.stdev(values),row['targets'][target]['sample_sd']);close(100*st.stdev(values)/st.mean(values),row['targets'][target]['sample_cv_percent'])
    def route(ds,key,part,tr,te):
        ids=[r['condition_id'] for r in tr]
        if key=='median':return [st.median(r['targets'][c.ENERGY]['mean'] for r in tr)]*len(te)
        if key=='median_product':
            ts=states[ds,part['time_fit_id']];c.require(ts['training_condition_ids']==ids,'Median-product time context differs')
            q=st.median(r['targets'][c.QUOTIENT]['mean'] for r in tr);return replay(ts,te)*q/1000
        s=states[ds,part['fit_id']];c.require(s['training_condition_ids']==ids,'Forecast training context mismatch');c.split_guard(tr,te)
        if key.startswith('product::'):
            ts=states[ds,part['time_fit_id']];c.require(ts['training_condition_ids']==s['training_condition_ids'] and s['fit_role']=='quotient' and ts['fit_role']=='time','Product component context/role mismatch')
            qs=replay(s,te);times=replay(ts,te)
            if 'quotient_values' in part:close(qs,part['quotient_values']);close(times,part['timing_ms_values'])
            return qs*times/1000
        return replay(s,te)
    selections=c.read(c.OUT/'selections.json');c.require(len(selections)==19,'Expected18 outer+one final selection for SHORT')
    selection_map={};trial_count=0
    for selection in selections:
        ds=selection['dataset_id'];train=[byid[x] for x in selection['training_condition_ids']];drows=[r for r in rows if r['dataset_id']==ds]
        outer=selection['outer_family'];c.require(train==[r for r in drows if outer is None or r['family_group']!=outer],'Outer family split differs')
        score={};qscore={}
        for key,parts in selection['inner_trials'].items():
            rec=[];qrec=[];c.require({p['family'] for p in parts}=={r['family_group'] for r in train},'Inner family grid differs')
            for part in parts:
                tr=[r for r in train if r['family_group']!=part['family']];te=[r for r in train if r['family_group']==part['family']];c.split_guard(tr,te)
                c.require(part['validation_ids']==[r['condition_id'] for r in te],'Inner held-family rows differ')
                if part['values'] is None:continue
                values=route(ds,key,part,tr,te);close(values,part['values']);trial_count+=len(te)
                for i,(r,p) in enumerate(zip(te,values,strict=True)):
                    rec.append(dict(model=r['model'],actual=r['targets'][c.ENERGY]['mean'],predicted=float(p)))
                    if key.startswith('product::'):qrec.append(dict(model=r['model'],actual=r['targets'][c.QUOTIENT]['mean'],predicted=part['quotient_values'][i]))
            score[key]=c.architecture_mae(rec) if len(rec)==len(train) else None
            if key.startswith('product::'):qscore[key]=c.architecture_mae(qrec) if len(qrec)==len(train) else None
        for key,value in score.items():
            if value is None:c.require(selection['scores'][key] is None,'Unavailable inner score was fabricated')
            else:close(value,selection['scores'][key])
        chosen={}
        for alias,cs in c.v8.groups(c.candidates()).items():
            item=c.choose({x['id']:score['v8::'+x['id']] for x in cs},cs);chosen[alias]='v8::'+item['id'] if item else None
        for alias,prefix,cs,ss in [('Direct_Ridge','direct::',c.references()[0],score),('Physics_pair','base::',c.references()[1],score),('D_Ridge_energy','product::',c.references()[0],score),('D_Ridge_quotient','product::',c.references()[0],qscore)]:
            item=c.choose({x['id']:ss[prefix+x['id']] for x in cs},cs);chosen[alias]=prefix+item['id'] if item else None
        c.require(chosen==selection['selected'],'Inner-only selection mismatch');selection_map[ds,outer]=selection
    predictions=c.read(c.OUT/'predictions.json');seen=set()
    for p in predictions:
        key=(p['dataset_id'],p['method'],p['condition_id']);c.require(key not in seen,'Duplicate OOF prediction');seen.add(key)
        r=byid[p['condition_id']];tr=[x for x in rows if x['dataset_id']==p['dataset_id'] and x['family_group']!=r['family_group']];c.split_guard(tr,[r]);close(p['actual'],r['targets'][c.ENERGY]['mean'])
        part=dict(fit_id=p['fit_id'],time_fit_id=p['time_fit_id']);value=route(p['dataset_id'],p['route_key'],part,tr,[r])[0];close(value,p['predicted'])
        if p['method'] in selection_map[p['dataset_id'],r['family_group']]['selected']:
            c.require(p['route_key']==selection_map[p['dataset_id'],r['family_group']]['selected'][p['method']],'Outer score promoted a different candidate')
    for m in c.read(c.OUT/'metrics.json'):
        pp=[p for p in predictions if p['dataset_id']==m['dataset_id'] and p['method']==m['method']]
        if m['scope']!='pooled':key={'family':'family_group','model':'model','batch':'batch_size'}[m['scope']];pp=[p for p in pp if p[key]==m['group']]
        for key,value in independent_scores(pp).items():
            if value is None:c.require(m[key] is None,'Undefined metric invented')
            else:close(value,m[key])
    regrets=c.read(c.OUT/'regrets.json')
    for ds in c.DATASETS:
        expected=study.regrets([p for p in predictions if p['dataset_id']==ds],[r for r in rows if r['dataset_id']==ds])
        actual=[{k:v for k,v in r.items() if k!='dataset_id'} for r in regrets if r['dataset_id']==ds];c.require(expected==actual,'Batch-choice regret mismatch')
    final=c.read(c.OUT/'final-models.json');seal=c.read(c.OUT/'model-seal.json');c.require(c.sha(c.OUT/'final-models.json')==seal['final_models_sha256'],'Final model seal differs')
    for protocol in final['protocols']:
        ds=protocol['dataset_id'];c.require(protocol['selected']==selection_map[ds,None]['selected'],'Final full-data choice differs')
        for s in protocol['states']:c.require(s==states[ds,s['fit_id']],'Final coefficient/state differs')
    failures=c.read(c.OUT/'failures.json');attempted=set(index)
    for failure in failures:
        if failure['stage']=='fit':
            ids=tuple(failure['training_condition_ids']);ds=byid[ids[0]]['dataset_id'];attempted.add((ds,failure['fit_role'],failure['candidate_id'],ids))
    c.require(len(attempted)==3956,'Fit context attempts do not match frozen budget')
    study.check();result=dict(status='passed',states_checked=len(states),attempted_contexts_checked=len(attempted),raw_repeats_reconstructed=len(raw),inner_prediction_values_replayed=trial_count,
        outer_predictions_replayed=len(predictions),selections_checked=len(selections),metric_rows_checked=len(c.read(c.OUT/'metrics.json')),regret_rows_checked=len(regrets),failure_records_preserved=len(failures),hardware_runs=0,holdout_used=False,
        qualification='Independent coefficient/KKT/physics/prediction/raw/metric replay. Existing fixed feature vector definitions and regret helper reused;known32 development OOF is not blind validation.')
    c.save(c.OUT/'independent-verification.json',result);return result

if __name__=='__main__':print(c.json.dumps(audit(),indent=2))
