"""Independent V5 procedural replay for V6 entry checks; no framework/device imports."""
import math
import statistics as st

CORE=('ln1p_conv_macs','ln1p_linear_macs','ln_fp32_parameter_storage_bytes','ln_conv_linear_io','batch_is_2','batch_is_4')
REFERENCE=('ln_macs','ln_conv_linear_io','batch_is_2','batch_is_4','depthwise_mac_fraction','other_grouped_mac_fraction','ln1p_other_tensor_visits')
FEATURES={'v5_compute_weights':CORE,'common_data_v4_reference':REFERENCE}
ALPHAS=(.1,1.,10.,100.)


def validate_rows(rows,targets):
    if len({r['condition_id'] for r in rows})!=len(rows):raise ValueError('Duplicate condition')
    groups={};runs=[]
    for r in rows:
        name=r['model'];group=r['family_group']
        if name in groups and groups[name]!=group:raise ValueError('One model crosses families')
        groups[name]=group
        if r['condition_id']!=f"{name}:batch={r['batch_size']}":raise ValueError('Condition identity mismatch')
        if r['batch_size'] not in (1,2,4):raise ValueError('Historical V5 encoding supports only1/2/4')
        if r['batch_is_2']!=int(r['batch_size']==2) or r['batch_is_4']!=int(r['batch_size']==4):raise ValueError('Batch encoding mismatch')
        for key in set(CORE+REFERENCE):
            if not math.isfinite(r[key]):raise ValueError('Nonfinite static feature')
        for target in targets:
            values=r[target+'_repeat_values']
            if len(values)!=3 or any(not math.isfinite(v) or v<=0 for v in values):raise ValueError('Invalid repeat targets')
            if not math.isclose(r[target],st.mean(values),rel_tol=1e-12,abs_tol=1e-12):raise ValueError('Mean differs from repeats')
        ids=r.get('run_ids',r.get('intel_run_ids',r.get('gpu_run_ids',[])))
        if len(ids)!=3:raise ValueError('Three source run IDs required')
        runs.extend(ids)
    if len(set(runs))!=len(runs):raise ValueError('Run reused across conditions')
    if len(set(groups.values()))<3:raise ValueError('Nested groups require at least three families')
    return groups


def folds(rows):
    for group in sorted({r['family_group'] for r in rows}):
        train=[r for r in rows if r['family_group']!=group];test=[r for r in rows if r['family_group']==group]
        if {r['model'] for r in train}&{r['model'] for r in test}:raise ValueError('Architecture leakage')
        yield group,train,test


def fit(rows,features,target,alpha,solve):
    means=[st.mean(r[k] for r in rows) for k in features]
    scales=[st.pstdev(r[k] for r in rows) or 1. for k in features]
    z=[[(r[k]-mu)/sd for k,mu,sd in zip(features,means,scales,strict=True)] for r in rows]
    y=[math.log(r[target]) for r in rows];intercept=st.mean(y);p=len(features)
    a=[[math.fsum(r[i]*r[j] for r in z)+(alpha if i==j else 0.) for j in range(p)] for i in range(p)]
    b=[math.fsum(r[i]*(v-intercept) for r,v in zip(z,y,strict=True)) for i in range(p)]
    return dict(features=list(features),means=means,scales=scales,intercept=intercept,
        coefficients=solve(a,b),alpha=alpha,training_condition_ids=[r['condition_id'] for r in rows])


def predict(fitted,row):
    return math.exp(fitted['intercept']+math.fsum(c*(row[k]-mu)/sd for k,c,mu,sd in
        zip(fitted['features'],fitted['coefficients'],fitted['means'],fitted['scales'],strict=True)))


def tune(rows,features,target,solve,fit_records):
    trials=[]
    for alpha in ALPHAS:
        scores=[];inner=[]
        for group,train,test in folds(rows):
            fitted=fit(train,features,target,alpha,solve);fit_records.append(fitted)
            predictions=[predict(fitted,r) for r in test]
            mae=st.mean(abs(y-r[target]) for y,r in zip(predictions,test,strict=True));scores.append(mae)
            inner.append(dict(held_out_family=group,fit=fitted,validation_condition_ids=[r['condition_id'] for r in test],predictions=predictions,mae=mae))
        trials.append(dict(alpha=alpha,equal_family_mae=st.mean(scores),inner=inner))
    selected=min(trials,key=lambda r:(r['equal_family_mae'],-r['alpha']))
    return selected['alpha'],trials


def percentile(values,q):
    ordered=sorted(values);position=(len(ordered)-1)*q;lo=math.floor(position);hi=math.ceil(position)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(position-lo)


def scores(rows):
    errors=[p['predicted']-p['actual'] for p in rows];actual=[p['actual'] for p in rows]
    if any(v<=0 for v in actual):raise ValueError('Percentage metrics require positive targets')
    ape=[100*abs(e)/y for e,y in zip(errors,actual,strict=True)]
    variance=math.fsum((y-st.mean(actual))**2 for y in actual)
    families={g:[abs(p['predicted']-p['actual']) for p in rows if p['family_group']==g] for g in sorted({p['family_group'] for p in rows})}
    family_maes={g:st.mean(v) for g,v in families.items()}
    family_mapes={g:st.mean(100*abs(p['predicted']-p['actual'])/p['actual'] for p in rows if p['family_group']==g) for g in families}
    return dict(n=len(rows),mae=st.mean(abs(e) for e in errors),rmse=math.sqrt(st.mean(e*e for e in errors)),
        r2=1-math.fsum(e*e for e in errors)/variance if variance else None,mape_percent=st.mean(ape),
        median_ape_percent=st.median(ape),p90_ape_percent=percentile(ape,.9),equal_family_mae=st.mean(family_maes.values()),
        worst_family_mae=max(family_maes.values()),worst_family_mape_percent=max(family_mapes.values()),
        nonpositive_predictions=sum(p['predicted']<=0 for p in rows))


def replay(rows,targets,solve):
    validate_rows(rows,targets);fit_records=[];outer=[];predictions=[]
    for group,train,test in folds(rows):
        for target in targets:
            selected={};trials={}
            for method,features in FEATURES.items():
                alpha,trials[method]=tune(train,features,target,solve,fit_records)
                selected[method]=fit(train,features,target,alpha,solve);fit_records.append(selected[method])
            outer.append(dict(held_out_family=group,target=target,trials=trials,selected_fits=selected))
            median=st.median(r[target] for r in train)
            for row in test:
                for method in ('training_median',*FEATURES):
                    value=median if method=='training_median' else predict(selected[method],row)
                    predictions.append(dict(condition_id=row['condition_id'],model=row['model'],family_group=row['family_group'],batch_size=row['batch_size'],
                        target=target,method=method,actual=row[target],predicted=value))
    final={}
    for target in targets:
        final[target]={}
        for method,features in FEATURES.items():
            alpha,trials=tune(rows,features,target,solve,fit_records);fitted=fit(rows,features,target,alpha,solve);fit_records.append(fitted)
            final[target][method]=dict(fit=fitted,trials=trials)
    metrics=[]
    for target in targets:
        for method in ('training_median',*FEATURES):
            selected=[p for p in predictions if p['target']==target and p['method']==method]
            metrics.append(dict(target=target,method=method,scope='pooled',group='pooled',**scores(selected)))
            for group in sorted({p['family_group'] for p in selected}):
                metrics.append(dict(target=target,method=method,scope='family',group=group,**scores([p for p in selected if p['family_group']==group])))
    return dict(fits=fit_records,outer=outer,predictions=predictions,metrics=metrics,final=final)
