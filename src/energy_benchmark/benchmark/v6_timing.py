"""Bounded V6 offline timing study. No framework, sensor or device imports.

All target-dependent fitting and transformations belong to the supplied train
rows. Candidate order is the predeclared exact-tie priority, never outer score.
"""
import itertools
import math
import numpy as np
from energy_benchmark.models.static_v6 import FEATURE_SETS
from energy_benchmark.benchmark.method_comparison import kernel
from energy_benchmark.benchmark.v6_reproduction import folds, scores

SPLINE_BASE = ('ln_total_macs','ln_weight_bytes','ln_batch','inverse_batch','depthwise_mac_fraction')
HYBRID_BASE = ('ln_total_macs','ln_amortized_proxy_bytes','ln_batch','depthwise_mac_fraction','ln_batch_x_ln_macs','ln_batch_x_ln_proxy_bytes')
V5_BASE = ('ln1p_conv_macs','ln1p_linear_macs','ln_weight_bytes','ln_conv_linear_io','batch_is_2','batch_is_4')
RATES = tuple(2.**k for k in range(-8,9))
TARGETS = ('forward_ms_per_image','pipeline_ms_per_image')
DATASETS = ('gpu_short','gpu_long','gpu_large')


def matrix():
    out=[]
    def add(method,representation,**p):
        out.append(dict(id=f'{method}_{sum(c["method"]==method for c in out)+1}',method=method,
                        representation=representation,parameters=p,status='available'))
    for rep in ('compute_batch','memory_batch_interactions'):
        for a in (1.,100.): add('ridge',rep,alpha=a)
    for a,r in itertools.product((.01,.1),(.25,.75)): add('elastic_net','operator_mix',alpha=a,l1_ratio=r)
    for q,a in itertools.product((.25,.5),(1.,100.)): add('additive_spline','operator_mix',quantile=q,alpha=a)
    for l,n in itertools.product((1.,2.),(.01,.1)): add('gaussian_process','operator_mix',length_factor=l,noise_variance=n)
    for g,a in itertools.product((.5,.125),(.1,10.)): add('kernel_ridge','memory_batch_interactions',gamma_factor=g,alpha=a)
    for shape,inv in itertools.product(('max','sum'),(False,True)): add('physics_proxy','memory_batch_interactions',shape=shape,inverse_overhead=inv)
    for shape,a in itertools.product(('max','sum'),(1.,100.)): add('hybrid','memory_batch_interactions',shape=shape,alpha=a)
    for depth,l2 in itertools.product((2,3),(1.,10.)):
        add('boosting','operator_mix',max_depth=depth,l2_regularization=l2,max_iter=100,
            learning_rate=.05,min_samples_leaf=8,early_stopping=False,random_state=20261103)
        out[-1].update(status='unavailable',reason='sklearn HistGradientBoostingRegressor is not installed; no substitution or installation')
    return out


def reference_matrix():
    return [dict(id=f'v5_alpha_{a:g}',method='v5_procedure',representation='v5_reference',parameters=dict(alpha=a),status='available')
            for a in (100.,10.,1.,.1)]  # Larger alpha wins exact V5 ties.


def columns(c):
    method=c['method']
    if method=='additive_spline': return SPLINE_BASE
    if method=='hybrid': return HYBRID_BASE
    if method=='physics_proxy': return ('ln_total_macs','ln_amortized_proxy_bytes','inverse_batch')
    if method=='v5_procedure': return V5_BASE
    return FEATURE_SETS[c['representation']]


def array(rows,names):
    x=np.array([[r['features'][k] for k in names] for r in rows],dtype=float)
    if not np.isfinite(x).all(): raise ValueError('Nonfinite predictors')
    return x


def nnls_faces(x,y):
    """Exact tiny NNLS by all closed orthant faces (including zero)."""
    best=(float(y@y),np.zeros(x.shape[1]),())
    for n in range(1,x.shape[1]+1):
        for face in itertools.combinations(range(x.shape[1]),n):
            coef=np.linalg.lstsq(x[:,face],y,rcond=None)[0]
            if np.any(coef<0): continue
            b=np.zeros(x.shape[1]);b[list(face)]=coef
            residual=x@b-y;sse=float(residual@residual)
            if sse<best[0]:best=(sse,b,face)
    return best


def physics_design(rows,state,rate):
    x=np.exp(array(rows,('ln_total_macs','ln_amortized_proxy_bytes')))/np.asarray(state['medians'])
    shape=np.maximum(rate*x[:,0],x[:,1]) if state['shape']=='max' else rate*x[:,0]+x[:,1]
    cols=[np.ones(len(rows)),shape]
    if state['inverse_overhead']: cols.append(array(rows,('inverse_batch',))[:,0])
    return np.column_stack(cols)


def fit_physics(rows,y,shape,inverse_overhead):
    state=dict(shape=shape,inverse_overhead=inverse_overhead,
               medians=np.median(np.exp(array(rows,('ln_total_macs','ln_amortized_proxy_bytes'))),axis=0).tolist())
    trials=[];best=None
    for rate in RATES:
        sse,b,face=nnls_faces(physics_design(rows,state,rate),y)
        trials.append(dict(rate=rate,sse=sse,coefficients=b.tolist(),active_face=list(face)))
        if best is None or sse<best['sse']:best=trials[-1]
    state.update(rate=best['rate'],coefficients=best['coefficients'],rate_trials=trials)
    return state


def physics_predict(state,rows):
    return physics_design(rows,state,state['rate'])@state['coefficients']


def basis(raw,c,knots=None):
    if c['method']!='additive_spline':return raw,None
    if knots is None:knots=np.quantile(raw[:,:3],c['parameters']['quantile'],axis=0).tolist()
    return np.column_stack((raw,np.maximum(raw[:,:3]-knots,0))),knots


def elastic(z,y,alpha,ratio):
    n,p=z.shape;gram=z.T@z/n;rhs=z.T@y/n;b=np.zeros(p)
    l1=alpha*ratio;l2=alpha*(1-ratio)
    for iteration in range(1,100001):
        for j in range(p):
            rho=rhs[j]-gram[j]@b+gram[j,j]*b[j]
            b[j]=math.copysign(max(abs(rho)-l1,0.),rho)/(gram[j,j]+l2)
        grad=gram@b-rhs+l2*b
        violation=np.where(b!=0,abs(grad+l1*np.sign(b)),np.maximum(abs(grad)-l1,0))
        kkt=float(max(violation))
        if kkt<=1e-9:return b,dict(iterations=iteration,kkt_max=kkt)
    raise ArithmeticError('Elastic Net failed fixed 100000-iteration KKT criterion')


def fit(rows,c,target):
    if not rows or c['status']!='available':raise ValueError('Empty training or unavailable candidate')
    rows=sorted(rows,key=lambda r:r['condition_id'])
    y=np.array([r['targets'][target]['mean'] for r in rows],dtype=float)
    if not np.isfinite(y).all() or np.any(y<=0):raise ValueError('Invalid positive target')
    names=columns(c);raw=array(rows,names);method=c['method'];p=c['parameters']
    state=dict(candidate=c,target=target,training_condition_ids=[r['condition_id'] for r in rows],
        columns=list(names),raw_min=raw.min(0).tolist(),raw_max=raw.max(0).tolist())
    if method in ('physics_proxy','hybrid'):
        state['physics']=fit_physics(rows,y,p['shape'],p.get('inverse_overhead',True))
        if method=='physics_proxy':return state
        base=physics_predict(state['physics'],rows)
        if np.any(base<=0):raise ArithmeticError('Nonpositive hybrid training base')
        logy=np.log(y/base)
    else:logy=np.log(y)
    x,knots=basis(raw,c);mu=x.mean(0);sd=x.std(0);sd[sd==0]=1
    z=(x-mu)/sd;intercept=float(logy.mean());yc=logy-intercept
    condition=float(np.linalg.cond(np.column_stack((np.ones(len(rows)),z))))
    state.update(knots=knots,means=mu.tolist(),scales=sd.tolist(),intercept=intercept,
                 basis_count=x.shape[1],design_rank=int(np.linalg.matrix_rank(np.column_stack((np.ones(len(rows)),z)))),
                 design_condition=condition if math.isfinite(condition) else None)
    if method=='elastic_net':
        b,diagnostics=elastic(z,yc,p['alpha'],p['l1_ratio']);state['diagnostics']=diagnostics
    elif method in ('kernel_ridge','gaussian_process'):
        gamma=p.get('gamma_factor',.5/(p.get('length_factor',1.)**2))/z.shape[1]
        k=kernel(z,z,gamma);state.update(z_train=z.tolist(),gamma=gamma)
        if method=='kernel_ridge':
            col=k.mean(0);grand=float(k.mean());k=k-col[None,:]-col[:,None]+grand
            state.update(kernel_column_means=col.tolist(),kernel_grand_mean=grand)
            a=k+p['alpha']*np.eye(len(rows))
        else:a=k+p['noise_variance']*np.eye(len(rows))
        chol=np.linalg.cholesky(a);b=np.linalg.solve(chol.T,np.linalg.solve(chol,yc))
        state['chol']=chol.tolist();state['solve_residual_max']=float(np.max(abs(a@b-yc)))
    else:
        a=z.T@z+p['alpha']*np.eye(z.shape[1]);b=np.linalg.solve(a,z.T@yc)
        state['solve_residual_max']=float(np.max(abs(a@b-z.T@yc)))
    state['coefficients']=b.tolist()
    return state


def predict(state,rows):
    c=state['candidate'];method=c['method'];raw=array(rows,state['columns'])
    outside=(raw<state['raw_min'])|(raw>state['raw_max'])
    ranges=[[name for name,flag in zip(state['columns'],r) if flag] for r in outside]
    interval=None;variance_roundoff=0
    if method=='physics_proxy':values=physics_predict(state['physics'],rows)
    else:
        x,_=basis(raw,c,state['knots']);z=(x-state['means'])/state['scales']
        if method in ('kernel_ridge','gaussian_process'):
            cross=kernel(z,np.array(state['z_train']),state['gamma'])
            if method=='kernel_ridge':
                cross=cross-np.asarray(state['kernel_column_means'])[None,:]-cross.mean(1)[:,None]+state['kernel_grand_mean']
            else:
                v=np.linalg.solve(np.array(state['chol']),cross.T);variance=1-np.sum(v*v,axis=0)
                if variance.min() < -1e-9:raise ArithmeticError('Invalid GP latent variance')
                variance_roundoff=int(np.sum(variance<0));variance=np.maximum(variance,0)+c['parameters']['noise_variance']
            logs=state['intercept']+cross@state['coefficients']
        else:logs=state['intercept']+z@state['coefficients']
        with np.errstate(over='raise',under='raise',invalid='raise'):
            values=np.exp(logs)
            if method=='hybrid':values=values*physics_predict(state['physics'],rows)
            if method=='gaussian_process':
                radius=1.6448536269514722*np.sqrt(variance)
                interval=np.column_stack((np.exp(logs-radius),np.exp(logs+radius))).tolist()
    if not np.isfinite(values).all() or np.any(values<=0):raise ArithmeticError('Nonpositive/nonfinite prediction; no clipping/fallback')
    return dict(values=values.tolist(),range_violations=ranges,interval90=interval,gp_variance_roundoff=variance_roundoff)


def select(trials,candidates):
    return min(candidates,key=lambda c:(trials[c['id']]['equal_family_mae'],candidates.index(c)))


def regret(predictions,training_rows,target):
    batches=sorted({r['batch_size'] for r in training_rows})
    # Training-only policy: equal-family mean of each model's ratio to its own minimum.
    model_rows={m:[r for r in training_rows if r['model']==m] for m in sorted({r['model'] for r in training_rows})}
    family_names=sorted({r['family_group'] for r in training_rows})
    policy_scores={b:float(np.mean([np.mean([next(r['targets'][target]['mean'] for r in rr if r['batch_size']==b)/min(r['targets'][target]['mean'] for r in rr)
            for rr in model_rows.values() if rr[0]['family_group']==f]) for f in family_names])) for b in batches}
    policy=min(batches,key=lambda b:(policy_scores[b],-b));out=[]
    for model in sorted({r['model'] for r in predictions}):
        rr=sorted((r for r in predictions if r['model']==model),key=lambda r:r['batch_size'])
        optimum=min(r['actual'] for r in rr);pmin=min(r['predicted'] for r in rr)
        predicted_ties=[r['batch_size'] for r in rr if abs(r['predicted']-pmin)<=1e-12*max(1.,abs(pmin))]
        actual_ties=[r['batch_size'] for r in rr if abs(r['actual']-optimum)<=1e-12*max(1.,abs(optimum))]
        choices={'predicted':max(predicted_ties),'always_smallest':min(batches),'always_largest':max(batches),'training_policy':policy}
        costs={name:next(r['actual'] for r in rr if r['batch_size']==b)/optimum-1 for name,b in choices.items()}
        out.append(dict(model=model,family_group=rr[0]['family_group'],choices=choices,regret=costs,
                        predicted_ties=predicted_ties,actual_ties=actual_ties,training_policy_scores=policy_scores))
    return out
