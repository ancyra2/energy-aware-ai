"""V7 offline energy mathematics; immutable V6 estimators are dependencies.

No measurements or timing-model fitting. Features are explicitly allowlisted.
"""
import math
import numpy as np
from energy_benchmark.benchmark import v6_timing as timing
from energy_benchmark.benchmark.v6_reproduction import folds, scores

ENERGY = 'energy_j_per_image'
POWER = 'power_or_quotient_w'
TIME = 'pipeline_s_per_image'
DATASETS = ('pi','intel','gpu_short','gpu_long')

def matrix():
    # Retain exactly the already tested mathematical definitions, no score search.
    return [dict(c, id='v7_'+c['id']) for c in timing.matrix() if c['status']=='available']

def references():
    return timing.reference_matrix()

def assert_static(candidate):
    names=timing.columns(candidate)
    allowed=set(k for keys in timing.FEATURE_SETS.values() for k in keys)
    allowed.update(timing.V5_BASE+timing.SPLINE_BASE+timing.HYBRID_BASE)
    if not set(names)<=allowed:raise ValueError('Nonstatic predictor')
    return names

def fit(rows,candidate,target):
    if target not in (ENERGY,POWER):raise ValueError('V7 cannot fit a timing model')
    if any(not r.get('energy_fit_eligible',False) or r['cohort']!='historical20' for r in rows):
        raise ValueError('Ineligible or reserved label in training')
    if len({r['dataset_id'] for r in rows})!=1:raise ValueError('Do not pool source protocols')
    assert_static(candidate)
    return timing.fit(rows,candidate,target)

def assert_timing_context(state,train,test):
    ids={r['condition_id'] for r in train}
    if set(state['training_condition_ids'])!=ids:raise ValueError('Timing training context differs')
    if ids & {r['condition_id'] for r in test}:raise ValueError('Timing label leakage')
    if {r['model'] for r in train}&{r['model'] for r in test}:raise ValueError('Architecture leakage')
    if {r['family_group'] for r in train}&{r['family_group'] for r in test}:raise ValueError('Family leakage')

def combine(power,time_seconds):
    power=np.asarray(power);time_seconds=np.asarray(time_seconds)
    if power.shape!=time_seconds.shape or np.any(time_seconds<=0):raise ValueError('Invalid seconds')
    values=power*time_seconds
    if not np.isfinite(values).all() or np.any(values<=0):raise ValueError('Invalid combined energy')
    return values.tolist()

def scoped_metrics(predictions):
    result=[]
    for method in sorted({p['method'] for p in predictions}):
        rr=[p for p in predictions if p['method']==method]
        for scope,key in [('pooled',None),('family','family_group'),('model','model'),('batch','batch_size')]:
            groups=['pooled'] if key is None else sorted({r[key] for r in rr})
            for group in groups:
                pp=rr if key is None else [r for r in rr if r[key]==group]
                result.append(dict(method=method,scope=scope,group=group,**scores(pp)))
    return result

def decisions(predictions,training_rows):
    """Batch regret and descriptive architecture/batch minimum, no accuracy gate."""
    # All rows of one held-out family are scored together.
    batch=timing.regret(predictions,training_rows,ENERGY)
    minimum=min(r['predicted'] for r in predictions)
    ties=[r for r in predictions if math.isclose(r['predicted'],minimum,rel_tol=1e-12,abs_tol=1e-12)]
    choice=sorted(ties,key=lambda r:(-r['batch_size'],r['model']))[0]
    actual_min=min(r['actual'] for r in predictions)
    return dict(batch=batch,architecture_and_batch=dict(
        predicted_choice=choice['condition_id'],regret=choice['actual']/actual_min-1,
        scope='Within this held-out family/cohort and protocol; assumes all classifiers are acceptable, not an accuracy-constrained deployment decision',
        smallest_batch_rule_actual=min((r for r in predictions if r['batch_size']==min(p['batch_size'] for p in predictions)),key=lambda r:r['model'])['actual']/actual_min-1))
