"""Same registered V5 mathematics with explicit GPU long-window target names; no hardware."""
import math
import statistics

import numpy as np

from energy_benchmark.benchmark import static_prediction_v5 as pi

historical = pi.historical
TARGETS = ('gpu_device_counter_j_per_image', 'pipeline_ms_per_image')
ALPHAS, METHODS, RIDGE_METHODS = pi.ALPHAS, pi.METHODS, pi.RIDGE_METHODS
FEATURES = {'v5_compute_weights': pi.CORE,
            'common_data_v4_reference': historical.CANDIDATES['positive_operation_proxy'][1]}
require = historical.require


def build_rows(templates, runs, checkpoints):
    require(len(templates)==60 and len(runs)==180,'Expected sixty conditions and 180 GPU long-window runs')
    require(len({r['run_id'] for r in runs})==180,'Repeated GPU long-window run identity')
    groups = {}
    for row in runs:
        require(row['processed_images']==12000 and row['unique_images']==100 and row['panel_cycles']==120, 'GPU long-window workload differs')
        require(row['domain']=='nvml_device_energy' and row['source']=='nvidia_nvml_total_energy_consumption', 'GPU source/domain differs')
        require(math.isclose(row[TARGETS[0]],row['energy_j']/row['processed_images'],rel_tol=1e-12), 'GPU actual-image energy denominator differs')
        require(math.isclose(row[TARGETS[1]],1000*row['pipeline_s']/row['processed_images'],rel_tol=1e-12), 'GPU actual-image time denominator differs')
        groups.setdefault((row['model'],row['batch_size']),[]).append(row)
    require(set(groups)=={(r['model'],r['batch_size']) for r in templates},'GPU long-window condition coverage differs')
    features = tuple(dict.fromkeys((*FEATURES['v5_compute_weights'],*FEATURES['common_data_v4_reference'])))
    result = []
    for template in templates:
        model, batch = template['model'],template['batch_size']
        require(template['checkpoint_sha256']==checkpoints[model]['sha256'],'GPU long-window/static checkpoint differs')
        source = sorted(groups[(model,batch)],key=lambda r:r['round'])
        require(len(source)==3 and [r['round'] for r in source]==[1,2,3],'All three rounds must remain')
        row = {key:template[key] for key in (*features,'condition_id','model','batch_size','family_group','family_group_v4')}
        row.update(checkpoint_sha256=template['checkpoint_sha256'],gpu_run_ids=[r['run_id'] for r in source],repeat_count=3,
            processed_images_per_run=12000,unique_images=100,panel_cycles=120,workload_scope='gpu_long_window')
        for target in TARGETS:
            values = [r[target] for r in source]
            require(all(historical.finite(v) and v>0 for v in values),'GPU long-window target must be positive and finite')
            mean,sd = statistics.mean(values),statistics.stdev(values)
            row.update({target:mean,target+'_repeat_values':values,target+'_sample_sd':sd,target+'_cv_percent':100*sd/mean})
        result.append(row)
    require(len({r['condition_id'] for r in result})==60,'Duplicate condition identity')
    return result


def fit(rows, method, target, alpha):
    require(method in RIDGE_METHODS and target in TARGETS and alpha in ALPHAS,
            'Unregistered GPU long-window V5 fit')
    features = FEATURES[method]
    context = historical.context(rows)
    require(all(historical.finite(r[target]) and r[target] > 0 for r in rows), 'Invalid GPU long-window targets')
    require(all(historical.finite(r[k]) for r in rows for k in features), 'Invalid static descriptors')
    means = [statistics.mean(r[k] for r in rows) for k in features]
    raw_scales = [statistics.pstdev(r[k] for r in rows) for k in features]
    scales = [s or 1. for s in raw_scales]
    z = (np.asarray([[r[k] for k in features] for r in rows], dtype=np.float64)-means)/scales
    y = np.asarray([math.log(r[target]) for r in rows], dtype=np.float64)
    intercept = statistics.mean(y.tolist())
    coefficients = np.linalg.solve(z.T@z+alpha*np.eye(len(features)), z.T@(y-intercept))
    require(np.isfinite(coefficients).all(), 'Nonfinite fit')
    design = np.column_stack((np.ones(len(rows)),z))
    singular = np.linalg.svd(design,compute_uv=False)
    tolerance = float(singular[0]*max(design.shape)*np.finfo(np.float64).eps)
    return {'method':method,'candidate':method,'target':target,'target_scale':'log','alpha':alpha,
        'features':list(features),'means':means,'scales':scales,'intercept':intercept,
        'coefficients':coefficients.tolist(), 'diagnostics':{**context,
            'constant_columns':[k for k,s in zip(features,raw_scales) if s==0],
            'standardized_design_rank_including_intercept':int(np.sum(singular>tolerance)),
            'standardized_design_column_count_including_intercept':len(features)+1,
            'rank_tolerance':tolerance,'rank_rule':'float64 SVD: s_max * max(n,p) * machine epsilon',
            'singular_values':singular.tolist(),
            'feature_ranges':{k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in features}}}


def tune(rows, method, target):
    trials = []
    for alpha in ALPHAS:
        inner = []
        for fold in historical.split_manifest(rows):
            train = [r for r in rows if r['condition_id'] in fold['training_condition_ids']]
            test = [r for r in rows if r['condition_id'] in fold['held_out_condition_ids']]
            fitted = fit(train,method,target,alpha)
            predictions = [{'condition_id':r['condition_id'],'actual':r[target],
                'predicted':historical.predict(fitted,r),'outside_training_range':historical.outside_ranges(fitted,r)} for r in test]
            inner.append({**fold,'fit':fitted,'validation_predictions':predictions,
                          'mae':historical.scores(predictions)['mae']})
        trials.append({'method':method,'alpha':alpha,'equal_family_mae':statistics.mean(r['mae'] for r in inner),
                       'inner_folds':inner})
    return trials


def metrics(predictions):
    result = []
    for target in TARGETS:
        for method in METHODS:
            subset = [r for r in predictions if r['target']==target and r['method']==method]
            families = [('family',g,[r for r in subset if r['family_group']==g]) for g in sorted({r['family_group'] for r in subset})]
            equal = statistics.mean(historical.scores(rows)['mae'] for _,_,rows in families)
            groups = families + [('architecture',g,[r for r in subset if r['model']==g]) for g in sorted({r['model'] for r in subset})]
            groups += [('batch',str(b),[r for r in subset if r['batch_size']==b]) for b in (1,2,4)]
            groups.append(('pooled','pooled',subset))
            result.extend({'target':target,'method':method,'scope':scope,'group':group,
                **historical.scores(rows),'equal_family_mae':equal if scope=='pooled' else None} for scope,group,rows in groups)
    return result


def batch_selection(predictions):
    result = []
    for target in TARGETS:
        for method in METHODS:
            subset = [r for r in predictions if r['target']==target and r['method']==method]
            for name in sorted({r['model'] for r in subset}):
                rows = [r for r in subset if r['model']==name]
                a,b = min(r['actual'] for r in rows),min(r['predicted'] for r in rows)
                actual = sorted(r['batch_size'] for r in rows if r['actual']==a)
                predicted = sorted(r['batch_size'] for r in rows if r['predicted']==b)
                result.append({'target':target,'method':method,'model':name,
                    'observed_minimum_batches':actual,'predicted_minimum_batches':predicted,
                    'observed_minimum_batch':actual[0],'predicted_minimum_batch':predicted[0],
                    'match':actual[0]==predicted[0],'predicted_tie':len(predicted)>1,
                    'tie_rule':'smallest batch for exact tied minima; descriptive only'})
    return result


def evaluate(rows):
    folds = historical.split_manifest(rows)
    require(len(folds)==8,'Exactly eight registered groups required')
    predictions, fits = [],[]
    for fold in folds:
        train = [r for r in rows if r['condition_id'] in fold['training_condition_ids']]
        test = [r for r in rows if r['condition_id'] in fold['held_out_condition_ids']]
        for target in TARGETS:
            trials = {method:tune(train,method,target) for method in RIDGE_METHODS}
            fitted = {method:fit(train,method,target,pi.select(trials[method])['alpha']) for method in RIDGE_METHODS}
            median = statistics.median(r[target] for r in train)
            fits.append({**fold,'target':target,'inner_trials':trials,'selected_fits':fitted,
                         'training_target_median':median,'training_context':historical.context(train)})
            for row in test:
                for method in METHODS:
                    value = median if method=='training_median' else historical.predict(fitted[method],row)
                    predictions.append({'condition_id':row['condition_id'],'model':row['model'],
                        'family_group':row['family_group'],'family_group_v4':row.get('family_group_v4'),
                        'batch_size':row['batch_size'],'target':target,'method':method,
                        'selected_alpha':None if method=='training_median' else fitted[method]['alpha'],
                        'actual':row[target],'predicted':value,'residual':value-row[target],
                        'absolute_error':abs(value-row[target]),'observed_repeat_sample_sd':row[target+'_sample_sd'],
                        'observed_repeat_cv_percent':row[target+'_cv_percent'],
                        'outside_training_range':{} if method=='training_median' else historical.outside_ranges(fitted[method],row)})
    return {'folds':folds,'fits':fits,'predictions':predictions,'metrics':metrics(predictions),
            'batch_selection':batch_selection(predictions)}


def final_fit(rows):
    targets = {}
    for target in TARGETS:
        trials = {method:tune(rows,method,target) for method in RIDGE_METHODS}
        targets[target] = {'fits':{method:fit(rows,method,target,pi.select(trials[method])['alpha']) for method in RIDGE_METHODS},
            'selection_trials':trials,'training_target_median':statistics.median(r[target] for r in rows)}
    return {'status':'exploratory_all_known_gpu_long_window_labels_fit','primary_method':'v5_compute_weights',
            'prospective_validation':False,'training_context':historical.context(rows),'targets':targets}
