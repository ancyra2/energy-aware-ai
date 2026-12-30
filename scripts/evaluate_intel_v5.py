"""Register, fit and independently verify Intel V5; no CNN/measurement execution."""
import argparse
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import platform
import statistics
import sys

import numpy as np
import yaml

from energy_benchmark.benchmark import intel_static_v5 as model
from energy_benchmark.benchmark import static_prediction_v5 as pi
from energy_benchmark.results.reusable import write_csv
from audit_intel_cpu_campaign import audit, sha
from verify_pi_prediction_v5 import all_fits, verify_fit, check_trials, close

ROOT = Path(__file__).resolve().parents[1]


def save(path, document):
    with path.open('x') as stream:
        json.dump(document,stream,indent=2,allow_nan=False)
        stream.write('\n')


def protected_hashes(root):
    name = 'docs/analysis/pi5-prediction-v5-20261014/seal.json'
    path = root/name
    seal = json.loads(path.read_text())
    result = {name:sha(path)}
    for group in ('source_hashes','protected_hashes','files'):
        for name,expected in seal[group].items():
            if sha(root/name)!=expected:
                raise ValueError('Protected Pi source/output changed: '+name)
            result[name]=expected
    # Preserve additional Pi method/postprocessing artifacts without modifying them.
    for directory in ('docs/analysis/pi5-method-comparison-v1-20261014',
                      'docs/analysis/pi5-prediction-v5-20261014'):
        for p in (root/directory).iterdir():
            if p.is_file():
                result[str(p.relative_to(root))]=sha(p)
    return result


def verify(path, rows):
    registration=json.loads((path/'implementation_registration.json').read_text())
    evaluation=json.loads((path/'evaluation.json').read_text())
    final=json.loads((path/'final_model.json').read_text())
    by_id={r['condition_id']:r for r in rows}
    if registration['folds']!=evaluation['folds'] or len(by_id)!=60:
        raise ValueError('Fold/count register differs')
    if datetime.fromisoformat(registration['created_at_utc'])>=datetime.fromisoformat(evaluation['completed_at_utc']):
        raise ValueError('Fit predates register')
    count,maximum=0,0.
    for document in (evaluation,final):
        for fitted in all_fits(document):
            maximum=max(maximum,verify_fit(fitted,by_id)); count+=1
    if count!=1060:
        raise ValueError('Expected 1060 independent fit checks')
    selected={}
    for record in evaluation['fits']:
        train,test=set(record['training_condition_ids']),set(record['held_out_condition_ids'])
        if train&test or train|test!=set(by_id) or test!={k for k,r in by_id.items() if r['family_group']==record['held_out_family']}:
            raise ValueError('Outer group leak or coverage error')
        for method,trials in record['inner_trials'].items():
            choice=check_trials(trials,by_id,record['target'],train)
            fitted=record['selected_fits'][method]
            if choice['alpha']!=fitted['alpha']:
                raise ValueError('Outer alpha differs from inner selection')
            selected[(record['held_out_family'],record['target'],method)]=fitted
    for target,record in final['targets'].items():
        for method,trials in record['selection_trials'].items():
            choice=check_trials(trials,by_id,target,set(by_id))
            if choice['alpha']!=record['fits'][method]['alpha']:
                raise ValueError('Final alpha differs')
    predictions=evaluation['predictions']
    if len(predictions)!=360 or len({(r['condition_id'],r['target'],r['method']) for r in predictions})!=360:
        raise ValueError('OOF coverage differs')
    for p in predictions:
        row=by_id[p['condition_id']]
        close(p['actual'],row[p['target']])
        if p['method']=='training_median':
            value=statistics.median(r[p['target']] for r in rows if r['family_group']!=row['family_group'])
        else:
            f=selected[(row['family_group'],p['target'],p['method'])]
            value=math.exp(f['intercept']+math.fsum(c*(row[k]-m)/s for k,c,m,s in
                zip(f['features'],f['coefficients'],f['means'],f['scales'],strict=True)))
        close(p['predicted'],value)
        close(p['residual'],value-p['actual'])
        close(p['absolute_error'],abs(value-p['actual']))
    for metric in evaluation['metrics']:
        subset=[p for p in predictions if p['target']==metric['target'] and p['method']==metric['method']]
        if metric['scope']!='pooled':
            key={'family':'family_group','architecture':'model','batch':'batch_size'}[metric['scope']]
            subset=[p for p in subset if str(p[key])==metric['group']]
        errors=[p['predicted']-p['actual'] for p in subset]
        close(metric['mae'],statistics.mean(abs(v) for v in errors))
        close(metric['rmse'],math.sqrt(statistics.mean(v*v for v in errors)))
        close(metric['mape_percent'],100*statistics.mean(abs(e)/p['actual'] for e,p in zip(errors,subset)))
        variance=math.fsum((p['actual']-statistics.mean(r['actual'] for r in subset))**2 for p in subset)
        if variance:
            close(metric['r2'],1-math.fsum(v*v for v in errors)/variance)
        elif metric['r2'] is not None:
            raise ValueError('Constant R2 should be unavailable')
        if metric['scope']=='pooled':
            maes=[statistics.mean(abs(p['predicted']-p['actual']) for p in subset if p['family_group']==g)
                  for g in sorted({p['family_group'] for p in subset})]
            close(metric['equal_family_mae'],statistics.mean(maes))
    for record in evaluation['batch_selection']:
        subset=[p for p in predictions if p['model']==record['model'] and p['method']==record['method'] and p['target']==record['target']]
        a,b=min(p['actual'] for p in subset),min(p['predicted'] for p in subset)
        actual=sorted(p['batch_size'] for p in subset if p['actual']==a)
        predicted=sorted(p['batch_size'] for p in subset if p['predicted']==b)
        if record['observed_minimum_batches']!=actual or record['predicted_minimum_batches']!=predicted or record['match']!=(actual[0]==predicted[0]):
            raise ValueError('Batch-minimum comparison differs')
    if len(evaluation['metrics'])!=192 or len(evaluation['batch_selection'])!=120:
        raise ValueError('Export count differs')
    return {'status':'verified','independent_solver':'stdlib scalar Cholesky, not numpy.solve',
        'independent_fit_checks':count,'maximum_coefficient_absolute_difference':maximum,
        'prediction_checks':360,'metric_checks':192,'batch_selection_checks':120,
        'nested_group_selection_verified':True,'fresh_prospective_validation':False,
        'local_physical_validation':False}


def report(evaluation, final, pi_evaluation):
    lines=['# Intel-specific V5 exploratory evaluation','',
        'Same six static features, eight groups and nested alpha selection as Pi V5; separately fitted on Intel targets.',
        'All outcomes were previously observed. This is not zero-shot Pi transfer or fresh prospective validation.',
        'All twenty architectures, sixty equal-run means and 180 Intel runs remain; no exclusions or post-score tuning.',
        '', '## Pooled outer held-out results','',
        '| Target | Method | MAE | RMSE | MAPE (%) | R2 | Equal-family MAE |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in evaluation['metrics']:
        if r['scope']=='pooled':
            lines.append(f"| {r['target']} | {r['method']} | {r['mae']:.6f} | {r['rmse']:.6f} | {r['mape_percent']:.3f} | {r['r2']:.6f} | {r['equal_family_mae']:.6f} |")
    lines+=['','MAE/RMSE use package-counter J/image or pipeline ms/image, respectively. References are retained, not selected as replacements.',
        '', '## V5 group-held-out results','', '| Target | Group | MAE | MAPE (%) | R2 |','|---|---|---:|---:|---:|']
    for r in evaluation['metrics']:
        if r['scope']=='family' and r['method']=='v5_compute_weights':
            score='unavailable' if r['r2'] is None else f"{r['r2']:.6f}"
            lines.append(f"| {r['target']} | {r['group']} | {r['mae']:.6f} | {r['mape_percent']:.3f} | {score} |")
    lines+=['','## Same-procedure Pi/Intel comparison','',
        '| Platform and target | V5 R2 | V5 MAPE (%) |','|---|---:|---:|']
    for platform_name,document in (('Pi',pi_evaluation),('Intel',evaluation)):
        for r in document['metrics']:
            if r['scope']=='pooled' and r['method']=='v5_compute_weights':
                lines.append(f"| {platform_name}: {r['target']} | {r['r2']:.6f} | {r['mape_percent']:.3f} |")
    lines+=['','Pi energy is conditional PowerJoular estimation; Intel energy is an uncalibrated package-counter bracketing delta.',
        'Side-by-side predictive scores do not establish physical energy accuracy, savings, equivalent domains or causal hardware superiority.',
        'Different target scales/distributions and runtime/thermal conditions remain. Small one-model groups can have large negative R2.',
        '', '## Descriptive batch minima','', '| Target | Method | Matches / 20 |','|---|---|---:|']
    for target in model.TARGETS:
        for method in model.METHODS:
            subset=[r for r in evaluation['batch_selection'] if r['target']==target and r['method']==method]
            lines.append(f"| {target} | {method} | {sum(r['match'] for r in subset)}/20 |")
    lines+=['','Final all-known-label V5 alphas: '+json.dumps({t:final['targets'][t]['fits']['v5_compute_weights']['alpha'] for t in model.TARGETS}),
        'These all-data fits are exploratory and are not the source of held-out performance scores.',
        '', 'No same-window time/power/temperature/accuracy input, correction, smearing, clipping, regrouping or new grid was added.',
        'Preserve all negative outcomes, range warnings, repeat variability and the acquisition source/window/continuity limitations.',
        'Pi V3/V4/V5, source seals and Word v11 remain unchanged. No new CNN, observer, GPU work or Word editing occurred.',
        '', 'See implementation_registration.json, rows.json, evaluation.json, final_model.json, predictions.csv, metrics.csv,',
        'batch_selection.csv and verification.json. fit_seal.json and seal.json retain source/output hashes.']
    return '\n'.join(lines)+'\n'


def run(root=ROOT):
    config_path=root/'configs/intel_v5.yaml'
    config=yaml.safe_load(config_path.read_text())
    if config['training_targets']!=list(model.TARGETS) or config['methods']!=list(model.METHODS) or config['alpha_grid']!=list(model.ALPHAS):
        raise ValueError('Unregistered target/method/grid')
    if config['hardware_execution_enabled'] is not False or config['zero_shot_pi_transfer'] is not False:
        raise ValueError('Offline Intel-only refitting required')
    output=root/config['output_directory']
    if output.exists() or not output.resolve().is_relative_to(root.resolve()/'artifacts/analysis'):
        raise ValueError('Use a fresh artifact output path')
    protected=protected_hashes(root)
    campaign=root/config['campaign_directory']
    proof,runs,_=audit(campaign,root)
    pi_config_path=root/config['pi_v5_config']
    pi_config=yaml.safe_load(pi_config_path.read_text())
    dataset_path=root/pi_config['dataset']['directory']/'dataset.json'
    dataset=json.loads(dataset_path.read_text())
    templates=pi.build_rows(dataset,pi_config)
    plan=json.loads((campaign/'plan.json').read_text())
    rows=model.build_rows(templates,runs,plan['checkpoints'])
    pi_evaluation_path=root/'docs/analysis/pi5-prediction-v5-20261014/evaluation.json'
    pi_evaluation=json.loads(pi_evaluation_path.read_text())
    folds=model.historical.split_manifest(rows)
    if folds!=pi_evaluation['folds']:
        raise ValueError('Intel folds differ from preserved Pi V5')
    paths=[config_path,pi_config_path,dataset_path,pi_evaluation_path,root/'docs/INTEL_V5_SPEC.md',
        root/'scripts/evaluate_intel_v5.py',root/'scripts/audit_intel_cpu_campaign.py',
        root/'scripts/verify_pi_prediction_v5.py',root/'src/energy_benchmark/benchmark/intel_static_v5.py',
        root/'src/energy_benchmark/benchmark/static_prediction_v5.py',root/'src/energy_benchmark/benchmark/static_prediction_v4.py',
        root/'tests/test_intel_static_v5.py']
    sources={str(p.relative_to(root)):sha(p) for p in paths}
    sources.update(proof['source_and_raw_sha256'])
    if 'torch' in sys.modules or 'torchvision' in sys.modules:
        raise ValueError('Offline fitting must not initialize inference runtime')
    output.mkdir(parents=True,exist_ok=False)
    timestamp=datetime.now(UTC).isoformat()
    save(output/'implementation_registration.json',{'schema_version':'1.0','protocol_id':config['protocol_id'],
        'created_at_utc':timestamp,'status':'known_outcomes_registered_before_intel_fit',
        'config':config,'pi_procedure_config':pi_config,'folds':folds,'source_hashes':sources,
        'protected_hashes':protected,'acquisition_audit':{k:v for k,v in proof.items() if k!='source_and_raw_sha256'},
        'python':platform.python_version(),'numpy':np.__version__,
        'all_intel_outcomes_previously_observed':True,'hardware_execution_enabled':False})
    save(output/'rows.json',{'schema_version':'1.0','targets':list(model.TARGETS),'rows':rows})
    write_csv(output/'features.csv',rows)
    try:
        evaluation=model.evaluate(rows)
        final=model.final_fit(rows)
        save(output/'evaluation.json',{'schema_version':'1.0','registered_at_utc':timestamp,
            'completed_at_utc':datetime.now(UTC).isoformat(),'status':'exploratory_intel_group_held_out',
            'energy_source_kind':'hardware_reported_package_counter','local_physical_validation':False,
            'fresh_prospective_validation':False,**evaluation})
        save(output/'final_model.json',{'schema_version':'1.0',**final})
        for name in ('predictions','metrics','batch_selection'):
            write_csv(output/(name+'.csv'),evaluation[name])
        (output/'REPORT.md').write_text(report(evaluation,final,pi_evaluation))
        save(output/'fit_seal.json',{'schema_version':'1.0','source_hashes':sources,'protected_hashes':protected,
            'files':{str(p.relative_to(root)):sha(p) for p in output.iterdir() if p.is_file()}})
        verification=verify(output,rows)
        save(output/'verification.json',verification)
        if protected_hashes(root)!=protected or any(sha(root/name)!=value for name,value in sources.items()):
            raise ValueError('Source/protected output changed during fitting')
        save(output/'seal.json',{'schema_version':'1.0','status':'verified_exploratory_intel_v5_preserved',
            'source_hashes':sources,'protected_hashes':protected,
            'files':{str(p.relative_to(root)):sha(p) for p in output.iterdir() if p.is_file()}})
    except Exception as error:
        save(output/'failure.json',{'status':'failed_preserved_no_retuning','reason':f'{type(error).__name__}: {error}'})
        raise
    return {'status':'verified_exploratory_intel_v5_preserved','output_directory':str(output),
            'verification':verification,'pooled_metrics':[r for r in evaluation['metrics'] if r['scope']=='pooled']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(run(),indent=2,allow_nan=False))
