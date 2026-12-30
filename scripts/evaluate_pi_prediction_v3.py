"""Small nested-family Ridge comparison using saved static shapes; no torch import."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import evaluate_pi_prediction as v1
import evaluate_pi_prediction_v2 as v2
from extract_pi_static_features import digest

FEATURES = {
    'parameters': ['parameter_count', 'batch_size'],
    'compute': ['conv_linear_macs_per_image', 'batch_size'],
    'compute_tensor': ['conv_linear_macs_per_image', 'activation_io_elements_per_image', 'batch_size'],
}
ALPHAS = (0.1, 1.0, 10.0, 100.0)


def activation_elements(record: dict) -> int:
    v1.require(record['input_shape'] == [1,3,224,224], 'Unexpected feature input shape')
    v1.require(bool(record['layers']), 'Missing layer audit')
    total = 0
    for layer in record['layers']:
        v1.require(layer['type'] in ('Conv2d', 'Linear'), 'Unexpected counted operation')
        for key in ('input_shape', 'output_shape'):
            shape = layer[key]
            v1.require(bool(shape) and shape[0] == 1 and all(type(x) is int and x > 0 for x in shape),
                       'Invalid layer shape')
            total += math.prod(shape)
    return total


def fit(rows: list[dict], features: list[str], target: str, mode: str, alpha: float) -> dict:
    v1.require(mode in ('log','original') and v1.positive(alpha), 'Invalid fit settings')
    v1.require(len(rows)>1 and all(v1.positive(r[target]) for r in rows), 'Invalid targets')
    x = [v2.transform(r,features) for r in rows]
    n = len(features)
    means = [statistics.mean(r[j] for r in x) for j in range(n)]
    scales = [statistics.pstdev(r[j] for r in x) or 1.0 for j in range(n)]
    z = [[(r[j]-means[j])/scales[j] for j in range(n)] for r in x]
    y = [math.log(r[target]) if mode=='log' else r[target] for r in rows]
    intercept = statistics.mean(y)
    a = [[math.fsum(r[i]*r[j] for r in z)+(alpha if i==j else 0.0)
          for j in range(n)] for i in range(n)]
    b = [math.fsum(r[j]*(val-intercept) for r,val in zip(z,y)) for j in range(n)]
    return {'features':features, 'target_mode':mode, 'alpha':alpha, 'means':means,
            'scales':scales, 'intercept':intercept, 'coefficients':v2.solve_spd(a,b)}


def predict(fitted: dict, row: dict) -> float:
    x = v2.transform(row,fitted['features'])
    y = fitted['intercept'] + math.fsum(c*(v-m)/s for c,v,m,s in zip(
        fitted['coefficients'],x,fitted['means'],fitted['scales']))
    value = math.exp(y) if fitted['target_mode']=='log' else y
    v1.require(math.isfinite(value), 'Nonfinite prediction')
    return value


def tune(train: list[dict], features: list[str], target: str, mode: str) -> tuple[float,list]:
    families = sorted({r['family'] for r in train})
    v1.require(len(families)>=3, 'Too few inner families')
    trials = []
    for alpha in ALPHAS:
        inner = []
        for family in families:
            inner_train = [r for r in train if r['family']!=family]
            validation = [r for r in train if r['family']==family]
            fitted = fit(inner_train,features,target,mode,alpha)
            inner.append({'validation_family':family,
                'train_condition_ids':[r['condition_id'] for r in inner_train],
                'validation_condition_ids':[r['condition_id'] for r in validation],
                'mae':statistics.mean(abs(predict(fitted,r)-r[target]) for r in validation)})
        trials.append({'alpha':alpha,'equal_family_mae':statistics.mean(r['mae'] for r in inner),
                       'inner_folds':inner})
    selected = min(trials,key=lambda t:(t['equal_family_mae'],-t['alpha']))['alpha']
    return selected,trials


def metrics_for(predictions: list[dict]) -> list[dict]:
    metrics = []
    for target in v1.TARGETS:
        for method in dict.fromkeys(r['method'] for r in predictions):
            subset = [r for r in predictions if r['method']==method and r['target']==target]
            family_maes = []
            groups = [('family',f,[r for r in subset if r['held_out_family']==f])
                      for f in dict.fromkeys(v1.FAMILIES.values())]
            groups += [('batch',str(b),[r for r in subset if r['batch_size']==b]) for b in (1,2,4)]
            groups += [('pooled','pooled',subset)]
            for scope,name,rows in groups:
                score = v1.scores(rows)
                if scope=='family': family_maes.append(score['mae'])
                metrics.append({'target':target,'method':method,'scope':scope,'group':name,
                    **score,'nonpositive_prediction_count':sum(r['predicted']<=0 for r in rows),
                    **({'equal_family_mean_mae':statistics.mean(family_maes)} if scope=='pooled' else {})})
    return metrics


def evaluate(rows: list[dict], folds: list[dict]) -> tuple[list,list,list]:
    predictions,_,_ = v1.evaluate(rows,folds)
    fits = []
    for fold in folds:
        train = [r for r in rows if r['condition_id'] in fold['train_condition_ids']]
        test = [r for r in rows if r['condition_id'] in fold['test_condition_ids']]
        for target in v1.TARGETS:
            for name,features in FEATURES.items():
                for mode in ('log','original'):
                    method = f'{name}_{mode}'
                    alpha,trials = tune(train,features,target,mode)
                    fitted = fit(train,features,target,mode,alpha)
                    train_scores = v1.scores([{'actual':r[target],'predicted':predict(fitted,r)} for r in train])
                    ranges = {k:[min(r[k] for r in train),max(r[k] for r in train)] for k in features}
                    outside = [{'condition_id':r['condition_id'],'feature':k,'value':r[k],
                                'training_range':ranges[k]} for r in test for k in features
                               if not ranges[k][0]<=r[k]<=ranges[k][1]]
                    fits.append({'held_out_family':fold['held_out_family'],'target':target,'method':method,
                        'train_condition_ids':fold['train_condition_ids'],'test_condition_ids':fold['test_condition_ids'],
                        'inner_selection':trials,'fit':fitted,'training_scores':train_scores,
                        'outside_training_range':outside})
                    for r in test:
                        value = predict(fitted,r)
                        predictions.append({'condition_id':r['condition_id'],'model':r['model'],
                            'batch_size':r['batch_size'],'held_out_family':r['family'],'target':target,
                            'method':method,'actual':r[target],'predicted':value,
                            'absolute_error':abs(value-r[target])})
    return predictions,fits,metrics_for(predictions)


def load_inputs(dataset: Path, features_path: Path, previous: Path, v1_spec: Path, v2_spec: Path) -> tuple[list,dict]:
    manifest = json.loads((dataset/'manifest.json').read_text())
    v1.require(manifest['spec_sha256']==digest(v1_spec), 'V1 specification hash mismatch')
    v1.require(manifest['schema_version']=='1.0' and manifest['status']=='audited_not_fitted', 'Invalid dataset')
    for name in ('conditions.csv','runs.csv'):
        v1.require(digest(dataset/name)==manifest['output_hashes'][name], 'Dataset hash mismatch')
    features = json.loads(features_path.read_text())
    prior = json.loads(previous.read_text())
    v1.require(prior['features_sha256']==digest(features_path), 'Feature hash mismatch')
    v1.require(features['spec_sha256']==digest(v2_spec), 'V2 specification hash mismatch')
    v1.require(features['dataset_manifest_sha256']==digest(dataset/'manifest.json'), 'Feature dataset mismatch')
    v1.require(features['execution_device']=='meta' and features['numeric_inference_performed'] is False,
               'Expected saved meta-only features')
    by_model = {r['model']:r for r in features['models']}
    v1.require(len(features['models'])==len(by_model)==8 and set(by_model)==set(v1.FAMILIES),'Invalid model set')
    with (dataset/'runs.csv').open(newline='') as stream:
        for r in csv.DictReader(stream):
            v1.require(r['checkpoint_sha256']==by_model[r['model']]['checkpoint_sha256'],'Checkpoint mismatch')
    with (dataset/'conditions.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k in v1.FEATURES: r[k] = int(r[k])
        for k in v1.TARGETS: r[k] = float(r[k])
        architecture = by_model[r['model']]
        v1.require(r['parameter_count']==architecture['parameter_count'],'Parameter mismatch')
        r['conv_linear_macs_per_image'] = architecture['conv_linear_macs_per_image']
        r['activation_io_elements_per_image'] = activation_elements(architecture)
    return rows,manifest


def run(dataset: Path, features: Path, previous: Path, spec: Path, v1_spec: Path, v2_spec: Path, output: Path) -> dict:
    v1.require(not output.exists(),'Output exists; choose a fresh directory')
    spec_hash = digest(spec)
    rows,manifest = load_inputs(dataset,features,previous,v1_spec,v2_spec)
    predictions,fits,metrics = evaluate(rows,manifest['folds'])
    result = {'schema_version':'3.0','result_type':'pi_static_prediction_evaluation',
        'status':'completed','exploratory':True,'feature_sets':FEATURES,'alpha_grid':ALPHAS,
        'selection_metric':'inner equal-family MAE in original target units',
        'condition_count':24,'architecture_count':8,'outer_fold_count':5,
        'source_kind':'model_estimate','local_physical_validation':False,
        'input_hashes':{'spec':spec_hash,'v1_spec':digest(v1_spec),'v2_spec':digest(v2_spec),
            'features':digest(features),'prior_evaluation':digest(previous),
            'dataset_manifest':digest(dataset/'manifest.json')},
        'script_hashes':{n:digest(Path(__file__).with_name(n)) for n in (
            'evaluate_pi_prediction_v3.py','evaluate_pi_prediction_v2.py','evaluate_pi_prediction.py',
            'prepare_pi_prediction.py','extract_pi_static_features.py')},
        'fits':fits,'metrics':metrics,'limitations':[
            'Prior v1/v2 outcomes inspected; not a blind confirmatory test.',
            'Eight architectures and five groups; inner selection uses only four groups.',
            'Activation IO proxy is not peak memory or actual memory traffic.',
            'Energy labels are conditional software estimates, not physical ground truth.',
            'All six candidates reported; no unbiased outer-score winner selection claimed.']}
    output.mkdir(parents=True)
    for name,table in [('predictions.csv',predictions),('conditions.csv',rows)]:
        with (output/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    result['output_hashes'] = {n:digest(output/n) for n in ('predictions.csv','conditions.csv')}
    (output/'evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=Path('docs/analysis/pi5-prediction-dataset-20261005'))
    p.add_argument('--features',type=Path,default=Path('docs/analysis/pi5-static-features-20261006/features.json'))
    p.add_argument('--previous',type=Path,default=Path('docs/analysis/pi5-prediction-v2-20261006/evaluation.json'))
    p.add_argument('--spec',type=Path,default=Path('docs/PI5_PREDICTION_V3_SPEC.md'))
    p.add_argument('--v1-spec',type=Path,default=Path('docs/PI5_PREDICTION_SPEC.md'))
    p.add_argument('--v2-spec',type=Path,default=Path('docs/PI5_PREDICTION_V2_SPEC.md'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=run(**vars(args))
    print(json.dumps([r for r in result['metrics'] if r['scope']=='pooled'],indent=2))


if __name__=='__main__':
    main()
