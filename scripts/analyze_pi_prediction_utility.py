"""Read-only analysis of frozen predictions, selection utility and pipeline scope."""
from __future__ import annotations
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import statistics

from extract_pi_static_features import digest
from prepare_pi_prediction import FAMILIES, TARGETS, require
from evaluate_pi_prediction import scores

METHODS=('log_ridge_alpha1','compute_tensor_original')


def read_csv(path: Path) -> list[dict]:
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def average_ranks(values: list[float]) -> list[float]:
    ranks=[0.0]*len(values)
    ordered=sorted(range(len(values)),key=values.__getitem__)
    for _,indices in itertools.groupby(ordered,key=values.__getitem__):
        group=list(indices)
        positions=[ordered.index(i)+1 for i in group]
        rank=statistics.mean(positions)
        for i in group:ranks[i]=rank
    return ranks


def rank_correlation(a: list[float], b: list[float]) -> float | None:
    a,b=average_ranks(a),average_ranks(b)
    ma,mb=statistics.mean(a),statistics.mean(b)
    denom=math.sqrt(sum((x-ma)**2 for x in a)*sum((x-mb)**2 for x in b))
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/denom if denom else None


def choice(rows: list[dict]) -> dict:
    require(len(rows)>1,'Choice needs at least two candidates')
    require(all(math.isfinite(r['predicted']) and math.isfinite(r['actual']) and r['actual']>0 for r in rows),'Invalid costs')
    best=min(r['actual'] for r in rows);minimum=min(r['predicted'] for r in rows)
    selected=min((r for r in rows if r['predicted']==minimum),key=lambda r:r['condition_id'])
    pairs={'concordant':0,'discordant':0,'predicted_tie_only':0,'actual_tie_only':0,'both_tied':0}
    for a,b in itertools.combinations(rows,2):
        x=a['actual']-b['actual'];y=a['predicted']-b['predicted']
        key=('both_tied' if x==y==0 else 'predicted_tie_only' if y==0 else
             'actual_tie_only' if x==0 else 'concordant' if x*y>0 else 'discordant')
        pairs[key]+=1
    return {'candidate_count':len(rows),'predicted_choice':selected['condition_id'],
        'predicted_minimum_ties':sorted(r['condition_id'] for r in rows if r['predicted']==minimum),
        'observed_minimum_ties':sorted(r['condition_id'] for r in rows if r['actual']==best),
        'observed_minimum_cost':best,'observed_cost_of_choice':selected['actual'],
        'excess_cost':selected['actual']-best,'excess_percentage':100*(selected['actual']/best-1),
        'choice_is_observed_minimum':selected['actual']==best,
        'spearman':rank_correlation([r['actual'] for r in rows],[r['predicted'] for r in rows]),
        'pair_ordering':pairs}


def component_row(stats: dict, identity: dict) -> dict:
    n=stats['measured_images'];wall=stats['wall_clock_measured_duration_s']
    forward=stats['summed_inference_duration_s'];prep=stats['preparation_duration_s'];transfer=stats['transfer_duration_s']
    require(n>0 and all(math.isfinite(v) and v>=0 for v in (wall,forward,prep,transfer)) and wall>0,'Invalid timing')
    residual=wall-forward-prep-transfer
    require(residual>=-1e-8,'Timing components exceed wall')
    require(math.isclose(stats['overhead_duration_s'],wall-forward,abs_tol=1e-8),'Overhead mismatch')
    return {**identity,'pipeline_ms_per_image':1000*wall/n,'forward_ms_per_image':1000*forward/n,
        'preparation_ms_per_image':1000*prep/n,'transfer_ms_per_image':1000*transfer/n,
        'residual_loop_ms_per_image':1000*residual/n,'nonforward_ms_per_image':1000*(wall-forward)/n,
        'nonforward_percentage':100*(wall-forward)/wall}


def analyze(predictions: list[dict]) -> tuple[list,list]:
    decisions=[];errors=[]
    for target in TARGETS:
        for method in METHODS:
            subset=[r for r in predictions if r['target']==target and r['method']==method]
            require(len(subset)==24 and {r['condition_id'] for r in subset}=={f'{m}:b{b}' for m in FAMILIES for b in (1,2,4)},'Expected 24 conditions')
            sets=[('within_model_batch',model,[r for r in subset if r['model']==model],True) for model in FAMILIES]
            for family in dict.fromkeys(FAMILIES.values()):
                for batch in (1,2,4):
                    group=[r for r in subset if r['held_out_family']==family and r['batch_size']==batch]
                    if len(group)>1:sets.append(('within_family_model',f'{family}:b{batch}',group,True))
            sets += [('crossfit_fixed_batch',str(b),[r for r in subset if r['batch_size']==b],False) for b in (1,2,4)]
            sets += [('crossfit_global','all',subset,False)]
            for kind,key,group,same in sets:
                if same:require(len({r['held_out_family'] for r in group})==1,'Mixed fit choice')
                decisions.append({'target':target,'method':method,'choice_type':kind,'group':key,
                                  'same_outer_fit':same,**choice(group)})
            groups=[('family',f,[r for r in subset if r['held_out_family']==f]) for f in dict.fromkeys(FAMILIES.values())]
            groups += [('batch',str(b),[r for r in subset if r['batch_size']==b]) for b in (1,2,4)]
            groups += [('family_batch',f'{f}:b{b}',[r for r in subset if r['held_out_family']==f and r['batch_size']==b]) for f in dict.fromkeys(FAMILIES.values()) for b in (1,2,4)]
            for kind,key,group in groups:
                errors.append({'target':target,'method':method,'scope':kind,'group':key,**scores(group),
                    'mean_signed_error':statistics.mean(r['predicted']-r['actual'] for r in group),
                    'max_absolute_error':max(abs(r['predicted']-r['actual']) for r in group)})
    return decisions,errors


def run(dataset: Path, evaluation: Path, plan: Path, output: Path) -> dict:
    require(not output.exists(),'Output exists')
    manifest=json.loads((dataset/'manifest.json').read_text());ev=json.loads((evaluation/'evaluation.json').read_text())
    require(ev['schema_version']=='3.0','Expected frozen v3')
    require(ev['input_hashes']['dataset_manifest']==digest(dataset/'manifest.json'),'Dataset manifest changed')
    for name in ('runs.csv','conditions.csv'):require(digest(dataset/name)==manifest['output_hashes'][name],'Dataset hash mismatch')
    for name,sha in ev['output_hashes'].items():require(digest(evaluation/name)==sha,'Evaluation output changed')
    # Verify the complete raw source set, including estimator records, without modifying it.
    for path,sha in manifest['source_hashes'].items():require(digest(Path(path))==sha,'Raw source changed: '+path)
    predictions=read_csv(evaluation/'predictions.csv')
    conditions={r['condition_id']:r for r in read_csv(dataset/'conditions.csv')}
    for r in predictions:
        r['batch_size']=int(r['batch_size'])
        for k in ('actual','predicted','absolute_error'):r[k]=float(r[k])
        require(r['held_out_family']==FAMILIES[r['model']],'Family mismatch')
        require(math.isclose(r['actual'],float(conditions[r['condition_id']][r['target']]),rel_tol=1e-12),'Target mismatch')
    decisions,errors=analyze(predictions)
    components=[]
    for row in read_csv(dataset/'runs.csv'):
        raw=json.loads(Path(row['inference_file']).read_text())
        require(raw['run_id']==row['inference_run_id'],'Run identity mismatch')
        comp=component_row(raw['statistics'],{k:row[k] for k in ('condition_id','model','family','batch_size','run_id','repeat_index')})
        require(math.isclose(comp['pipeline_ms_per_image'],float(row['pipeline_ms_per_image']),rel_tol=1e-12),'Pipeline target mismatch')
        components.append(comp)
    require(len(components)==72 and len({r['run_id'] for r in components})==72,'Expected 72 unique runs')
    totals=[]
    fields=[k for k in components[0] if k.endswith('_ms_per_image')]
    for cid,condition in conditions.items():
        reps=[r for r in components if r['condition_id']==cid];require(len(reps)==3,'Expected three repeats')
        means={k:statistics.mean(r[k] for r in reps) for k in fields}
        totals.append({'condition_id':cid,'model':condition['model'],'batch_size':int(condition['batch_size']),**means,
            'pipeline_ms_sample_sd':statistics.stdev(r['pipeline_ms_per_image'] for r in reps),
            'forward_ms_sample_sd':statistics.stdev(r['forward_ms_per_image'] for r in reps),
            'nonforward_share_of_mean_wall_percentage':100*means['nonforward_ms_per_image']/means['pipeline_ms_per_image'],
            'v3_time_absolute_error':next(r['absolute_error'] for r in predictions if r['condition_id']==cid and r['method']=='compute_tensor_original' and r['target']=='pipeline_ms_per_image')})
    result={'schema_version':'1.0','result_type':'frozen_pi_prediction_utility','status':'completed',
        'source_kind':'model_estimate','local_physical_validation':False,
        'source_hash_count_verified':len(manifest['source_hashes']),
        'frozen_v3_sha256':digest(evaluation/'evaluation.json'),'plan_sha256':digest(plan),
        'dataset_manifest_sha256':digest(dataset/'manifest.json'),'script_sha256':digest(Path(__file__)),
        'decisions':decisions,'errors':errors,'pipeline_conditions':totals,
        'limitations':['Descriptive after v3 selection; no independent test.',
            'Across-family rankings combine different fitted regressors; not a deployed selector evaluation.',
            'Cost-only comparison; no accuracy constraint or application error tolerance.',
            'Repeat variation does not establish statistically distinct optima.',
            'Pipeline components are time only; no per-component energy allocation.']}
    output.mkdir(parents=True)
    for name,table in [('pipeline_runs.csv',components),('pipeline_conditions.csv',totals),('errors.csv',errors)]:
        with (output/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    result['output_hashes']={n:digest(output/n) for n in ('pipeline_runs.csv','pipeline_conditions.csv','errors.csv')}
    (output/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=Path('docs/analysis/pi5-prediction-dataset-20261005'))
    p.add_argument('--evaluation',type=Path,default=Path('docs/analysis/pi5-prediction-v3-20261006'))
    p.add_argument('--plan',type=Path,default=Path('docs/analysis/pi5-prediction-utility-20261006/PLAN.md'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=run(**vars(args))
    print(json.dumps({'status':result['status'],'source_hash_count_verified':result['source_hash_count_verified']}))


if __name__=='__main__':main()
