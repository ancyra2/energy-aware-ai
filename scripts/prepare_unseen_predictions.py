"""Lock old-data-only V3 deployment fits, then predict new meta-only architectures."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path

import evaluate_pi_prediction_v3 as v3
from extract_pi_static_features import digest, count_meta, validate_state

FEATURES=v3.FEATURES['compute_tensor']
NAMES=('densenet121','regnet_y_400mf','squeezenet1_1')
FAMILIES={'densenet121':'densenet','regnet_y_400mf':'regnet','squeezenet1_1':'squeezenet'}
FREEZE=Path('docs/analysis/pi5-prediction-utility-20261006/freeze.json')
EVALUATION=Path('docs/analysis/pi5-prediction-v3-20261006/evaluation.json')
SPEC=Path('docs/PI5_FINAL_PREDICTOR_LOCK_SPEC.md')
require=v3.v1.require


def verify_hashes(hashes: dict) -> None:
    for path,checksum in hashes.items():require(digest(Path(path))==checksum,'Source changed: '+path)


def old_sources() -> dict:
    frozen=json.loads(FREEZE.read_text());hashes={str(FREEZE):digest(FREEZE),**frozen['files']}
    verify_hashes(hashes)
    evaluation=json.loads(EVALUATION.read_text())
    for name,checksum in evaluation['script_hashes'].items():
        path=Path('scripts')/name;require(digest(path)==checksum,'Dependency changed: '+name);hashes[str(path)]=checksum
    manifestpath=Path('docs/analysis/pi5-prediction-dataset-20261005/manifest.json')
    manifest=json.loads(manifestpath.read_text());verify_hashes(manifest['source_hashes'])
    hashes[str(manifestpath)]=digest(manifestpath)
    for name,checksum in manifest['output_hashes'].items():
        path=manifestpath.parent/name;require(digest(path)==checksum,'Old dataset changed');hashes[str(path)]=checksum
    hashes.update(manifest['source_hashes'])
    for path in (SPEC,Path(__file__)):hashes[str(path)]=digest(path)
    return hashes


def fit_original_rows(rows: list[dict]) -> dict:
    require(len(rows)==24 and len({r['condition_id'] for r in rows})==24,'Expected 24 unique conditions')
    require({r['model'] for r in rows}==set(v3.v1.FAMILIES),'Only original models may train')
    for r in rows:
        require(r['family']==v3.v1.FAMILIES[r['model']],'Original family mismatch')
        require(r['batch_size'] in (1,2,4) and r['condition_id']==f"{r['model']}:b{r['batch_size']}", 'Condition mismatch')
    require(len({(r['model'],r['batch_size']) for r in rows})==24,'Duplicate original model/batch')
    fits={}
    for target in v3.v1.TARGETS:
        alpha,trials=v3.tune(rows,FEATURES,target,'original')
        fits[target]={'fit':v3.fit(rows,FEATURES,target,'original',alpha),'selection_trials':trials}
    return fits


def lock(output: Path) -> dict:
    require(not output.exists(),'Preserve existing predictor lock')
    sources=old_sources()
    path=Path('docs/analysis/pi5-prediction-v3-20261006/conditions.csv')
    with path.open(newline='') as stream:rows=list(csv.DictReader(stream))
    for r in rows:
        for key in ('parameter_count','batch_size',*FEATURES):r[key]=int(r[key])
        for key in v3.v1.TARGETS:r[key]=float(r[key])
    result={'schema_version':'1.0','result_type':'pi_final_training_only_predictor','status':'locked',
       'created_at_utc':datetime.now(timezone.utc).isoformat(),'method':'compute_tensor_original',
       'training_condition_ids':[r['condition_id'] for r in rows],
       'training_model_names':sorted({r['model'] for r in rows}),
       'alpha_grid':list(v3.ALPHAS),'selection_rule':'LOFO on five original families, equal-family MAE, exact ties larger alpha',
       'feature_ranges':{key:[min(r[key] for r in rows),max(r[key] for r in rows)] for key in FEATURES},
       'targets':fit_original_rows(rows),'source_hashes':sources,'local_physical_validation':False,
       'notes':['Final fit on original 24 conditions; not historical outer-fit performance.',
         'No new checkpoint, accuracy or measured target is read by lock command.',
         'New-family labels may never enter this fit or alpha selection.']}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return result


def predict_rows(locked: dict, records: list[dict]) -> list[dict]:
    require(len(records)==3 and {r['model'] for r in records}==set(NAMES),'Expected three new models')
    rows=[]
    for r in records:
        for batch in (1,2,4):
            feature_row={**r,'batch_size':batch}
            outside={key:{'value':feature_row[key],'training_range':bounds}
                     for key,bounds in locked['feature_ranges'].items() if not bounds[0]<=feature_row[key]<=bounds[1]}
            for target in v3.v1.TARGETS:
                value=v3.predict(locked['targets'][target]['fit'],feature_row)
                rows.append({'condition_id':f"{r['model']}:b{batch}",'model':r['model'],
                  'family':FAMILIES[r['model']],'batch_size':batch,'target':target,'predicted':value,
                  'unit':'J/image (conditional software estimate)' if target.startswith('estimated') else 'ms/image (pipeline wall)',
                  'actual':None,'nonpositive_prediction':value<=0,'outside_training_range':outside,
                  'checkpoint_sha256':r['checkpoint_sha256']})
    return rows


def predict(lockpath: Path, lock_sha256: str, auditpath: Path, output: Path) -> dict:
    require(not output.exists(),'Preserve prospective predictions')
    require(digest(lockpath)==lock_sha256,'Predictor lock hash mismatch')
    locked=json.loads(lockpath.read_text());verify_hashes(locked['source_hashes'])
    audit=json.loads(auditpath.read_text());verify_hashes(audit['source_hashes'])
    require(locked['status']=='locked' and locked['method']=='compute_tensor_original','Invalid predictor lock')
    require(audit['status']=='verified_metadata','Checkpoint audit incomplete')
    import torch
    import torchvision
    records=[];sources={str(lockpath):lock_sha256,str(auditpath):digest(auditpath)}
    for entry in audit['models']:
        name=entry['model'];require(name in NAMES,'Unexpected checkpoint')
        path=Path(entry['checkpoint_path']);require(digest(path)==entry['checkpoint_sha256'],'Checkpoint changed')
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint=torch.load(path,map_location='meta',weights_only=True,mmap=True)
        require(checkpoint['model_name']==name and checkpoint['num_classes']==10 and checkpoint['image_size']==224,'Checkpoint mismatch')
        if name=='regnet_y_400mf':
            from torchvision.models.regnet import BlockParams,RegNet
            params=BlockParams.from_init_params(depth=16,w_0=48,w_a=27.89,w_m=2.09,group_width=8,se_ratio=.25)
            with torch.device('meta'):model=RegNet(params,num_classes=10)
        else:
            with torch.device('meta'):model=torchvision.models.get_model(name,weights=None,num_classes=10)
        validate_state(model,checkpoint['state_dict'])
        parameters=sum(p.numel() for p in model.parameters());require(parameters==entry['parameter_count'],'Parameter mismatch')
        record={'model':name,'checkpoint_sha256':entry['checkpoint_sha256'],'parameter_count':parameters,
          'input_shape':[1,3,224,224],**count_meta(model,(1,3,224,224))}
        require(record['output_shape']==[1,10],'Classifier output mismatch')
        record['activation_io_elements_per_image']=v3.activation_elements(record)
        records.append(record)
        for source in (path,Path(inspect.getfile(type(model)))):sources[str(source)]=digest(source)
    predictions=predict_rows(locked,records)
    result={'schema_version':'1.0','result_type':'prospective_unseen_architecture_predictions',
      'created_at_utc':datetime.now(timezone.utc).isoformat(),'status':'predicted_before_pi_cost_collection',
      'predictor_lock_sha256':lock_sha256,'source_hashes':sources,'method':locked['method'],
      'torch_version':str(torch.__version__),'torchvision_version':torchvision.__version__,
      'execution_device':'meta','numeric_cnn_inference_performed':False,'models':records,
      'predictions':predictions,'local_physical_validation':False,
      'qualifications':['Actual targets unavailable; predictions are not measurements.',
        'Pooling, concatenation and other non-Conv2d/Linear operations stay excluded.',
        'Nonpositive predictions are retained, not clipped; no new-data fitting.']}
    output.mkdir(parents=True)
    for name,rows in [('predictions.csv',predictions),('features.csv',[{k:r[k] for k in
        ('model','checkpoint_sha256','parameter_count','conv_linear_macs_per_image','activation_io_elements_per_image')} for r in records])]:
        with (output/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
            writer.writerows({k:json.dumps(v) if isinstance(v,dict) else v for k,v in r.items()} for r in rows)
    result['output_hashes']={name:digest(output/name) for name in ('predictions.csv','features.csv')}
    (output/'predictions.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('lock');a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('predict');a.add_argument('--lock',type=Path,required=True);a.add_argument('--lock-sha256',required=True)
    a.add_argument('--audit',type=Path,default=Path('docs/analysis/pi5-unseen-checkpoints-20261012/audit.json'))
    a.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.command=='lock':
        r=lock(args.output);print(json.dumps({'lock_file':str(args.output),'sha256':digest(args.output),
         'selected_alphas':{t:v['fit']['alpha'] for t,v in r['targets'].items()}},indent=2))
    else:
        r=predict(args.lock,args.lock_sha256,args.audit,args.output)
        print(json.dumps({'predictions':len(r['predictions']),
         'nonpositive':sum(x['nonpositive_prediction'] for x in r['predictions'])},indent=2))
