"""Read-only checkpoint/record audit on meta storage; no forward pass or downloads."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

MODELS=('densenet121','regnet_y_400mf','squeezenet1_1')
WEIGHTS={'densenet121':'IMAGENET1K_V1','regnet_y_400mf':'IMAGENET1K_V2','squeezenet1_1':'IMAGENET1K_V1'}

def digest(path: Path) -> str:
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def require(ok: bool, reason: str) -> None:
    if not ok:raise ValueError(reason)

def audit(root: Path, preparation: Path, manifest_path: Path, output: Path) -> dict:
    require(not output.exists(),'Preserve previous audits; choose absent output')
    import torch
    import torchvision
    plan=json.loads(preparation.read_text());manifest=json.loads(manifest_path.read_text())
    split_path=root/'split_seed_42.json'
    require(digest(split_path)==plan['split_sha256']==manifest['split_sha256'],'Split hash mismatch')
    split=json.loads(split_path.read_text());classes=split['classes']
    expected_classes=[name for name,index in sorted(manifest['class_to_index'].items(),key=lambda x:x[1])]
    require(classes==expected_classes,'Class mapping mismatch')
    require([len(split[k]) for k in ('train','val','test')]==[18900,4050,4050],'Split sizes mismatch')
    with (root/'results_summary.csv').open(newline='') as stream:
        summary=list(csv.DictReader(stream))
    require(len(summary)==3 and {x['model'] for x in summary}==set(MODELS),'Unexpected/duplicate summary models')
    sources={str(p):digest(p) for p in (preparation,manifest_path,split_path,root/'results_summary.csv',Path(__file__))}
    records=[]
    for name in MODELS:
        folder=root/name;path=folder/'best_checkpoint.pt'
        require(all((folder/p).is_file() for p in ('best_checkpoint.pt','completed.json','training_history.csv','classification_report.json','confusion_matrix.png')),'Incomplete model folder: '+name)
        for p in folder.iterdir():
            if p.is_file():sources[str(p)]=digest(p)
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint=torch.load(path,map_location='meta',weights_only=True,mmap=True)
        require(checkpoint['model_name']==name and checkpoint['num_classes']==10,'Checkpoint identity mismatch')
        require(checkpoint['class_names']==classes and checkpoint['image_size']==224,'Checkpoint class/shape mismatch')
        require(checkpoint['seed']==42 and checkpoint['split_file']=='split_seed_42.json','Checkpoint seed/split mismatch')
        require(checkpoint['split_sha256']==plan['split_sha256'] and
                checkpoint['dataset_enumeration_sha256']==plan['enumeration_sha256'],'Checkpoint data provenance mismatch')
        require(checkpoint['initial_weights']==WEIGHTS[name] and
                checkpoint['training_protocol_id']=='eurosat-unseen-families-v1','Training provenance mismatch')
        require(checkpoint['imagenet_mean']==[.485,.456,.406] and checkpoint['imagenet_std']==[.229,.224,.225],'Normalization mismatch')
        # RegNet's builder computes a tiny architecture-width list using tolist(),
        # which cannot execute on meta. Derive only that list on CPU; all model
        # parameters remain meta, with no numerical forward or weight allocation.
        if name=='regnet_y_400mf':
            from torchvision.models.regnet import BlockParams, RegNet
            block=BlockParams.from_init_params(depth=16,w_0=48,w_a=27.89,w_m=2.09,group_width=8,se_ratio=.25)
            with torch.device('meta'):model=RegNet(block,num_classes=10)
        else:
            with torch.device('meta'):
                model=torchvision.models.get_model(name,weights=None,num_classes=10)
        state=checkpoint['state_dict'];expected=model.state_dict()
        require(set(state)==set(expected),'State keys mismatch: '+name)
        require(all(state[k].device.type=='meta' and state[k].shape==expected[k].shape and state[k].dtype==expected[k].dtype for k in state),'State shape/dtype mismatch: '+name)
        params=sum(p.numel() for p in model.parameters())
        completed=json.loads((folder/'completed.json').read_text())
        report=json.loads((folder/'classification_report.json').read_text())
        with (folder/'training_history.csv').open(newline='') as stream:history=list(csv.DictReader(stream))
        require(completed['model']==name and completed['total_params']==params,'Completed identity/count mismatch')
        listed=next(x for x in summary if x['model']==name)
        require(int(listed['total_params'])==params,'Summary parameter mismatch')
        for key in ('test_accuracy','test_macro_f1','best_val_macro_f1'):
            value=float(checkpoint[key])
            require(math.isfinite(value) and 0<=value<=1,'Invalid metric')
            require(math.isclose(value,float(completed[key]),abs_tol=1e-12,rel_tol=0) and
                    math.isclose(value,float(listed[key]),abs_tol=1e-12,rel_tol=0),'Metric record mismatch')
        require(math.isclose(report['accuracy'],checkpoint['test_accuracy'],abs_tol=1e-12,rel_tol=0) and
                math.isclose(report['macro avg']['f1-score'],checkpoint['test_macro_f1'],abs_tol=1e-12,rel_tol=0),'Classification report mismatch')
        supports={c:sum(s['split']=='test' and s['class_name']==c for s in manifest['samples']) for c in classes}
        require(all(report[c]['support']==supports[c] for c in classes) and report['macro avg']['support']==4050,'Test class support mismatch')
        head=[x for x in history if x['phase']=='head'];full=[x for x in history if x['phase']=='full']
        require(len(head)==1 and 1<=len(full)<=8 and len(history)==len(head)+len(full),'Training phase count mismatch')
        require(math.isclose(max(float(x['val_macro_f1']) for x in history),checkpoint['best_val_macro_f1'],abs_tol=1e-12,rel_tol=0),'Validation selection mismatch')
        records.append({'model':name,'checkpoint_path':str(path),'checkpoint_sha256':sources[str(path)],
          'parameter_count':params,'colab_test_accuracy':checkpoint['test_accuracy'],
          'colab_test_macro_f1':checkpoint['test_macro_f1'],'best_val_macro_f1':checkpoint['best_val_macro_f1'],
          'head_epochs_completed':len(head),'full_epochs_completed':len(full),
          'training_torch_version':str(checkpoint['torch_version']),
          'training_torchvision_version':str(checkpoint['torchvision_version']),
          'initial_weights':checkpoint['initial_weights'],'state_keys_shapes_dtypes_verified':True,
          'local_pi_accuracy':None,'numeric_tensor_contents_verified':False})
    result={'schema_version':'1.0','result_type':'unseen_checkpoint_metadata_audit','status':'verified_metadata',
      'models':records,'source_hashes':sources,'local_runtime':{'torch':str(torch.__version__),'torchvision':torchvision.__version__},
      'qualifications':['Restricted weights_only loading with meta storage, no inference or numeric storage scan.',
       'Metrics are supplied Colab results, not new local Pi accuracy.',
       'Local dataset pixel content was not reread; matching split/enumeration is not pixel validation.',
       'Stored history/metadata consistency does not independently prove every training setting was executed.',
       'Benchmark/model allowlists and frozen V3 remain unchanged; final predictor lock still pending.']}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('artifacts/eurosat_thesis_unseen_models'))
    p.add_argument('--preparation',type=Path,default=Path('docs/analysis/pi5-unseen-preparation-20261012/provenance.json'))
    p.add_argument('--manifest',type=Path,default=Path('artifacts/data-manifests/20260921T110537572387_colab_bound_manifest_ad8f873ad29140aea89ae103b4bb4114.json'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=audit(a.root,a.preparation,a.manifest,a.output)
    print(json.dumps({'status':r['status'],'models':r['models']},indent=2))
