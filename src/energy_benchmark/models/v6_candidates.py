"""Load sealed V6 timing candidates and predict from supplied static descriptors.

No fitting, inference, energy measurement or implicit dataset/target selection.
"""
import hashlib
import json
import math
from pathlib import Path
from energy_benchmark.benchmark.v6_timing import predict


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def predict_candidate(bundle_directory,dataset,target,descriptor,variant='primary'):
    base=Path(bundle_directory).resolve();index=json.loads((base/'bundle.json').read_text())
    root=Path(__file__).resolve().parents[3]
    for name,h in index['runtime_code_hashes'].items():
        if sha(root/name)!=h:raise ValueError('Runtime code differs from frozen bundle: '+name)
    if descriptor.get('rule_version')!=index['feature_rule']:raise ValueError('Static feature rule differs from frozen model')
    if dataset not in index['primary_procedures']:raise ValueError('Unknown dataset; select an explicit frozen protocol')
    if target not in index['targets']:raise ValueError('Unknown timing target')
    procedure=index['primary_procedures'][dataset] if variant=='primary' else index['variants'].get(variant)
    if procedure is None:raise ValueError('Unknown variant')
    model=next((m for m in index['models'] if m['dataset']==dataset and m['target']==target and m['procedure']==procedure),None)
    if model is None:raise ValueError('Requested reference is unavailable for this protocol')
    path=(base/model['path']).resolve()
    if not path.is_relative_to(base) or sha(path)!=model['sha256']:raise ValueError('Frozen model content differs')
    state=json.loads(path.read_text());features=dict(descriptor['features']);batch=features.get('batch_size')
    if type(batch) is not int or batch not in index['allowed_batches'][dataset]:raise ValueError('Batch outside frozen protocol')
    features.update(batch_is_2=int(batch==2),batch_is_4=int(batch==4))
    for k in state['columns']:
        value=features.get(k)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):raise ValueError('Missing or invalid static feature: '+k)
    result=predict(state,[dict(features=features)])
    return dict(bundle_version=index['version'],dataset=dataset,target=target,unit='ms/image',procedure=procedure,
        preset=state['candidate']['id'],batch_size=batch,predicted_ms_per_image=result['values'][0],
        range_violations=result['range_violations'][0],status='exploratory_candidate_not_prospectively_validated',
        model_sha256=model['sha256'],checkpoint_sha256=descriptor.get('checkpoint_sha256'),
        limitation='Static descriptor prediction for the selected frozen setup; no guarantee outside observed feature support')
