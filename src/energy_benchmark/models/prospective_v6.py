"""Six sealed timm CNNs; strict reconstruction without model topology changes.

The historical model registry and inference engine are left unchanged.
"""
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[3]
PREDICTIONS = Path('artifacts/analysis/v6-prospective-preparation-v1-20261104')
NOTEBOOK = Path('artifacts/analysis/v6-notebook-source-audit-v1-20261104')
DEPENDENCIES = Path('artifacts/preparation/v6-prospective-deps-v1-20261104')
PREDICTION_SEAL = '1906e9200aa3699e49aa502d97b9a925abb71ae5f196efb937b22c00429a3c00'
NOTEBOOK_SEAL = 'f048aecd8dca3b94502ba78b4aff64d6322975cdc1be92de5caad507be85b2b7'
NAMES = ('ghostnet_100', 'repvgg_a0', 'convmixer_1024_20_ks9_p14',
         'xception41', 'res2net50_26w_4s', 'mobileone_s0')
BUILDER = {'pretrained': False, 'num_classes': 10, 'in_chans': 3}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def verify_seal(root, relative, expected):
    base = (root / relative).resolve()
    require(digest(base / 'seal.json') == expected, 'Accepted evidence seal changed')
    seal = read(base / 'seal.json')
    actual = {str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}
    require(actual == set(seal['files']) | {'seal.json'}, 'Sealed file inventory differs')
    for name, h in seal['files'].items():
        path = (base / name).resolve()
        require(path.is_relative_to(base) and digest(path) == h, 'Sealed evidence changed: ' + name)
    return seal


def identities(root=ROOT, *, verify=True):
    root = Path(root).resolve()
    if verify:
        verify_seal(root, PREDICTIONS, PREDICTION_SEAL)
        verify_seal(root, NOTEBOOK, NOTEBOOK_SEAL)
    rows = read(root / PREDICTIONS / 'model-identities.json')['models']
    require(tuple(r['model'] for r in rows) == NAMES, 'Six-model identities/order differ')
    return {r['model']: r for r in rows}


def timm_library(root=ROOT):
    """Use precisely the sealed staged library; never install/download implicitly."""
    root = Path(root).resolve()
    source = read(root / PREDICTIONS / 'registration.json')['timm_source_hashes']
    for name, h in source.items():
        require(digest(root / name) == h, 'Pinned timm source changed: ' + name)
    base = (root / DEPENDENCIES).resolve()
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))
    timm = importlib.import_module('timm')
    require(timm.__version__ == '1.0.30' and Path(timm.__file__).resolve().is_relative_to(base),
            'Use the exact staged timm1.0.30; restart a process that imported another version')
    return timm


def topology(model):
    """Recreate the sealed module/config/state-shape ledger, not a fused graph."""
    def literal(value):
        if isinstance(value, (tuple, list)):
            return [literal(x) for x in value]
        if isinstance(value, dict):
            return {str(k): literal(v) for k,v in value.items()}
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)
    fields = ('in_channels','out_channels','groups','kernel_size','stride','padding','dilation',
              'padding_mode','in_features','out_features','normalized_shape','eps','num_features',
              'output_size','ceil_mode','count_include_pad','inplace','approximate','p')
    rows=[]
    for name, module in model.named_modules():
        config={k:literal(getattr(module,k)) for k in fields if hasattr(module,k)}
        if hasattr(module,'bias'):
            config['bias']=module.bias is not None
        rows.append({'name':name,'type':type(module).__module__+'.'+type(module).__qualname__,
                     'config':config,'direct_parameters':{
                         k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in module.named_parameters(recurse=False)}})
    return rows


def reconstruct(data, record, *, device, library):
    """Device meta is solely for static verification; CPU/CUDA is future runtime."""
    import torch
    require(device in ('meta','cpu','cuda'), 'Only meta/cpu/cuda are supported')
    require(data['model_name'] == record['model'] and data['timm_model_id'] == record['timm_id'], 'Checkpoint identity differs')
    require(data['model_builder_kwargs'] == BUILDER and data['timm_version'] == '1.0.30', 'Builder contract differs')
    require(data['training_contract_sha256'] == record['training_contract_sha256'], 'Training contract differs')
    require(data['training_config']['model_specifications'][record['model']] == data['model_specification'], 'Specification differs')
    require(data['num_classes'] == 10 and data['image_size'] == 224
            and data['imagenet_mean'] == [0.485,0.456,0.406] and data['imagenet_std'] == [0.229,0.224,0.225],
            'Class/input/normalization contract differs')
    require(data['class_names'] == data['training_config']['class_names'], 'Class order differs')
    if device == 'cuda':
        require(torch.cuda.is_available(), 'CUDA requested but unavailable; no CPU fallback')
    with torch.device('meta'):
        model=library.create_model(record['timm_id'], **BUILDER)
    expected=model.state_dict();state=data['state_dict']
    require(set(state)==set(expected), 'State keys differ from original training topology')
    require(all(isinstance(state[k],torch.Tensor) and state[k].shape==expected[k].shape
                and state[k].dtype==expected[k].dtype for k in expected), 'State shapes/dtypes differ')
    require(topology(model)==record['topology'], 'Model topology/config differs from sealed blueprint')
    model.load_state_dict(state, strict=True, assign=True)
    require(sum(p.numel() for p in model.parameters())==record['parameter_count'], 'Parameter count differs')
    if device != 'meta':
        require(all(t.device.type!='meta' for t in (*model.parameters(),*model.buffers())),
                'Unrestored meta buffer/parameter; do not invent a replacement')
        model.to(device)
    return model.eval()


def load_checkpoint(path, *, device='cpu', root=ROOT):
    import torch
    from energy_benchmark.models.checkpoint import LoadedCheckpoint
    root=Path(root).resolve();path=Path(path).resolve()
    rows=identities(root)
    matches=[r for r in rows.values() if path==(root/r['checkpoint_path']).resolve()]
    require(len(matches)==1, 'Checkpoint is outside the six sealed identities')
    record=matches[0];library=timm_library(root)
    with path.open('rb') as stream:
        h=hashlib.file_digest(stream,'sha256').hexdigest()
        require(h==record['checkpoint_sha256'], 'Checkpoint bytes differ from frozen forecast')
        stream.seek(0)
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            data=torch.load(stream,map_location='meta' if device=='meta' else 'cpu',weights_only=True)
    model=reconstruct(data,record,device=device,library=library)
    metadata={k:v for k,v in data.items() if k!='state_dict'}
    for k in ('torch_version','torchvision_version'):
        if k in metadata:metadata[k]=str(metadata[k])
    metadata['parameter_count']=record['parameter_count']
    return LoadedCheckpoint(model,metadata,h,device)


def real_data_adapter(loader=load_checkpoint):
    """Bind only the loader in a private globals copy of the unchanged old loop.

    No monkeypatch of the historical module or copy/edit of its timing code.
    The adapter shares exactly its original code object/defaults/closure.
    """
    from energy_benchmark.benchmark.real_data import run_real_data
    function=FunctionType(run_real_data.__code__,{**run_real_data.__globals__,'load_checkpoint':loader},
                          run_real_data.__name__,run_real_data.__defaults__,run_real_data.__closure__)
    function.__kwdefaults__=dict(run_real_data.__kwdefaults__ or {})
    return function
