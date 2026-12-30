"""Pure saved-metadata coverage adapter; no framework or target imports."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import importlib.util, math, sys

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from prospective_v6_input_adapter_v2 import bind
from energy_benchmark.models import static_v4 as v4,static_v6 as v6

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
original=load('static_coverage_frozen_v8',ROOT/'research/v8-operator-aware-v1-20261105/extract.py')
EXTRA=frozenset({'interpolation','division'})
legacy_summary=bind(v4.summarize_graph,EXCLUDED_CATEGORIES=v4.EXCLUDED_CATEGORIES|EXTRA)
legacy_architecture=bind(v6.architecture_features,summarize_graph=legacy_summary)
legacy_derive=bind(original.derive,summarize_graph=legacy_summary,architecture_features=legacy_architecture)

def require(x,msg):
    if not x:raise ValueError(msg)
def single(node):
    require(len(node['inputs'])==1 and len(node['inputs'][0]['tensors'])==1 and node['inputs'][0]['parameter_or_constant'] is False,'Expected one nonconstant tensor input')
    x=node['inputs'][0]['tensors'][0]
    require(x['dtype']=='torch.float32' and all(y['dtype']=='torch.float32' for y in node['outputs']),'Expected FP32 tensors')
    return x
def same_shape(node):
    x=single(node);require(len(node['outputs'])==1 and node['outputs'][0]['shape']==x['shape'],'Shape-preserving tensor operation required');return x

def resolve(graph):
    g=deepcopy(graph);changes=[]
    for n in g['nodes']:
        if n['category']!='unclassified' or not n['outputs']:continue
        kind=n['graph_kind'];module=n.get('concrete_module_type');target=n['target'];new=None;unavailable=[]
        if kind=='call_module' and module=='torch.nn.modules.upsampling.Upsample' and n['module_type']=='Upsample':
            x=single(n);require(len(n['outputs'])==1,'Single interpolation output required');y=n['outputs'][0]
            require(len(x['shape'])==len(y['shape'])==4 and x['shape'][:2]==y['shape'][:2] and x['shape'][0]==1 and all(a<=b for a,b in zip(x['shape'][2:],y['shape'][2:])),'Invalid batch-one NCHW upsampling shape')
            new='interpolation';unavailable=['mode','align_corners','recompute_scale_factor','internal_kernel_or_traffic']
        elif kind=='call_module' and module=='torch.nn.modules.batchnorm.BatchNorm1d' and n['module_type']=='BatchNorm1d':
            x=same_shape(n);cfg=n['module_config'];eps=cfg.get('eps')
            require(len(x['shape']) in (2,3) and x['shape'][0]==1 and cfg.get('num_features')==x['shape'][1] and type(eps) in (int,float) and math.isfinite(eps) and eps>0,'Invalid BatchNorm1d shape/config')
            new='normalization'
        elif kind=='call_module' and module=='torch.nn.modules.activation.LeakyReLU' and n['module_type']=='LeakyReLU':
            same_shape(n);new='activation'
            if 'negative_slope' not in n['module_config']:unavailable=['negative_slope']
        elif kind=='call_function' and target=='_operator.truediv' and n['module_type'] is None and module is None:
            same_shape(n);args=n['args']
            require(len(args)==2 and args[0]=={'node':n['inputs'][0]['node']} and type(args[1]) in (int,float) and math.isfinite(args[1]) and args[1]!=0 and not n['kwargs'],'Only tensor/literal-nonzero-scalar true division supported')
            new='division'
        elif kind=='call_method' and target=='split' and n['module_type'] is None and module is None:
            x=single(n);args=n['args'];kwargs=n['kwargs']
            require(len(args) in (2,3) and args[0]=={'node':n['inputs'][0]['node']} and type(args[1]) is int and args[1]>0 and set(kwargs)<= {'dim'} and not (len(args)==3 and 'dim' in kwargs),'Only literal-size tensor split supported')
            dim=kwargs.get('dim',args[2] if len(args)==3 else 0)
            require(type(dim) is int and -len(x['shape'])<=dim<len(x['shape']),'Invalid split dimension');dim%=len(x['shape'])
            size=args[1];expected=(x['shape'][dim]+size-1)//size
            require(len(n['outputs'])==expected,'Split output count differs')
            for i,y in enumerate(n['outputs']):
                shape=list(x['shape']);shape[dim]=min(size,x['shape'][dim]-i*size)
                require(y['shape']==shape and y['stride']==x['stride'],'Split shape/view strides differ')
            require(sum(y['elements'] for y in n['outputs'])==x['elements'],'Split element conservation failed');new='layout'
        require(new is not None,'Unsupported tensor operation remains: '+n['node']+' '+target)
        changes.append(dict(node=n['node'],target=target,concrete_module_type=module,old_category=n['category'],new_category=new,unavailable_configuration=unavailable,
                            legacy_scope_exclusion=new in EXTRA))
        n['category']=new
    g['category_counts']=dict(sorted(Counter(n['category'] for n in g['nodes']).items()))
    require([x['shape'] for x in g['outputs']]==[[1,10]],'Expected saved ten-class output')
    return g,changes

def derive(graph,parameters,weights):
    g,changes=resolve(graph);summary=legacy_summary(g)
    base,new,layers,operators=legacy_derive(g,parameters,weights)
    details={d['node']:d for d in summary['node_details']};visits=Counter();calls=Counter()
    for n,layer in zip(g['nodes'],layers,strict=True):
        extra=details[n['node']]['input_elements']+details[n['node']]['output_elements'] if n['category'] in EXTRA else 0
        if n['category'] in EXTRA:
            visits[n['category']]+=extra;calls[n['category']]+=1
        layer['supplementary_logical_visits_per_image']=extra
        layer['expanded_logical_visits_per_image']=layer['logical_visits_per_image']+extra
        if n['category'] in EXTRA:layer['excluded_from_v6_visits']='Outside original13-type legacy scope; supplementary visits retained separately'
    for category,op in operators.items():
        op['supplementary_logical_visits_per_image']=visits[category]
        op['expanded_logical_visits_per_image']=op['logical_visits_per_image']+visits[category]
    additional=dict(interpolation_calls=calls['interpolation'],division_calls=calls['division'],
        interpolation_logical_visits_per_image=visits['interpolation'],division_logical_visits_per_image=visits['division'],
        expanded_logical_visits_per_image=base['features']['logical_activation_visits_per_image']+sum(visits.values()))
    require(sum(l['expanded_logical_visits_per_image'] for l in layers)==additional['expanded_logical_visits_per_image'],'Expanded visits partition mismatch')
    return dict(graph=g,changes=changes,base=base,new_features=new,scope_features=additional,layers=layers,operators=operators)
