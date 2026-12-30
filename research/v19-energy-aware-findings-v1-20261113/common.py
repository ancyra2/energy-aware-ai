"""Small device-free analysis helpers. No project inference/model modules."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,math,statistics as st,os
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
NAMESPACE=os.environ.get('V19_FINDINGS_NAMESPACE',HERE.name)
if not NAMESPACE.startswith('v19-energy-aware-findings-') or Path(NAMESPACE).name!=NAMESPACE:
    raise ValueError('Use a separate v19-energy-aware-findings-* output namespace')
OUT=ROOT/'artifacts/analysis'/NAMESPACE
DOC=ROOT/'docs/analysis'/NAMESPACE
LABEL={'pi':'Pi5 estimate','intel':'Intel package','g_short':'GPU SHORT300','g_long':'GPU LONG'}
PINS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p
    data=p.read_bytes();PINS[str(p.relative_to(ROOT))]=hashlib.sha256(data).hexdigest()
    return json.loads(data)
def save(p,data):
    p=Path(p)
    with p.open('x') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def grouped(rows,key):
    g=defaultdict(list)
    for r in rows:g[key(r)].append(r)
    return dict(g)
def describe(v):
    v=[float(x) for x in v if x is not None and math.isfinite(x)]
    return dict(n=len(v),min=min(v),median=st.median(v),mean=st.mean(v),max=max(v)) if v else dict(n=0,min=None,median=None,mean=None,max=None)
def rank(v):
    order=sorted(range(len(v)),key=lambda i:v[i]);out=[0.]*len(v);i=0
    while i<len(v):
        j=i+1
        while j<len(v) and v[order[j]]==v[order[i]]:j+=1
        for k in range(i,j):out[order[k]]=(i+1+j)/2
        i=j
    return out
def pearson(a,b):
    if len(a)<3 or st.pstdev(a)==0 or st.pstdev(b)==0:return None
    ma,mb=st.mean(a),st.mean(b)
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
def spearman(a,b):return pearson(rank(a),rank(b))
def score(rows):
    y=[r['actual'] for r in rows];p=[r['predicted'] for r in rows]
    sse=sum((a-b)**2 for a,b in zip(y,p));sst=sum((a-st.mean(y))**2 for a in y)
    return dict(n=len(y),architectures=len({r['model'] for r in rows}),
        r2=1-sse/sst if sst else None,sse=sse,sst=sst,target_variance=sst/len(y),
        mae=st.mean(abs(a-b) for a,b in zip(y,p)),rmse=math.sqrt(sse/len(y)),
        mape_percent=100*st.mean(abs(a-b)/a for a,b in zip(y,p)),
        signed_error=st.mean(b-a for a,b in zip(y,p)),overprediction_count=sum(b>a for a,b in zip(y,p)))
def cv(v):return 100*st.stdev(v)/st.mean(v)
def features(row):
    f=row.get('features',row.get('v6_features'));n=row['new_features'];b=row['batch_size']
    return dict(ln_total_macs=math.log(f['total_macs_per_image']),
        ln_parameter_count=math.log(f['parameter_count']),
        ln_amortized_proxy_bytes=math.log(f['fp32_weight_storage_bytes']/b+4*f['logical_activation_visits_per_image']),
        depthwise_mac_fraction=f['depthwise_mac_fraction'],pointwise_mac_fraction=f['pointwise_mac_fraction'],
        linear_mac_fraction=f['linear_mac_fraction'],ln1p_kernel_area=math.log1p(n['conv_kernel_area_mac_weighted']),
        ln1p_path_depth=math.log1p(n['tensor_path_call_depth']),
        ln1p_residual_add_count=math.log1p(n['residual_like_add_count']),
        ln1p_split_concat_calls=math.log1p(n['split_calls']+n['concatenation_calls']),ln_batch=math.log(b))
def nominal_integral(rows,lo,hi):
    pts=[]
    for r in rows:
        f=r['fields'].get('power_mw')
        if f and f['value'] is not None:pts.append(((f['before_ns']+f['after_ns'])/2,f['value']/1000))
    if len(pts)<2 or pts[0][0]>lo or pts[-1][0]<hi:return None
    assert all(a[0]<b[0] for a,b in zip(pts,pts[1:]))
    e=0.
    for (a,p),(b,q) in zip(pts,pts[1:]):
        l=max(a,lo);r=min(b,hi)
        if r>l:e+=(p+(q-p)*(l-a)/(b-a)+p+(q-p)*(r-a)/(b-a))/2*(r-l)/1e9
    return e
def name(s):
    return {'mobilenet_v3_small':'MobileNetV3 S','mobilenet_v3_large':'MobileNetV3 L',
      'mobilenetv4_conv_small':'MobileNetV4 S','convmixer_1024_20_ks9_p14':'ConvMixer',
      'res2net50_48w_2s':'Res2Net50 48w','res2net50_26w_4s':'Res2Net50 26w',
      'ese_vovnet19b_dw':'ESE VoVNet19b','shufflenet_v2_x1_0':'ShuffleNetV2'}.get(s,s.replace('_',' '))
