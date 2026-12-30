"""Prepared V8 numerical primitives. No entry point trains a model.

fit_candidate requires explicit authorization and rejects reserved-six records.
No fit was invoked during feature audit, including on fixtures.
"""
import math
import numpy as np
from energy_benchmark.models.static_v6 import representation
from energy_benchmark.benchmark.v6_timing import nnls_faces

def vector(row,group):
 f=row['v6_features'];n=row['new_features'];b=row['batch_size'];L=math.log1p
 if group=='F0':return list(representation(f,'operator_mix').values())
 common=[math.log(f['total_macs_per_image']),math.log(f['fp32_weight_storage_bytes']),math.log(b),1/b]
 if group=='F1':return common+[f['depthwise_mac_fraction'],f['pointwise_mac_fraction'],f['linear_mac_fraction'],L(f['eligible_tensor_calls'])]
 if group=='F2':return common+[L(n['conv_kernel_area_mac_weighted']),L(n['conv_output_channels_mac_weighted']),L(n['conv_output_spatial_area_mac_weighted']),n['large_kernel_depthwise_mac_fraction']]
 if group=='F3':return common+[L(n['tensor_path_call_depth']),L(n['extra_tensor_consumer_edges']),n['residual_like_add_count']/f['eligible_tensor_calls'],L(n['abstract_out_of_place_live_bytes_batch1'])]
 if group=='F4':
  return [(f['standard_conv_macs_per_image']-f['pointwise_conv_macs_per_image']+f['other_grouped_conv_macs_per_image']),f['depthwise_conv_macs_per_image'],f['pointwise_conv_macs_per_image'],f['linear_macs_per_image'],4*f['other_tensor_visits_per_image'],f['fp32_weight_storage_bytes']/b+4*f['logical_activation_visits_per_image'],1/b]
 raise ValueError(group)

def matrix():
 out=[dict(id=f'ridge_{g}_{a}',method='ridge',group=g,alpha=a) for g in ['F0','F1','F2','F3'] for a in [1.,100.]]
 out += [dict(id=f'nonnegative_F4_{a}',method='nonnegative',group='F4',alpha=a) for a in [0.,1.]]
 out += [dict(id=f'{m}_F4_{s}',method=m,group='F4',shape=s,alpha=100.) for m in ['physics','hybrid'] for s in ['sum','max']]
 return out

def physics_raw(rows):
 result=[]
 for r in rows:
  f=r['v6_features'];n=r['new_features']
  mac=vector(r,'F4')[:4]
  visits=[n['conv_spatial_logical_visits_per_image']+n['conv_grouped_logical_visits_per_image'],n['conv_depthwise_logical_visits_per_image'],n['conv_pointwise_logical_visits_per_image'],n['linear_logical_visits_per_image']]
  result.append(mac+[4*v for v in visits]+[4*f['other_tensor_visits_per_image']+f['fp32_weight_storage_bytes']/r['batch_size'],1/r['batch_size']])
 return np.asarray(result,float)

def fit_candidate(rows,y,c,*,authorized=False):
 if not authorized:raise PermissionError('V8 training disabled in this feature-only task')
 if any(r['role']!='development20' for r in rows):raise ValueError('Reserved transfer rows cannot train V8')
 y=np.asarray(y,float)
 if len(y)!=len(rows) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive finite timing targets required')
 state={'candidate':c,'training_models':sorted({r['model'] for r in rows})}
 method=c['method']
 if method=='ridge':
  x=np.array([vector(r,c['group']) for r in rows]);mu=x.mean(0);sd=x.std(0);sd[sd==0]=1;z=(x-mu)/sd;ly=np.log(y);center=float(ly.mean())
  beta=np.linalg.solve(z.T@z+c['alpha']*np.eye(z.shape[1]),z.T@(ly-center))
  state.update(mean=mu.tolist(),scale=sd.tolist(),intercept=center,beta=beta.tolist())
 else:
  raw=np.array([vector(r,'F4') for r in rows]) if method=='nonnegative' else physics_raw(rows)
  scale=np.median(raw,axis=0);scale[scale==0]=1;z=raw/scale
  if method!='nonnegative':
   op=np.maximum(z[:,:4],z[:,4:8]) if c['shape']=='max' else z[:,:4]+z[:,4:8]
   z=np.column_stack([op,z[:,8:]])
  x=np.column_stack([np.ones(len(rows)),z]);alpha=c['alpha'] if method=='nonnegative' else 0
  penalty=np.diag([0.]+[math.sqrt(alpha)]*(x.shape[1]-1))
  _,beta,_=nnls_faces(np.vstack([x,penalty]),np.r_[y,np.zeros(x.shape[1])])
  state.update(scale=scale.tolist(),beta=beta.tolist())
  if method=='hybrid':
   base=x@beta
   if (base<=0).any():raise ValueError('Nonpositive base; no clipping permitted')
   q=np.array([math.log1p(r['new_features']['conv_kernel_area_mac_weighted']) for r in rows]);mu=float(q.mean());sd=float(q.std()) or 1.;z=(q-mu)/sd
   state.update(residual_mean=mu,residual_scale=sd,residual_beta=float(z@np.log(y/base)/(z@z+c['alpha'])))
 return state

def predict(state,rows):
 c=state['candidate'];method=c['method']
 if method=='ridge':
  raw=np.array([vector(r,c['group']) for r in rows]);z=(raw-state['mean'])/state['scale'];p=np.exp(state['intercept']+z@state['beta'])
 else:
  raw=np.array([vector(r,'F4') for r in rows]) if method=='nonnegative' else physics_raw(rows);z=raw/state['scale']
  if method!='nonnegative':z=np.column_stack([np.maximum(z[:,:4],z[:,4:8]) if c['shape']=='max' else z[:,:4]+z[:,4:8],z[:,8:]])
  p=np.column_stack([np.ones(len(rows)),z])@state['beta']
  if method=='hybrid':
   q=np.array([math.log1p(r['new_features']['conv_kernel_area_mac_weighted']) for r in rows]);p=p*np.exp((q-state['residual_mean'])/state['residual_scale']*state['residual_beta'])
 if not np.isfinite(p).all():raise ValueError('Nonfinite prediction; preserve failure, do not clip')
 return p.tolist()

def ood_reference(x,signatures):
 """Predictor-only training statistics; never reads labels."""
 x=np.asarray(x,float);mu=x.mean(0);sd=x.std(0);sd[sd==0]=1;z=(x-mu)/sd
 distances=np.sqrt(((z[:,None,:]-z[None,:,:])**2).sum(2));np.fill_diagonal(distances,np.inf)
 return dict(min=x.min(0).tolist(),max=x.max(0).tolist(),mean=mu.tolist(),scale=sd.tolist(),z=z.tolist(),threshold=float(np.quantile(distances.min(1),.95)),signatures=sorted(set(signatures)))

def ood_check(ref,x,signatures):
 x=np.asarray(x,float);z=(x-ref['mean'])/ref['scale'];distance=float(np.sqrt(((np.array(ref['z'])-z)**2).sum(1)).min())
 return dict(out_of_range_columns=np.flatnonzero((x<ref['min'])|(x>ref['max'])).tolist(),maximum_absolute_standardized_distance=float(abs(z).max()),nearest_standardized_distance=distance,distance_threshold=ref['threshold'],distance_warning=distance>ref['threshold'],unseen_operator_configurations=sorted(set(signatures)-set(ref['signatures'])),prediction_clipped=False)
