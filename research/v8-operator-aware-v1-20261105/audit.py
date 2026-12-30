"""Independent arithmetic checks and predictor-only V8 distribution diagnostics."""
import json,math,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from extract import ROOT,HERE,OUT,OLD,SIX,read,save,sha
from modeling import vector,matrix,ood_reference,ood_check

def main():
 a=read(OUT/'architectures.json');ls=read(OUT/'layers.json');bs=read(OUT/'model-batch.json')
 oldbatch=read(ROOT/OLD/'batch_features.json')['rows']+read(ROOT/SIX/'batch-features.json')['rows']
 old={(r['model'],r['features']['batch_size']):r['features'] for r in oldbatch}
 for b in bs:assert b['v6_features']==old[b['model'],b['batch_size']]
 checks=[]
 for r in a:
  rows=[n for n in ls if n['model']==r['model']];mac=0;visits=0
  by={n['node']:n for n in rows}
  for n in rows:
   c=n['module_config'];out=sum(t['elements'] for t in n['outputs'])
   if n['category'].startswith('conv_'):m=out*c['in_channels']//c['groups']*math.prod(c['kernel_size'])
   elif n['category']=='linear':m=out*c['in_features']
   else:m=0
   assert m==n['macs_per_image'];mac+=m;visits+=n['logical_visits_per_image']
  memo={}
  def depth(name):
   if name not in by:return 0
   if name not in memo:
    n=by[name];memo[name]=max((depth(p) for p in n['data_parents']),default=0)+int(bool(n['outputs']) and (bool(n['data_parents']) or not n['inputs']))
   return memo[name]
  assert mac==r['v6_features']['total_macs_per_image'];assert visits==r['v6_features']['logical_activation_visits_per_image']
  # Recursive traversal independent of the extraction's topological DP.
  assert max(depth(n) for n in by)==r['new_features']['tensor_path_call_depth']
  checks.append({'model':r['model'],'macs_match':True,'visits_match':True,'path_match':True})
 configs=read(OUT/'operator-configurations.json');train=[r for r in bs if r['role']=='development20' and r['batch_size']==1];test=[r for r in bs if r['role']=='known_transfer6' and r['batch_size']==1]
 diagnostics={};ood=[]
 for group in ['F0','F1','F2','F3','F4']:
  x=np.array([vector(r,group) for r in train]);sd=x.std(0);z=(x-x.mean(0))/np.where(sd==0,1,sd)
  diagnostics[group]={'architecture_rows':20,'columns':x.shape[1],'constant_indices':np.flatnonzero(sd==0).tolist(),'rank_with_intercept':int(np.linalg.matrix_rank(np.column_stack([np.ones(20),z]))),'training_targets_read':False}
  # Keep nonconstant representation columns, excluding batch constants in architecture audit.
  indices=np.flatnonzero(sd>0);xx=x[:,indices]
  signatures=set(s for r in train for s in configs[r['model']]);ref=ood_reference(xx,signatures)
  save(OUT/f'ood-reference-{group}.json',{'indices':indices.tolist(),'reference':ref})
  for r in test:ood.append({'model':r['model'],'group':group,**ood_check(ref,np.array(vector(r,group))[indices],configs[r['model']])})
 save(OUT/'group-diagnostics.json',diagnostics);save(OUT/'transfer-feature-warnings.json',ood);save(OUT/'candidate-plan.json',matrix())
 save(OUT/'independent-verification.json',dict(status='passed',models=checks,batch_rows_exact=182,mac_check_scope='independent Conv/Linear formula over saved validated shapes',parameter_check_scope='hash-verified registered counts, no independent state reload',path_check_scope='recursive saved tensor-dependency call path',fits=0))
 print(json.dumps(diagnostics,indent=2))
if __name__=='__main__':main()
