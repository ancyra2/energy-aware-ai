"""Owner-triggered offline Pi32 fit/verification/forecast lock before Pi8 costs."""
from pathlib import Path
from datetime import datetime,UTC
import sys,ctypes,json,math,gzip,statistics as st
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
def guard(event,args):
    if event=='import' and str(args[0]).split('.')[0] in {'torch','torchvision','timm','pynvml','cupy','cuda'}:raise RuntimeError('No framework/device in Pi offline forecast stage')
    if event.startswith(('subprocess.','socket.')) or event in {'os.system','os.fork','os.posix_spawn','ctypes.dlopen'}:raise RuntimeError('No process/network/native library in offline fit')
    if event=='open' and isinstance(args[0],(str,bytes)) and str(args[0]).startswith(('/sys/','/dev/nvidia','/dev/dri')):raise RuntimeError('No device read in Pi offline fit')
sys.addaudithook(guard)
import core as c
import study,verify

def methods(p):
    return {**{'preset_'+x['id']:'v8::'+x['id'] for x in c.candidates()},**p['selected'],'Physics_max':'base::v7_physics_proxy_2','Physics_sum':'base::v7_physics_proxy_4','Training_median':'median','D_constant_quotient':'median_product',**{'D_preset_'+x['id']:'product::'+x['id'] for x in c.references()[0]}}

def route(p,key,rows,training,independent=False):
    states={(s['fit_role'],s['candidate']['id']):s for s in p['states']}
    def predict(state):return verify.replay(state,rows) if independent else c.v8.predict(state,rows) if state['fit_role']=='v8' else c.timing.predict(state,rows)['values']
    if key=='median':return np.array([st.median(r['targets'][c.ENERGY]['mean'] for r in training)]*len(rows))
    if key=='median_product':return np.asarray(predict(states['time','time_physics_proxy_3']))*st.median(r['targets'][c.QUOTIENT]['mean'] for r in training)/1000
    role,cid=key.split('::');role={'product':'quotient'}.get(role,role);state=states[role,cid];values=np.asarray(predict(state))
    if key.startswith('product::'):
        time=states['time','time_physics_proxy_3'];c.require(time['training_condition_ids']==state['training_condition_ids'],'Matched product training context required');values=values*np.asarray(predict(time))/1000
    return values

def freeze():
    c.require(not (c.OUT/'forecast-lock.json').exists(),'No repeat forecast lock');p=c.read(c.OUT/'final-models.json')['protocols'][0];train=c.read(c.REG/'rows.json');plan=c.read(c.PLAN)
    features=c.read(c.FEATURE/'holdout-static-model-batch.json');test=[]
    for name in plan['holdout_models']:
        for b in (1,2,4):
            f=next(r for r in features if r['model']==name and r['batch_size']==b)
            test.append(dict(model=name,batch_size=b,family_group=f['family_group'],checkpoint_sha256=f['checkpoint_sha256'],features=f['v6_features'],v6_features=f['v6_features'],new_features=f['new_features']))
    predictions={};unavailable={}
    for alias,key in methods(p).items():
        try:
            c.require(key is not None,'No available final selection');values=route(p,key,test,train);replay=route(p,key,test,train,True);np.testing.assert_allclose(values,replay,rtol=2e-8,atol=2e-10)
            c.require(np.isfinite(values).all() and (values>0).all(),'No nonfinite/nonpositive forecast repair');predictions[alias]=values.tolist()
        except (ValueError,ArithmeticError) as error:unavailable[alias]=repr(error)
    c.require('V8_joint' in predictions,'No primary forecast;Pi HOLD acquisition blocked')
    rows=[dict(model=r['model'],batch_size=r['batch_size'],checkpoint_sha256=r['checkpoint_sha256'],primary_route=p['selected']['V8_joint'],predicted_j_per_image=predictions['V8_joint'][i],
        actual_j_per_image=None,comparison_predictions={k:v[i] for k,v in predictions.items()},unavailable_comparisons=unavailable,source_kind='conditional_software_estimate') for i,r in enumerate(test)]
    c.save(c.OUT/'forecasts.json',rows);c.save(c.OUT/'forecast-lock.json',dict(version=c.VERSION,at_utc=datetime.now(UTC).isoformat(),conditions=24,predictions_sha256=c.sha(c.OUT/'forecasts.json'),
        model_sha256=c.sha(c.OUT/'final-models.json'),readiness_performed=False,prior_local_architecture_costs_exposed=True,pi_test_costs_used=False))
    paths=[c.OUT/'forecasts.json',c.OUT/'forecast-lock.json',c.OUT/'final-models.json',c.OUT/'model-seal.json',c.OUT/'independent-verification.json',c.REG/'seal.json']
    c.save(c.OUT/'forecast-seal.json',dict(files={str(p.relative_to(c.ROOT)):c.sha(p) for p in paths}));return dict(status='pi24_forecasts_locked',conditions=24,primary=p['selected']['V8_joint'],holdout_numeric_runs=0)

def main():
    c.require(not c.REG.exists() and not c.OUT.exists(),'No automatic refit/resume of Pi modeling')
    refs=c.references();c.save(c.REG/'design-lock.json',dict(version=c.VERSION,at_utc=datetime.now(UTC).isoformat(),spec_sha256=c.sha(HERE/'SPEC.md'),
        v8_candidates=c.candidates(),references=dict(direct=refs[0],energy_physics=refs[1],time=refs[2]),selection_groups={k:[x['id'] for x in v] for k,v in c.v8.groups(c.candidates()).items()},attempted_fit_budget=3956,holdout_used=False))
    study.prepare();study.run()
    def disabled(*a,**k):raise AssertionError('Production fitting disabled during independent Pi replay')
    c.fit_v8=c.v8.fit=c.timing.fit=study.Engine.obtain=disabled
    verify.audit();print(json.dumps(freeze(),indent=2))
if __name__=='__main__':main()
