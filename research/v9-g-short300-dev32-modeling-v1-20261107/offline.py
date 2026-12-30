"""File-only entrypoint: no device/framework/process/network operations."""
import sys,ctypes,unittest
from pathlib import Path
import numpy
# NumPy and stdlib ctypes initialize before the guard; no named device library.
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
def guard(event,args):
    if event=='import' and str(args[0]).split('.')[0] in {'torch','torchvision','timm','pynvml','cupy','cuda'}:
        raise RuntimeError('Forbidden framework/device import')
    if event.startswith(('subprocess.','socket.')) or event in {'os.system','os.fork','os.posix_spawn','ctypes.dlopen'}:
        raise RuntimeError('Forbidden process/network/library operation: '+event)
    if event=='open' and isinstance(args[0],(str,bytes)):
        name=str(args[0])
        if name.startswith(('/sys/','/dev/nvidia','/dev/dri')) or any(x in name for x in ['holdout-model-batch.json','holdout-architectures.json']):
            raise RuntimeError('Forbidden device/holdout descriptor read: '+name)
sys.addaudithook(guard)
import core as c
import study,verify,report

def lock():
    c.require(not c.REG.exists() and not c.OUT.exists(),'Exclusive new study required')
    old=c.read(c.ROOT/'artifacts/registrations/v9-g-short12000-dev32-modeling-v1-20261107/design-lock.json')
    pins={}
    for version,filenames in [('v9-g-short300-new6-v1-20261107',['audit.json','seal.json']),('gpu-g-short-twenty-review-v1-20261106',['source-hashes.json']),('gpu-g-short-six-review-v1-20261106',['source-hashes.json'])]:
        for name in filenames:
            p=c.ROOT/'artifacts/analysis'/version/name;pins[str(p.relative_to(c.ROOT))]=c.sha(p)
    for name in ['latest26-contract.json','seal.json']:
        p=c.ROOT/'artifacts/registrations/v9-g-short300-new6-v1-20261107'/name;pins[str(p.relative_to(c.ROOT))]=c.sha(p)
    old.update(version=c.VERSION,at_utc=study.stamp(),authorization='Owner requests latest26 SHORT300 plus six same-work models and all32 calculation before tests',
        spec_sha256=c.sha(HERE/'SPEC.md'),datasets={c.DATASETS[0]:[1,2,4]},observations_per_condition=3,repeat_sd_cv_available=True,
        holdout_used=False,holdout_static_and_prior_forecast_exposure=True,source_pins=pins)
    groups={name:[item['id'] for item in values] for name,values in c.v8.groups(c.candidates()).items()}
    c.require(old['v8_candidates']==c.candidates() and old['selection_groups']==groups,'Mathematical design differs')
    c.save(c.REG/'design-lock.json',old);return dict(status='design_locked',version=c.VERSION,maximum_fit_attempts=3956)

def disable(*args,**kwargs):raise AssertionError('Production fitting disabled during independent replay')
if __name__=='__main__':
    action=sys.argv[1]
    if action=='fixtures':
        tests=unittest.defaultTestLoader.discover(str(HERE),pattern='test_study.py');result=unittest.TextTestRunner(verbosity=2).run(tests)
        if not result.wasSuccessful():raise SystemExit(1)
    else:
        if action=='verify':c.fit_v8=c.v8.fit=c.timing.fit=study.Engine.obtain=disable
        funcs={'lock':lock,'prepare':study.prepare,'run':study.run,'verify':verify.audit,'report':report.run,'check':study.check}
        print(c.json.dumps(funcs[action](),indent=2))
