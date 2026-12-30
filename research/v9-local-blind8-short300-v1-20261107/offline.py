"""Guarded file-only forecast/fixture/readiness registration entrypoint."""
import sys,ctypes,unittest,importlib.util
from pathlib import Path
import numpy
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(HERE))
def guard(event,args):
    if event=='import' and str(args[0]).split('.')[0] in {'torch','torchvision','timm','pynvml','cupy','cuda'}:raise RuntimeError('No framework/device import')
    if event.startswith(('subprocess.','socket.')) or event in {'os.system','os.fork','os.posix_spawn','ctypes.dlopen'}:raise RuntimeError('No process/network/device library operation')
    if event=='open' and isinstance(args[0],(str,bytes)) and str(args[0]).startswith(('/sys/','/dev/nvidia','/dev/dri')):raise RuntimeError('No device read')
sys.addaudithook(guard)
def disabled(*a,**k):raise AssertionError('No refitting during forecast preparation')
action=sys.argv[1]
if action.startswith('readiness'):
    path=ROOT/'research/v9-local-blind8-short300-readiness-v1-20261107';sys.path.insert(0,str(path))
    if action=='readiness-fixtures':
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(path),pattern='test_readiness.py'))
        if not result.wasSuccessful():raise SystemExit(1)
    else:
        import readiness
        print(readiness.json.dumps(readiness.register() if action=='readiness-register' else readiness.check(),indent=2))
else:
    import forecast as f
    f.mathcore.fit_v8=f.mathcore.v8.fit=f.mathcore.timing.fit=disabled
    if action=='fixtures':
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(HERE),pattern='test_forecast.py'))
        if not result.wasSuccessful():raise SystemExit(1)
    else:print(f.json.dumps(f.freeze() if action=='freeze' else f.check(),indent=2))
