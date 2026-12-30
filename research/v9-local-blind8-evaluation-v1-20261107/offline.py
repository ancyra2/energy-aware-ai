"""Guarded evaluation entrypoint;never performs hardware or fitting."""
import sys,ctypes,unittest,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
def guard(event,args):
    if event=='import' and str(args[0]).split('.')[0] in {'torch','torchvision','timm','pynvml','cupy','cuda'}:raise RuntimeError('No framework/device import')
    if event.startswith(('subprocess.','socket.')) or event in {'os.system','os.fork','os.posix_spawn','ctypes.dlopen'}:raise RuntimeError('No process/network/library operation')
    if event=='open' and isinstance(args[0],(str,bytes)) and str(args[0]).startswith(('/sys/','/dev/nvidia','/dev/dri')):raise RuntimeError('No live device read')
sys.addaudithook(guard)
import evaluate as e
if sys.argv[1]=='fixtures':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(HERE),pattern='test_evaluation.py'))
    if not result.wasSuccessful():raise SystemExit(1)
elif sys.argv[1]=='prepare':print(json.dumps(e.prepare(),indent=2))
elif sys.argv[1]=='run':print(json.dumps(e.run(),indent=2))
elif sys.argv[1]=='verify':
    import verify
    print(json.dumps(verify.audit(),indent=2))
elif sys.argv[1]=='report':
    import report
    print(json.dumps(report.run(),indent=2))
else:print(json.dumps(e.check(),indent=2))
