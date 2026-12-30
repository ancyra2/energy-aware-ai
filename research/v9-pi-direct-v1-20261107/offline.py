"""Preparation entrypoint blocking real sensors,frameworks,processes and network."""
from pathlib import Path
import sys,ctypes,json,unittest
import numpy
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
def guard(event,args):
    if event=='import' and str(args[0]).split('.')[0] in {'torch','torchvision','timm','pynvml','cupy','cuda'}:raise RuntimeError('No real framework/device')
    if event.startswith(('subprocess.','socket.')) or event in {'os.system','os.fork','os.posix_spawn','ctypes.dlopen'}:raise RuntimeError('No process/network/library during preparation')
    if event=='open' and isinstance(args[0],(str,bytes)) and str(args[0]).startswith(('/sys/','/dev/nvidia','/dev/dri')):raise RuntimeError('No live device access')
sys.addaudithook(guard)
import support as s
if sys.argv[1]=='fixtures':
    suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_direct.py');sys.path.insert(0,str(s.ROOT/'tests'))
    from test_energy_run import EnergyRunTests
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(EnergyRunTests));result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise SystemExit(1)
elif sys.argv[1]=='model-fixtures':
    model=s.ROOT/'research'/s.MVERSION;sys.path.insert(0,str(model));suite=unittest.defaultTestLoader.discover(str(model),pattern='test_study.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise SystemExit(1)
elif sys.argv[1]=='build':print(json.dumps(s.load('pi_v9_file_builder',HERE/'build.py').build(),indent=2))
elif sys.argv[1]=='pack':print(json.dumps(s.load('pi_v9_support_packet',HERE/'packet.py').build_support(),indent=2))
else:print(json.dumps(s.check_assets(),indent=2))
