"""Capture the device-free suite and its identities in exclusive new files."""
import io,sys,unittest
from datetime import UTC,datetime
from common import *
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests'),str(HERE)]
MODULES=['test_expansion','test_nvidia_collector','test_nvidia_readiness','test_prospective_v6_runtime']
def main():
 require(not (DATA/'device-free-tests.json').exists() and not (DATA/'device-free-tests.log').exists(),'Preserve previous test evidence')
 class Result(unittest.TextTestResult):
  def startTest(self,test):self.identities.append(test.id());super().startTest(test)
  identities=[]
 suite=unittest.defaultTestLoader.loadTestsFromNames(MODULES);output=io.StringIO()
 result=unittest.TextTestRunner(stream=output,verbosity=2,resultclass=Result).run(suite)
 with (DATA/'device-free-tests.log').open('x') as f:f.write(output.getvalue())
 files=[*HERE.glob('*.py'),*(ROOT/'tests').glob('test_*.py')]
 save(DATA/'device-free-tests.json',{'at_utc':datetime.now(UTC).isoformat(),'modules':MODULES,'command':f'PYTHONPATH=src:scripts:tests:research/{VERSION} .venv/bin/python research/{VERSION}/run_device_free_tests.py','tests_run':result.testsRun,'test_ids':result.identities,'successful':result.wasSuccessful(),'failures':[(t.id(),e) for t,e in result.failures],'errors':[(t.id(),e) for t,e in result.errors],'skipped':[(t.id(),e) for t,e in result.skipped],'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in files},'actual_hardware_measurement':False,'trained_CNN_numeric_forward':False,'fixtures':'Fake NVML/RAPL/observer endpoints, tiny synthetic models, saved CPU/meta state only'})
 print(output.getvalue()[-300:]);require(result.wasSuccessful(),'Device-free suite failed; preserve the log and use a new test output version')
if __name__=='__main__':main()
