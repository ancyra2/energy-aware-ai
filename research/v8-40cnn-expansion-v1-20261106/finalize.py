"""Seal this preparation delivery; do not acquire any cost or device state."""
from common import *
def main():
 require(not (ROOT/RESULTS).exists(),'Preparation delivery must have no real new result directory')
 require(not any((PREP/p).exists() for p in ['bindings','claims','receipts']),'No hardware stage may have been invoked for this preparation delivery')
 files=dict(read(PREP/'inputs.json'));files.update(read(DATA/'historical-training-comparison.json')['source_hashes']);files.update(read(DATA/'device-free-tests.json')['source_hashes'])
 for folder in [HERE,DATA]:
  for path in folder.rglob('*'):
   if path.is_file() and '__pycache__' not in path.parts and path.name not in ['reproducibility-manifest.json','verification.json']:
    files[str(path.relative_to(ROOT))]=sha(path)
 verify_files(files)
 save(DATA/'reproducibility-manifest.json',{'version':VERSION,'scope':'offline checkpoint audit, unchanged static descriptors, software tests and unexecuted hardware plans','files':dict(sorted(files.items())),'preparation_seal_sha256':sha(PREP/'seal.json'),'excluded_for_non_circularity':['reproducibility-manifest.json','verification.json'],'real_hardware_runs':0,'trained_CNN_numeric_forwards':0,'model_fits':0,'holdout_costs_acquired':False})
 from verify import verify
 result=verify();save(DATA/'verification.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
