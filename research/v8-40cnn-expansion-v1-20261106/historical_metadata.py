"""Read old saved metadata on meta, verify checkpoint hashes; no model forward."""
import csv
from common import *

def main():
 import torch
 source=ROOT/'artifacts/registrations/nvidia-large-batch-device-campaign-v1/plan.json'
 old=read(source)['checkpoints']
 sixpath=ROOT/'artifacts/analysis/v6-prospective-preparation-v1-20261104/model-identities.json'
 six=read(sixpath)['models']
 checkpoints={n:{'path':r['path'],'sha256':r['sha256']} for n,r in old.items()}
 checkpoints.update({r['model']:{'path':r['checkpoint_path'],'sha256':r['checkpoint_sha256']} for r in six})
 require(len(checkpoints)==26,'Expected old26 checkpoint identities')
 contract=read(ROOT/'artifacts/eurosat_thesis_v8_40cnn_training_v1/training_contract.json')['contract']
 fields=list(read(DATA/'training-provenance.json')['contract_comparison'])
 hashes={str(source.relative_to(ROOT)):sha(source),str(sixpath.relative_to(ROOT)):sha(sixpath)};rows=[]
 for name,r in checkpoints.items():
  path=ROOT/r['path'];require(sha(path)==r['sha256'],'Historical checkpoint changed: '+name);hashes[r['path']]=r['sha256']
  with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):cp=torch.load(path,mmap=True,weights_only=True,map_location='meta')
  require(cp['model_name']==name,'Historical checkpoint identity differs')
  available=cp.get('training_config',{})
  comp={k:{'old':available.get(k),'new':contract[k],'status':'equal' if k in available and available[k]==contract[k] else 'different' if k in available else 'unrecorded'} for k in fields}
  input_fields=['seed','num_classes','class_names','image_size','imagenet_mean','imagenet_std']
  require(all(cp[k]==(10 if k=='num_classes' else contract[k]) for k in input_fields),'Historical input contract differs')
  split=path.parent.parent/'split_seed_42.json'
  require(sha(split)==contract['split_sha256'],'Historical group split differs');hashes[str(split.relative_to(ROOT))]=sha(split)
  rows.append({'model':name,'cohort':'old6' if name in {r['model'] for r in six} else 'old20','checkpoint_path':r['path'],'checkpoint_sha256':r['sha256'],'metadata_keys':list(cp.keys()),'input_metadata_equal':True,'group_split_bytes_equal':True,'embedded_split_sha256':cp.get('split_sha256'),'training_config_comparison':comp,'test_accuracy':cp['test_accuracy'],'test_macro_f1':cp['test_macro_f1'],'best_val_macro_f1':cp['best_val_macro_f1'],'training_protocol_id':cp.get('training_protocol_id'),'initial_weights':cp.get('initial_weights_id',cp.get('initial_weights_enum',cp.get('initial_weights'))),'torch_version':str(cp['torch_version']),'torchvision_version':str(cp['torchvision_version'])})
  del cp
 save(DATA/'historical-training-comparison.json',{'old_checkpoints':rows,'source_hashes':hashes,'no_historical_weights_changed':True,'numeric_cnn_forwards':0,'note':'Historical checkpoints without a complete embedded recipe retain unrecorded fields; matching input metadata and group split files do not independently prove remote training execution or original image bytes.'})
 print('Verified saved metadata and original hashes for 26 historical checkpoints; no forwards.')
if __name__=='__main__':main()
