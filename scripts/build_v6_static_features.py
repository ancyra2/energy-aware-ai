"""Offline V6 saved-graph feature derivation and explicit five-dataset target joins."""
from datetime import UTC,datetime
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
import yaml
from energy_benchmark.models import static_v6 as v6
from energy_benchmark.benchmark.v6_dataset import build_conditions,nested_manifests,DATASET_BATCHES,ENERGY_TARGETS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/analysis/v6-static-features-v1-20261103'
PUBLIC=ROOT/'docs/analysis/v6-static-features-v1-20261103'

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(name):return json.loads((ROOT/name).read_text())
def save(path,data):
 with path.open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
def verify_hashes(mapping):
 for name,expected in mapping.items():
  p=(ROOT/name).resolve()
  if not p.is_relative_to(ROOT.resolve()) or sha(p)!=expected:raise ValueError('Pinned source changed: '+name)


def normalized_runs(dataset_id,pi):
 if dataset_id=='pi':
  return [dict(model=r['model'],batch_size=r['batch_size'],run_id=r['run_id'],repeat_index=r['repeat_index'],
   processed_images=r['measured_images'],pipeline_s=r['wall_clock_measured_duration_s'],forward_s=r['summed_inference_duration_s'],
   energy_target_name=ENERGY_TARGETS[dataset_id],energy_j_per_image=r['conditional_estimated_energy_j_per_image'],checkpoint_sha256=r['checkpoint_sha256'],
   source_reference=dict(dataset='docs/analysis/pi5-reusable-dataset-20261014/dataset.json',run_id=r['run_id'],original_inference_file=r['inference_file'])) for r in pi['runs']]
 if dataset_id=='intel':
  source='artifacts/results/intel-cpu-package-campaign/20261030T172857398335_08676985cec04430af45835c9d03f5f4/summary.json'
  result=[]
  for attempt in read(source)['attempts']:
   r=attempt['outcome'];e=r['entry'];s=r['statistics']
   result.append(dict(model=e['model'],batch_size=e['batch_size'],run_id=r['run_id'],repeat_index=e['repeat_index'],
    processed_images=s['measured_images'],pipeline_s=s['wall_clock_measured_duration_s'],forward_s=s['summed_inference_duration_s'],
    energy_target_name=ENERGY_TARGETS[dataset_id],energy_j_per_image=r['energy']['energy_j_per_processed_image'],checkpoint_sha256=r['checkpoint_sha256'],
    source_reference=dict(summary=source,inference_json=r['inference_json'],run_id=r['run_id'])))
  return result
 audit_path=f'artifacts/analysis/v6-stage12-20261103/{dataset_id}-raw-reaudit/audit.json'
 registry={'gpu_short':'nvidia-gpu-matched-300-campaign-v1','gpu_long':'nvidia-gpu-device-campaign-v1','gpu_large':'nvidia-large-batch-device-campaign-v1'}
 cps=read('artifacts/registrations/'+registry[dataset_id]+'/plan.json')['checkpoints']
 return [dict(model=r['model'],batch_size=r['batch_size'],run_id=r['run_id'],repeat_index=r['repeat_index'],
  processed_images=r['processed_images'],pipeline_s=r['pipeline_s'],forward_s=r['forward_s'],energy_target_name=ENERGY_TARGETS[dataset_id],
  energy_j_per_image=r['energy_j_per_image'],checkpoint_sha256=cps[r['model']]['sha256'],
  source_reference=dict(audit=audit_path,run_id=r['run_id'],sequence_index=r['sequence_index'])) for r in read(audit_path)['runs']]


def main():
 if (OUT/'registration.json').exists():raise ValueError('Existing stage3 registration; preserve partial/complete evidence')
 config=yaml.safe_load((ROOT/'configs/v6_static_features_v1.yaml').read_text())
 assert config['protocol_id']==v6.RULE and config['batches']==list(v6.BATCHES)
 assert config['feature_sets']==list(v6.FEATURE_SETS) and config['models']==20
 assert config['hardware_execution_enabled'] is False and config['numeric_graph_execution_enabled'] is False
 assert config['target_datasets']==list(ENERGY_TARGETS) and config['gpu_large_energy_fit_eligible'] is False
 prior=read('artifacts/analysis/v6-stage12-20261103/completion.json');verify_hashes(prior['files'])
 stage12=read('artifacts/analysis/v6-stage12-20261103/registration.json');verify_hashes(stage12['protected_hashes'])
 source_names=['configs/v6_static_features_v1.yaml','docs/V6_STATIC_FEATURES_V1.md','docs/V6_RESEARCH_SPEC.md',
  'src/energy_benchmark/models/static_v6.py','src/energy_benchmark/models/static_v4.py',
  'src/energy_benchmark/benchmark/v6_dataset.py','src/energy_benchmark/benchmark/v6_reproduction.py',
  'scripts/build_v6_static_features.py','tests/test_v6_static_features.py','tests/test_v6_dataset.py',
  config['graph_path'],config['static_audit_path'],config['dataset_path'],config['family_config'],
  'artifacts/analysis/v6-stage12-20261103/completion.json',
  'artifacts/results/intel-cpu-package-campaign/20261030T172857398335_08676985cec04430af45835c9d03f5f4/summary.json',
  *[f'artifacts/analysis/v6-stage12-20261103/{d}-raw-reaudit/audit.json' for d in ['gpu_short','gpu_long','gpu_large']],
  'artifacts/thesis-files/Tez/P1A/13.pdf']
 hashes={name:sha(ROOT/name) for name in source_names}
 save(OUT/'registration.json',dict(protocol_id=v6.RULE,created_at_utc=datetime.now(UTC).isoformat(),
  config=config,feature_sets=v6.FEATURE_SETS,source_hashes=hashes,stage12_protection_sha256=sha(ROOT/'artifacts/analysis/v6-stage12-20261103/registration.json'),
  hardware_execution=False,model_fitting=False,selection_after_v6_scores=False))
 print('Feature contract and source register saved before extraction',flush=True)
 graphs=read(config['graph_path']);old=read(config['static_audit_path']);pi=read(config['dataset_path'])
 assert sha(ROOT/config['graph_path'])==old['graph_artifact']['sha256']
 static_by={r['model']:r for r in old['models']};models={m['model']:m for m in pi['models']}
 if len(graphs['models'])!=20 or len(models)!=20 or set(models)!=set(static_by):raise ValueError('Architecture coverage differs')
 family_config=yaml.safe_load((ROOT/config['family_config']).read_text())
 families={name:family for family,names in family_config['groups'].items() for name in names}
 cp_plan=read('artifacts/registrations/nvidia-large-batch-device-campaign-v1/plan.json')['checkpoints']
 architecture_records=[];batch_records=[];checks=0
 for m in graphs['models']:
  name=m['model'];meta=models[name];historical=static_by[name];cp=cp_plan[name]
  if m['status']!='verified' or meta['checkpoint_sha256']!=cp['sha256'] or sha(ROOT/cp['path'])!=cp['sha256']:raise ValueError('Graph/checkpoint identity differs')
  result=v6.architecture_features(m['graph'],meta['parameter_count'],meta['fp32_parameter_storage_bytes']);f=result['features']
  for key,source in [('total_macs_per_image','conv_linear_macs_per_image'),('conv_macs_per_image','conv_macs'),('linear_macs_per_image','linear_macs'),
       ('depthwise_conv_macs_per_image','depthwise_conv_macs'),('other_grouped_conv_macs_per_image','other_grouped_conv_macs'),
       ('conv_linear_io_elements_per_image','activation_io_elements_per_image'),('other_tensor_visits_per_image','other_tensor_visits')]:
   if f[key]!=historical[source]:raise ValueError('Historical graph recount mismatch: '+name+'/'+key)
   checks+=1
  architecture_records.append(dict(model=name,family_group=families[name],checkpoint_sha256=cp['sha256'],**result))
  for b in v6.BATCHES:
   batch_records.append(dict(feature_key=f'{name}:batch={b}',model=name,checkpoint_sha256=cp['sha256'],rule_version=v6.RULE,
    features=v6.batch_features(result,b),batch_scaling='Logical metadata scaling assumption, not measured allocations/traffic'))
  print('Derived',name,flush=True)
 batch_by={r['feature_key']:r for r in batch_records};conditions=[];fold_registry={};dataset_counts={};raw_runs=[]
 for dataset_id in config['target_datasets']:
  runs=normalized_runs(dataset_id,pi)
  rows=build_conditions(dataset_id,runs,batch_by,families,DATASET_BATCHES[dataset_id]);conditions.extend(rows)
  fold_registry[dataset_id]=nested_manifests(rows);dataset_counts[dataset_id]=dict(runs=len(runs),conditions=len(rows))
  raw_runs.extend(dict(dataset_id=dataset_id,**r) for r in runs)
  if dataset_id=='pi':
   for row in rows:
    orig=next(c for c in pi['conditions'] if c['condition_id']==row['source_condition_id'])
    if not math.isclose(row['targets']['forward_ms_per_image']['mean'],orig['amortized_forward_ms_per_image'],rel_tol=1e-12,abs_tol=1e-12):raise ValueError('Pi forward target mismatch')
    if not math.isclose(row['targets']['pipeline_ms_per_image']['mean'],orig['pipeline_ms_per_image'],rel_tol=1e-12,abs_tol=1e-12):raise ValueError('Pi pipeline mismatch')
 if len(batch_records)!=140 or len(architecture_records)!=20 or len(conditions)!=320 or len(raw_runs)!=960:raise ValueError('V6 coverage mismatch')
 if len({r['condition_id'] for r in conditions})!=320:raise ValueError('Cross-dataset condition collision')
 # Additional combined-family manifest only verifies a sensitivity-study invariant; no pooled primary data/fit.
 combined=nested_manifests(conditions)
 quality={}
 for dataset_id in config['target_datasets']:
  selected=[r for r in conditions if r['dataset_id']==dataset_id];quality[dataset_id]={}
  for name in v6.FEATURE_SETS:
   x=np.asarray([list(v6.representation(batch_by[r['feature_key']]['features'],name).values()) for r in selected],dtype=np.float64)
   mu=x.mean(axis=0);sd=x.std(axis=0);z=(x-mu)/np.where(sd==0,1,sd)
   # Descriptive predictor-only rank diagnostics; these statistics are not exported as a fitting scaler.
   design=np.column_stack([np.ones(len(z)),z])
   quality[dataset_id][name]=dict(rows=len(selected),columns=list(v6.FEATURE_SETS[name]),
    ranges={key:[float(x[:,j].min()),float(x[:,j].max())] for j,key in enumerate(v6.FEATURE_SETS[name])},
    constant_columns=[key for key,s in zip(v6.FEATURE_SETS[name],sd) if s==0],
    standardized_design_rank_including_intercept=int(np.linalg.matrix_rank(design)),column_count_including_intercept=design.shape[1],
    fitting_scaler=False,used_target_values=False)
 save(OUT/'architectures.json',dict(rule_version=v6.RULE,models=architecture_records))
 save(OUT/'batch_features.json',dict(rule_version=v6.RULE,feature_sets=v6.FEATURE_SETS,rows=batch_records))
 save(OUT/'condition_targets.json',dict(datasets=dataset_counts,conditions=conditions,energy_domains_separate=True,gpu_large_energy_ineligible=True))
 save(OUT/'normalized_source_runs.json',dict(runs=raw_runs))
 save(OUT/'folds.json',dict(primary_datasets=fold_registry,combined_sensitivity_invariant_only=combined))
 save(PUBLIC/'quality.json',quality)
 verify_hashes(hashes);verify_hashes(stage12['protected_hashes']);verify_hashes(prior['files'])
 if 'torch' in sys.modules or 'torchvision' in sys.modules:raise ValueError('Offline feature extraction imported an inference framework')
 save(PUBLIC/'verification.json',dict(status='verified_feature_stage3_no_v6_fitting',architecture_records=20,batch_records=140,condition_records=320,source_runs=960,
  architecture_numeric_features=len(architecture_records[0]['features']),batch_catalog_numeric_fields=len(batch_records[0]['features']),
  old_count_reconciliation_checks=checks,graph_nodes_revalidated=sum(len(r['node_audit']) for r in architecture_records),
  representations={k:len(v) for k,v in v6.FEATURE_SETS.items()},dataset_counts=dataset_counts,outer_folds_per_dataset=8,inner_folds_per_outer=7,
  unavailable_fields=list(architecture_records[0]['unavailable']),protected_previous_files=len(stage12['protected_hashes']),
  source_hashes=hashes,torch_imported=False,new_graph_execution=False,hardware_access=False,model_fit=False,word_edit=False))
 print('Verified20 architectures,140 batch descriptors,320 separate condition means,960 source runs; no fitting',flush=True)

if __name__=='__main__':main()
