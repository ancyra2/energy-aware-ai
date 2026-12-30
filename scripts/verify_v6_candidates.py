#!/usr/bin/env python3
"""Verify exported identity and independent math; never invoke a fitter."""
import gzip
import importlib.util
import json
import math
from pathlib import Path
from energy_benchmark.models.v6_candidates import predict_candidate,sha

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/models/v6-timing-candidates-v1-20261103'
PUBLIC=ROOT/'docs/analysis/v6-candidate-lock-v1-20261103'
def read(p):return json.loads(p.read_text())


def main():
    reg=read(OUT/'registration.json')
    for n,h in {**reg['protected_hashes'],**reg['sources']}.items():assert sha(ROOT/n)==h,n
    index=read(OUT/'bundle.json');assert len(index['models'])==28 and sum(m['primary'] for m in index['models'])==10
    for n,h in index['runtime_code_hashes'].items():assert sha(ROOT/n)==h,n
    catalog=read(OUT/'descriptor-catalog.json');original=read(ROOT/'artifacts/analysis/v6-static-features-v1-20261103/batch_features.json')
    assert catalog==original
    bykey={r['feature_key']:r for r in catalog['rows']}
    conditions=read(ROOT/'artifacts/analysis/v6-static-features-v1-20261103/condition_targets.json')['conditions']
    spec=importlib.util.spec_from_file_location('independent',ROOT/'scripts/verify_v6_gpu_timing.py')
    independent=importlib.util.module_from_spec(spec);spec.loader.exec_module(independent)
    archive_cache={};checked=0;maxdelta=0.;model_checks=[]
    for entry in index['models']:
        path=OUT/entry['path'];assert sha(path)==entry['sha256'];state=read(path)
        archive=entry['source_state_archive']
        if archive not in archive_cache:archive_cache[archive]={s['fit_id']:s for s in map(json.loads,gzip.open(ROOT/archive,'rt'))}
        assert state==archive_cache[archive][entry['source_fit_id']]
        final=read(ROOT/entry['source_final']);assert final['selected'][entry['procedure']]==entry['preset']
        assert final['candidate_fit_ids'][entry['preset']]==entry['source_fit_id']
        rr=[r for r in conditions if r['dataset_id']==entry['dataset']]
        assert set(state['training_condition_ids'])=={r['condition_id'] for r in rr}
        rows=[]
        for r in rr:
            f=dict(bykey[r['feature_key']]['features']);b=r['batch_size'];f.update(batch_is_2=int(b==2),batch_is_4=int(b==4));rows.append(dict(features=f))
        expected,_=independent.predict(state,rows)
        variant=next(k for k,v in index['variants'].items() if v==entry['procedure'])
        for r,e in zip(rr,expected):
            out=predict_candidate(OUT,entry['dataset'],entry['target'],bykey[r['feature_key']],variant)
            assert math.isclose(out['predicted_ms_per_image'],float(e),rel_tol=2e-8,abs_tol=2e-9)
            maxdelta=max(maxdelta,abs(out['predicted_ms_per_image']-float(e)));checked+=1
            if entry['primary']:
                primary=predict_candidate(OUT,entry['dataset'],entry['target'],bykey[r['feature_key']])
                assert primary==out
        model_checks.append(dict(dataset=entry['dataset'],target=entry['target'],procedure=entry['procedure'],preset=entry['preset'],original_final_state_identical=True,known_training_descriptors_checked=len(rr)))
    assert checked==1760
    cards=read(OUT/'model-cards.json');assert len(cards)==28
    for card in cards:
        finalpath=ROOT/card['source_final'];mm=read(finalpath.parent/'metrics.json')
        assert card['existing_procedure_oof_metrics']==next(m for m in mm if m['scope']=='pooled' and m['method']==card['procedure'])
    for n,h in reg['protected_hashes'].items():assert sha(ROOT/n)==h,n
    result=dict(status='passed',models_identical_to_original_final_states=28,primary_routes=10,known_descriptor_replays=checked,
        max_absolute_independent_difference=maxdelta,metric_card_linkage_checks=28,prior_protected_files_verified=len(reg['protected_hashes']),
        new_fits=0,new_device_runs=0,new_architectures_measured=0,interpretation='Serialization/runtime check on known training descriptors; not an accuracy or prospective test',model_checks=model_checks)
    for p in (OUT/'verification.json',PUBLIC/'verification.json'):p.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
