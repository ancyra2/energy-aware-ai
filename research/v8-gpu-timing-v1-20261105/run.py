from common import *
import gzip,statistics as st

def main():
 OUT.mkdir(parents=True,exist_ok=False)
 rows=load_rows();cs=m.matrix();save(OUT/'rows.json',rows)
 pins={str(p.relative_to(ROOT)):sha(p) for p in [HERE/'run.py',HERE/'common.py',HERE/'SPEC.md',PRIOR/'modeling.py',FEATURE/'model-batch.json',ROOT/'artifacts/analysis/v6-static-features-v1-20261103/condition_targets.json']}
 save(OUT/'registration.json',dict(sources=pins,candidates=cs,training_cohort=20,unique_fit_budget=3108))
 for dataset in DATASETS:
  rr=[r for r in rows if r['dataset_id']==dataset]
  for target in TARGETS:
   dest=OUT/dataset/target;dest.mkdir(parents=True);cache={};preds=[];selections=[]
   def fit(tr,c):
    key=(c['id'],tuple(r['condition_id'] for r in tr))
    if key not in cache:
     s=m.fit_candidate(tr,[r['targets'][target]['mean'] for r in tr],c,authorized=True);s['training_condition_ids']=list(key[1]);s['fit_id']=str(len(cache));cache[key]=s
    return cache[key]
   def tune(tr):
    scores={c['id']:[] for c in cs}
    for g,itr,ite in v.folds(tr):
     assert_split(itr,ite)
     for c in cs:
      p=m.predict(fit(itr,c),ite);scores[c['id']].append(st.mean(abs(x-r['targets'][target]['mean']) for x,r in zip(p,ite)))
    groups={'joint':cs,**{g:[c for c in cs if c['group']==g] for g in ['F0','F1','F2','F3','F4']},**{g:[c for c in cs if c['method']==g] for g in ['ridge','nonnegative','physics','hybrid']}}
    chosen={g:min(cc,key=lambda c:st.mean(scores[c['id']])) for g,cc in groups.items()}
    selections.append(dict(training_condition_ids=[r['condition_id'] for r in tr],scores=scores,chosen={k:c['id'] for k,c in chosen.items()}));return chosen
   for g,tr,te in v.folds(rr):
    assert_split(tr,te);chosen=tune(tr)
    for alias,c in {**{c['id']:c for c in cs},**{'nested_'+k:c for k,c in chosen.items()}}.items():
     s=fit(tr,c)
     for r,p in zip(te,m.predict(s,te)):preds.append(dict(condition_id=r['condition_id'],model=r['model'],family_group=g,batch_size=r['batch_size'],method=alias,candidate_id=c['id'],fit_id=s['fit_id'],actual=r['targets'][target]['mean'],predicted=p))
   chosen=tune(rr)
   for c in cs:fit(rr,c)
   assert len(cache)==518
   with gzip.open(dest/'fits.jsonl.gz','wt') as f:
    for s in cache.values():f.write(json.dumps(s)+'\n')
   save(dest/'predictions.json',preds);save(dest/'metrics.json',metrics(preds));save(dest/'selections.json',selections)
   save(dest/'final.json',dict(chosen={k:c['id'] for k,c in chosen.items()},states=[s for s in cache.values() if len(s['training_condition_ids'])==len(rr)]))
   print(dataset,target,'complete',flush=True)
 verify(pins)
 save(OUT/'training-completion.json',dict(unique_states=3108,GPU_runs=0,transfer_evaluation_pending=True))
if __name__=='__main__':main()
