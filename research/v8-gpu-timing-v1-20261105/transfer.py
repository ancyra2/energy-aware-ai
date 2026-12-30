from common import *
def main():
 pool=feature_pool();forecasts=[]
 for d in DATASETS:
  test=[r for r in pool.values() if r['role']=='known_transfer6' and r['batch_size'] in ([8,16,32,64] if d=='gpu_large' else [1,2,4])]
  for t in TARGETS:
   final=read(OUT/d/t/'final.json');states={s['candidate']['id']:s for s in final['states']}
   for method,cid in final['chosen'].items():
    for r,p in zip(test,m.predict(states[cid],test)):forecasts.append(dict(dataset=d,target=t,method='nested_'+method,model=r['model'],family_group=r['family_group'],batch_size=r['batch_size'],predicted=p,actual=None))
 save(OUT/'frozen-transfer-forecasts.json',forecasts)
 save(OUT/'forecast-seal.json',{'sha256':sha(OUT/'frozen-transfer-forecasts.json')})
 lines=['# V8 GPU timing results','', 'Historical protocols only; no G pooling. Known-six retrospective transfer, no prospective claim. All14 predeclared candidates retained. No GPU execution or energy fitting.','']
 for t in TARGETS:
  lines+=['## '+t,'','| Protocol | V6 MAE | V8 MAE | V6 R² | V8 R² | MAE improvement % |','|---|---:|---:|---:|---:|---:|']
  for d in DATASETS:
   a=next(x for x in read(BASE/d/t/'metrics.json') if x['method']=='nested_physics_proxy' and x['scope']=='pooled');b=next(x for x in read(OUT/d/t/'metrics.json') if x['method']=='nested_joint' and x['scope']=='pooled')
   lines.append(f"| {d} | {a['mae']:.4f} | {b['mae']:.4f} | {a['r2']:.4f} | {b['r2']:.4f} | {100*(a['mae']-b['mae'])/a['mae']:.2f} |")
 transfer=[]
 for d in DATASETS:
  e=read(ROOT/f'artifacts/analysis/v6-{d.replace("_","-")}-prospective-evaluation-v1-20261104/evaluation.json');obs={(x['model'],x['batch_size']):x for x in e['condition_means']}
  for p in forecasts:
   if p['dataset']==d:transfer.append({**p,'actual':obs[p['model'],p['batch_size']][p['target']]})
 save(OUT/'transfer-predictions.json',transfer)
 mm=[]
 for d in DATASETS:
  for t in TARGETS:mm.extend(dict(dataset=d,target=t,**x) for x in metrics([p for p in transfer if p['dataset']==d and p['target']==t]))
 save(OUT/'transfer-metrics.json',mm)
 lines+=['','## Retrospective transfer','','| Protocol | Target | V8 R² | V8 MAPE % |','|---|---|---:|---:|']
 for x in mm:
  if x['method']=='nested_joint' and x['scope']=='pooled':lines.append(f"| {x['dataset']} | {x['target']} | {x['r2']:.4f} | {x['mape_percent']:.2f} |")
 lines+=['','Preliminary numerical report. Independent replay, OOD, regret and figure delivery remain pending; do not treat this as the final verified report.']
 (HERE/'PRELIMINARY.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
