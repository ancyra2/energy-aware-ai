import json,gzip,math,hashlib,statistics as st
from pathlib import Path
from energy_benchmark.benchmark import v6_timing as v
R=Path(__file__).resolve().parents[2]; H=Path(__file__).resolve().parent; O=R/'artifacts/analysis/gpu-g-product-modeling-v1-20261105'; B=R/'artifacts/analysis/gpu-g-modeling-v1-20261105'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows={r['condition_id']:r for r in read(B/'rows.json')}
with gzip.open(O/'fits.jsonl.gz','rt') as f: states={s['fit_id']:s for s in map(json.loads,f)}
assert len(states)==1036
for path,h in read(O/'registration.json')['sources'].items():assert sha(R/path)==h
preds=read(O/'predictions.json'); replay=0
for p in preds:
 if 'fit_id' not in p:continue
 s=states[p['fit_id']];r=rows[p['condition_id']]
 assert r['condition_id'] not in s['training_condition_ids']
 assert r['family_group'] not in {rows[x]['family_group'] for x in s['training_condition_ids']}
 q=v.predict(s,[r])['values'][0]
 assert math.isclose(q,p['quotient_prediction'],rel_tol=1e-8,abs_tol=1e-10)
 t=r['targets']['pipeline_ms_per_image']['mean']/1000 if p['method']=='B_measured_time_DIAGNOSTIC' else p['timing_prediction_s']
 assert math.isclose(q*t,p['predicted'],rel_tol=1e-8,abs_tol=1e-10); replay+=1
for event in read(O/'timing-contexts.json'):
 assert not set(event['train'])&set(event['test'])
 assert not {rows[x]['family_group'] for x in event['train']}&{rows[x]['family_group'] for x in event['test']}
metrics=read(O/'metrics.json')
for m in metrics:
 pp=[p for p in preds if p['method']==m['method'] and (m['scope']=='pooled' or p['family_group' if m['scope']=='family' else 'model']==m['group'])]
 y=[p['actual'] for p in pp]; err=[p['predicted']-p['actual'] for p in pp];den=sum((a-st.mean(y))**2 for a in y)
 vals={'mae':st.mean(abs(e) for e in err),'rmse':math.sqrt(st.mean(e*e for e in err)),'r2':1-sum(e*e for e in err)/den,'mape_percent':100*st.mean(abs(e/a) for e,a in zip(err,y))}
 for k,x in vals.items():assert math.isclose(x,m[k],rel_tol=1e-8,abs_tol=1e-10),(m['method'],k)
(O/'verification.json').write_text(json.dumps({'status':'passed','states':len(states),'replayed_predictions':replay,'metric_rows':len(metrics),'scope':'Saved quotient-state replay, product arithmetic, disjoint families, source hashes, independent scalar metrics; no independent solver refit'},indent=2)+'\n')
direct=read(B/'gpu_g_large/gpu_device_counter_j_per_image/metrics.json')
lines=['# 240 koşuluk G kampanyası: enerji modelleme karşılaştırması','', '240 koşu = 20 mimari × 4 batch (8,16,32,64) × 3 tekrar. Modelleme 80 koşul ortalaması üzerinde, 8 dış aile ve 7 iç aile katlamasıyla yapıldı. Altı ek mimari bu sonuçlara dahil değildir.','', '## Doğrudan enerji tahmini','', '| Yöntem | R² | MAE (J/görüntü) | RMSE | MAPE % |','|---|---:|---:|---:|---:|']
for m in direct:
 if m['scope']=='pooled' and (m['method'].startswith('nested_') or m['method']=='training_median'):lines.append(f"| {m['method']} | {m['r2']:.6f} | {m['mae']:.6f} | {m['rmse']:.6f} | {m['mape_percent']:.3f} |")
lines+=['','## Oran × tahmini süre yaklaşımı','', 'Q = ortalama sayaç enerjisi / ortalama pipeline süresi. Q fiziksel güç olarak doğrulanmış değildir. Süre için önceden belirlenen physics_proxy_3 yolunun yeni G verisindeki, aynı eğitim katlamalarına ait katsayıları kullanıldı. 28 oran modeli, 1036 benzersiz uyum tamamlandı. Bu ek karşılaştırma önceki sonuçlar bilinirken yapılmıştır.','', '| Yöntem | R² | MAE (J/görüntü) | RMSE | MAPE % |','|---|---:|---:|---:|---:|']
for m in metrics:
 if m['scope']=='pooled' and not m['method'].startswith('B_preset'):lines.append(f"| {m['method']} | {m['r2']:.6f} | {m['mae']:.6f} | {m['rmse']:.6f} | {m['mape_percent']:.3f} |")
lines+=['','B_energy_selected iç katlamada enerji hatasına; B_quotient_selected oran hatasına göre seçim yapar. Ölçülmüş süre kullanan DIAGNOSTIC satırı statik tahmin başarısı değildir; gerçek süreyi önceden bilmek gerekir. Sabit eğitim-medyanı oranı güçlü bir referanstır; karmaşık oran modelinin mutlaka katkı sağladığı söylenemez.','', '## Eski sonuçlarla anlamlı karşılaştırma','', '- Eski büyük-batch enerji etiketleri V7 modellemesine uygun bulunmamıştı. Bu nedenle aynı protokol ve hedefte eski→yeni enerji R² farkı verilemez.', '- Eski küçük-batch (1/2/4) GPU enerji fiziksel vekil modellerinin R² değerleri kısa/uzun protokolde yaklaşık 0,851/0,866; hibrit 0,829/0,859 idi. Yeni batch, ölçüm protokolü ve etiketler farklıdır; bunlar bağlamsal karşılaştırmadır.', '- Önceki yaklaşık 0,60 enerji R² değerleri ayrı altı mimari testiyle ilgiliydi. Yeni 20 mimarinin dış-katlama sonucu 0,960 bu testin yerine geçmez. Yeni G altı-mimari testi henüz yok.', '- Eski/yeni ortak seçimli ileri-geçiş süre R²: 0,973396/0,973143; pipeline: 0,938247/0,934076. Sürede genel bir iyileşme yok; benzer düzeydeler.', '- Enerji tekrar CV medyanı yaklaşık %45,08’den %3,13’e indi; önceki iki katına sıçrama yeni kampanyada tekrarlanmadı. Ancak sayaç/integral uyuşmazlığı yeni kampanyada %5,60–56,38; fiziksel enerji doğruluğu kanıtlanmış değildir.', '', 'Birincil doğrudan seçim prosedürü R²=0,932108; Elastic Net ailesinin ayrı sonucu 0,960280. Dış sonuçlara bakıp kazananı birincil sonuç ilan etmiyoruz. Oran×süre seçimli prosedürü 0,877666 ile doğrudan yaklaşımı geçmedi. Tüm 28 sabit ayar, kötü sonuçlar dahil, JSON metriklerinde korunmuştur. Dört kullanılamayan boosting ayarı çalıştırılmış sayılmamıştır.','', '## Doğrulama','',f'{replay} kayıtlı oran tahmini yeniden oynatıldı; {len(metrics)} metrik satırının MAE/RMSE/R²/MAPE değerleri bağımsız hesaplandı. Eğitim/test aile ayrımı ve kaynak özetleri doğrulandı. GPU koşusu yapılmadı.']
(H/'REPORT.md').write_text('\n'.join(lines)+'\n')
files=list(H.glob('*'))+list(O.glob('*'))
(H/'seal.json').write_text(json.dumps({'files':{str(p.relative_to(R)):sha(p) for p in files if p.is_file() and p.name!='seal.json'}},indent=2)+'\n')
print('Verified and report sealed')
