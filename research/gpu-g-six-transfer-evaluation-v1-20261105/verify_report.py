import json,math,statistics as st,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;O=R/'artifacts/analysis/gpu-g-six-transfer-evaluation-v1-20261105'
def read(p):return json.loads(p.read_text())
ps=read(O/'predictions.json');ms=read(O/'metrics.json'); frozen=read(R/'research/gpu-g-six-transfer-v1-20261105/frozen-predictions.json')
lookup={(p['target'],p['method'],p['condition_id']):p for p in ps}
for p in frozen:assert lookup[p['target'],p['method'],p['condition_id']]['predicted']==p['predicted'] and p['actual'] is None
for m in ms:
 pp=[p for p in ps if p['target']==m['target'] and p['method']==m['method'] and (m['scope']=='pooled' or p['model' if m['scope']=='model' else 'batch_size']==m['group'])]
 y=[p['actual'] for p in pp];e=[p['predicted']-p['actual'] for p in pp];d=sum((a-st.mean(y))**2 for a in y)
 vals={'mae':st.mean(abs(a) for a in e),'rmse':math.sqrt(st.mean(a*a for a in e)),'r2':1-sum(a*a for a in e)/d,'mape_percent':100*st.mean(abs(a/b) for a,b in zip(e,y))}
 for k,val in vals.items():assert math.isclose(val,m[k],rel_tol=1e-9,abs_tol=1e-9)
cs=read(R/'artifacts/analysis/gpu-g-six-transfer-review-v1-20261105/condition-summary.json')
cv=[c['metrics']['energy_j']['sample_cv_percent'] for c in cs]
lines=['# G protokolü: 20 eğitim / 6 test sonuçları','', '72 koşunun protokol denetimi geçti. 6 mimari × batch 8/16/32/64 × 3 tekrar; skorlar 24 koşul ortalaması üzerinde. Test verisiyle yeniden eğitim veya yöntem seçimi yapılmadı. Önceden sabitlenen 2592 tahmin değişmeden değerlendirildi; eğitim medyanı referansı ayrıca raporlandı.','',f'Enerji tekrar CV medyanı %{st.median(cv):.3f}; en yüksek %{max(cv):.3f}. Bunlar fiziksel kalibrasyon kanıtı değildir.','', '## Yöntem aileleri ve ana prosedür','', '| Hedef | Yöntem | R² | MAE | RMSE | MAPE % |','|---|---|---:|---:|---:|---:|']
for m in ms:
 if m['scope']=='pooled' and (m['method'].startswith('nested_') or m['method']=='training_median'):lines.append(f"| {m['target']} | {m['method']} | {m['r2']:.6f} | {m['mae']:.6f} | {m['rmse']:.6f} | {m['mape_percent']:.3f} |")
lines+=['','Enerji MAE/RMSE birimi J/görüntü; süreler ms/görüntü. nested adları eğitimdeki seçim prosedürünü ifade eder; bu testte yeniden iç doğrulama yapılmadı.','', '## Ana enerji prosedürünün model bazındaki hatası','', '| Model | R² (4 batch) | MAPE % |','|---|---:|---:|']
for m in ms:
 if m['target']=='gpu_device_counter_j_per_image' and m['method']=='nested_joint' and m['scope']=='model':lines.append(f"| {m['group']} | {m['r2']:.6f} | {m['mape_percent']:.3f} |")
lines+=['','Her modelde yalnız dört batch vardır; gerçek değerler birbirine yakınken R² çok büyük negatif olabilir. Bu değerler korunmuştur; mutlak ve yüzde hatalarla birlikte okunmalıdır.','', '## Yorum','', 'Ana prosedür enerji R²=0,527036, ileri-geçiş R²=0,557642, pipeline R²=0,655637. Önceki 20 model üzerindeki çapraz doğrulama skorları yeni altı mimariye taşınmadı. Özellikle ConvMixer ana enerji prosedüründe %45,64 MAPE ile zorlayıcıdır; bu bir neden analizi değildir.','', 'Ayrı yöntem ailesi karşılaştırmasında spline enerji R²=0,853498 ile yüksek; hibrit MAPE=%9,648 ile düşük hata verdi. R² ve MAPE farklı özellikleri ölçer. Bu test sonuçlarına göre kazananı seçip bağımsız ana sonuç olarak ilan etmiyoruz. Tüm sabit 28 ayarın, model/batch skorlarının ve batch seçim hatalarının JSON kayıtları korunmuştur.','', 'Eski yaklaşık 0,60 GPU enerji skorları başka batch/protokoldeki altı-model testleridir; aynı koşullu iyileşme iddiası yapılamaz. Yeni ölçümlerin daha tutarlı olması, görülmemiş mimarilere genellemenin otomatik düzeleceği anlamına gelmedi. Daha önce görülen tarihsel altı-model sonuçları ve ConvMixer tanı koşuları nedeniyle tamamen kör keşif testi değildir.','', 'Bu değerlendirme önceden dondurulmuş doğrudan enerji ve iki süre hedefini kapsar. Ayrı oran×süre uzantısı bu dondurulmuş tahmin kümesinde bulunmaz.','',f'Kontrol: {len(ms)} metrik satırının R²/MAE/RMSE/MAPE değerleri bağımsız yeniden hesaplandı; {len(frozen)} tahmin önceden dondurulmuş değerleriyle birebir karşılaştırıldı.']
(H/'REPORT.md').write_text('\n'.join(lines)+'\n')
(O/'verification.json').write_text(json.dumps({'status':'passed','metric_rows':len(ms),'frozen_predictions_unchanged':len(frozen),'energy_cv_median_percent':st.median(cv),'energy_cv_max_percent':max(cv)},indent=2)+'\n')
files=[p for p in list(H.glob('*'))+list(O.glob('*')) if p.is_file() and p.name!='seal.json']
(H/'seal.json').write_text(json.dumps({'files':{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}},indent=2)+'\n')
print((O/'verification.json').read_text())
