"""Check the small-batch timing hypothesis using existing records only."""
from pathlib import Path
import hashlib,json,statistics as st
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/analysis'/Path(__file__).parent.name
DOC=ROOT/'docs/analysis'/Path(__file__).parent.name
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=ROOT/'artifacts/analysis/v10-device-energy-ranks-v1-20261109/conditions.json'
x=json.loads(p.read_text());sources={str(p.relative_to(ROOT)):sha(p)}
rows=[]
for model in sorted({r['model'] for r in x['g_short']}):
    a=[r for r in x['g_short'] if r['model']==model]
    b=[r for r in x['g_long'] if r['model']==model]
    short=st.mean(r['time_ms_per_image'] for r in a)
    long=st.mean(r['time_ms_per_image'] for r in b)
    rows.append(dict(model=model,short_ms_per_image=short,long_ms_per_image=long,
        short_to_long_time_ratio=short/long,
        short_mean_measured_pipeline_s=short*300/1000,
        long_mean_measured_pipeline_s=long*12288/1000))
cvs={}
for ns,dataset,key in [('v9-g-short300-dev32-modeling-v1-20261107','g_short_300_latest26_plus6_dev32','short'),
                       ('v9-dev32-intel-g-long-v1-20261107','g_long','long')]:
    p=ROOT/'artifacts/registrations'/ns/'rows.json'
    sources[str(p.relative_to(ROOT))]=sha(p)
    data=[r for r in json.loads(p.read_text()) if r['dataset_id']==dataset]
    cvs[key]=dict(development_conditions=len(data),median_energy_cv_percent=st.median(r['targets']['energy_j_per_image']['sample_cv_percent'] for r in data),
        median_pipeline_time_cv_percent=st.median(r['targets']['pipeline_ms_per_image']['sample_cv_percent'] for r in data))
record=dict(source_sha256=sources,models=rows,development_repeat_variation=cvs,
    short_slower_per_image_count=sum(r['short_ms_per_image']>r['long_ms_per_image'] for r in rows),
    median_short_to_long_time_ratio=st.median(r['short_to_long_time_ratio'] for r in rows),
    short_total_pipeline_shorter_count=sum(r['short_mean_measured_pipeline_s']<r['long_mean_measured_pipeline_s'] for r in rows),
    causal_effect_identified=False,hardware_jobs=0,model_fits=0)
dest=OUT/'timing-hypothesis-review.json'
if dest.exists():assert json.loads(dest.read_text())==record
else:
    with dest.open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
report='''# Küçük batch ve düşük GPU SHORT R² yorumu

13 Kasım 2026. Aynı 40 checkpoint’in kayıtlı süreleri incelendi. Her protokolde
batch ortalamaları eşit ağırlıklı karşılaştırıldı. SHORT, görüntü başına 40/40
modelde daha yavaştı. SHORT/LONG süre oranının ortancası 1,3867 idi.
Toplam ölçülen pipeline süresi ise SHORT’ta 40/40 modelde daha kısaydı.
SHORT 300, LONG 12.288 görüntü oluşumu içerdiğinden bu iki süre ifadesi ayrıdır.

ResNet50 için SHORT ortalama 5,7148 ms/görüntü ve koşu başına 1,7144 saniye,
LONG ortalama 4,4138 ms/görüntü ve koşu başına 54,2366 saniyeydi.

32 geliştirme CNN’inin koşul ortalamalarında, tekrar CV ortancaları:

| Protokol | Enerji CV % | Pipeline süresi CV % |
|---|---:|---:|
| SHORT300 | 18,9527 | 0,4564 |
| LONG | 2,1247 | 0,2647 |

Küçük batch’lerde başlatma ve senkronizasyon maliyetlerinin göreli payının
artması GPU davranışıyla uyumlu bir hipotezdir. NVIDIA, küçük işlerin
kernel başlatma maliyetiyle sınırlanabildiğini ve batch artışının bu durumda
throughput’u iyileştirebildiğini açıklar. Kaynak TensorRT belgesidir ve genel
CUDA mekanizmasına dayanak sağlar; mevcut PyTorch koşularının aynı darboğaza
sahip olduğunu kanıtlamaz.

Kaynak: https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html#enqueue-bound-workloads
Erişim: 13 Kasım 2026.

Daha uzun görüntü başına süre tek başına düşük R² gerektirmez. Tutarlı bir
batch etkisi uygun modelle öğrenilebilir. Kayıtlı SHORT sürelerinin görece
kararlı, enerji tekrarlarının daha değişken olması; kaynak/pencere davranışı,
oturum farkları ve özelliklerin yetersizliği gibi açıklamaların da açık
tutulmasını gerektirir. Bu çalışma düşük R²’nin nedenini belirlemez.
Batch büyüklüğü ve ölçüm uzunluğu birlikte değiştiğinden etkileri mevcut
karşılaştırmada ayrı ayrı tanımlanmamaktadır. Bunları ayırmak, aynı batch’te
farklı ölçüm uzunlukları ve aynı uzunlukta farklı batch’ler gerektirir.

Yeni koşu, sensör sorgusu, model eğitimi veya tez belgesi değişikliği yapılmadı.
Önceki karşılaştırma dosyaları ve mühürleri değiştirilmedi.
'''
dest=DOC/'TIMING_REVIEW_TR.md'
if dest.exists():assert dest.read_text()==report
else:
    with dest.open('x') as f:f.write(report)
dest=OUT/'timing-review-seal.json'
if dest.exists():assert dest.stat().st_size==0
with dest.open('w' if dest.exists() else 'x') as f:
    json.dump(dict(code_sha256=sha(__file__),files={str(p.relative_to(ROOT)):sha(p) for p in [OUT/'timing-hypothesis-review.json',DOC/'TIMING_REVIEW_TR.md']}),f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in record.items() if k not in ['models','source_sha256']},indent=2))
