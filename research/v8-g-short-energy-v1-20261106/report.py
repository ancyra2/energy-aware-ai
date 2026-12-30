"""Report new G short only and a separately labelled long comparison."""
import csv
import io
from collections import Counter
import models
from common import *
from run_v2 import FINAL

CORE = ('V5_procedure', 'G_ridge', 'G_elastic_net', 'G_physics_proxy', 'G_hybrid', 'G_joint',
        'G_D_energy_selected', 'G_D_ridge', 'V8_A_ridge', 'V8_B_nonnegative', 'V8_C_hybrid', 'V8_joint')

def write(path, value):
    with path.open('x') as stream:
        stream.write(value.rstrip()+'\n')

def table(rows, columns):
    def fmt(v):
        return '—' if v is None else f'{v:.6f}' if isinstance(v, float) else str(v).replace('|', '/')
    return '\n'.join(['| '+' | '.join(t for t, _ in columns)+' |', '| '+' | '.join('---' for _ in columns)+' |']+
        ['| '+' | '.join(fmt(r.get(k)) for _, k in columns)+' |' for r in rows])

def export(name, rows):
    save(FINAL/(name+'.json'), rows)
    if rows:
        b = io.StringIO()
        writer = csv.DictWriter(b, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)
        write(FINAL/(name+'.csv'), b.getvalue())

def main():
    audit = read(FINAL/'independent-verification.json')
    assert audit['status'] == 'passed'
    mm, pp, rr, oo = [read(FINAL/n) for n in ('metrics.json', 'predictions.json', 'regret.json', 'ood.json')]
    pooled = [m for m in mm if m['scope'] == 'pooled']
    for name, rows in [('comparison-all', pooled), ('predictions-all', pp), ('batch-regret-all', rr), ('ood-all', oo)]:
        export(name, rows)
    for scope in ('family', 'model', 'batch'):
        export(scope+'-errors', [m for m in mm if m['scope'] == scope])
    get = lambda co, method: next(m for m in pooled if m['cohort'] == co and m['method'] == method)
    cols = [('Yöntem', 'method'), ('MAE J/image', 'mae'), ('RMSE', 'rmse'), ('R²', 'r2'), ('MAPE %', 'mape_percent'), ('Median APE %', 'median_ape_percent'), ('Equal-family MAE', 'equal_family_mae'), ('Worst-family MAPE %', 'worst_family_mape_percent')]
    tables = {co: table([get(co, m) for m in CORE], cols) for co in ('historical_oof', 'additional6_retrospective')}
    write(HERE/'COMPARISON.md', '# Yeni G short: ayrı model sonuçları\n\nBirim J/görüntü; yalnız batch1/2/4,300 ölçülen görüntü. V5 burada aynı orijinal prosedürün yeni-short referansıdır; korunmuş eski V5 katsayıları değiştirilmedi. G_* referanslar aynı yeni-short üzerinde ayrı öğrenildi.\n\n## 20 CNN: nested aile-dışı doğrulama\n\n'+tables['historical_oof']+'\n\n## 6 CNN: retrospektif aktarım testi\n\n'+tables['additional6_retrospective']+'\n\n## Tüm sabit adaylar ve kontroller\n\n'+table(pooled, [('Kohort', 'cohort')]+cols))

    long = read(ROOT/'artifacts/analysis/v8-g-long-energy-v1-20261106/metrics.json')
    cross = []
    for method in ('V8_A_ridge', 'V8_B_nonnegative', 'V8_C_hybrid', 'V8_joint'):
        for co in ('historical_oof', 'additional6_retrospective'):
            for protocol, metric in [('new_G_short_1_2_4', get(co, method)), ('new_G_long_8_16_32_64', next(m for m in long if m['method'] == method and m['cohort'] == co and m['scope'] == 'pooled'))]:
                cross.append(dict(protocol=protocol, cohort=co, method=method, **{k: metric[k] for k in ('n', 'mae', 'rmse', 'r2', 'mape_percent')}))
    export('short-long-comparison', cross)
    distributions = []
    for protocol, dirname in [('new_G_short_1_2_4', FINAL), ('new_G_long_8_16_32_64', ROOT/'artifacts/analysis/v8-g-long-energy-v1-20261106')]:
        for co, filename in [('historical_oof', 'historical-rows.json'), ('additional6_retrospective', 'transfer-rows.json')]:
            rows = read(dirname/filename)
            y = [r['targets'][ENERGY]['mean'] for r in rows]
            distributions.append(dict(protocol=protocol, cohort=co, n=len(y), mean=st.mean(y), min=min(y), max=max(y), target_variance=st.pvariance(y), target_sd=st.pstdev(y)))
    export('target-distributions', distributions)
    write(HERE/'SHORT_LONG.md', '''# Short ve long karşılaştırması

Short yeni G batch1/2/4 ve300 görüntü; long yeni G batch8/16/32/64 ve12.288
görüntüdür. İki protokol eğitimde veya skor hesabında birleştirilmedi. Batch,
iş yükü, toplama zamanı ve kısa-pencere kaynak davranışı birlikte farklıdır;
farkları yalnız duration'ın nedensel etkisi diye yorumlayamayız.

'''+table(cross, [('Protokol', 'protocol'), ('Kohort', 'cohort'), ('Yöntem', 'method'), ('Koşul', 'n'), ('MAE', 'mae'), ('RMSE', 'rmse'), ('R²', 'r2'), ('MAPE %', 'mape_percent')])+'''

'''+table(distributions, [('Protokol', 'protocol'), ('Kohort', 'cohort'), ('Mean J/image', 'mean'), ('Min', 'min'), ('Max', 'max'), ('Hedef varyansı', 'target_variance')])+'''

R²=1−MSE/target_variance. Farklı kümelerdeki R² artışı aynı mutlak hatanın
azaldığını göstermez. B long altılı R²0,917144/MAPE%7,280545 iken short
0,735768/%17,692101. Short B'nin20-CNN CV R²'si−8,994348: transferdeki
pozitif skor tarihsel aile başarısızlığını geçersiz kılmaz. Eski long sayıları
değişmedi; yeni short analizinin daha zayıf sonucu aynen korunur.
''')

    special = [m for m in mm if m['scope'] == 'model' and m['group'] in ('convnext_tiny', 'convmixer_1024_20_ks9_p14', 'repvgg_a0', 'mobileone_s0') and m['method'] in CORE]
    export('special-architectures', special)
    # Explicit mathematical contribution audit of the observed B failure.
    states = []
    with gzip.open(FINAL/'fits.jsonl.gz', 'rt') as stream:
        states = [json.loads(line) for line in stream]
    byfit = {s['fit_id']: s for s in states}
    allrows = read(FINAL/'historical-rows.json')
    decomposition = []
    names = ('intercept', 'spatial_grouped_MAC', 'depthwise_MAC', 'pointwise_MAC', 'linear_MAC', 'other_logical_bytes', 'logical_bytes_amortized_weights', 'inverse_batch')
    for p in pp:
        if p['method'] != 'V8_B_nonnegative' or p['model'] != 'convnext_tiny':
            continue
        s = byfit[p['fit_id']]
        r = next(r for r in allrows if r['condition_id'] == p['condition_id'])
        tr = [r for r in allrows if r['condition_id'] in s['training_condition_ids']]
        x = models.design([r], s['candidate'])[0]
        contribution = (np.r_[1., x/s['scale']]*s['beta']).tolist()
        assert math.isclose(sum(contribution), p['predicted'], rel_tol=1e-10)
        decomposition.append(dict(batch=p['batch_size'], candidate=s['candidate']['id'], actual=p['actual'], predicted=p['predicted'],
            training_max_linear_MAC=max(r['features']['linear_macs_per_image'] for r in tr), heldout_linear_MAC=r['features']['linear_macs_per_image'], contributions=dict(zip(names, contribution, strict=True))))
    export('convnext-cost-decomposition', decomposition)
    write(HERE/'SPECIAL_ARCHITECTURES.md', '''# Özel mimariler ve B modelinin ağır başarısızlığı

'''+table(special, [('Kohort', 'cohort'), ('CNN', 'group'), ('Yöntem', 'method'), ('MAE', 'mae'), ('R²', 'r2'), ('MAPE %', 'mape_percent')])+'''

B tarihsel ConvNeXt fold'unda alpha0 seçti. Eğitimde en yüksek Linear MAC
119.578.624 iken dışarıdaki ConvNeXt4.161.805.824 Linear MAC içerir (yaklaşık
34,8 kat). Öğrenilen lineer maliyet katkısı tek başına yaklaşık4,9217 J/image;
toplam tahmin batch1/2/4 için5,4075/5,2916/5,2337 iken etiketler
0,7232/0,5848/0,4199'dur. Mimari MAE4,73497 J/image, MAPE%866,3067.

Bu, kaydedilmiş regresyon denklemindeki ekstrapolasyonun somut hesabıdır;
gerçek Linear katmanlarının4,92 J tükettiği iddiası değildir. Katsayı katkıları
convnext-cost-decomposition.csv/JSON içinde. Bu fold çıkarılmadı, katsayılar
düzeltilmedi ve sonradan alpha değiştirilmedi. B'nin altılı R²0,7358 sonucu bu
başarısızlığı gizlemez: altılıda bu tarihsel ConvNeXt fold'u yoktur ve son model
ConvNeXt dahil bütün20 mimariden öğrenmiştir.

ConvMixer short MAPE: V8 A/joint%66,08; B%31,63; C%51,42. RepVGG A%96,98.
V6 veya long süre hatası düzeltilmiş sayılmaz; yeni enerji değerlendirmesidir.
''')
    family = [m for m in mm if m['scope'] == 'family' and m['cohort'] == 'historical_oof' and m['method'] in CORE]
    write(HERE/'FAMILY_ERRORS.md', '# Aile bazında hatalar\n\nSekiz konservatif aile korunur. Her CNN’in üç batch’i/tekrarları aynı fold içinde;20 bağımsız mimari,60 koşul vardır. Negatif R² satırları silinmedi.\n\n'+table(family, [('Yöntem', 'method'), ('Aile', 'group'), ('MAE', 'mae'), ('R²', 'r2'), ('MAPE %', 'mape_percent')]))
    ablation = [m for m in pooled if m['method'] in ('V8_F0_control', 'V8_F1', 'V8_F2', 'V8_F3', 'V8_A_ridge')]
    write(HERE/'FEATURE_AUDIT.md', '''# Hazır feature dataset ve ablation

26 CNN'in önceden çıkarılan katman/operatör/graph verileri yeniden çıkarılmadı.
60 training+18 transfer feature satırı model/batch/checkpoint ile bağlandı. F0
V6 operator_mix, F1 operator proportions, F2 layer geometry, F3 graph; F4 cost
göstergeleri. En fazla8 Ridge girdisi,7 B girdisi,1 C residual girdisi. Mantıksal
tensor erişimi fiziksel DRAM trafiği, saved-call sayısı CUDA kernel sayısı değildir.
Katman başına bağımsız enerji etiketi üretilmedi.

'''+table(ablation, [('Kohort', 'cohort'), ('Grup', 'method'), ('MAE', 'mae'), ('R²', 'r2'), ('MAPE %', 'mape_percent')])+'''

V5 referansı için gereken batch_is_2/batch_is_4 sütunları batch kimliğinden
deterministik türetildi; V8 49-alanlı eski feature kümesi değiştirilmedi. Bu iki
alan V5 schema adapter'ıdır, hedefe dayalı yeni özellik seçimi değildir.
''')
    save(FINAL/'feature-dataset-index.json', {str(p.relative_to(ROOT)): sha(p) for p in FEATURE.glob('*.json')})

    regret_summary = []
    for co in ('historical_oof', 'additional6_retrospective'):
        for method in sorted({r['method'] for r in rr}):
            group = [r for r in rr if r['cohort'] == co and r['method'] == method]
            for policy in ('predicted', 'always_smallest', 'always_largest', 'training_policy'):
                regret_summary.append(dict(cohort=co, method=method, policy=policy, models=len(group), choices=dict(Counter(r['choices'][policy] for r in group)),
                    mean_regret_percent=100*st.mean(r['regret'][policy] for r in group), max_regret_percent=100*max(r['regret'][policy] for r in group), optimal=sum(abs(r['regret'][policy]) < 1e-12 for r in group)))
    export('batch-regret-summary', regret_summary)
    write(HERE/'BATCH_SELECTION.md', '''# Batch regret

Regret=seçilen batch gözlenen J/image / aynı CNN'in en düşük gözlenen J/image−1.
Eğitim politikası training-only equal-family normalized-cost ile kurulur.

'''+table([r for r in regret_summary if r['method'] in CORE and r['policy'] in ('predicted', 'always_largest')], [('Kohort', 'cohort'), ('Yöntem', 'method'), ('Politika', 'policy'), ('Mean regret %', 'mean_regret_percent'), ('Max regret %', 'max_regret_percent'), ('Optimal', 'optimal')])+'''

V8 A/B/C/joint her mimaride batch4 seçer, always4 ile aynı: tarihsel ortalama
%4,3530, maksimum%31,1356; altılı ortalama%3,4148, maksimum%13,0170.
G D energy-selected bir tarihsel modelde batch2 seçerek ortalamayı%3,0571'e
indirir. Bu sayısal bir karar farkıdır; yüksek tekrar CV nedeniyle kararlı fiziksel
enerji optimumu iddiası değildir. V8 regresyonları batch kazancı sağlamadı.
''')
    ood_summary = []
    for co in ('historical_oof', 'additional6_retrospective'):
        for g in ('F0', 'F1', 'F2', 'F3', 'F4'):
            group = [r for r in oo if r['cohort'] == co and r['group'] == g and r['condition_id'].endswith('batch=1')]
            ood_summary.append(dict(cohort=co, group=g, architectures=len(group), range_warnings=sum(bool(r['out_of_range_columns']) for r in group),
                distance_warnings=sum(r['distance_warning'] for r in group), unseen_configs=sum(bool(r['unseen_operator_configurations']) for r in group)))
    export('ood-summary', ood_summary)
    extremes = []
    for co in ('historical_oof', 'additional6_retrospective'):
        for method in CORE:
            r = max((p for p in pp if p['cohort'] == co and p['method'] == method), key=lambda r: abs(r['predicted']-r['actual'])/r['actual'])
            extremes.append(dict(cohort=co, method=method, model=r['model'], batch=r['batch_size'], actual=r['actual'], predicted=r['predicted'], ape_percent=100*abs(r['predicted']-r['actual'])/r['actual']))
    export('extreme-predictions', extremes)
    write(HERE/'OOD.md', '# OOD ve ekstrapolasyon\n\nTraining-only range ve95th-percentile nearest-architecture distance; her CNN’den tek batch1 statik satır, batch koordinatları çıkarılmış. Tam Conv imza yeniliği ayrı uyarı; etiketler eşik kurmaz. Hiçbir uyarı kırpma/fallback başlatmaz.\n\n'+table(ood_summary, [('Kohort', 'cohort'), ('Grup', 'group'), ('CNN', 'architectures'), ('Range', 'range_warnings'), ('Distance', 'distance_warnings'), ('Unseen', 'unseen_configs')])+'\n\n'+table(extremes, [('Kohort', 'cohort'), ('Yöntem', 'method'), ('CNN', 'model'), ('Batch', 'batch'), ('Etiket', 'actual'), ('Tahmin', 'predicted'), ('APE %', 'ape_percent')]))
    diagnostics = [dict(fit_id=s['fit_id'], kind=s['fit_kind'], target=s['target'], candidate=s['candidate']['id'], training_conditions=len(s['training_condition_ids']),
        rank=s.get('design_rank'), condition=s.get('design_condition'), coefficients=s.get('beta', s.get('coefficients')), scales=s.get('scale', s.get('scales')), means=s.get('mean', s.get('means'))) for s in states]
    export('fit-diagnostics', diagnostics)
    final = read(FINAL/'final-models.json')
    write(HERE/'MODEL_CARDS.md', '# Son modeller ve katsayı kayıtları\n\nfinal-models.json bütün all20 parametrelerini, fits.jsonl.gz2701 inner/outer/final durumu taşır. Son all20 durumlar CV skorlarını üretmez. Eğitim skoru raporlanmadı. C yalnız tek residual katsayısı öğrenir; aynı-context yeni-short fizik tabanı değişmez. B katsayıları istatistiksel maliyetlerdir, fiziksel operatör Joule ölçümleri değildir. Rank/conditioning ve katsayılar fit-diagnostics.csv/JSON içinde.\n\n'+table([dict(alias=k, **v) for k, v in final['choices'].items()], [('Prosedür', 'alias'), ('Tip', 'kind'), ('Son aday', 'candidate_id')]))
    quality = read(ROOT/'research/gpu-g-short-summary-v1-20261106/summary.json')
    export('measurement-quality', quality)
    write(HERE/'MEASUREMENT_QUALITY.md', '''# Yeni G short enerji kaynağı

234 protokol-denetimli koşu:20×3×3=180;6×3×3=54. Batch1/2/4,40 warm-up
görüntü (40/20/10 batch),300 measured görüntü (300/150/75 batch),100 kimlik×3,
FP32/dört thread ve G collector. Her koşuda iki endpoint total-energy çağrısı,
aralık içi energy sorgusu0. Yeni hardware run veya veri düzeltmesi yoktur.

Training enerji CV medyan%23,5152, maksimum%63,4768; aktarım medyan%25,4938,
maksimum%47,1324. Pipeline CV medyanları yaklaşık%0,476/%0,519. Tüm tekrarlar
ve ortalamalar korundu; yüksek-CV veya kötü tahminli CNN'ler çıkarılmadı.

Sayaç/power-integral farkları training%92,73–1854,81, aktarım%81,43–1269,65.
Kısa güç örnekleri ortalama/update/başlangıç-kuyruk ve pencere etkilerine duyarlı;
bu farkın nedeni burada kanıtlanmadı. Bu sonuçtan yeni fiziksel GPU tüketiminin
bu kadar değiştiği veya G long'da giderilen iki kat sıçramanın aynı mekanizmayla
geri geldiği çıkarılamaz. Hiçbir correction/integral substitution yapılmadı.

Buradaki target yeni-short NVML-device sayaç etiketidir; kalibre edilmiş fiziksel
GPU/process/bütün laptop enerjisi değildir. D yalnız sayaç/pipeline bölümü ile
tahmini sürenin çarpımıdır; gerçek süre prediction girdisi olmadı. Ölçüm belirsizliği
ile model ekstrapolasyonunu ayrı tutuyoruz: ikisi de sonuçları sınırlar, ancak
bütün tahmin hatalarının ölçümden kaynaklandığı kanıtlanmış değildir.
''')
    write(HERE/'REPRODUCIBILITY.md', f'''# Yeniden denetim

SPEC ve adaylar fitting öncesinde registration.json ile kilitlendi. İlk deneme
V5 için batch_is_2 eksik olduğu için ilk fold tamamlanmadan durdu. Orijinal
failure.json, kaynaklar ve girişler korundu. run_v2.py sadece batch_is_2/
batch_is_4 deterministik adapter'ını ekleyerek recovery-v2'ye yazar; hedef,
V8 feature tanımı, grid ve aileler değişmedi. Altı cihazsız test geçti.

Yeni short:1184 reference-energy,37 fixed-route pipeline,1036 quotient,444 V8
durumu; toplam2701. Eski V5/V6/V7/G/V8 modelleri değiştirilmedi.234 raw endpoint
ve görüntü normalizasyonu,5226 tahmin,3216 metrik,1742 regret,390 OOD ve2315
pinned kod/girdi doğrulandı. V8 ve lineer referans katsayıları augmented least-
squares, fizik tabanları KKT ile ayrı kontrol edildi. Quotient/ms/J farklı birimler
için KKT complementarity y'y ile normalize edildi; en büyük gözlenen relatif
residual yaklaşık1,55e−12, kabul eşiği1e−9. Hiçbir model durumu bu denetim için değişmedi.
GP/KRR/Elastic referans replay'i mevcut prediction uygulamasını kullanır; bağımsız
solver yeniden üretimi diye sunulmaz. Scalar metrik/regret/OOD hesabı ayrıdır.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:research/v8-g-short-energy-v1-20261106 .venv/bin/python research/v8-g-short-energy-v1-20261106/verify.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:research/v8-g-short-energy-v1-20261106 .venv/bin/python -m unittest discover -s research/v8-g-short-energy-v1-20261106 -p 'test_*.py' -v
```

Verify tekrar edilebilir; prepare/run/run_v2/report mevcut çıktıyı overwrite etmez.
Son sayısal klasör:artifacts/analysis/v8-g-short-energy-v1-20261106/recovery-v2.
Kaynak/teslim hashleri delivery-manifest.json içinde. Kurulum/GPU işi0; V17 korunur.
''')
    primary = []
    for co in ('historical_oof', 'additional6_retrospective'):
        a, b, c = [get(co, m) for m in ('V5_procedure', 'G_ridge', 'V8_joint')]
        primary.append(dict(cohort=co, v5mae=a['mae'], gmae=b['mae'], v8mae=c['mae'], v5r2=a['r2'], gr2=b['r2'], v8r2=c['r2']))
    export('primary-comparison', primary)
    write(HERE/'REPORT.md', '''# V8 — yeni G SHORT enerji tahmini

2026-11-06. **Yeni G short20+6 koşuları üzerinde hesaplama ve bağımsız denetim
tamamlandı. Sonuçlar G long'dan belirgin zayıf; başarısızlıklar korunmuştur.**

20 CNN:180 raw koşu→60 üç-tekrar ortalaması. Altı CNN:54 raw koşu→18 ortalama.
Batch1/2/4,300 ölçülen görüntü. Long8/16/32/64 ile birleştirilmedi, eski
endpoint-only short yerine geçirilmedi. Sekiz aileli nested CV; bütün batch ve
tekrarlar CNN ile birlikte. All20 son modellerle altılı retrospektif test ayrı.

A/B/C aynı12 V8 adayıdır. C için yeni-short aynı-fold fizik tabanları gerekir;
bu yüzden28 V6/V7-tipi referans ve4 V5 ayarı yeni-short verisinde ayrıca fit edildi.
Eski model parametreleri değişmedi. D için sabit physics_proxy_4 route'unun
yeni-short pipeline durumları ve quotient modelleri kullanıldı; gerçek süre input
değildir. Primary V8_joint10 adayı içte seçer, altılı puanıyla değiştirilmedi.

## V5/G-Ridge/V8 ortak seçici — MAE J/görüntü

'''+table(primary, [('Kohort', 'cohort'), ('V5 MAE', 'v5mae'), ('G Ridge MAE', 'gmae'), ('V8 joint MAE', 'v8mae'), ('V5 R²', 'v5r2'), ('G Ridge R²', 'gr2'), ('V8 joint R²', 'v8r2')])+'''

## 20 CNN: aile-dışı nested test sonuçları

'''+tables['historical_oof']+'''

## Ayrı 6 CNN: retrospektif test sonuçları

'''+tables['additional6_retrospective']+'''

**B short test R²0,735768, MAE0,158303 ve MAPE%17,692101.** Long'daki
0,917144/%7,280545 sonucu korunur; short'ta aynı başarı tekrarlanmadı. B20-CNN
CV R²−8,994348 ve worst-family MAPE%866,3067 ile ciddi başarısızlık gösterir.
Bu yüzden yalnız pozitif altılı sonucuna bakıp sağlam bir genel model denemez.

## Bilimsel yorum

1. **A ve temsil:** A tarihsel R²0,373607, altılı0,000722. All20 iç seçim F3
   alpha1 seçer; sonuçlardan sonra feature/model değiştirilmedi. F2 altılıda
   0,612181 ile daha iyi görünür, ama bu sonuçla primary değiştirilmez.
2. **B'nin tarihsel başarısızlığı:** ConvNeXt dışarıdaki Linear MAC kapsamı eğitim
   maksimumunun yaklaşık34,8 katı. Alpha0 maliyet fit'i Linear terimine yaklaşık
   4,9217 J/image katkı verir; actual0,42–0,72 iken tahmin5,23–5,41 olur.
   Bu model ekstrapolasyonudur, gerçek Linear enerjisi değildir. Fold çıkarılmadı.
3. **C:** Tarihsel0,739388, altılı0,414227 R²; iki-fizik tabanının altılı
   0,420373 sonucunu iyileştirmez. Short için hybrid üstünlüğü yok.
4. **Referanslar:** V5 prosedürü tarihsel0,753586, altılı0,467308. D Ridge
   tarihsel0,813415, altılı0,536169. Daha iyi reference skorları fiziksel enerji
   kalibrasyonu veya measured-time deployment girdisi olduğu anlamına gelmez.
5. **Batch:** V8 A/B/C/joint hep4 seçerek always4 ile aynı regret verir.
   D energy-selected bir tarihsel batch2 kararıyla mean regret'i%4,3530'dan
   %3,0571'e indirir; noisy-label descriptif sonuçtur.
6. **Ölçüm:** Enerji CV medyanları%23,52/%25,49; long'dan yüksektir. Büyük
   counter/integral farkları korunur. Model hatalarının tamamının sensörden
   kaynaklandığı veya aynı eski iki-kat mekanizmanın geri geldiği kanıtlanmadı.
7. **R² yorumu:** İki kohort/protokolün varyansı, mimarileri ve eğitim bağlamı
   farklıdır. R² artışı tek başına mutlak hata azalması değildir. MAE/RMSE ve
   target-distributions.csv birlikte okunmalı.
8. **Bağımsız doğrulama:** Altı CNN'in önceki maliyet/hata sonuçları biliniyor;
   bu yeni modelleme retrospektiftir. Final parametreler ve null-actual forecasts
   altılı label join'den önce kilitlendi; bu geçmiş exposure'ı silmez.

## Denetim ve çıktılar

2701 yeni durum,5226 tahmin,3216 metrik,1742 regret,390 OOD ve234 raw koşunun
normalizasyonu doğrulandı.2315 pinned girdi/kod değişmedi; altı test geçti.
Yeni hardware benchmark/profil/kurulum yok, V17 ve long sonuçları değişmedi.
İlk V5 schema-adapter hatası ve başarısız girişim arşivde korunur.

- [COMPARISON.md](COMPARISON.md): bütün yöntem/sabit aday sonuçları.
- [SHORT_LONG.md](SHORT_LONG.md): ayrı protokol tabloları ve hedef dağılımları.
- [SPECIAL_ARCHITECTURES.md](SPECIAL_ARCHITECTURES.md): ConvNeXt maliyet ayrışımı ve özel CNN'ler.
- [FAMILY_ERRORS.md](FAMILY_ERRORS.md), [FEATURE_AUDIT.md](FEATURE_AUDIT.md): aile/feature analizi.
- [BATCH_SELECTION.md](BATCH_SELECTION.md), [OOD.md](OOD.md): karar ve ekstrapolasyon.
- [MODEL_CARDS.md](MODEL_CARDS.md): final seçimler ve katsayı kayıtları.
- [MEASUREMENT_QUALITY.md](MEASUREMENT_QUALITY.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md): kapsam ve denetim.

Sayısal modeller/CSV/JSON:artifacts/analysis/v8-g-short-energy-v1-20261106/recovery-v2.
Sonraki bilimsel adım, short sayaç tutarlılığı ile operatör maliyet ekstrapolasyonunu
ayrı, önceden kayıtlı çalışmalarda incelemek ve yeni mimarilerde tahminleri ölçüm
öncesinde kilitlemektir. Burada yeni ölçüm veya sonuç-sonrası model değişikliği yapılmadı.
''')
    write(HERE/'README.md', '# V8 on new G short\n\nRead [REPORT.md](REPORT.md). New G short batch1/2/4 is complete. Long stays separate. Final numeric output: `artifacts/analysis/v8-g-short-energy-v1-20261106/recovery-v2`; parent retains the initial V5-schema failure. Verification commands are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).')
    save(FINAL/'report-summary.json', dict(status='completed_verified', protocol='new G short', batches=BATCHES,
        historical=[get('historical_oof', m) for m in CORE], retrospective=[get('additional6_retrospective', m) for m in CORE],
        general_success_established=False, independent_blind_test=False, long_results_unchanged=True, hardware_runs=0))
    print('Short reports, complete CSV/JSON and separate short/long comparison generated')

if __name__ == '__main__':
    main()
