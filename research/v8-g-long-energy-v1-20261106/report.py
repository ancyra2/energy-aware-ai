"""Produce G-long-specific research tables, preserving every unsuccessful model."""
import csv
import io
from collections import Counter
from common import *

CORE = ('G_ridge', 'G_elastic_net', 'G_physics_proxy', 'G_hybrid', 'G_joint',
        'G_D_B_energy_selected', 'V8_A_ridge', 'V8_B_nonnegative', 'V8_C_hybrid', 'V8_joint')

def write(path, value):
    with path.open('x') as stream:
        stream.write(value.rstrip()+'\n')

def table(rows, columns):
    def fmt(value):
        if value is None:
            return '—'
        if isinstance(value, float):
            return f'{value:.6f}'
        return str(value).replace('|', '/')
    return '\n'.join(['| '+' | '.join(t for t, _ in columns)+' |', '| '+' | '.join('---' for _ in columns)+' |']+
        ['| '+' | '.join(fmt(r.get(k)) for _, k in columns)+' |' for r in rows])

def export(name, rows):
    save(OUT/(name+'.json'), rows)
    if rows:
        buf = io.StringIO()
        keys = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(buf, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()} for r in rows)
        write(OUT/(name+'.csv'), buf.getvalue())

def main():
    verification = read(OUT/'independent-verification.json')
    assert verification['status'] == 'passed'
    mm = read(OUT/'metrics.json')
    pp = read(OUT/'predictions.json')
    rr = read(OUT/'regret.json')
    oo = read(OUT/'ood.json')
    pooled = [r for r in mm if r['scope'] == 'pooled']
    for scope in ('family', 'model', 'batch'):
        export(scope+'-errors', [r for r in mm if r['scope'] == scope])
    export('comparison-all', pooled)
    export('predictions-all', pp)
    export('batch-regret-all', rr)
    export('ood-all', oo)
    get = lambda co, method: next(r for r in pooled if r['cohort'] == co and r['method'] == method)
    cols = [('Yöntem', 'method'), ('MAE J/image', 'mae'), ('RMSE', 'rmse'), ('R²', 'r2'), ('MAPE %', 'mape_percent'), ('Median APE %', 'median_ape_percent'), ('Equal-family MAE', 'equal_family_mae'), ('Worst-family MAPE %', 'worst_family_mape_percent')]
    tables = {co: table([get(co, m) for m in CORE], cols) for co in ('historical_oof', 'additional6_retrospective')}
    write(HERE/'COMPARISON.md', '''# Yeni G long: enerji karşılaştırması

Batch 8/16/32/64, aynı kaynak ve protokol. Tarihsel ve aktarım tabloları ayrı.
G_* adları daha önce G verisine uygulanmış V6/V7 tipi yöntemlerdir; eski küçük-
batch V7 katsayıları değildir. V5 orijinal binary batch kodlaması bu aralıkta
uygulanamaz; karşılaştırılabilir V5 MAE/R² değeri yoktur. V5 yerine1/2/4 sayıları
konmadı ve yöntem sessizce yeniden tanımlanmadı. Yeni G short ölçümü henüz yok.

## Tarihsel nested leave-one-family-out —20 CNN,80 koşul

'''+tables['historical_oof']+'''

## Bilinen altı CNN: retrospektif aktarım —24 koşul

'''+tables['additional6_retrospective']+'''

## Tüm sabit adaylar, kontroller ve D duyarlılık modelleri

'''+table(pooled, [('Kohort', 'cohort')]+cols)+'''

G_elastic_net tarihsel R²0,960280 ile yüksek, ancak aynı aile seçiminin altılı
R²'si0,527036'dır. V8_A tarihsel0,953512, aktarım0,171168. V8_B'nin aktarım
R²'si0,917144, tarihsel0,839466. Dış sonuçlara göre bunlardan birini yeni
bağımsız doğrulanmış kazanan ilan etmiyoruz. Önceden tanımlı V8_joint korunur.
''')

    feature = [r for r in pooled if r['method'] in ('V8_F0_control', 'V8_F1', 'V8_F2', 'V8_F3', 'V8_A_ridge', 'V8_B_nonnegative')]
    write(HERE/'FEATURE_AUDIT.md', '''# Özellik kapsamı ve kontrollü ablasyon

Tamamlanmış özellik çıkarımı tekrar edilmedi. Önceki V8 veri kümesindeki26 CNN,
8.599 saved-call,393 operatör özeti ve182 model/batch kaydı korundu. G için80
eğitim ve24 aktarım satırı model/batch/checkpoint ile bağlandı; mevcut49 V6
numeric batch alanı birebir eşleşti. Ayrıca26 batch1 satırı yalnız mimari OOD
referansı için kullanıldı; batch1 enerji eğitimi yapılmadı.

F0 V6 operator_mix, F1 operatör oranları, F2 katman konfigürasyonu, F3 graph,
F4 ayrılmış MAC/logical-byte maliyet bileşenleri. En fazla8 Ridge girdisi,7 B
girdisi ve1 C residual girdisi. Tüm69 katalog alanı birlikte regresyona verilmedi.
Katman konfigürasyonları kernel/channel/spatial/stride/padding/dilation/groups;
normalization/activation/pooling/add/multiply/concat/split ayrımları ve graph
depth/branch/reuse/soyut canlı aktivasyon kapsamı eski FEATURE_SPEC içinde.
MAC ve mantıksal ziyaretler statik göstergedir; gerçek CUDA kernel sayısı,
fusion veya fiziksel DRAM trafiği değildir. Katman başına bağımsız enerji etiketi yok.

'''+table(feature, [('Kohort', 'cohort'), ('Grup/yöntem', 'method'), ('MAE', 'mae'), ('R²', 'r2'), ('MAPE %', 'mape_percent'), ('Worst-family MAPE %', 'worst_family_mape_percent')])+'''

Graph F3 tarihsel Ridge sonucunda en yararlı grup: R²0,953512/MAPE%9,3412.
Bu dış sonuçtan F3'ü sonradan birincil yöntem seçmiyoruz. All20 iç seçim de F3
alpha1 seçti, fakat altılıda R²0,171168'e düştü. F1 aktarımda R²0,937713 ile
güçlü görünürken tarihsel R²0,443168; bu da ayrı bir karşıt bulgudur.
F2 aktarım R²−4,527889 ve ConvMixer MAPE%162,7653: ayrıntılı katman geometrisi
tek başına güvenilir genelleme sağlamadı. F3'ün dört yeni alanı birlikte değiştiği
için tek tek değişken önem sırası veya nedensel katkı iddiası kurulamaz.

feature-dataset-index.json hazır veri setlerinin SHA-256 ve tam proje yollarını
taşır; yeni ham feature extraction veya model meta-çalıştırması yoktur.
''')
    save(OUT/'feature-dataset-index.json', {str(p.relative_to(ROOT)): sha(p) for p in FEATURE.glob('*.json')})

    family = [r for r in mm if r['scope'] == 'family' and r['cohort'] == 'historical_oof' and r['method'] in CORE]
    write(HERE/'FAMILY_ERRORS.md', '# Konservatif aile hataları\n\nSekiz aile: ConvNeXt1, DenseNet2, Inception1, MBConv/mobile7, plain-conv/classifier2, residual5, ShuffleNet1, SqueezeNet1. Her CNN’in dört batch’i aynı fold içinde. Negatif aile R² değerleri korunur; dört benzer enerji değeri üzerinde R² çok kararsız olabilir.\n\n'+table(family, [('Yöntem', 'method'), ('Aile', 'group'), ('MAE', 'mae'), ('R²', 'r2'), ('MAPE %', 'mape_percent')]))
    special = [r for r in mm if r['scope'] == 'model' and r['group'] in ('convnext_tiny', 'convmixer_1024_20_ks9_p14', 'repvgg_a0', 'mobileone_s0') and r['method'] in CORE+('V8_F1', 'V8_F2')]
    export('special-architectures', special)
    write(HERE/'SPECIAL_ARCHITECTURES.md', '''# ConvMixer, ConvNeXt, RepVGG ve MobileOne

ConvNeXt tarihsel aile-dışı tahmindir; diğer üçü önceden bilinen altı-G-CNN
aktarımının parçalarıdır. Enerji MAPE'leri süre MAPE'si değildir. Yeni süre
modeli veya GPU profili çalıştırılmadı; eski V6 ve timing-V8 aynen korunur.

'''+table(special, [('Kohort', 'cohort'), ('CNN', 'group'), ('Yöntem', 'method'), ('MAE', 'mae'), ('R²', 'r2'), ('MAPE %', 'mape_percent')])+'''

ConvNeXt A ile%5,6588 MAPE'ye iner (G Ridge%38,0456; G joint%14,7917).
ConvMixer A/joint ile%61,4898'e kötüleşir (G joint%45,6404); B%17,2460'a,
F1%9,1618'e iner. F1'in kötü tarihsel performansı ve bilinen aktarım sonuçları
nedeniyle bu değerlerden sonra F1'e geçilmedi. F2 ConvMixer'de%162,7653'e çıkar.
B MobileOne/RepVGG'de%2,8189/%2,6437 sağlar, A%29,4976/%42,7275'tir.
C ConvMixer'i yaklaşık%40,30'da bırakır; mekanizma çözülmüş değildir.

Dört batch'te enerji farkı küçük olduğundan ConvMixer B'nin R²'si bile−182,1503
olabilir. Bu satırlar gizlenmez; MAE/MAPE ile birlikte okunur. Önceki9×9 depthwise,
LayerNorm/Linear ve çok-dallı checkpoint bulguları yorum hipotezidir; ölçülmüş
operatör enerjileri veya hatanın kanıtlanmış nedeni değildir.
''')

    regret_summary = []
    for co in ('historical_oof', 'additional6_retrospective'):
        for method in sorted({r['method'] for r in rr}):
            group = [r for r in rr if r['method'] == method and r['cohort'] == co]
            for policy in ('predicted', 'always_smallest', 'always_largest', 'training_policy'):
                regret_summary.append(dict(cohort=co, method=method, policy=policy, models=len(group),
                    mean_regret_percent=100*st.mean(r['regret'][policy] for r in group), max_regret_percent=100*max(r['regret'][policy] for r in group),
                    optimal=sum(abs(r['regret'][policy]) < 1e-12 for r in group), choices=dict(Counter(r['choices'][policy] for r in group))))
    export('batch-regret-summary', regret_summary)
    write(HERE/'BATCH_SELECTION.md', '''# Batch 8/16/32/64 kararları

Regret=seçilen batch gözlenen J/image / aynı CNN'in gözlenen minimumu−1.
Model başına eşit ağırlık. Eğitim politikası yalnız eğitim ailelerinin normalize
enerji oranlarından kurulur; gerçek optimum seçim girdisi değildir.

'''+table([r for r in regret_summary if r['method'] in CORE and r['policy'] in ('predicted', 'always_largest')],
    [('Kohort', 'cohort'), ('Yöntem', 'method'), ('Politika', 'policy'), ('Mean regret %', 'mean_regret_percent'), ('Max regret %', 'max_regret_percent'), ('Optimal', 'optimal')])+'''

V8 A/B/C/joint,20 tarihsel CNN'in ve6 aktarım CNN'inin hepsinde batch64 seçer.
Sonuçları always64 ile aynı: tarihsel mean%2,001857/max%37,492682; altılı
mean%0,422207/max%2,327639. Daha iyi enerji regresyonu burada yeni batch
kararı kazandırmadı. Bunlar kayıtlı sayaç ortalamaları üzerindeki sonuçlardır;
yakın batch farklarında fiziksel enerji optimumu veya kararlı sıralama iddiası yoktur.
''')

    ood_summary = []
    for co in ('historical_oof', 'additional6_retrospective'):
        for g in ('F0', 'F1', 'F2', 'F3', 'F4'):
            group = [r for r in oo if r['cohort'] == co and r['group'] == g and r['condition_id'].endswith('batch=8')]
            ood_summary.append(dict(cohort=co, group=g, architectures=len(group), range_warnings=sum(bool(r['out_of_range_columns']) for r in group),
                distance_warnings=sum(r['distance_warning'] for r in group), unseen_configs=sum(bool(r['unseen_operator_configurations']) for r in group)))
    export('ood-summary', ood_summary)
    extremes = []
    for co in ('historical_oof', 'additional6_retrospective'):
        for method in CORE+('V8_F0_control', 'V8_F1', 'V8_F2', 'V8_F3'):
            group = [p for p in pp if p['cohort'] == co and p['method'] == method]
            r = max(group, key=lambda r: abs(r['predicted']-r['actual'])/r['actual'])
            extremes.append(dict(cohort=co, method=method, model=r['model'], batch=r['batch_size'], actual=r['actual'], predicted=r['predicted'], ape_percent=100*abs(r['predicted']-r['actual'])/r['actual']))
    export('extreme-predictions', extremes)
    base_warnings = []
    byid = {r['condition_id']: r for r in historical_rows()+transfer_rows()}
    states = []
    with gzip.open(OUT/'fits.jsonl.gz', 'rt') as stream:
        states = [json.loads(line) for line in stream]
    for p in pp:
        if p['method'] != 'V8_C_hybrid':
            continue
        s = next(s for s in states if s['fit_id'] == p['fit_id'])
        r = byid[p['condition_id']]
        base_warnings.append(dict(cohort=p['cohort'], condition_id=p['condition_id'],
            candidate_id=s['candidate']['id'], range_violations=timing.predict(s['base'], [r])['range_violations'][0]))
    export('hybrid-base-warnings', base_warnings)
    write(HERE/'OOD.md', '''# OOD ve ekstrapolasyon

Range ve nearest-distance referansları her eğitim katında yalnız eğitim
mimarilerinden hesaplandı. Mimari için batch1 statik satır, batch koordinatları
çıkarılmış temsil kullanılır; bu batch1 enerji veya hedef kullanımı değildir.
Threshold: leave-one-training-architecture-out en yakın mesafelerin%95 yüzdeliği.
Gerçek batch desteği8/16/32/64 ayrıca denetlenir. Tam Conv imza yeniliği ayrı
uyarıdır; bütün yeni CNN'lerde görülmesi tek başına başarısızlık kanıtı değildir.

'''+table(ood_summary, [('Kohort', 'cohort'), ('Grup', 'group'), ('CNN', 'architectures'), ('Range', 'range_warnings'), ('Distance', 'distance_warnings'), ('Unseen config', 'unseen_configs')])+'''

'''+table(extremes, [('Kohort', 'cohort'), ('Yöntem', 'method'), ('CNN', 'model'), ('Batch', 'batch'), ('Gerçek', 'actual'), ('Tahmin', 'predicted'), ('APE %', 'ape_percent')])+'''

F2 ConvMixer aktarımında ağır aşırı tahmin ve negatif R² üretir. F0/F1 de
bazı tarihsel ailelerde büyük hatalar verir. F3'ün ConvMixer distance eşiğini
aşmaması doğru tahmin garantisi değildir. C için tabanın range uyarıları da
ayrıca korunur. Hiçbir uyarı kırpma, model değiştirme veya fallback başlatmadı.
''')

    final = read(OUT/'final-models.json')
    selection_rows = []
    for s in read(OUT/'selections.json'):
        train = [byid[i] for i in s['training_ids']]
        held = sorted({r['family_group'] for r in historical_rows()}-{r['family_group'] for r in train})
        for alias, cid in s['chosen'].items():
            selection_rows.append(dict(context=held[0] if held else 'final_all20', training_architectures=len({r['model'] for r in train}), alias=alias, candidate=cid))
    export('selected-candidates', selection_rows)
    diagnostics = [dict(fit_id=s['fit_id'], candidate=s['candidate']['id'], training_architectures=len(s['training_models']),
        rank=s['design_rank'], columns=s['design_columns'], condition=s['design_condition'], kkt_raw=s.get('kkt_violation')) for s in states]
    export('fit-diagnostics', diagnostics)
    write(HERE/'MODEL_CARDS.md', '''# Model kayıtları

Tüm444 inner/outer/final durum fits.jsonl.gz içinde; final-models.json yalnız
all20 son parametrelerini taşır. Alpha/ölçek/intercept/katsayı/min-max/rank/condition
ve C'nin değişmeyen tam G tabanı saklanır. Son all20 modeller outer-CV skorunda
kullanılmadı. A log hedefli Ridge; B original-unit nonnegative SSE+L2, intercept
cezasız; C tek residual katsayısı, alpha100 ve residual intercept yoktur.
B'nin seyrek sıfır-medyan operatör sütunlarında scale1 kullanımı condition'ı
büyütebilir. KKT denetimi sütun-normalize dual residual ve orijinal-birim
complementarity kullanır. Katsayılar fiziksel olarak ayrıştırılmış katman enerjileri
değildir. C'nin exp düzeltmesi matematiksel olarak sınırsızdır; kapasitesi yalnız
tek girdi/katsayı ve shrinkage ile sınırlanmıştır.

'''+table(selection_rows, [('Dış aile/final', 'context'), ('Eğitim CNN', 'training_architectures'), ('Prosedür', 'alias'), ('Aday', 'candidate')])+'''

Outer V8_joint altı fold'da A_F3_1, DenseNet fold'unda B_F4_1 ve plain-conv
fold'unda C_sum seçti. All20 son seçim A_F3_1. Joint CV ile ayrı A CV bu nedenle
aynı prosedür değildir. Bilinen altılıda B/F1 iyi diye final seçim değiştirilmedi.
''')

    write(HERE/'MEASUREMENT_SCOPE.md', '''# Kullanılan kampanya ve ölçüm sınırları

Bu araştırma yeni G long'a aittir:20×4×3=240 eğitim,6×4×3=72 aktarım koşusu,
her biri12.288 ölçülen görüntü,128 kimlik×96,256 warm-up görüntü. Batch8/16/32/64
için warm-up32/16/8/4; measured iterations1536/768/384/192. FP32/checkpoint/panel
ve preprocessing eski kayıtların sözleşmesidir; yeni CNN çalıştırılmadı.

Yeni G'nin aralık içi total-energy sorgusu kaldırılmış; sadece başlangıç/son
enerji okumaları kalmıştır. İki kat sıçrama yeni kampanyada tekrarlanmamıştır:
round3/1 enerji medyanı0,99372, enerji CV medyanı%3,1274 (eski anomalide%45,08).
Altılı CV medyanı%1,574. Bu nedenle yeni G etiketleri owner'ın açık düzeltmesiyle
bu ayrı modelleme için kullanıldı. Eski sorunlu büyük-batch değerleri kullanılmadı,
düzeltilmedi, ikiye bölünmedi ve G ile karıştırılmadı.

Kalan sayaç/power-integral farkı yeni240 koşuda%5,60–56,38'dir. Bu farklı bir
sınırlamadır: pratikte giderilen iki kat sıçrama tekrar varmış gibi anlatılmaz;
fakat bağımsız fiziksel kalibrasyon iddiası da kurulmaz. Enerji NVML GPU-device
etiketidir; bütün dizüstü/process/CPU enerjisi değildir. Üç tekrar kararlı batch
sıralamasını garanti etmez. R² ölçüm doğruluğunun yüzdesi değildir.

D'nin bölümü mean(counter J/image)/mean(pipeline s/image) biçimindedir; sayaç
ve pipeline pencereleri tam aynı değildir. Yeni all20 D aktarım tahminleri
önceden öğrenilmiş G quotient ve G timing durumlarından hesaplandı; ölçülmüş
süre input olmadı. Fiziksel aynı-pencere güç×süre modeli iddiası yoktur.

Yeni G short verisi henüz yok; short bu araştırmada unavailable/future olarak
korunur. Eski1/2/4 short sonuçları bu eksik hücreyi doldurmaz. V17/V6/V7 ve
önceki yanlış kapsamlı V8 küçük-batch çalışması ayrı arşiv olarak korunur.
''')

    write(HERE/'NEXT_VALIDATION.md', '''# Sonraki bilimsel aşama

G long çalışması tamamlandı. G short henüz yapılmadı; owner gelecekte ölçüm
yapacağını belirtti. Burada short kaydı, launch script'i veya benchmark yoktur.
Gelecekte short'un workload/batch/observer/endpoint sözleşmesi ayrı belirlenmeli;
aynı CNN'lerde yeni kısa çalışma protokol/duration-transfer testidir, bağımsız
yeni mimari testi değildir. Long etiketlerden short enerjisi türetilmemeli.

Mevcut26 CNN'in maliyetleri biliniyor. Yeni mimari doğrulamasında daha önce
önerilen FasterNet-T0/InceptionNeXt-Tiny/RepViT-M0.9/HorNet-Tiny7×7 adayları,
önceden cost-label exposure ve akrabalık incelemesiyle seçilebilir. Bu bir onaylı
edinim listesi değildir. Static graph/checkpoint/deployment biçimi sabitlenip
ölçümden önce A/B/C/joint tahminleri ve OOD uyarıları kilitlenmeli. B'nin şu anki
altılı başarısına göre tek primary yöntem seçmek yeni ve doğrulanması gereken
bir araştırma kararıdır; bu sonuç bağımsız üstünlük sayılmaz.

Yeni G rejimi korunmalı; yeni kampanya tekrarlanabilirliği ve uygun aynı-kapsam
fiziksel referans soruları ayrı kayıtlarla ele alınmalı. Yeni deney veya Nsight,
model indirme, fine-tuning ve sistem ayarı otomatik başlatılmamalı. Task accuracy
gerekiyorsa yeni checkpointler için EuroSAT doğruluğu ayrıca değerlendirilmelidir.
''')

    write(HERE/'REPRODUCIBILITY.md', f'''# Yeniden denetim ve veri koruması

SPEC ve12 aday G-V8 fit öncesinde registration.json ile kilitlendi. Eski V8
matematik kaynakları değişmeden yüklendi; yeni common.py yalnız G eligibility/
identity/target adapter'ıdır. C base adları aynı matematikteki archived G
physics_proxy_2/4 durumlarına bağlandı; eski V7 veya G modelleri eğitilmedi.

37 bağlam×12=444 yeni durum (74 tek-parametre C residual). Bağımsız denetim
{verification['predictions_checked']} tahmin,{verification['metric_rows_checked']} metrik satırı,
{verification['regrets_checked']} regret ve{verification['ood_records_checked']} OOD kaydı;
312 raw GPU endpoint farkı/görüntü sayısı/normalizasyon ve3051 pinned girdi/kod
hash'i kontrol etti. Beş G-adapter/numeric test geçti. GPU/short koşusu0, kurulum0.

Ridge ve C katsayıları augmented least-squares ile bağımsız yeniden hesaplandı;
B için objective ve normalize KKT denetlendi. Eski nonphysics referanslar kendi
mevcut prediction uygulamasıyla replay edildi; onlar için bağımsız solver-refit
iddiası yoktur. Scalar metrik/regret/OOD hesapları ayrı arithmetic ile doğrulandı.

Repository kökünden:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:research/v8-g-long-energy-v1-20261106 .venv/bin/python research/v8-g-long-energy-v1-20261106/verify.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:research/v8-g-long-energy-v1-20261106 .venv/bin/python -m unittest discover -s research/v8-g-long-energy-v1-20261106 -p 'test_*.py' -v
```

prepare/run/report mevcut çıktıları overwrite etmez. Verify tekrar edilebilir ve
var olan receipt aynıysa korur. Tüm parametreler/foldlar/inner seçimler/final null-
actual forecasts ve SHA-256 kaynakları saklıdır. report-summary.json son durumu,
delivery-manifest.json bütün bu sürümün çıktılarının hashlerini taşır. Aşama
completion.json içindeki verification_pending tarihsel aşama kaydıdır; son
independent-verification.json passed receipt'i değerlendirmeyi tamamlar.
''')

    primary = []
    for co in ('historical_oof', 'additional6_retrospective'):
        a, b = get(co, 'G_ridge'), get(co, 'V8_joint')
        primary.append(dict(cohort=co, v5='N/A: original1/2/4 encoding', g_mae=a['mae'], v8_mae=b['mae'], g_r2=a['r2'], v8_r2=b['r2']))
    export('primary-comparison', primary)
    answers = '''1. **Operatör farkındalığı yararlı mı?** A tarihsel G Ridge MAE'sini0,024151'den
   0,015072'ye indirir, R²0,892152'den0,953512'ye çıkar. Ancak A aktarım MAE'si
   0,085983 ve R²0,171168; G Ridge0,060236/0,611170'ten kötü. Primary V8_joint
   hem tarihsel hem aktarımda eski G_joint'i geçmedi. Genel üstünlük yok.
2. **Yararlı gruplar:** F3 graph tarihsel en iyi Ridge grubudur; all20 iç seçim
   A_F3_1'i seçer. F1 altılıda iyi, tarihselde zayıf; sonuçlardan sonra model seçilmez.
3. **Katman ayrıntısı:** F2 geometri genel başarı getirmedi; ConvMixer'de aşırı
   tahmin yaptı. B'nin ayrılmış maliyet temsili altılıda yararlı görünür; bu20
   mimariden öğrenilen whole-network maliyet göstergesidir, fiziksel katman enerjisi değil.
4. **Physics/hybrid:** C, aynı iç-seçilmiş iki fizik tabanının MAE'sini0,021616'dan
   0,021121'e hafif düşürür; R²0,907056→0,913125. Ama aktarım MAE0,047306,
   taban0,047300 ile hemen hemen aynı. Her koşulda daha iyi veya fiziksel doğrulanmış değil.
5. **D:** G'nin önceden öğrenilmiş quotient×tahmini süre modelleri korundu. Energy-
   selected tarihsel0,026724/0,877666, altılı0,045849/0,661370; doğrudan G_joint
   tarihselde daha iyi, B aktarımda daha iyi. Measured-time girdi yok, window sınırlı.
6. **Özel CNN'ler:** ConvNeXt A'da%5,66 MAPE'ye iner. ConvMixer A'da%61,49'a
   bozulur; B%17,25, F1%9,16 sağlar. RepVGG/MobileOne B'de yaklaşık%2,64/%2,82.
   Aynı yöntemin bütün mimarilerde üstünlüğü yok; süre modelini düzelttik denmez.
7. **Ekstrapolasyon:** F2 aktarım R²−4,527889 ve ConvMixer%162,77 MAPE korunur.
   Bazı model-içi R² değerleri çok negatiftir. OOD uyarısının olmaması doğruluk garantisi değil.
8. **Batch:** A/B/C/joint hepsi64 seçer; always64'ü aşmaz. Tarihsel regret%2,0019,
   altılı%0,4222. Regresyon kazanımı yeni karar kazanımına dönüşmedi.
9. **Ölçüm:** İki kat sıçrama yeni G kampanyasında görülmedi ve bu veri kullanıldı.
   Kalan counter/integral farkı ayrı bir sınırdır; eski anomalili veri dahil edilmedi.
10. **Doğrulama:** Altılı artık bilinen retrospektif aktarım; B'nin iyi sonucu yeni
    primary seçim gerekçesi yapılamaz. G short gelecekteki owner işi; yeni mimarilerde
    ölçüm-öncesi sabit tahminler bağımsız doğrulama için hâlâ gerekir.
'''
    write(HERE/'REPORT.md', '''# V8 — Operator-Aware Energy Prediction: yeni G LONG

2026-11-06. **Owner'ın belirttiği doğru veri kümesine V8 uygulandı: G long,
batch8/16/32/64. Short ileride yapılacak; bu çalışmada ölçülmedi veya doldurulmadı.**

Önceki V8 raporu eski küçük-batch1/2/4 verisini kullanmıştı. Bu ayrı sürüm o
sonuçları değiştirmeden owner'ın kapsam düzeltmesini uygular. Eğitim:20 CNN,
80 koşul ortalaması,240 ham koşu. Aktarım:bilinen6 CNN,24 koşul,72 G koşusu.
Tekrarlar bağımsız CNN sayılmaz. Sekiz aileli nested CV; bütün preprocessing,
hiperparametre ve yöntem seçimi eğitim katları içinde. Aynı12 V8 adayı korunur.

## Aynı yeni-G hedefindeki birincil karşılaştırma

G referansı=önceki G verisindeki V7-tipi nested Ridge; V8=önceden tanımlı
10-aday joint. Orijinal V5 bu batch aralığı için tanımlı değildir.

'''+table(primary, [('Kohort', 'cohort'), ('V5', 'v5'), ('G Ridge MAE', 'g_mae'), ('V8 joint MAE', 'v8_mae'), ('G Ridge R²', 'g_r2'), ('V8 joint R²', 'v8_r2')])+'''

## Tarihsel nested-CV —80 koşul

'''+tables['historical_oof']+'''

## Bilinen altı CNN: retrospektif aktarım —24 koşul

'''+tables['additional6_retrospective']+'''

MAE/RMSE birimi J/görüntü. G_* eski küçük-batch katsayıları değil, daha önce
bu yeni G kampanyasında eğitilmiş yöntemlerdir. G_joint28 mevcut adayı içte
seçer; V8_joint10 operator-aware adayı. Kendi aday setlerinin nested performansıdır.
V8_A ayrı inner-selected Ridge ailesidir; primary joint yerine dış puanla geçirilmedi.

**B aktarımda MAE0,029168, R²0,917144 ve MAPE%7,280545 elde etti.** Buna
karşılık tarihsel MAE0,029244, R²0,839466 ile G Ridge/G joint'ten zayıf. All20
seçim B değil A_F3_1'dir; altılı sonucuna bakılarak seçim değiştirilmedi.
V8_A tarihselde MAE0,015072, R²0,953512, MAPE%9,341228 ile güçlü; altılıya
genelleme sorunu sürüyor. Bu çift yönlü bulgu korunur, tek bir başarı puanına indirgenmez.

## Bilimsel değerlendirme

'''+answers+'''
## Doğrulama, ölçüm kapsamı ve arşiv

444 yeni durum (74 C residual),3.744 tahmin,1.800 metrik satırı,936 regret ve520
OOD kaydı bağımsız denetlendi. 312 ham koşunun enerji endpoint farkı ve12.288
görüntüye normalizasyonu yeniden hesaplandı. 3.051 pinned kod/girdi değişmedi.
Beş cihazsız G test geçti; yeni GPU/short işi0, kurulum0, V6/V7/G refit0.

İki kat sıçramanın yeni G'de tekrarlanmaması ile fiziksel kalibrasyon ayrı
sorulardır. Yeni G kullanıldı; eski anomalili büyük-batch kullanılmadı. Kalan
sayaç/integral farkı ve sayaç/pipeline pencere farkı korunur. Bilinen20+6 CNN,
önceki hata/feature hipotezleri ve sonradan yapılan bu analiz nedeniyle
tamamen kör doğrulama iddiası yoktur. Yeni tahmin seal'i geçmiş exposure'ı silmez.

- [COMPARISON.md](COMPARISON.md): bütün yöntemler/sabit adaylar, nested ve aktarım ayrı.
- [FEATURE_AUDIT.md](FEATURE_AUDIT.md): hazır veri kapsamı ve F0–F4 ablasyonları.
- [FAMILY_ERRORS.md](FAMILY_ERRORS.md), [SPECIAL_ARCHITECTURES.md](SPECIAL_ARCHITECTURES.md): aile/CNN hataları.
- [BATCH_SELECTION.md](BATCH_SELECTION.md), [OOD.md](OOD.md): regret ve ekstrapolasyon.
- [MODEL_CARDS.md](MODEL_CARDS.md): seçimler, rank/conditioning ve katsayı kayıtları.
- [MEASUREMENT_SCOPE.md](MEASUREMENT_SCOPE.md): yeni G long ile eski ölçümlerin ayrımı.
- [NEXT_VALIDATION.md](NEXT_VALIDATION.md): gelecekteki short ve yeni mimari doğrulaması.
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md): tekrar denetim komutları.

Sayısal modeller/CSV/JSON: artifacts/analysis/v8-g-long-energy-v1-20261106.
V17 ve önceki araştırmalar korunur; yeni tez yazımı veya donanım ölçümü yapılmadı.
''')
    write(HERE/'README.md', '# V8 on new G long\n\nRead [REPORT.md](REPORT.md). Only completed G long at8/16/32/64 is modeled. New G short is future work. Numerical outputs: `artifacts/analysis/v8-g-long-energy-v1-20261106`. Use [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for verification; no acquisition command is provided.')
    save(OUT/'report-summary.json', dict(status='completed_verified', protocol='new G long', batches=BATCHES,
        short='future owner measurement; not performed', primary_method='V8_joint', original_V5='unavailable',
        historical=[get('historical_oof', m) for m in CORE], retrospective=[get('additional6_retrospective', m) for m in CORE],
        independent_validation=False, general_superiority_established=False, hardware_runs=0))
    print('New G long report and all CSV/JSON comparisons generated')

if __name__ == '__main__':
    main()
