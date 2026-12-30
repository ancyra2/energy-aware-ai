"""Generate reviewable V8 evidence tables without fitting or changing predictions."""
import csv
import io
from collections import Counter
from common import *
from resume import RECOVERY

METHODS = ('V5_Ridge', 'V7_Ridge', 'V7_Physics', 'V7_Hybrid', 'V7_Joint', 'V7_D_Product',
           'V8_joint', 'V8_A_ridge', 'V8_B_nonnegative', 'V8_C_hybrid')
LABELS = {
    'V5_Ridge': 'V5 Ridge (A_v5)', 'V7_Ridge': 'V7 doğrudan Ridge',
    'V7_Physics': 'V7 physics (4 aday)', 'V7_Hybrid': 'V7 hybrid',
    'V7_Joint': 'V7 joint (28 aday)', 'V7_D_Product': 'V7 bölüm × V6 tahmini süre',
    'V8_joint': 'V8 joint (önceden tanımlı 10 aday)', 'V8_A_ridge': 'V8 A: operator-aware Ridge',
    'V8_B_nonnegative': 'V8 B: nonnegative cost', 'V8_C_hybrid': 'V8 C: V7 physics + residual',
}

def write(path, value):
    with path.open('x') as stream:
        stream.write(value.rstrip()+'\n')

def cell(value):
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value).replace('|', '/')

def table(rows, columns):
    return '\n'.join(['| '+' | '.join(title for title, _ in columns)+' |',
                      '| '+' | '.join('---' for _ in columns)+' |']+
                     ['| '+' | '.join(cell(row.get(key)) for _, key in columns)+' |' for row in rows])

def export(name, rows):
    save(RECOVERY/(name+'.json'), rows)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()} for r in rows)
        write(RECOVERY/(name+'.csv'), stream.getvalue())

def main():
    verification = read(RECOVERY/'independent-verification-v2.json')
    assert verification['status'] == 'passed'
    mm, predictions, regrets, ood = [], [], [], []
    for dataset in DATASETS:
        for filename, dest in [('metrics.json', mm), ('predictions.json', predictions), ('regret.json', regrets), ('ood.json', ood)]:
            dest.extend(dict(dataset=dataset, **r) for r in read(RECOVERY/dataset/filename))
    pooled = [r for r in mm if r['scope'] == 'pooled']
    get = lambda dataset, cohort, method: next(r for r in pooled if r['dataset'] == dataset and r['cohort'] == cohort and r['method'] == method)
    export('comparison-all', pooled)
    export('family-errors', [r for r in mm if r['scope'] == 'family'])
    export('model-errors', [r for r in mm if r['scope'] == 'model'])
    export('batch-errors', [r for r in mm if r['scope'] == 'batch'])
    export('predictions-all', predictions)
    export('batch-regret-all', regrets)
    export('ood-all', ood)

    comparison_tables = {}
    for cohort in ('historical_oof', 'additional6_retrospective'):
        rows = []
        for d in DATASETS:
            a, b, c = (get(d, cohort, m) for m in ('V5_Ridge', 'V7_Ridge', 'V8_joint'))
            rows.append(dict(protocol=d, v5mae=a['mae'], v7mae=b['mae'], v8mae=c['mae'], v5r2=a['r2'], v7r2=b['r2'], v8r2=c['r2']))
        comparison_tables[cohort] = table(rows, [('GPU Protocol', 'protocol'), ('V5 MAE', 'v5mae'), ('V7 MAE', 'v7mae'), ('V8 MAE', 'v8mae'), ('V5 R²', 'v5r2'), ('V7 R²', 'v7r2'), ('V8 R²', 'v8r2')])
    full = ['# Yöntemleri ayrı tutan enerji karşılaştırması', '',
            'MAE/RMSE: J/görüntü. V5 ve V7 kayıtlı iç içe prosedürlerdir; V8_joint birincil önceden tanımlı prosedürdür. V8_A ve diğer alt yöntemler kendi iç seçimlerini yapar. D yalnız donanım sayacı/pipeline bölümü duyarlılık karşılaştırmasıdır.', '']
    cols = [('Protokol', 'dataset'), ('Yöntem', 'method'), ('MAE', 'mae'), ('RMSE', 'rmse'), ('R²', 'r2'), ('MAPE %', 'mape_percent'), ('Median APE %', 'median_ape_percent'), ('Equal-family MAE', 'equal_family_mae'), ('Worst-family MAPE %', 'worst_family_mape_percent')]
    for cohort in ('historical_oof', 'additional6_retrospective'):
        full += ['## '+cohort, '', comparison_tables[cohort], '', table([r for r in pooled if r['cohort'] == cohort and r['method'] in METHODS+('V7_Physics_pair', 'V7_Base_max', 'V7_Base_sum', 'V7_D_Ridge_Product')], cols), '']
    full += ['Tüm sabit adaylar ve F0–F3 ablasyonları comparison-all.csv/JSON içindedir. V7_Joint ve F0 kontrolünün aşırı negatif R² değerleri korunmuştur; bunlar tek bir V7 puanında gizlenmez. Altı modelde B iyi diye birincil V8_joint değiştirilmedi.']
    write(HERE/'COMPARISON.md', '\n'.join(full))

    ablations = [r for r in pooled if r['method'] in ('V8_F0_control', 'V8_F1', 'V8_F2', 'V8_F3', 'V8_A_ridge', 'V8_joint')]
    write(HERE/'FEATURE_AUDIT.md', '''# Hazır özelliklerin denetimi ve kontrollü ablasyonlar

Özellik çıkarımı tekrar yapılmadı. Önceki veri seti: artifacts/analysis/v8-operator-aware-v1-20261105.
26 CNN, 8.599 kayıtlı çağrı, 393 operatör özeti, 182 model/batch satırı; 28 mimari ve
182×49 V6 alanı eşleşmiş. Toplam69 mimari katalog alanı, bağımsız69 öğrenme girdisi
değildir. Bu çalışmada yalnız60+60 tarihsel enerji koşulu kullanıldı. Altı CNN'in
özellikleri son tahmin için ayrı tutuldu. Eski verify.py 94 hash kaydını doğruladı.

layers.json kernel/channel/spatial/stride/padding/dilation/groups, operatör MAC ve
mantıksal tensor ziyaretlerini taşır. operators.json standard/depthwise/pointwise/
grouped/linear/normalization/activation/pooling/add/multiply/concat/split ayrımını
korur. Graph node/edge/depth/branch/reuse/soyut canlı aktivasyon göstergeleri hazırdır.
Desteklenmeyen tensor-üreten işlem0; tensor üretmeyen588 shape/assert çağrısı ayrı.
FX ön yüzü gerçek kernel/fusion veya fiziksel DRAM trafiği değildir. Soyut canlı
bellek gerçek VRAM tepe değeri değildir. RepVGG/MobileOne mevcut çok dallı
checkpoint biçimindedir; deployment fusion uygulanmadı.

F0: V6 operator_mix; F1: operatör oranları; F2: katman konfigürasyonu;
F3: graph/topology; F4: ayrılmış maliyet terimleri. F1 tamamen yeni bilgi değildir.
F0–F3 Ridge en fazla8 girdi; B7, C1 residual girdisi kullanır. Tam katalog üzerinde
hedefe dayalı özellik araması yoktur. F3'ün dört graph girdisi birlikte değişir;
bu deney tek tek hangi graph alanının nedensel yarar sağladığını belirleyemez.

'''+table(ablations, [('Protokol', 'dataset'), ('Kohort', 'cohort'), ('Yöntem', 'method'), ('MAE', 'mae'), ('R²', 'r2'), ('MAPE %', 'mape_percent')])+'''

F3 tarihsel doğrulamada en güçlü Ridge temsilidir; F2'nin ayrıntılı katman
geometrisi tek başına iyileşme getirmedi. Bu dış sonuçlardan F3'ü sonradan yeni
bir doğrulanmış birincil yöntem olarak seçmiyoruz. F3 yeni altılıda kötüleşir.
Korelasyonlar ve veri kümesi kapsamı önceki coverage.json/correlations.json ve
v6-compatibility.json dosyalarında korunur. Yeni feature-dataset-index.json bu
hazır veri dosyalarının tam konum ve SHA-256 değerlerini içerir.
''')
    save(RECOVERY/'feature-dataset-index.json', {str(p.relative_to(ROOT)): sha(p) for p in sorted(FEATURE.glob('*.json'))})

    family = [r for r in mm if r['scope'] == 'family' and r['cohort'] == 'historical_oof' and r['method'] in METHODS]
    write(HERE/'FAMILY_ERRORS.md', '# Aile hataları\n\nSekiz konservatif aile V5/V7 ile aynı. mbconv_mobile7, residual5, plain_conv_large_classifier2, densenet2, kalan4 aile birer CNN içerir. Batch/tekrar bağımsız mimari sayılmaz. Negatif R² ve worst-family hataları korunur. Küçük ailelerde R² özellikle kararsızdır; istatistiksel anlamlılık iddiası yoktur.\n\n'+table(family, [('Protokol', 'dataset'), ('Yöntem', 'method'), ('Aile', 'group'), ('MAE', 'mae'), ('R²', 'r2'), ('MAPE %', 'mape_percent')]))
    special = [r for r in mm if r['scope'] == 'model' and r['group'] in ('convnext_tiny', 'convmixer_1024_20_ks9_p14', 'mobileone_s0', 'repvgg_a0') and r['method'] in METHODS]
    export('special-architectures', special)
    write(HERE/'SPECIAL_ARCHITECTURES.md', '''# ConvMixer, ConvNeXt, MobileOne ve RepVGG

ConvNeXt tarihsel aile dışı tahmindir; diğer üçü bilinen retrospektif aktarım.
Enerji MAPE, eski V6 pipeline süre MAPE'siyle aynı hedef değildir. Yeni süre
modeli eğitilmedi. Mevcut V8 süre çalışması yalnız ön rapor olarak korunur.

ConvMixer'in20 adet9×9 depthwise ve1024 kanallı16×16 iç haritaları, ConvNeXt'in
18 adet7×7 depthwise/23 LayerNorm/37 Linear çağrısı farklı statik profillerdir.
Bunlar süre/enerji hatasının kanıtlanmış nedeni değildir; aynı MAC sayısı aynı
kernel davranışı veya enerji anlamına gelmez. Eski kernel izleri seçilmiş
iş yüklerine aittir, tüm26 CNN'e genellenemez.

'''+table(special, [('Protokol', 'dataset'), ('Kohort', 'cohort'), ('CNN', 'group'), ('Yöntem', 'method'), ('MAE', 'mae'), ('MAPE %', 'mape_percent')])+'''

V8_joint/A ConvMixer hatasını yaklaşık%56–57'ye çıkarır; V5 yaklaşık%29–33'tür.
B bu hatayı yaklaşık%18–19'a indirir ama tarihsel sonuçları daha zayıftır.
C ConvNeXt'te yaklaşık%8,5–9,1 MAPE sağlar; A/joint yaklaşık%25–29'dur.
ConvNeXt long'da V7 Ridge'in%96,88 hatası azalır, fakat V5'in%22,48 değerine
göre A/joint%29,19 ile kötüleşir. RepVGG'de A/joint yaklaşık%60–69'a çıkar.
Bu başarısızlıklar korunur; bilinen altılıya göre yöntem değiştirilmez.
''')

    regret_summary = []
    for d in DATASETS:
        for co in ('historical_oof', 'additional6_retrospective'):
            for method in sorted({r['method'] for r in regrets}):
                rr = [r for r in regrets if r['dataset'] == d and r['cohort'] == co and r['method'] == method]
                for policy in ('predicted', 'always_smallest', 'always_largest', 'training_policy'):
                    regret_summary.append(dict(dataset=d, cohort=co, method=method, policy=policy, models=len(rr),
                        mean_regret_percent=100*st.mean(r['regret'][policy] for r in rr),
                        max_regret_percent=100*max(r['regret'][policy] for r in rr),
                        optimal=sum(abs(r['regret'][policy]) < 1e-12 for r in rr),
                        batch_choices=dict(Counter(r['choices'][policy] for r in rr))))
    export('batch-regret-summary', regret_summary)
    write(HERE/'BATCH_SELECTION.md', '''# Batch seçimi ve regret

Regret=seçilen batch'in gözlenen J/görüntü değeri / aynı CNN'in gözlenen minimumu−1.
Mimari başına eşit ağırlık; gerçek optimum yalnız değerlendirme içindir. Eğitim
politikası her eğitim ailesine eşit ağırlıklı normalize enerjiyle seçilir.
Üç tekrar bağımsız CNN sayılmaz. Her seçim batch1/2/4 ile sınırlıdır.

'''+table([r for r in regret_summary if r['method'] in METHODS and r['policy'] in ('predicted', 'always_largest')],
         [('Protokol', 'dataset'), ('Kohort', 'cohort'), ('Yöntem', 'method'), ('Politika', 'policy'), ('Mean regret %', 'mean_regret_percent'), ('Max regret %', 'max_regret_percent'), ('Optimal', 'optimal')])+'''

V8 A/B/C/joint her CNN'de batch4 seçerek always4 ile aynı sonuçları verir.
Daha düşük regresyon hatası burada daha iyi batch kararına dönüşmedi.
Tarihsel mean regret short%0,01769, long%0,48605; long maksimum%9,72090.
Altılıda short%0,79721, long%0,19868. V7 D long tarihsel seçiminde%1,83125
ortalama regret ile always4'ten kötüdür. İki kampanya arası farkı yalnız çalışma
süresinin nedensel etkisi diye yorumlamıyoruz. Gürültülü sayaç etiketindeki
minimum, fiziksel olarak kararlı enerji optimumu iddiası değildir.
''')

    summary_ood = []
    for d in DATASETS:
        for co in ('historical_oof', 'additional6_retrospective'):
            for group in ('F0', 'F1', 'F2', 'F3', 'F4'):
                rr = [r for r in ood if r['dataset'] == d and r['cohort'] == co and r['group'] == group and r['condition_id'].endswith('batch=1')]
                summary_ood.append(dict(dataset=d, cohort=co, group=group, architectures=len(rr),
                    range_warnings=sum(bool(r['out_of_range_columns']) for r in rr), distance_warnings=sum(r['distance_warning'] for r in rr),
                    unseen_configuration_warnings=sum(bool(r['unseen_operator_configurations']) for r in rr)))
    export('ood-summary', summary_ood)
    extremes = []
    for d in DATASETS:
        for co in ('historical_oof', 'additional6_retrospective'):
            for method in ('V7_Joint', 'V8_F0_control', 'V8_F1', 'V8_F2', 'V8_F3', 'V8_joint', 'V8_B_nonnegative'):
                rr = [r for r in predictions if r['dataset'] == d and r['cohort'] == co and r['method'] == method]
                worst = max(rr, key=lambda r: abs(r['predicted']-r['actual'])/r['actual'])
                extremes.append(dict(dataset=d, cohort=co, method=method, model=worst['model'], batch=worst['batch_size'],
                                     actual=worst['actual'], predicted=worst['predicted'], ape_percent=100*abs(worst['predicted']-worst['actual'])/worst['actual']))
    export('extreme-predictions', extremes)
    base_warnings = []
    for d in DATASETS:
        rows = [r for r in read(RECOVERY/'historical-rows.json') if r['dataset_id'] == d]
        final = read(RECOVERY/d/'final-models.json')
        for s in final['states']:
            if s['candidate']['kind'] != 'C':
                continue
            for r in [r for r in pool().values() if r['role'] == 'known_transfer6' and r['batch_size'] in (1, 2, 4)]:
                rr = {**r, 'features': r['v6_features']}
                result = timing.predict(s['base'], [rr])
                base_warnings.append(dict(dataset=d, candidate=s['candidate']['id'], model=r['model'], batch=r['batch_size'], base_range_violations=result['range_violations'][0]))
    export('hybrid-base-range-warnings', base_warnings)
    write(HERE/'OOD.md', '''# Ekstrapolasyon ve OOD

Aralıklar ve uzaklıklar her eğitim katında yeniden hesaplandı; altı modelin
hedefi/özelliği eşik kurulumuna katılmadı. Mimari uzaklıkları batch1'de tek satır/CNN
ile hesaplandı; batch koordinatları çıkarıldı. Eşik: eğitim mimarilerinin leave-one-
architecture-out en yakın uzaklıklarının%95 yüzdeliği. Bunlar hata garantisi veya
kalibre güven aralığı değildir. Hiçbir uyarı sonucu kırpma/fallback yapılmadı.

'''+table(summary_ood, [('Protokol', 'dataset'), ('Kohort', 'cohort'), ('Grup', 'group'), ('CNN', 'architectures'), ('Range', 'range_warnings'), ('Distance', 'distance_warnings'), ('Unseen config', 'unseen_configuration_warnings')])+'''

ConvMixer F2'de3 aralık ihlali ve10,1891 mesafe (eşik3,4356), F4'te2 ihlal ve
14,3864 mesafe (eşik4,3862) verir. F0 mesafe uyarısı vermez; F3 bir aralık ihlali
verir ama mesafe eşiğini aşmaz. Uyarı olmaması doğru tahmin garantisi değildir.
Her tarihsel ailede ve altı yeni CNN'in hepsinde en az bir görülmemiş Conv
konfigürasyonu vardır; tam imza bu küçük örneklemde çok katıdır.

'''+table(extremes, [('Protokol', 'dataset'), ('Kohort', 'cohort'), ('Yöntem', 'method'), ('CNN', 'model'), ('Batch', 'batch'), ('Gerçek J/image', 'actual'), ('Tahmin', 'predicted'), ('APE %', 'ape_percent')])+'''

F0 kontrolü ve V7 joint ConvNeXt ekstrapolasyonunda aşırı negatif R² üretir.
F1/F2 de bazı ailelerde bozulur; daha çok ayrıntı otomatik genelleme sağlamaz.
Tam satır bazlı uyarılar ood-all.csv/JSON, C'nin taban aralıkları ayrıca
hybrid-base-range-warnings.csv/JSON içindedir. C'nin residual katsayısı sınırlı
kapasitelidir ama exp dönüşümü için matematiksel global üst sınır yoktur.
''')

    cards = ['# Model kartları ve saklanan parametreler', '', 'Tüm katsayılar/preprocessing/fold kimlikleri fits.jsonl.gz ve final-models.json içinde. All20 son modeller outer-CV puanı üretmek için kullanılmadı. Ridge log hedefi orijinal ölçeğe exp ile döner; smearing yoktur. B orijinal birimde nonnegative SSE+L2 kullanır. C tek residual katsayısıdır, taban V7 parametreleri aynen korunur.', '']
    diagnostics = []
    for d in DATASETS:
        final = read(RECOVERY/d/'final-models.json')
        cards += ['## '+d, '', table([dict(alias=k, candidate=v) for k, v in final['chosen'].items()], [('Prosedür', 'alias'), ('All20 seçimi', 'candidate')]), '']
        for s in final['states']:
            cards += [f"### {s['candidate']['id']}", '', '```json', json.dumps({k: v for k, v in s.items() if k != 'base'}, indent=2), '```', '']
        with gzip.open(RECOVERY/d/'fits.jsonl.gz', 'rt') as stream:
            for line in stream:
                s = json.loads(line)
                diagnostics.append(dict(dataset=d, candidate=s['candidate']['id'], fit_id=s['fit_id'],
                    training_architectures=len(s['training_models']), rank=s['design_rank'], columns=s['design_columns'], condition=s['design_condition'], kkt=s.get('kkt_violation'),
                    zero_median_scale1_columns=[i for i, value in enumerate(s['scale']) if value == 1.] if s['candidate']['kind'] == 'B' else []))
    export('fit-diagnostics', diagnostics)
    cards += ['B bazı seyrek operatör sütunlarında sıfır medyan→1 ölçek kullanır; bu büyük condition sayıları üretebilir. Bu durum ve düşük rank gizlenmez. Katsayılar fiziksel olarak tanımlanabilir bağımsız operatör enerjileri değildir. Bağımsız KKT denetimi sütun normuna göre dual residual ve orijinal-birim complementarity kullanır; mutlak MAC-birimli gradient uygun tolerans değildir. Matematiksel denetim geçmesi bilimsel modelin iyi genellendiğini göstermez.']
    write(HERE/'MODEL_CARDS.md', '\n'.join(cards))

    write(HERE/'MEASUREMENT_LIMITS.md', '''# GPU ölçüm bağlamı: sorun çözülmüş değildir

gpu-measurement-audit-v2 ve gpu-observer-review-v1 başlangıç kayıtları korundu.
Eski büyük-batch enerji CV medyan%45,08/maksimum%84,88; round3/1 enerji yaklaşık2,12
iken süreler benzer. İzleyici açık/kapalı12 kontrolde süre farkı en fazla yaklaşık
%0,405, enerji artışı%97–105 ve sayaç/integral oranı2,19–2,28 idi.

Daha sonraki gpu-query-isolation-review-v1, sabit ConvNeXt iş yükünde yaklaşık100ms
aralıkla arka plan/shared-handle total-energy sorgusunu büyük farkla en dar ilişkili
işlem olarak ayırdı. C/F kollarında fark, A/B/D/E'de benzer doubling yoktu. API'nin
iç mekanizması veya gerçek fiziksel enerji değişimi kanıtlanmadı.

gpu-energy-collector-transfer-review-v3 ConvMixer'de G'nin interval enerji sorgusunu
kaldırdığında farkın büyük bölümünü önlediğini, F/G oranlarının2,0361/2,0800 olduğunu
buldu. G sayaç/integral farkı%9,807–13,027 kaldı. gpu-g-acceptance-review-v1 tek
üretim-adapter koşusunda bu farkı%9,1864 buldu; fiziksel doğruluk doğrulanmadı.
Üretim G adapter entegrasyonu ve sonraki G büyük-batch enerji/süre/product/altılı
çalışmaları mevcuttur. Bunlar ayrı veri rejimidir; bu V8'e hiçbir G etiketi alınmadı.

Eski kampanyalarda sorgu/sürücü durumunun eşdeğerliği bilinmiyor. Bu sonuçlarla
eski J değerleri düzeltilmedi, ikiye bölünmedi, düşük/yüksek rejim diye seçilmedi.
Tarihsel short/long hedefler orijinal NVML-device sayaç etiketleridir; CPU-package,
Pi yazılım kestirimi, GPU-process veya bütün dizüstü enerjisi değildir. Kaynak
yanlılığı bütün eski protokoller için fiziksel yorumu sınırlar; short/long'un burada
kullanılabilir olması kalibre oldukları anlamına gelmez.

Sayaç penceresi pipeline'ı çevreler; sınırlar tam eşleşmez. D'nin E/pipeline-s
bölümü doğrulanmış aynı-pencere ortalama güç değildir. İç içe eğitim kimliği eşleşen
dondurulmuş V6 tahmini kullanıldı; gerçek süre tahmin girdisi olmadı. Önceki V6
route seçimi tarihsel süre sonuçlarından etkilenmişti. Katsayı sızıntısını önlemek
bu eski model-seçimi etkisini ortadan kaldırmaz. D sonuçları duyarlılık bulgusudur.

R² veya düşük tekrar CV fiziksel sensör doğruluğunu kanıtlamaz. Mevcut veriyle enerji
modellemesi tamamlandı; yeni ölçüm, Nsight veya sistem ayarı yapılmadı.
''')

    write(HERE/'VALIDATION_PLAN.md', '''# Bağımsız V8 doğrulaması — öneri, çalıştırılmadı

Bir sonraki çalışma, ölçüm güvenilirliği ve yeni mimarilere transfer sorularını
ayrı kayıtlarla ele almalı. Mevcut20+6 CNN yeni kör test olamaz. Yeni kayıt öncesi
mimari maliyet sonuçlarının bu projede bilinmediği owner ile doğrulanmalı.

Önerilen adaylar: [FasterNet-T0](https://github.com/JierunChen/FasterNet) kısmi
convolution; [InceptionNeXt-Tiny](https://github.com/sail-sg/inceptionnext) ayrılmış
büyük-kernel depthwise dalları; [RepViT-M0.9](https://github.com/THU-MIG/RepViT)
mobil convolution ve reparameterization; [HorNet-Tiny 7×7](https://github.com/raoyongming/HorNet)
gated convolution. Bunlar dört bağımsız taksonomik aile kabul edilmemeli: önceki
MBConv/ConvNeXt/reparameterized modellerle akrabalıkları önceden kaydedilmeli.
Seçim çalışma ilkelerine dayalı öneridir; checkpoint/uyumluluk/bellek garantisi değil.
HorNet'in global-filter varyantı yerine7×7 varyantı seçilerek Fourier işlemleri
CNN kapsamını sessizce değiştirmemeli. Bu öneriler için hiçbir ağırlık indirilmedi.

1. Aday/checkpoint/10-sınıf başı/224×224 FP32/eval/deployment biçimi/graph hash ve
   veri bölünmesini maliyet ölçmeden sabitle. Görev doğruluğu karşılaştırılacaksa
   ayrı EuroSAT fine-tuning/accuracy planı gerekir; ImageNet doğruluğu yerine geçmez.
2. Mevcut final A/B/C/joint modellerini değişmeden kullan, bütün adayların null-actual
   J/image tahminlerini, OOD uyarılarını ve batch tercihlerini SHA-256 ile kilitle.
   B'nin altılıdaki iyi sonucu onu sonradan tek birincil yöntem yapmamalı. Yeni
   primary endpoint önceden seçilmeli; A/B/C aynı yeni kohortta korunmalı.
3. Önce ayrı sayaç güvenilirlik kaydı: endpoint-only ve G'yi eşlenmiş/sırası dengeli
   kontrollerde test et. G'nin enerji sorgusu yokluğu, query zarfı, cadence ve güç
   örneklerinin iç ortalaması/latansı korunmalı. Mümkünse aynı fiziksel kapsam ve
   zaman penceresinde bağımsız kalibre referans gerekir; bütün dizüstü prizi GPU
   device için doğrudan aynı hedef değildir. Başarı ölçütleri ölçümden önce yazılmalı.
4. Tahmin edilen hedef ile yeni ölçüm rejimi farklıysa bunu protocol-transfer olarak
   ayrıca raporla. G etiketi eski endpoint-only hedefin otomatik yerine geçemez.
   Aynı protokolde kör doğrulama iddiası için rejim uyumluluğu ayrıca gösterilmeli.
5. Gelecekte yetkilendirilirse: short için eski100-identity/300-occurrence;
   long için eski100-identity/12.000-occurrence sözleşmesini kullan. İkisinde de
   warm-up40 görüntü, yani batch1/2/4 için40/20/10 warm-up batch'tir. Sözleşmeyi
   kayıt dosyalarından birebir doğrula. Batch1/2/4, üç fresh-process tekrar ve önceden
   dengelenmiş sıra; kaynak/driver/env/arka plan kapsamı kaydedilmeli. Yeni örneklem
   dörde sınırlıysa short+long toplam4×3×3×2=72 ana koşu olur; sayaç kontrolleri ayrı.
   Bu sayılar yalnız öneridir, launch komutu veya ölçüm yetkisi değildir.
6. Geliştirme verisine ekleyip yeniden eğitim yapmadan önce bir defalık ölçüm-sonrası
   tahmin denetimi; aile/mimari MAE/MAPE, worst-case ve regret. Başarısızlık/OOM/
   eksik sensör/uyumsuz graph kayıtları dışlanmadan korunmalı. Yeni12/20 aile varmış
   gibi batch/tekrar şişirilmemeli. Donanım/profil çalışması owner'ın ayrı onayına bağlı.
''')

    write(HERE/'REPRODUCIBILITY.md', '''# Tekrar üretim ve başarısız girişimin korunması

İlk SPEC ve12 aday fitting öncesinde registration.json ile7903 kaynak dosyasına
bağlandı. İlk short çalışması444 durumu ve null-actual transfer tahminlerini
kaydetti; transfer aile-adı assertion'ında durdu. Matematiksel aday değişmedi.
failure.json, orijinal kısa modeller ve tahminler korunur. resume.py yalnız
transfer rapor gruplarını kimlik/hash/static-feature doğrulamasıyla eşler;
V7 bireysel model adları, V8 topology adları kullanıyordu (reserved_* diye özel
bir V7 taksonomi yoktur). recovery-v2 ilk444 durumu yeniden hesaplamadan kullandı,
long için444 yeni durum üretti. Short son katsayıları ve tahminleri birebir aynı.

Toplam888 özgün yeni durum;148 tanesi dondurulmuş V7 taban üzerinde1-parametre
residual uyumudur. V6/V7 yeniden eğitilmedi. 7.903 önceki dosyanın SHA-256 değeri
başta/sonda aynı; V17 dahil. Bağımsız denetim468 ham GPU koşusunun endpoint farkını,
görüntü sayısını, üç tekrar ortalamasını;888 durum,4.836 tahmin,18 iç seçim kaydı,
2.976 metrik satırı,1.612 model/karar kaydı ve780 OOD kaydını doğrular.
V5 arşiv tahmin farkı short4,33e−15/long3,28e−15 düzeyindedir.

Yeni6 matematik testi,12 önceki feature testi,6 önceki timing primitive testi ve
6 V7 testi geçti. Transfer-adapter regresyon testi de ayrıca çalıştırılır.
KKT denetiminin ilk mutlak gradient toleransı seyrek/sıfır-medyan MAC sütunlarında
uygun değildi; verifier sütun-normalize dual residual ve orijinal birimde
complementarity kullanacak şekilde düzeltildi. Model durumları değişmedi.

Repository kökünden tekrarlanabilir salt-okuma denetimi:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:research/v8-energy-v1-20261106 .venv/bin/python research/v8-energy-v1-20261106/verify.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:research/v8-energy-v1-20261106 .venv/bin/python -m unittest discover -s research/v8-energy-v1-20261106 -p 'test_*.py' -v
```

prepare/run/resume mevcut çıktı dizinlerini overwrite etmez. Yeni tam yeniden
üretim için ayrı sürüm/çıktı yolu kaydı gerekir; mevcut kampanyayı yeniden başlatma.
Ek bağımlılık kurulmadı; mevcut .venv yalnız NumPy ve standart kütüphaneyle kullanıldı.
report.py sayısal sonuçlardan tabloları üretir, hiçbir estimator eğitmez. Son
delivery-manifest.json rapor/verifier/ek-test ve çıktıların hashlerini taşır.
''')

    answers = '''1. **Gerçek iyileşme:** A Ridge tarihsel MAE/R² bakımından V5/V7 Ridge'i iki
   protokolde iyileştirdi. Fakat primary V8_joint short'ta V5'ten kötü, long'da
   iyileşse de V7 physics/hybrid'den kötü; altılıda A/joint belirgin kötüleşiyor.
   Genel ve bağımsız doğrulanmış üstünlük sonucu yoktur.
2. **Özellik grubu:** F3 graph grubu tarihsel Ridge ablasyonunda en iyi; F1/F2
   bazı ailelerde ağır ekstrapolasyon yapıyor. Bu sonuçlardan tek graph değişkeni
   önem sırası veya nedensel etki çıkarılamaz. Son all20 A seçimi her iki protokolde
   F3 alpha1; aktarımda başarısızlığı da korunur.
3. **Katman ayrıntısı:** Yeni configuration uyarıları ve yorumlanabilir hata
   hipotezleri sağladı; kompakt F2 Ridge genel tahmini iyileştirmedi. B'nin ayrılmış
   maliyet göstergeleri altılıda yararlı görünür, tarihsel CV'de zayıftır.
4. **Physics istikrarı:** V7 physics ve C aşırı log-regresyon patlamalarına göre
   daha sınırlı sonuçlar üretir. Ancak C tarihsel MAE'de taban çiftini iyileştirmedi:
   short0,047727 vs0,047549; long0,046958 vs0,046102. C'nin R²'si de daha düşük.
   Fiziksel kalibrasyon veya bütün ailelerde üstün istikrar kanıtı değildir.
5. **Süre×güç:** V7 D altılıda V5/A'dan daha düşük MAE verebilir; V7 hybrid,
   physics veya B'yi evrensel olarak geçmez. GPU'da bu model fiziksel güç değil
   counter/pipeline bölümü çarpımıdır. Gerçek süre input değildir. Yeni güç/süre
   araması sınırlı veri ve pencere sorunu nedeniyle yapılmadı.
6. **ConvMixer/ConvNeXt:** ConvMixer B'de iyileşir, A/joint'te kötüleşir. C,
   ConvNeXt MAPE'sini azaltır. V7 Ridge long'daki büyük hata A'da azalsa da V5'e
   göre üstünlük yoktur. Süre hatası düzeltilmiş iddiası yoktur.
7. **Ekstrapolasyon:** Evet. F1/F2 ve F0 kontrolünün çok negatif R² değerleri,
   RepVGG'nin A/joint yaklaşık%60–69 hatası korunur. OOD uyarıları tahmin
   doğruluğunu garanti etmez. B katsayıları kollinear/sparse özelliklerden
   etkilendiğinden fiziksel operatör maliyeti diye yorumlanmaz.
8. **Batch seçimi:** Hayır; V8 A/B/C/joint her yerde batch4 seçti ve always4
   regret'ini tekrarladı. Daha iyi enerji regresyonu ayrı bir karar kazancı sağlamadı.
9. **Sayaç güvenilirliği:** Tahmin hedefi fiziksel olarak kalibre edilmemiş eski
   NVML etiketi. Yeni sorgu izolasyonu olası mekanizmayı daraltır, eski değerleri
   doğrulamaz/düzeltmez. G ve bütün büyük-batch enerji etiketleri eğitim dışında.
10. **Sonraki aşama:** Yeni mimarilerde ölçüm öncesi dondurulmuş tahminler ve
    ayrı ölçüm-rejimi doğrulaması gerekir. Önceden bilinen20+6 maliyet bu amaçla
    tekrar kör test olamaz. VALIDATION_PLAN bu öneriyi somutlaştırır; uygulanmadı.
'''
    write(HERE/'REPORT.md', '''# V8 — Operator-Aware GPU Energy Prediction

2026-11-06. **Mevcut verilerle çevrimdışı enerji modellemesi ve bağımsız sayısal
denetim tamamlandı. Genellenebilir V8 üstünlüğü gösterilmedi.** V17, V6/V7,
ham ölçümler ve eski tahminler korunur. Yeni GPU benchmark/Nsight/kurulum yoktur.

## Hazır V8 durumu ve yöntem

Özellik çıkarımı ve uyumluluk tamamlanmıştı; tekrar edilmedi. Önceki V8 süre
ön raporu ayrı tutuldu. Enerjiye özel yeni SPEC,12 aday ve888 özgün durum;
short/long ayrı, yalnız20 tarihsel CNN×3 batch×3 tekrar. Üç tekrar tek koşul
ortalamasına girer. Sekiz dış aile ve iç aile seçimi; ölçekler/hiperparametreler
yalnız eğitimde. A: F1–F3 Ridge; B: nonnegative operator-cost; C: dondurulmuş
V7 physics üzerine tek regularized residual; D: değişmeyen V7 quotient×V6-time.
Primary V8_joint A/B/C'den10 adayı iç MAE ile seçer. F0 karşılaştırma kontrolüdür.

## Tarihsel nested leave-one-family-out — birincil karşılaştırma

V5=V5 Ridge A_v5; V7=V7 doğrudan Ridge A_nested_ridge; V8=önceden belirlenen
V8_joint. MAE J/görüntü; aynı60 koşul, aynı aileler. Başka V7 yöntemleri aşağıdaki
tabloda veya COMPARISON.md içinde açık isimle ayrıdır.

'''+comparison_tables['historical_oof']+'''

## Bilinen altı CNN — retrospektif aktarım, farklı tablo

Her yöntem all20 son modeliyle18 koşulu tahmin eder. Bu enerji çalışmasında
altılının enerji etiketleri feature/hyperparameter/model/threshold seçimine girmedi. Enerji sonuçları daha önce
bilindiğinden bu ayrım yeni kör doğrulama sağlamaz. Önceki feature hipotezleri
özellikle bilinen ConvMixer/ConvNeXt süre hatalarından etkilenmiştir.

'''+comparison_tables['additional6_retrospective']+'''

## A/B/C ve isimlendirilmiş referanslar

'''+table([r for r in pooled if r['method'] in ('V5_Ridge', 'V7_Ridge', 'V7_Physics', 'V7_Hybrid', 'V7_D_Product', 'V8_A_ridge', 'V8_B_nonnegative', 'V8_C_hybrid')],
    [('Protokol', 'dataset'), ('Kohort', 'cohort'), ('Yöntem', 'method'), ('MAE', 'mae'), ('R²', 'r2'), ('MAPE %', 'mape_percent'), ('Equal-family MAE', 'equal_family_mae'), ('Worst-family MAPE %', 'worst_family_mape_percent')])+'''

B altılıda0,050869/0,055198 J/görüntü MAE ve0,883412/0,866649 R² verir;
tarihsel MAE0,064670/0,060657 ile V5'ten kötüdür. Bilinen altılıdaki sonuca göre
B birincil yöntem yapılmadı. A'nın short pooled MAE iyileşmesine karşı equal-family
MAE0,049037 değeri V7 Ridge0,048453'ten biraz kötüdür: aile ağırlıkları sonucu değiştirir.
V7_Joint dış tahminlerinde R² short−248320,82, long−1421623,81; V8 F0 kontrolünde
−288141,80/−1105217,25 değerleri de tam tabloda korunur. V7_Ridge ile karıştırılmaz.

## Bilimsel sorulara cevaplar

'''+answers+'''
## Kanıt ve sınırlar

Bağımsız verifier888 durumu,4.836 tahmini,18 seçim kaydını,2.976 metrik satırını,
1.612 regret kaydını ve780 OOD kaydını kontrol etti;468 ham short/long koşusunun
endpoint farkı ve görüntü başına normalizasyonu yeniden hesaplandı. 7.903 önceki
dosyanın hash'i aynı. İlk aktarım aile-adı hatası ve KKT doğrulama-toleransı
onarımı REPRODUCIBILITY.md içinde açıklanır; katsayılar ve başarısız girişim korunur.

Yalnız20 bağımsız mimari ve8 aile vardır; güçlü anlamlılık veya evrensel model
iddiası kurulamaz. Bilinen sonuçlara dayalı araştırma geçmişi nested CV ile
silinmez. Tüm sonuçlar kaynak-kapsamına özgü, retrospektif ve sensör doğruluğuyla
sınırlıdır. Space AI motivasyonu donanımın uzayda doğrulandığı anlamına gelmez.

## Dosya rehberi

- [FEATURE_AUDIT.md](FEATURE_AUDIT.md): hazır veri, kapsam ve F0–F3 ablasyonları.
- [COMPARISON.md](COMPARISON.md): yöntemleri ayrı tutan nested/transfer tabloları.
- [FAMILY_ERRORS.md](FAMILY_ERRORS.md): konservatif aile hataları.
- [SPECIAL_ARCHITECTURES.md](SPECIAL_ARCHITECTURES.md): ConvMixer/ConvNeXt ve iki diğer CNN.
- [BATCH_SELECTION.md](BATCH_SELECTION.md), [OOD.md](OOD.md): karar ve ekstrapolasyon.
- [MODEL_CARDS.md](MODEL_CARDS.md): parametreler, rank/conditioning sınırlamaları.
- [MEASUREMENT_LIMITS.md](MEASUREMENT_LIMITS.md): daha yeni GPU denetimlerinin ayrımı.
- [VALIDATION_PLAN.md](VALIDATION_PLAN.md): ölçüm öncesi kilitlenecek yeni doğrulama.
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md): komutlar ve korunan başarısız girişim.

Sayısal çıktılar: artifacts/analysis/v8-energy-v1-20261106/recovery-v2. Bütün
fixed-preset sonuçları, modeller, inner seçimler, tahminler, JSON ve CSV tabloları
buradadır. Yeni tez metni/DOCX yazılmadı; bu bağımsız araştırma raporudur.
''')
    write(HERE/'README.md', '# V8 energy research\n\nStart with [REPORT.md](REPORT.md). Final numerical outputs are in `artifacts/analysis/v8-energy-v1-20261106/recovery-v2`. The parent output retains the initial transfer-schema failure and original short states; do not delete or rerun over it. Read [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for safe verification. No hardware command is provided.')
    save(RECOVERY/'report-summary.json', dict(status='completed_verified', comparison=pooled, primary_method='V8_joint',
        independent_validation=False, general_superiority_established=False, hardware_runs=0, prior_files_unchanged=7903))
    print('Reports and CSV/JSON evidence generated without fitting')

if __name__ == '__main__':
    main()
