"""Mission-oriented explanatory questions from existing, immutable evidence.

All scenario parameters below are illustrative assumptions, not mission facts.
No fitting, hardware access or change to previous evaluations.
"""
from pathlib import Path
from collections import Counter
import hashlib,json,math,statistics as st

ROOT=Path(__file__).resolve().parents[2]
NS=Path(__file__).parent.name
OUT=ROOT/'artifacts/analysis'/NS
DOC=ROOT/'docs/analysis'/NS
pins={}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(name):
    p=ROOT/name;pins[name]=sha(p);return json.loads(p.read_text())
def save(p,x):
    with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def main():
    conditions=read('artifacts/analysis/v10-device-energy-ranks-v1-20261109/conditions.json')
    seal=read('artifacts/analysis/v10-device-energy-ranks-v1-20261109/seal.json')
    for name,h in seal['files'].items():
        assert sha(ROOT/'artifacts/analysis/v10-device-energy-ranks-v1-20261109'/name)==h
    ranks=read('artifacts/analysis/v10-device-energy-ranks-v1-20261109/comparison.json')
    accuracy=read('docs/analysis/pi5-local-accuracy-pareto-20261007/results/summary.json')
    regrets=read('artifacts/analysis/v9-local-blind8-evaluation-v1-20261107/batch-regret.json')
    gpucompare=read('artifacts/analysis/v10-gpu-short-long-comparison-v1-20261113/comparison.json')
    timingreview=read('artifacts/analysis/v10-gpu-short-long-comparison-v1-20261113/timing-hypothesis-review.json')
    gp=read('artifacts/analysis/v10-pi-feature-ablation32-v1-20261109/metrics.json')
    gpother=read('artifacts/analysis/v10-gp3-intel-long32-v1-20261109/metrics.json')
    mlp=read('artifacts/analysis/v10-pi-mlp32-test8-v1-20261109/metrics.json')
    log=read('artifacts/analysis/v10-pi-loglog32-test8-v1-20261109/metrics.json')
    for name in ['docs/analysis/pi5-local-accuracy-pareto-20261007/REPORT.md',
                 'docs/analysis/pi5-deployment-scenarios-20261007/REPORT.md',
                 'artifacts/analysis/v9-local-blind8-evaluation-v1-20261107/REPORT.md',
                 'docs/THESIS_WRITING_GUIDE.md','docs/LITERATURE_STATUS.md']:
        pins[name]=sha(ROOT/name)
    lookup={k:{(r['model'],r['batch_size']):r for r in rows} for k,rows in conditions.items()}
    models=sorted({r['model'] for r in conditions['pi']})
    assert len(models)==40
    assert sum(len(v) for v in conditions.values())==520
    for r in (r for values in conditions.values() for r in values):
        assert len(r['repeat_values'])==3 and math.isclose(st.mean(r['repeat_values']),r['energy'],rel_tol=1e-12)
    matched={}
    for other in ['intel','pi']:
        ratios=[lookup[other][key]['time_ms_per_image']/r['time_ms_per_image'] for key,r in lookup['g_short'].items()]
        assert len(ratios)==120
        matched[other]=dict(conditions=120,architectures=40,gpu_faster=sum(v>1 for v in ratios),
            median_speedup=st.median(ratios),min_speedup=min(ratios),max_speedup=max(ratios))
    # User selected both sparse arrivals and a ready backlog. Their exact mission
    # demand is unknown. The numeric parameters here are declared assumptions.
    parameters=dict(stream_arrival_images_per_s=1,stream_mean_service_screen_ms=100,
        ready_backlog_images=1024,ready_backlog_processing_budget_s=60,
        measured_service_cost_assumed_constant=True,cold_start_included=False,
        batching_wait_measured=False,tail_latency_measured=False,
        sustained_deployment_verified=False,orbit_or_contact_period_assumed=False)
    scenario_rows=[];capacity={};batch_agreement={}
    for protocol,rr in conditions.items():
        allbest=[];same=0
        for m in models:
            rows=[r for r in rr if r['model']==m]
            fastest=min(rows,key=lambda r:(r['time_ms_per_image'],r['batch_size']))
            lowest=min(rows,key=lambda r:(r['energy'],r['batch_size']))
            same+=fastest['batch_size']==lowest['batch_size']
            backlog_s=parameters['ready_backlog_images']*fastest['time_ms_per_image']/1000
            allbest.append(backlog_s)
            b1=lookup[protocol].get((m,1))
            scenario_rows.append(dict(protocol=protocol,model=m,
                checkpoint_sha256=fastest['checkpoint_sha256'],
                observed_fastest_batch=fastest['batch_size'],
                observed_lowest_energy_batch=lowest['batch_size'],
                fastest_ms_per_image=fastest['time_ms_per_image'],
                projected_1024_images_s=backlog_s,
                projected_within_60s=backlog_s<=60,
                b1_mean_service_ms=b1['time_ms_per_image'] if b1 else None,
                one_image_per_s_mean_load_proxy=b1['time_ms_per_image']/1000 if b1 else None,
                mean_service_within_100ms=b1['time_ms_per_image']<=100 if b1 else None))
        b1s=[r for r in rr if r['batch_size']==1]
        capacity[protocol]=dict(architectures=40,backlog_1024_in60s_count=sum(t<=60 for t in allbest),
            batch1_available=bool(b1s),
            batch1_mean_service_under100ms_count=sum(r['time_ms_per_image']<=100 for r in b1s) if b1s else None,
            batch1_mean_service_under1000ms_count=sum(r['time_ms_per_image']<=1000 for r in b1s) if b1s else None)
        batch_agreement[protocol]=dict(architectures=40,same_time_and_energy_minimum_count=same,
            minimum_energy_batch_counts=dict(sorted(Counter(min((r for r in rr if r['model']==m),key=lambda r:r['energy'])['batch_size'] for m in models).items())))
    aa={r['model']:r for r in accuracy['rows']}
    assert len(aa)==8
    # Join only verified classification/cost identities. No classification result
    # is invented for the remaining 32 CNNs or another device/precision/batch.
    for m,r in aa.items():
        current=lookup['pi'][m,1]
        assert current['checkpoint_sha256']==r['checkpoint_sha256']
        assert math.isclose(current['energy'],r['estimated_energy_per_image_j'],rel_tol=1e-12)
        assert math.isclose(current['time_ms_per_image'],r['pipeline_ms_per_image'],rel_tol=1e-12)
    small,big=aa['mobilenet_v3_small'],aa['convnext_tiny']
    tradeoff=dict(accuracy_difference_percentage_points=100*(big['accuracy']-small['accuracy']),
        extra_correct_images=big['correct_images']-small['correct_images'],test_images=4050,
        conditional_energy_ratio=big['estimated_energy_per_image_j']/small['estimated_energy_per_image_j'],
        mean_pipeline_time_ratio=big['pipeline_ms_per_image']/small['pipeline_ms_per_image'],
        small_1024_b1_projected_s=1024*small['pipeline_ms_per_image']/1000,
        big_1024_b1_projected_s=1024*big['pipeline_ms_per_image']/1000,
        paired_significance_tested=False)
    selection={}
    for dataset in ['intel','g_long','g_short']:
        rows=[r for r in regrets if r['dataset']==dataset and r['method']=='V8_joint']
        assert len(rows)==8
        selection[dataset]=dict(test_architectures=8,
            all_choices_equal_always_largest=all(r['choices']['predicted']==r['choices']['always_largest'] for r in rows),
            mean_predicted_regret_percent=100*st.mean(r['regret']['predicted'] for r in rows),
            mean_always_largest_regret_percent=100*st.mean(r['regret']['always_largest'] for r in rows))
    wait=[dict(arrival_images_per_s=1,batch=b,mean_full_batch_collection_wait_s=(b-1)/2,
        first_image_full_batch_collection_wait_s=b-1,
        assumption='Deterministic 1 image/s arrivals, full batches only, no timeout; excludes service and cold start')
        for b in [1,4,32,64]]
    external=[
      dict(id='NASA_AVIONICS',title='NASA State of the Art Small Spacecraft Technology 8.0 Small Spacecraft Avionics',
        url='https://www.nasa.gov/smallsat-institute/sst-soa/small-spacecraft-avionics/',
        sections=['8.2.1 Radiation effects and mitigation','8.2.3 Processor architectures'],
        supports='Mission-dependent selection, COTS cost/performance and reliability tradeoffs; no Pi5 flight qualification or measured prices.'),
      dict(id='ESA_PHISAT1',title='ESA Artificial Intelligence for Earth observation',
        url='https://www.esa.int/articles/artificial-intelligence-for-earth-observation',
        supports='Onboard filtering of cloudy observations to avoid downlinking unusable data; no performance transfer to EuroSAT classification.'),
      dict(id='ESA_PHISAT2',title='ESA Introducing Phisat 2',
        url='https://www.esa.int/articles/introducing-phsat-2',
        supports='Onboard applications include filtering, mapping and compression; mission motivation rather than our task replication.'),
      dict(id='NVIDIA_BATCH',title='NVIDIA TensorRT Performance Benchmarking',
        url='https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html#enqueue-bound-workloads',
        supports='Small-workload launch overhead and possible batching improvements; not proof of the bottleneck in our PyTorch runs.')]
    for e in external:e['access_date']='2026-11-13'
    report_data=dict(date='2026-11-13',source_hashes=pins,external_sources=external,
        question_status='Outcome-aware explanatory questions and future hypotheses, not newly preregistered hypothesis tests',
        mission_scope='Laboratory representation of the Earth-observation classification task; no environmental or orbit simulation',
        user_selected_scenarios='Both sparse single-image and ready-backlog processing',
        scenario_parameters=parameters,matched_gpu_timing=matched,capacity_projections=capacity,
        scenario_models=scenario_rows,batch_minimum_agreement=batch_agreement,
        verified_pi_accuracy_rows=list(aa.values()),accuracy_tradeoff=tradeoff,
        frozen_test_batch_choices=selection,full_batch_wait_examples=wait,
        gpu_short_long=gpucompare['summaries'],short_long_repeat_variation=timingreview['development_repeat_variation'],
        average_rank_pairs=ranks['scopes']['all40']['average_rank_pairs'],
        gp_pi=dict(development_r2=gp['development']['direct::base_3::gaussian_process']['r2'],
            retrospective_test_r2=gp['retrospective_test']['direct::base_3::gaussian_process']['r2']),
        new_hardware_jobs=0,new_model_fits=0,new_docx_versions=0)
    OUT.mkdir(parents=True,exist_ok=False);DOC.mkdir(parents=True,exist_ok=False)
    save(OUT/'evidence.json',report_data)
    save(DOC/'SOURCES.json',dict(local=pins,external=external))
    f=lambda x,d=2:f'{x:.{d}f}'.replace('.',',')
    lines=['# Tez için görev odaklı araştırma soruları ve mevcut yanıtlar','',
      '13 Kasım 2026. Amaç, biriken deneyleri cihaz seçimi, görev yeterliliği ve tahminin karar değeri etrafında birleştirmektir. '
      'Bu sorular mevcut sonuçlar görüldükten sonra oluşturuldu. Önceden kaydedilmiş yeni hipotez testleri değildir. '
      'Doğrudan gözlemler, açık varsayımlı hesaplar ve henüz doğrulanmayan neden açıklamaları ayrı tutulur.','',
      '## Araştırmanın görev çerçevesi','',
      'Temel soru şudur: Bir yer gözlem sınıflandırma görevinin doğruluk, iş yükü ve işlem süresi ihtiyacı altında hangi CNN, cihaz ve batch düzeni yeterli bir adaydır? '
      'Çalışma EuroSAT RGB görüntü parçalarının sınıflandırılmasını laboratuvarda temsil eder. '
      'Görev adımı değerlendirilir; vakum, radyasyon, yörünge, uydu termal ortamı ve uçuş güvenilirliği simüle edilmez. '
      'Tam uydu karesi, çok bantlı zincir, bulut filtresi ve coğrafi olarak bağımsız operasyonel başarı ölçülmüş değildir.','',
      'Buradaki edge örneği Pi5 üzerinde CPU çıkarımıdır. Edge cihazları GPU veya başka hızlandırıcılar da içerebilir. '
      'Bu nedenle karşılaştırma edge ile GPU arasında evrensel bir ayrım olarak kurulmaz. '
      'NASA, işlemci seçimini görev ihtiyacı ve güç/güvenilirlik kısıtlarıyla ilişkilendirir. COTS yaklaşımı maliyet avantajı sunabilir, ancak uçuş uygunluğu ayrı bir konudur. '
      '[NASA avionics](https://www.nasa.gov/smallsat-institute/sst-soa/small-spacecraft-avionics/).','',
      'ESA Φsat örnekleri, görüntünün bir kısmını uyduda işlemenin görev değerini gösterir. '
      'Φsat-1 bulutlu veriyi filtreleme, Φsat-2 ise filtreleme, haritalama ve sıkıştırma gibi uygulamalar için birincil örneklerdir. '
      'Bunlar bizim sınıflandırıcının aynı görevleri gerçekleştirdiği veya aynı aktarım kazancını sağladığı anlamına gelmez. '
      '[ESA Φsat-1](https://www.esa.int/articles/artificial-intelligence-for-earth-observation), '
      '[ESA Φsat-2](https://www.esa.int/articles/introducing-phsat-2).','',
      '## Öncelikli on soru ve yanıt durumu','',
      '| Soru ve sınanabilir beklenti | Mevcut yanıt | Tezde çıkarılabilecek sonuç |',
      '|---|---|---|',
      f"| 1. Aynı batch ve CNN’de GPU, CPU’lardan daha yüksek işlem kapasitesi sunar mı? | GPU SHORT, 120/120 eşleşen koşulda Intel ve Pi’den hızlı. Ortanca hızlanma Intel’e göre {f(matched['intel']['median_speedup'])}, Pi’ye göre {f(matched['pi']['median_speedup'])} kat. | Bu cihazlar, yazılım ve sıcak pipeline koşulları için destekleniyor. Enerji alanları ayrı olduğundan fiziksel enerji tasarrufu oranı çıkarılmaz. |",
      '| 2. GPU daha hızlı olsa bile düşük iş yüklü görevde Pi5 yeterli olabilir mi? | B1 ortalama işlem süreleri 40/40 CNN’de 1 saniyenin altında; 10/40 CNN’de 100 ms altında. MobileNetV3 Small 26,63 ms ve doğrulanmış yerel doğruluğu %98,00. | Düşük hızda gelen görüntülerde görev yeterliliği mümkün görünüyor. Bunlar sıcak ortalama hizmet süreleri; soğuk başlangıç veya en kötü gecikme garantisi değildir. |',
      '| 3. Daha yüksek sınıflandırma doğruluğu için ek maliyet ne kadar? | Doğrulanmış sekiz Pi checkpoint’inde ConvNeXt Tiny, MobileNetV3 Small’dan 0,3951 yüzde puan daha doğru; ortalama süre 8,41, koşullu tahmini enerji 5,33 kat. | Tek bir doğruluk kazananı yerine doğruluk–süre–enerji ödünleşimi incelenebilir. Farkın istatistiksel anlamlılığı gösterilmiş değildir. |',
      '| 4. En düşük J/görüntü veren büyük batch, seyrek gelen görüntüler için de uygun mu? | SHORT enerji minimumu 34/40 modelde b4, LONG 31/40 modelde b64. Ancak 1 görüntü/s akışta tam b64 dolumu için ortalama biriktirme beklemesi varsayımsal olarak 31,5 saniye. | Toplu throughput ve tek görüntü yanıt süresi ayrı görev hedefleridir. İyi J/görüntü tek başına uygun görev gecikmesi sağlamaz. |',
      '| 5. Aynı CNN’in enerji sırası platformlar arasında korunur mu? | Tam korunmuyor. Ortak batch ortalamalarında Intel–Pi Spearman 0,9330; Intel–SHORT 0,8086; SHORT–LONG 0,7880 ve bu son çiftte 780 model çiftinin 159’unda sıra ters. | Cihaz ve batch bilgisi olmadan evrensel bir düşük enerji CNN sıralaması önerilmez. LONG karşılaştırması farklı grid/iş yükünü de içerir. |',
      '| 6. SHORT başarısızlığını küçük batch ve kısa ölçüm penceresi açıklıyor mu? | Görüntü başına SHORT 40/40 CNN’de daha yavaş; ortanca süre oranı 1,3867. Geliştirme enerji CV ortancası SHORT %18,95, LONG %2,12; süre CV’leri %0,46 ve %0,26. | Uyumlu açıklayıcı hipotezdir, kanıtlanmış neden değildir. Batch, pencere, oturum ve kaynak etkileri ayrılmadan nedensellik kurulmaz. |',
      '| 7. Tek bir tahmin yöntemi bütün platformlarda aynı ölçüde uygun mu? | Pi üç-input GP geliştirme/test R² 0,9065/0,9262. Aynı GP LONG’da 0,6427/0,7520; özgün LONG yöntemi 0,8127/0,8877. | Platforma özgü modelleme desteklenir. GP’nin sonraki test skorları geriye dönüktür; özgün kilitli testler korunur. |',
      '| 8. Yüksek R² daha iyi batch seçimi sağlıyor mu? | Özgün sekiz-CNN Intel, LONG ve SHORT testlerinde tahminci, her CNN’de daima en büyük batch kontrolüyle aynı batch’i seçti. | Tahmin başarısı ve karar kazancı ayrı ölçülmelidir. Bu testlerde kontrolün üstünde batch seçimi faydası gösterilmedi. |',
      '| 9. Pi5 daha düşük toplam maliyetli veya toplam enerjili çözüm mü? | Satın alma/BOM, soğutma, boşta tüketim, başlangıç, güç kaynağı ve entegrasyon maliyetleri eş kapsamda yok. Pi yazılım tahmini ile RAPL/NVML kapsamları farklı. | Ekonomik üstünlük ve fiziksel tüm cihaz enerji üstünlüğü henüz yanıtlanamaz. Uygun maliyet bir karar kısıtı olarak tanımlanmalı. |',
      '| 10. Uyduda sınıflandırma, veriyi yere indirmekten daha yararlı mı? | Mevcut deney işlem maliyetini inceliyor; gerçek aktarım oranı, haberleşme enerjisi ve seçme politikasının yararı ölçülmedi. | Kaynaklarla desteklenen görev motivasyonudur. Sistem kazancı ayrıca görev parametreleriyle hesaplanmalıdır. |','',
      '## İki görev senaryosunun ilk hesapları','',
      'Kullanıcı hem tek görüntü hem toplu işleme senaryosunu seçti. Gerçek görev hız ve süre sınırı henüz verilmediğinden aşağıdaki değerler açıkça varsayımsaldır. '
      'Bunlar yeni benchmark sonucu veya uzay görevinin doğrulanmış gereksinimleri değildir.','',
      '### Senaryo A Seyrek gelen görüntüler','',
      'Varsayım: saniyede bir görüntü parçası gelir; cihaz hazır ve sıcak durumdadır. Batch birdir. '
      'Ortalama pipeline süresi, işlem hizmet süresinin vekili olarak kullanılır. '
      '100 ms eşiği yalnızca örnek bir ortalama-süre elemesidir; yüzdelik/gecikme garantisi değildir.','',
      '| Platform ve protokol | B1 ortalama süre ≤ 100 ms | B1 ortalama süre ≤ 1 s |',
      '|---|---:|---:|']
    labels={'intel':'Intel CPU','g_short':'GPU SHORT300','pi':'Pi5 CPU','g_long':'GPU LONG'}
    for k in ['intel','g_short','pi']:
        s=capacity[k];lines.append(f"| {labels[k]} | {s['batch1_mean_service_under100ms_count']}/40 | {s['batch1_mean_service_under1000ms_count']}/40 |")
    lines+=['',
      'Pi5 MobileNetV3 Small için ortalama hizmet süresi 26,63 ms’dir; 1 görüntü/s varsayımında hizmet süresi/toplam süre oranı yaklaşık %2,66 olur. '
      'Bu oran CPU kullanım yüzdesi veya güç ölçümü değildir. '
      'GPU’nun daha hızlı olması, bu örnek akış için zorunlu olduğu anlamına gelmez. '
      'Aynı zamanda Pi’nin daha az fiziksel enerji harcadığı sonucu da çıkmaz; boşta ve başlatma enerji verileri eksiktir.','',
      '### Senaryo B Hazır görüntü kuyruğu','',
      'Varsayım: 1.024 görüntü oluşumu işlem başlamadan önce hazırdır; örnek işlem bütçesi 60 saniyedir. '
      'Her model için kayıtlı ortalamada en hızlı batch kullanılır. Bu seçim gözlenen veriye göre sonradan yapılmıştır, tahminci tarafından doğrulanmış bir seçim değildir. '
      'T = 1.024 × kayıtlı ms/görüntü / 1.000 doğrusal hesabı uygulanır. '
      'Sürekli sıcaklığın, veri erişiminin ve kısa/uzun ölçüm kaynaklarının başka bir koşu uzunluğunda aynı kalacağı doğrulanmış değildir.','',
      '| Platform ve protokol | Varsayımsal 60 s bütçesine uyan CNN |',
      '|---|---:|']
    for k in ['intel','g_short','pi','g_long']:
        lines.append(f"| {labels[k]} | {capacity[k]['backlog_1024_in60s_count']}/40 |")
    lines+=['',
      'Pi5’te bu elemeden geçen altı aday aşağıdadır. Sınıflandırma doğrulukları tüm bu altı model için aynı yerel doğrulama setinde gösterilmiş sayılmaz; '
      'bu tablo yalnızca işlem süresi elemesidir.','',
      '| CNN | Gözlenen en hızlı batch | ms/görüntü | 1.024 görüntü için öngörülen s |',
      '|---|---:|---:|---:|']
    for r in scenario_rows:
        if r['protocol']=='pi' and r['projected_within_60s']:
            lines.append(f"| `{r['model']}` | {r['observed_fastest_batch']} | {f(r['fastest_ms_per_image'])} | {f(r['projected_1024_images_s'])} |")
    lines+=['',
      'Pi’nin bazı görevlerde yetersiz, bazılarında yeterli olabileceği bu örnekten görülebilir. '
      'Bu bulgu, bütün modellere yönelik bir gerçek zamanlılık veya uçuş uygunluğu iddiası değildir.','',
      '### Batch biriktirme gecikmesi','',
      'Periyodik geliş hızı λ ve yalnız tam batch işleme varsayımı altında, boş bir batch grubundaki ortalama biriktirme beklemesi '
      '(b − 1)/(2λ), ilk görüntünün beklemesi (b − 1)/λ olur. Bunlara işlem ve başlangıç süreleri eklenir. '
      'Timeout, kısmi batch ve örtüşmeli işleme bu varsayımsal modelin dışındadır.','',
      '| 1 görüntü/s akışta batch | Ortalama biriktirme beklemesi s | İlk görüntünün beklemesi s |',
      '|---:|---:|---:|']
    for r in wait:lines.append(f"| {r['batch']} | {f(r['mean_full_batch_collection_wait_s'],1)} | {f(r['first_image_full_batch_collection_wait_s'],1)} |")
    lines+=['',
      'Bu hesap, tüm görüntüleri önceden hazır benchmark’ta düşük J/görüntü veren b64’ün seyrek akışta neden otomatik seçim olamayacağını açıklar. '
      'Kaydedilmiş bir kuyruk deneyi veya ölçülmüş uçtan uca gecikme değildir.','',
      '## Doğruluk ve görev yeterliliğini birlikte değerlendirme','',
      'Doğruluk maliyeti karşılaştırması doğrulanmış sekiz yerel Pi FP32 checkpoint’iyle sınırlıdır. '
      'Bu çalışma kırk CNN’in veya bütün donanım/batch/precision seçeneklerinin yerel doğruluğunu yeniden ölçmez. '
      'Mevcut kimlik eşleştirmesi sekiz modelin checkpoint, b1 süre ve enerji değerlerini güncel kırklı dosyayla doğrular.','',
      f"ConvNeXt Tiny’nin MobileNetV3 Small’a göre doğruluk farkı {f(tradeoff['accuracy_difference_percentage_points'],4)} yüzde puandır; "
      f"4.050 görüntüde {tradeoff['extra_correct_images']} ek doğru sınıflandırmaya karşılık gelir. "
      f"Ortalama süre oranı {f(tradeoff['mean_pipeline_time_ratio'])}, koşullu tahmini enerji oranı {f(tradeoff['conditional_energy_ratio'])} kattır. "
      'Bu karşılaştırma doğruluk üstünlüğünün istatistiksel anlamlılığını veya yeni coğrafyalara aktarımı kanıtlamaz.','',
      'Araştırma sorusu “en yüksek doğruluk hangisinde?” yerine “görev için yeterli doğruluğu hangi kaynak maliyetiyle sağlıyor?” olarak kurulabilir. '
      'Göreve ait kabul edilebilir hata, özellikle kritik sınıflardaki yanlış negatifler ve gecikme sınırı sonradan doğrulanmalıdır. '
      'Genel doğruluk tek başına olay yakalama veya güvenlik görevinin başarısı sayılmaz.','',
      '## Tahmin modelinin görev kararına katkısı','',
      'Yüksek R² faydalı bir maliyet tahmini göstergesidir, fakat cihaz veya batch kararında ek kazancı tek başına kanıtlamaz. '
      'Özgün sekiz-CNN testlerindeki V8_joint seçimleri en büyük batch kontrolüyle tamamen aynıydı. '
      'Ortalama enerji pişmanlığı Intel’de %1,6628, LONG’da %6,6594, SHORT’ta %1,8653 olup kontrolle eşitti. '
      'Bu sonuç yalnızca mevcut batch kararını kapsar; model seçimi veya gelecek görev bütçelemesinde hiçbir değer olmadığı anlamına gelmez.','',
      'Pi üç değişkenli GP’nin geliştirme R²’si 0,9065 ve bilinen sekiz CNN değerlendirmesi 0,9262’dir. '
      'Bu sonraki araştırma geriye dönüktür. Aynı GP, LONG’da özgün operatör maliyeti modelinin altında kaldı. '
      'Platforma özgü modelleri korumak ve yeni model tercihlerini taze bir değerlendirmeyle sınamak daha savunulabilir.','',
      'Ek soru A: Daha çok değişken veya daha karmaşık yöntem her zaman iyi mi? '
      'Pi graf dokuzlu GP’nin geliştirme R²’si 0,4524 iken üçlü GP 0,9065’tir. '
      'İki gizli katmanlı MLP’nin geliştirme/test çifti 0,7970/0,9535’tir. '
      'Daha yüksek bilinen-test skoru ile daha güçlü aile dışı geliştirme aynı şey değildir.','',
      'Ek soru B: MAC tek başına yeterli mi? Pi log–log OLS’de yalnız MAC’ın geriye dönük test R²’si 0,1826, '
      'MAC + bellek vekili + batch’in 0,8923’tür. Bu ilişki bellek vekilinin fiziksel enerji katkısını ölçmez.','',
      '## Ekonomik ve haberleşme sorularını nasıl tamamlayacağız','',
      'Maliyet hipotezi için önce geliştirme prototipi maliyetiyle görevde kullanılabilir sistem maliyeti ayrılmalı. '
      'Aynı kapsamda kart/işlemci, bellek/depolama, güç kaynağı, soğutma, entegrasyon, yazılım ve görev güvenilirliği gereksinimleri kaydedilmeli. '
      'Henüz fiyat veya toplam sahip olma maliyeti oranı hesaplanmadı. Pi’nin daha ucuz bir prototip olması, uçuş sistemi için aynı oranı sağlamaz.','',
      'Düşük görev yükünde toplam enerji hesabı için aynı fiziksel kapsamda başlangıç, aktif işleme, boşta bekleme, soğutma ve haberleşme bileşenleri gerekir. '
      'Mevcut J/görüntü etiketleri bu bileşenlerin tamamını eş kapsamda sağlamaz. '
      'NASA kaynakları görev seçimindeki bu ödünleşimi destekler; bizim cihazlarımız için ekonomik veya fiziksel sonuç yerine geçmez.','',
      'Uyduda seçme/sınıflandırma için örnek karar koşulu şöyle kurulabilir: '
      'tasarruf edilen aktarım bitleri × bit başına aktarım enerjisi, ek işleme ve depolama enerjisinden büyük mü? '
      'Gerekli girdiler seçme politikası, tutulacak görüntü oranı, dosya boyutu, downlink hızı/gücü, haberleşme penceresi ve hatalı elemenin görev değeridir. '
      'Bunlar bilinmeden yerden işlemeye göre bir yüzde kazanç uydurulmamalı. '
      'EuroSAT arazi örtüsü doğruluğundan bulut filtreleme oranı veya gerçek downlink kazancı türetilmez.','',
      '## Tez için önerilen odak ve devam sırası','',
      'Ana anlatı dört soruya toplanabilir: görev için hangi cihaz/CNN yeterli; doğruluk maliyet dengesi nasıl; '
      'batch ve görev akışı kararı nasıl değiştiriyor; statik tahmin bu karara ne katıyor? '
      'Sıralama değişimi ve SHORT kaynak/pencere incelemesi bu ana soruların açıklayıcı bulguları olarak yer alır. '
      'Uzun algoritma tarihçesi ve kapalı hata ayıklama denemeleri ana anlatının omurgası yapılmaz.','',
      '1. Gerçek görev için görüntü parçası sayısı, geliş hızı, süre sınırı ve kabul edilebilir sınıf hataları netleştirilecek. '
      'Bu raporun 1 görüntü/s ve 1.024 görüntü/60 s değerleri ancak açık örnek varsayımlar olarak kullanılacak.',
      '2. Aynı kayıtlardan görev yeterlilik tablosu ve doğrulanmış kapsamda doğruluk–maliyet Pareto tablosu çıkarılacak. '
      'Ortalamaya dayalı tahmin ile gecikme garantisi ayrı tutulacak.',
      '3. Ekonomik üstünlük hedeflenirse eş kapsamlı prototip BOM verisi eklenecek. '
      'Fiziksel enerji, uçuş entegrasyonu ve haberleşme için eksik parametreler ayrı belirtilecek.',
      '4. Küçük batch’in düşük R²’ye neden olduğu iddiasını kesinleştirmek istenirse aynı batch/farklı uzunluk ve aynı uzunluk/farklı batch düzeni önceden tanımlanacak. '
      'Yeni koşular yalnızca bu cevaplanmamış nedensel soru için ve kullanıcı terminalinden yürütülecek.',
      '5. Sonraki tematik tez yazımı bu soru–bulgu–görev yorumu yapısını kullanacak. V19 bu araştırma geçişinde değiştirilmedi.','',
      '## Kanıt ve yeniden üretim','',
      '520 koşulun üç gerçek tekrar ortalamaları kontrol edildi. GPU/CPU süre karşılaştırması aynı 120 model–batch koşulunu kullandı. '
      'Sekiz yerel Pi doğruluk kaydı güncel checkpoint ve maliyet kimlikleriyle eşleştirildi. '
      'Senaryo hesapları ayrı varsayım alanlarında tutuldu. Kaynak ve çıktı SHA-256 kayıtları evidence.json ve seal.json içindedir. '
      'Hiçbir CNN yürütülmedi, donanım sorgulanmadı, enerji değeri düzeltilmedi, regresyon yeniden eğitilmedi veya Word sürümü oluşturulmadı.','',
      'Birincil kaynaklar SOURCES.json içinde başlık, URL, erişim tarihi ve destekledikleri sınırlı iddiayla kayıtlıdır. '
      'Daha önceki yerel literatür incelemeleri bağlam için kullanılmış, kapsamlı yeni tarama veya sistematik derleme iddiasında bulunulmamıştır.','']
    text='\n'.join(lines)
    with (DOC/'RESEARCH_QUESTIONS_TR.md').open('x') as f:f.write(text)
    save(OUT/'seal.json',dict(code_sha256=sha(__file__),files={str(p.relative_to(ROOT)):sha(p) for p in [OUT/'evidence.json',DOC/'SOURCES.json',DOC/'RESEARCH_QUESTIONS_TR.md']}))
    for n,h in pins.items():assert sha(ROOT/n)==h
    print(json.dumps(dict(report=str(DOC/'RESEARCH_QUESTIONS_TR.md'),matched_speedups=matched,
        capacity=capacity,accuracy_tradeoff=tradeoff,source_files=len(pins)),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
