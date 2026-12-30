"""Offline within-checkpoint SHORT300/LONG comparison of recorded J/image."""
from pathlib import Path
import hashlib,json,math,statistics as st
from collections import Counter

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'artifacts/analysis/v10-device-energy-ranks-v1-20261109'
OUT=ROOT/'artifacts/analysis'/Path(__file__).parent.name
DOC=ROOT/'docs/analysis'/Path(__file__).parent.name
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2);f.write('\n')

def main():
    seal=json.loads((SOURCE/'seal.json').read_text())
    for n,h in seal['files'].items():assert sha(SOURCE/n)==h,n
    source=json.loads((SOURCE/'conditions.json').read_text())
    short,long=source['g_short'],source['g_long']
    assert len(short)==120 and len(long)==160
    models=sorted({r['model'] for r in short})
    assert len(models)==40 and set(models)=={r['model'] for r in long}
    allids=[i for r in short+long for i in r['run_ids']]
    assert len(allids)==len(set(allids))==840
    for r in short+long:
        assert len(r['repeat_values'])==3
        assert math.isclose(st.mean(r['repeat_values']),r['energy'],rel_tol=1e-12)
    new6={'convnext_nano','dpn68','rexnet_100','hrnet_w18','ese_vovnet19b_dw','repvit_m0_9'}
    rows=[]
    for m in models:
        a=sorted((r for r in short if r['model']==m),key=lambda r:r['batch_size'])
        b=sorted((r for r in long if r['model']==m),key=lambda r:r['batch_size'])
        assert len({r['checkpoint_sha256'] for r in a+b})==1
        assert {r['cohort'] for r in a}=={r['cohort'] for r in b}
        av,bv=st.mean(r['energy'] for r in a),st.mean(r['energy'] for r in b)
        amin,bmin=min(a,key=lambda r:r['energy']),min(b,key=lambda r:r['energy'])
        cohort='test8' if a[0]['cohort']=='test' else ('new6' if m in new6 else 'historical26')
        rows.append(dict(model=m,cohort=cohort,checkpoint_sha256=a[0]['checkpoint_sha256'],
            short_mean_j_per_image=av,long_mean_j_per_image=bv,
            short_to_long_ratio=av/bv,long_reduction_percent=100*(1-bv/av),
            short_min_j_per_image=amin['energy'],short_min_batch=amin['batch_size'],
            long_min_j_per_image=bmin['energy'],long_min_batch=bmin['batch_size'],
            min_reduction_percent=100*(1-bmin['energy']/amin['energy']),
            all_long_conditions_below_all_short=max(r['energy'] for r in b)<min(r['energy'] for r in a),
            short_b1_to_b4_percent=100*(a[-1]['energy']/a[0]['energy']-1),
            long_b8_to_b64_percent=100*(b[-1]['energy']/b[0]['energy']-1),
            short_conditions=a,long_conditions=b))
    def summary(rr):
        return dict(n=len(rr),long_mean_lower=sum(r['long_mean_j_per_image']<r['short_mean_j_per_image'] for r in rr),
            median_long_reduction_percent=st.median(r['long_reduction_percent'] for r in rr),
            min_long_reduction_percent=min(r['long_reduction_percent'] for r in rr),
            max_long_reduction_percent=max(r['long_reduction_percent'] for r in rr),
            median_short_to_long_ratio=st.median(r['short_to_long_ratio'] for r in rr),
            long_min_lower=sum(r['long_min_j_per_image']<r['short_min_j_per_image'] for r in rr),
            median_min_reduction_percent=st.median(r['min_reduction_percent'] for r in rr),
            separated_grids=sum(r['all_long_conditions_below_all_short'] for r in rr),
            short_b1_to_b4_lower=sum(r['short_b1_to_b4_percent']<0 for r in rr),
            median_short_b1_to_b4_percent=st.median(r['short_b1_to_b4_percent'] for r in rr),
            long_b8_to_b64_lower=sum(r['long_b8_to_b64_percent']<0 for r in rr),
            median_long_b8_to_b64_percent=st.median(r['long_b8_to_b64_percent'] for r in rr),
            short_min_batch_counts=dict(sorted(Counter(r['short_min_batch'] for r in rr).items())),
            long_min_batch_counts=dict(sorted(Counter(r['long_min_batch'] for r in rr).items())))
    stats={k:summary([r for r in rows if k=='all40' or r['cohort']==k]) for k in ['all40','historical26','new6','test8']}
    OUT.mkdir(parents=True,exist_ok=False);DOC.mkdir(parents=True,exist_ok=False)
    save(OUT/'comparison.json',dict(source_conditions_sha256=sha(SOURCE/'conditions.json'),
        source_seal_sha256=sha(SOURCE/'seal.json'),conditions=280,unique_runs=840,
        source='NVML GPU-device cumulative-counter differences per measured image',
        short=dict(batches=[1,2,4],measured_images_per_run=300),
        long=dict(batches=[8,16,32,64],measured_images_per_run=12288),
        summaries=stats,models=rows,hardware_jobs=0,model_fits=0))
    f=lambda x:f'{x:.4f}'.replace('.',',')
    pct=lambda x:f'{x:.1f}'.replace('.',',')
    lines=['# Aynı CNN için GPU SHORT300 ve GPU LONG enerjisi','',
      'Bu karşılaştırma regresyon tahminlerini değil, aynı checkpoint’in kayıtlı NVML GPU cihazı enerji değerlerini kullanır. '
      'Her batch değeri üç gerçek koşunun ortalama J/görüntü değeridir. Ortalama sütununda batch koşulları eşit ağırlıklıdır. '
      'Minimum sütununda en düşük batch ortalaması seçilir; en düşük tek tekrar seçilmez.','',
      'SHORT300: 300 görüntü, batch 1/2/4. LONG: 12.288 ölçülen görüntü oluşumu, batch 8/16/32/64. '
      'Aynı batch veya aynı koşu uzunluğunda kontrollü bir karşılaştırma değildir. Görüntü başına enerji J/görüntü birimindedir; güç W biriminde farklı bir büyüklüktür.','',
      f"40 CNN’in tamamında LONG ortalaması daha düşüktür. Model bazındaki düşüşlerin ortancası %{pct(stats['all40']['median_long_reduction_percent'])}, "
      f"aralığı %{pct(stats['all40']['min_long_reduction_percent'])}–%{pct(stats['all40']['max_long_reduction_percent'])} olur. "
      f"SHORT/LONG oranının ortancası {f(stats['all40']['median_short_to_long_ratio'])} kattır. "
      'Bu, 40 modelin yüzde değişimlerinin ortancasıdır; toplam enerji oranı veya tüm görüntülerin havuzlanmış ortalaması değildir.','',
      f"En düşük batch ortalamaları karşılaştırıldığında da LONG 40/40 CNN’de daha düşüktür; düşüş ortancası %{pct(stats['all40']['median_min_reduction_percent'])} olur. "
      '39 CNN’de LONG’un en yüksek batch ortalaması bile SHORT’un en düşük batch ortalamasından düşüktür. '
      'RegNetY 008’de aralıklar örtüşür; bu modelin LONG ortalaması ve minimumu yine daha düşüktür.','',
      '## Model bazında ortalama ve minimum enerji','',
      '| CNN | SHORT ort. J/görüntü | LONG ort. J/görüntü | LONG düşüşü % | SHORT minimum · batch | LONG minimum · batch |',
      '|---|---:|---:|---:|---:|---:|']
    for r in sorted(rows,key=lambda r:r['short_mean_j_per_image']):
        lines.append(f"| `{r['model']}` | {f(r['short_mean_j_per_image'])} | {f(r['long_mean_j_per_image'])} | {pct(r['long_reduction_percent'])} | {f(r['short_min_j_per_image'])} · b{r['short_min_batch']} | {f(r['long_min_j_per_image'])} · b{r['long_min_batch']} |")
    lines+=['','## Her batch koşulundaki değerler','',
      '| CNN | S b1 | S b2 | S b4 | L b8 | L b16 | L b32 | L b64 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in sorted(rows,key=lambda r:r['short_mean_j_per_image']):
        lines.append('| `'+r['model']+'` | '+' | '.join(f(x['energy']) for x in r['short_conditions']+r['long_conditions'])+' |')
    lines+=['','## Batch davranışı','',
      f"SHORT b1’den b4’e geçişte {stats['all40']['short_b1_to_b4_lower']}/40 CNN’de J/görüntü düşer; model bazındaki değişimin ortancası %{pct(stats['all40']['median_short_b1_to_b4_percent'])} olur. "
      f"LONG b8’den b64’e geçişte {stats['all40']['long_b8_to_b64_lower']}/40 CNN’de düşer; ortanca değişim %{pct(stats['all40']['median_long_b8_to_b64_percent'])} olur.",'',
      'Minimum SHORT batch sayıları: '+str(stats['all40']['short_min_batch_counts'])+'. '
      'Minimum LONG batch sayıları: '+str(stats['all40']['long_min_batch_counts'])+'.','',
      '## Kohortlara göre fark','',
      '| Kohort | CNN | LONG ortalama düşüşünün ortancası % | SHORT/LONG oranının ortancası |',
      '|---|---:|---:|---:|']
    for k,label in [('historical26','Önceki 26 geliştirme CNN’i'),('new6','Eklenen 6 geliştirme CNN’i'),('test8','8 test CNN’i')]:
        s=stats[k];lines.append(f"| {label} | {s['n']} | {pct(s['median_long_reduction_percent'])} | {f(s['median_short_to_long_ratio'])} |")
    lines+=['',
      'Kohortlar farklı mimariler ve farklı edinim oturumları içerir. Bu farkları mimari veya oturum etkisine tek başına atfetmek mümkün değildir. '
      'Test sekizlisindeki azalma, tüm kırklı grubun azalmasından farklıdır.','',
      '## Yorum sınırı ve doğrulama','',
      'Daha büyük batch’lerde görüntü başına iş paylaşımının değişmesi ve uzun koşulda başlangıç maliyetlerinin daha fazla görüntüye yayılması olası açıklamalardır. '
      'Bu veriler iki etkiyi ayrı ayrı ölçmez. SHORT300’ün önceki kaynak kararlılığı ve sayaç/güç-integrali uyumsuzluğu uyarıları geçerlidir. '
      'Bu sonuçlar yalnızca mevcut kaynak etiketlerinin davranışını gösterir; tüm farkın gerçek fiziksel verim kazancı olduğu söylenemez. '
      'Hiçbir enerji değeri düzeltilmedi, ikiye bölünmedi veya çıkarılmadı.','',
      'Kaynak koşul dosyasının ve dört mühürlü karşılaştırma dosyasının SHA-256 değerleri doğrulandı. '
      '280 koşulun üç tekrar ortalaması, 840 benzersiz koşu kimliği ve 40 modelin eşleşen checkpoint kimlikleri kontrol edildi. '
      'Yeni GPU koşusu, sensör sorgusu, model eğitimi veya DOCX değişikliği yapılmadı.','']
    report='\n'.join(lines)
    with (DOC/'REPORT_TR.md').open('x') as f:f.write(report)
    with (OUT/'REPORT_TR.md').open('x') as f:f.write(report)
    save(OUT/'seal.json',dict(code_sha256=sha(__file__),files={n:sha(OUT/n) for n in ['comparison.json','REPORT_TR.md']}))
    print(json.dumps(dict(output=str(DOC/'REPORT_TR.md'),summaries=stats),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
