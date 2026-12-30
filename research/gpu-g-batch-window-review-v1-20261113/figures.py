"""Source-qualified scientific SVG/PNG from the verified factorial means."""
from pathlib import Path
import json,hashlib
from reportlab.graphics.shapes import Drawing,Rect,Line,String
from reportlab.graphics import renderSVG,renderPDF
from reportlab.lib.colors import HexColor,white
import pypdfium2

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/analysis'/HERE.name;DOC=ROOT/'docs/analysis'/HERE.name
MODELS=['mobilenet_v3_small','convnext_tiny','regnety_008','convmixer_1024_20_ks9_p14']
NAMES=['MobileNetV3 S','ConvNeXt Tiny','RegNetY 008','ConvMixer']
def text(d,x,y,s,size=10,bold=False,anchor='start',color='#222222'):
    d.add(String(x,y,s,fontName='Helvetica-Bold' if bold else 'Helvetica',fontSize=size,textAnchor=anchor,fillColor=HexColor(color)))
def line(d,x1,y1,x2,y2,color='#dddddd',dash=None):d.add(Line(x1,y1,x2,y2,strokeColor=HexColor(color),strokeWidth=.6,strokeDashArray=dash))
def main():
    results=json.loads((OUT/'results.json').read_text());lookup={(r['model'],r['batch_size'],r['processed_images']):r for r in results['condition_means']}
    d=Drawing(1100,760);d.add(Rect(0,0,1100,760,fillColor=white,strokeColor=None))
    text(d,30,728,'Batch and measurement-window effects on GPU energy labels',18,True)
    for i,(label,color) in enumerate([('384 measured images','#D55E00'),('12,288 measured images','#0072B2')]):
        d.add(Rect(50+260*i,691,12,12,fillColor=HexColor(color),strokeColor=None));text(d,69+260*i,693,label,11)
    panels=[(4,'energy_cv_percent',70,440,35,[0,10,20,30],'Energy repeat CV (%)'),
        (32,'energy_cv_percent',620,440,35,[0,10,20,30],'Energy repeat CV (%)'),
        (4,'median_counter_integral_ratio',70,130,3.4,[0,1,2,3],'Counter / nominal power integral'),
        (32,'median_counter_integral_ratio',620,130,3.4,[0,1,2,3],'Counter / nominal power integral')]
    for batch,field,x,y,limit,ticks,label in panels:
        w,h=425,190;text(d,x,y+h+38,label,10);text(d,x+w/2,y+h+16,f'Batch {batch}',12,True,'middle')
        for tick in ticks:
            py=y+tick/limit*h;line(d,x,py,x+w,py);text(d,x-10,py-3,str(tick),9,anchor='end')
        line(d,x,y,x+w,y,'#555555');line(d,x,y,x,y+h,'#555555')
        if field=='median_counter_integral_ratio':line(d,x,y+h/limit,x+w,y+h/limit,'#777777',[3,3])
        for i,model in enumerate(MODELS):
            center=x+(i+.5)*w/4
            for offset,n,color in [(-29,384,'#D55E00'),(1,12288,'#0072B2')]:
                value=lookup[model,batch,n][field];height=value/limit*h
                d.add(Rect(center+offset,y,28,height,fillColor=HexColor(color),strokeColor=None))
                text(d,center+offset+14,y+height+6,f'{value:.2f}',8,anchor='middle')
            text(d,center,y-20,NAMES[i],9,anchor='middle')
    text(d,30,62,'Source: 48 owner-run G GPU jobs; four known CNNs, sixteen three-repeat means; same 128-image panel and 256-image warm-up.',9)
    text(d,30,45,'CV is descriptive repeatability. Ratios are medians of three runs. NVML counter and nominal integral share driver provenance; neither is physical calibration.',9)
    text(d,30,28,'Batch 4/32 and image count 384/12,288 are crossed. These results do not replace original 32+8 predictions or provide a new independent test R2.',9)
    svg=DOC/'batch-window-effects.svg';png=DOC/'batch-window-effects.png';pdf=OUT/'batch-window-effects.pdf'
    assert not any(p.exists() for p in [svg,png,pdf,OUT/'figure-manifest.json'])
    svg.write_text(renderSVG.drawToString(d));renderPDF.drawToFile(d,str(pdf))
    doc=pypdfium2.PdfDocument(str(pdf));page=doc[0];bitmap=page.render(scale=1.8);bitmap.to_pil().save(png);bitmap.close();page.close();doc.close()
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    with (OUT/'figure-manifest.json').open('x') as f:json.dump(dict(svg=str(svg.relative_to(ROOT)),png=str(png.relative_to(ROOT)),svg_sha256=digest(svg),png_sha256=digest(png),source=str((OUT/'results.json').relative_to(ROOT))),f,indent=2);f.write('\n')
    for name in ['REPORT.md','REPORT_TR.md']:
        with (DOC/name).open('a') as f:f.write(f'\n![Controlled batch/window comparison]({png})\n\n[Scalable SVG]({svg}).\n')
    print(json.dumps(dict(figures=1,panels=4,svg=str(svg),png=str(png))))

if __name__=='__main__':main()
