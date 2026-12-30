"""Scientific SVG/PNG figures using bundled ReportLab and PDFium; no installs."""
from common import *
from reportlab.graphics.shapes import Drawing,Line,String,Circle,Rect,PolyLine
from reportlab.graphics import renderSVG,renderPDF
from reportlab.lib.colors import HexColor,Color,white,black
import pypdfium2 as pdfium

FIG=DOC/'figures-final';QA=OUT/'figure-render-final';manifest=[]
COL={'intel':'#0072B2','pi':'#009E73','g_short':'#D55E00','g_long':'#6B5AA6','gp':'#B44291'}
def load(n):return json.loads((OUT/n).read_text())
def text(d,x,y,s,size=9,color='#222222',anchor='start',bold=False):
    d.add(String(x,y,str(s),fontName='Helvetica-Bold' if bold else 'Helvetica',fontSize=size,fillColor=HexColor(color),textAnchor=anchor))
def line(d,x1,y1,x2,y2,color='#bbbbbb',width=.6,dash=None):
    d.add(Line(x1,y1,x2,y2,strokeColor=HexColor(color),strokeWidth=width,strokeDashArray=dash))
def canvas(title,w=1000,h=700):
    d=Drawing(w,h);d.add(Rect(0,0,w,h,fillColor=white,strokeColor=None));text(d,30,h-28,title,16,bold=True);return d
def legend(d,items,x=50,y=650):
    for label,color in items:
        d.add(Circle(x,y+3,3,fillColor=HexColor(color),strokeColor=None));text(d,x+8,y,label,9);x+=145
def axis(d,box,xvals,yvals,title,xlabel,ylabel,logx=False,logy=False,symlog=False,bounds=None):
    x,y,w,h=box
    tx=lambda v:math.log10(v) if logx else v
    ty=lambda v:(math.copysign(math.log10(1+abs(v)),v) if symlog else math.log10(v) if logy else v)
    xs=[tx(v) for v in xvals];ys=[ty(v) for v in yvals]
    xmin,xmax=min(xs),max(xs);ymin,ymax=min(ys),max(ys)
    if bounds:xmin,xmax,ymin,ymax=bounds
    else:
        padx=(xmax-xmin)*.07 or .5;pady=(ymax-ymin)*.1 or .5
        xmin-=padx;xmax+=padx;ymin-=pady;ymax+=pady
        if not logx and min(xvals)>=0:xmin=max(0,xmin)
        if not logy and not symlog and min(yvals)>=0:ymin=max(0,ymin)
    X=lambda v:x+(tx(v)-xmin)/(xmax-xmin)*w
    Y=lambda v:y+(ty(v)-ymin)/(ymax-ymin)*h
    line(d,x,y,x+w,y,'#555555');line(d,x,y,x,y+h,'#555555')
    for i in range(5):
        xx=xmin+(xmax-xmin)*i/4;px=x+w*i/4
        line(d,px,y,px,y+h,'#eeeeee')
        value=10**xx if logx else xx
        label=f'{value:.2g}' if abs(value)<.01 or abs(value)>999 else f'{value:.2f}'.rstrip('0').rstrip('.')
        text(d,px,y-14,label,8,anchor='middle')
    if symlog:
        ticks=[v for v in [-1000,-100,-10,0,10,100,1000,10000] if ymin<=ty(v)<=ymax]
        for v in ticks:
            py=Y(v);line(d,x,py,x+w,py,'#eeeeee');text(d,x-7,py-3,str(v),8,anchor='end')
    else:
        for i in range(5):
            yy=ymin+(ymax-ymin)*i/4;py=y+h*i/4;v=10**yy if logy else yy
            line(d,x,py,x+w,py,'#eeeeee');text(d,x-7,py-3,f'{v:.2g}',8,anchor='end')
    text(d,x+w/2,y+h+13,title,10,anchor='middle',bold=True)
    text(d,x+w/2,y-31,xlabel,9,anchor='middle')
    # Horizontal y label above the panel avoids rotated/cropped text in SVG.
    text(d,x,y+h+28,ylabel,8)
    return X,Y,(xmin,xmax,ymin,ymax)
def scatter(d,box,points,title,xlabel,ylabel,**kwargs):
    X,Y,_=axis(d,box,[p['x'] for p in points],[p['y'] for p in points],title,xlabel,ylabel,**kwargs)
    for p in sorted(points,key=lambda p:p.get('size',2.6)):d.add(Circle(X(p['x']),Y(p['y']),p.get('size',2.6),fillColor=HexColor(p.get('color','#0072B2')),strokeColor=white,strokeWidth=.35))
    return X,Y
def export(d,stem,caption,source_files):
    FIG.mkdir(parents=True,exist_ok=True);QA.mkdir(parents=True,exist_ok=True)
    text(d,30,26,caption[0],8)
    if len(caption)>1:text(d,30,13,caption[1],8)
    svg=FIG/(stem+'.svg');png=FIG/(stem+'.png');pdf=QA/(stem+'.pdf')
    assert not svg.exists() and not png.exists()
    renderSVG.drawToFile(d,str(svg));renderPDF.drawToFile(d,str(pdf))
    p=pdfium.PdfDocument(str(pdf));page=p[0];bitmap=page.render(scale=1.8);im=bitmap.to_pil();im.save(png);im.close();bitmap.close();page.close();p.close()
    manifest.append(dict(id=stem,caption=caption,sources=source_files,svg=str(svg.relative_to(ROOT)),png=str(png.relative_to(ROOT)),
        svg_sha256=sha(svg),png_sha256=sha(png),width_pt=d.width,height_pt=d.height))

def main():
    if FIG.exists() or QA.exists() or (OUT/'figure-manifest-final.json').exists():
        raise FileExistsError('Choose a fresh V19_FINDINGS_NAMESPACE; final figures are immutable')
    residual=load('h2-residuals.json');gpu=load('h1-gpu-raw-replay.json');decision=load('h4-decisions.json')
    mission=load('h5-mission-and-accuracy.json');ood=load('h6-reliability.json');thermal=load('q10-thermal.json')
    d=canvas('GPU energy repeatability and measurement window',1000,430)
    legend(d,[(LABEL[k],COL[k]) for k in ['g_short','g_long']],y=372)
    for box,xf,xlabel in [((65,85,380,230),'mean_pipeline_s','Measured pipeline duration per run (s, log)'),((570,85,380,230),'time_cv','Pipeline repeat CV (%, log)')]:
        pts=[dict(x=r[xf],y=r['energy_cv'],color=COL[r['protocol']]) for r in gpu['conditions']]
        scatter(d,box,pts,'All 40 CNNs, three runs per condition',xlabel,'Energy repeat CV (%)',logx=True)
    export(d,'01_gpu_variability',['Source: saved 840 G GPU runs, 280 condition means. SHORT: b1/2/4, 300 images; LONG: b8/16/32/64, 12,288 images.',
        'NVML device labels; no physical calibration. Batch/window effects are confounded. Repeat CV is not sensor accuracy.'],['h1-gpu-raw-replay.json'])

    dev=[r for r in residual['architectures'] if r['cohort']=='development' and r['method']=='V8_joint']
    d=canvas('Architecture residuals and static descriptors')
    legend(d,[(LABEL[k],COL[k]) for k in LABEL],y=645)
    for box,f,title in [((70,390,380,170),'ln_total_macs','Compute scale'),((570,390,380,170),'ln_amortized_proxy_bytes','Logical memory scale'),
                        ((70,110,380,170),'depthwise_mac_fraction','Depthwise MAC fraction'),((570,110,380,170),'ln1p_path_depth','Graph path depth')]:
        pts=[dict(x=r['features'][f],y=100*(r['mean_predicted']/r['mean_actual']-1),color=COL[r['protocol']]) for r in dev]
        scatter(d,box,pts,title,f,'Signed relative error (%, signed log scale)',symlog=True)
    export(d,'02_residual_features',['Source: original V9 family-excluded development forecasts, 32 architecture means per protocol; all batches retained.',
        'Associations are exploratory, not mechanisms. Pi=conditional software estimate; Intel=package; GPU=device.'],['h2-residuals.json'])

    d=canvas('Architecture-family development errors',1000,650)
    families=sorted({r['family'] for r in dev});protocols=list(LABEL);cellw=170;rh=24;left=260;top=553
    text(d,30,600,'Architecture-balanced mean absolute percentage error (%)',11)
    for j,p in enumerate(protocols):text(d,left+(j+.5)*cellw,top+25,LABEL[p],10,anchor='middle',bold=True)
    data=residual['families'];vals=[r['mean_ape'] for r in data if r['cohort']=='development' and r['method']=='V8_joint'];vmax=max(math.log1p(v) for v in vals)
    for i,f in enumerate(families):
        y=top-(i+1)*rh;text(d,left-10,y+8,f,9,anchor='end')
        for j,p in enumerate(protocols):
            r=next(r for r in data if r['protocol']==p and r['cohort']=='development' and r['method']=='V8_joint' and r['family']==f)
            z=math.log1p(r['mean_ape'])/vmax;color=Color(1-.8*z,1-.72*z,1-.45*z)
            d.add(Rect(left+j*cellw,y,cellw,rh,fillColor=color,strokeColor=white,strokeWidth=1))
            text(d,left+(j+.5)*cellw,y+8,f"{r['mean_ape']:.1f}",9,color='#ffffff' if z>.75 else '#111111',anchor='middle')
    export(d,'03_family_errors',['Source: saved V9 outer-family predictions. Eighteen families; cells average architecture MAPE, not independent batch observations.',
        'Color uses log(1+MAPE); printed values are untransformed percent. No failed model or architecture was excluded.'],['h2-residuals.json'])

    d=canvas('Prediction fit and batch decision utility')
    legend(d,[('Other unique forecasts','#999999'),('Original primary','#0072B2'),('Training median','#D55E00'),('Pi GP retrospective',COL['gp'])],y=645)
    for p,box in zip(['intel','g_long','g_short','pi'],[(70,390,380,170),(570,390,380,170),(70,110,380,170),(570,110,380,170)]):
        rr=[r for r in decision['unique_forecast_vectors'] if r['protocol']==p]
        pts=[]
        for r in rr:
            key='Pi_GP3_retrospective' if 'Pi_GP3_retrospective' in r['aliases'] else 'V8_joint' if 'V8_joint' in r['aliases'] else 'Training_median' if 'Training_median' in r['aliases'] else None
            pts.append(dict(x=r['r2'],y=r['batch_regret_percent'],color=COL['gp'] if key=='Pi_GP3_retrospective' else '#0072B2' if key=='V8_joint' else '#D55E00' if key=='Training_median' else '#999999',size=4 if key else 2.5))
        X,Y=scatter(d,box,pts,LABEL[p]+' (8 test CNNs)','Energy R2','Mean batch regret (%)')
        base=rr[0]['always_largest_regret_percent'];line(d,box[0],Y(base),box[0]+box[2],Y(base),'#333333',1,[4,3])
    export(d,'04_accuracy_vs_regret',['Source: original saved test forecasts; exact duplicate vectors deduplicated. Dashed line: always-largest batch baseline.',
        'These methods are not independent trials. Pi GP is retrospective. R2 concerns source labels, not physical calibration.'],['h4-decisions.json'])

    d=canvas('Pi classification accuracy and estimated energy trade-off',1100,570)
    rows=mission['accuracy_rows'];pts=[dict(x=100*r['accuracy'],y=r['energy'],color='#0072B2' if r['energy_accuracy_pareto'] else '#999999',size=4) for r in rows]
    X,Y=scatter(d,(75,110,415,330),pts,'Verified eight checkpoints at batch one','Local classification accuracy (%)','Conditional estimated J/image')
    offsets={'mobilenet_v3_small':(-5,-18),'shufflenet_v2_x1_0':(8,10),'resnet18':(-10,12),'efficientnet_b0':(12,-14),
             'mobilenet_v3_large':(-85,7),'convnext_tiny':(-100,8),'efficientnet_b2':(-90,6),'resnet50':(8,5)}
    for r in rows:
        dx,dy=offsets[r['model']];text(d,X(100*r['accuracy'])+dx,Y(r['energy'])+dy,name(r['model']),8)
    text(d,650,470,'Expected aggregate estimate / correct count',10,bold=True)
    sortedrows=sorted(rows,key=lambda r:r['expected_energy_per_correct']);maxe=max(r['expected_energy_per_correct'] for r in rows)*1.25
    for i,r in enumerate(sortedrows):
        y=420-i*38;text(d,725,y+6,name(r['model']),8,anchor='end')
        width=r['expected_energy_per_correct']/maxe*270
        d.add(Rect(740,y,width,22,fillColor=HexColor('#0072B2'),strokeColor=None))
        text(d,745+width,y+6,f"{r['expected_energy_per_correct']:.3f}",8)
    text(d,880,91,'Estimated J per expected correct classification',9,anchor='middle')
    export(d,'05_accuracy_energy_pareto',['Source: verified Pi CPU FP32 b1 accuracy on 4,050 images; cost from separate three-repeat 300-image panels.',
        'PowerJoular estimates, not physical board energy. e/accuracy is an aggregate proxy, not retry or class-conditional cost.'],['h5-mission-and-accuracy.json'])

    d=canvas('Illustrative mission workload feasibility',1100,570)
    legend(d,[(LABEL[k],COL[k]) for k in LABEL],y=515)
    rows=mission['capacity_curves'];X,Y,_=axis(d,(70,110,450,320),[r['images'] for r in rows],[r['feasible'] for r in rows],
        'Ready backlog with a 60 s processing budget','Ready image occurrences (log)','Feasible CNN count',logx=True,bounds=(math.log10(64),math.log10(65536),0,40))
    for p in LABEL:
        rr=[r for r in rows if r['protocol']==p]
        d.add(PolyLine([(X(r['images']),Y(r['feasible'])) for r in rr],strokeColor=HexColor(COL[p]),strokeWidth=1.4,fillColor=None))
        for r in rr:d.add(Circle(X(r['images']),Y(r['feasible']),2,fillColor=HexColor(COL[p]),strokeColor=None))
    text(d,660,450,'Three declared scenario screens',11,bold=True)
    for i,case in enumerate(['A_sparse','B_stream','C_backlog']):
        xx=670+i*130
        for j,p in enumerate(LABEL):
            r=next(r for r in mission['scenario_counts'] if r['protocol']==p and r['scenario']==case);height=r['feasible']/40*280
            d.add(Rect(xx+j*22,120,18,height,fillColor=HexColor(COL[p]),strokeColor=None));text(d,xx+j*22+9,125+height,str(r['feasible']),8,anchor='middle')
        text(d,xx+42,98,case.split('_')[0],10,anchor='middle',bold=True)
    text(d,625,65,'A: 0.1 image/s, b1, 5 s. B: 10 image/s, 0.25 s. C: 1,024 ready images, 60 s.',8)
    export(d,'06_mission_feasibility',['Source: recorded pipeline means; arithmetic workload/queue projections, not new measured workloads or deadline guarantees.',
        'LONG has no b1 and full-batch waiting in B; zeros are grid-policy effects, not a GPU hardware inability. No spacecraft energy/qualification claim.'],['h5-mission-and-accuracy.json'])

    cond=read('artifacts/analysis/v10-device-energy-ranks-v1-20261109/conditions.json')
    d=canvas('Architecture ranking reversals at a common batch size',1200,450)
    for (p,q),box in zip([('intel','pi'),('intel','g_short'),('g_short','pi')],[(65,100,290,245),(460,100,290,245),(855,100,290,245)]):
        a={r['model']:r['energy'] for r in cond[p] if r['batch_size']==1};b={r['model']:r['energy'] for r in cond[q] if r['batch_size']==1};names=sorted(a)
        ra,rb=rank([a[m] for m in names]),rank([b[m] for m in names])
        pts=[dict(x=x,y=y,color='#0072B2') for x,y in zip(ra,rb)]
        X,Y=scatter(d,box,pts,'b1: rho = '+f'{spearman(ra,rb):.3f}',LABEL[p]+' rank',LABEL[q]+' rank',bounds=(0,40,0,40))
        line(d,X(1),Y(1),X(40),Y(40),'#555555',.8,[3,3])
    export(d,'07_ranking_reversals',['Source: same 40 checkpoint identities, b1 three-repeat source-label means. Rank 1 is lowest energy within each source.',
        'Pi software estimates, RAPL package and NVML device values are distinct domains. Cross-domain rank agreement is not physical calibration.'],['q7-rank-reversals.json'])

    d=canvas('Static distance and out-of-family prediction error')
    for p,box in zip(['intel','g_long','g_short','pi'],[(70,390,380,170),(570,390,380,170),(70,110,380,170),(570,110,380,170)]):
        ds={r['model']:r['distance'] for r in ood['distances'] if r['representation']=='operator_graph8' and r['cohort']=='development'}
        rows=[r for r in dev if r['protocol']==p]
        assoc=next(r for r in ood['associations'] if r['protocol']==p and r['cohort']=='development' and r['method']=='V8_joint' and r['representation']=='operator_graph8')
        pts=[dict(x=ds[r['model']],y=r['mape_percent'],color=COL[p]) for r in rows]
        scatter(d,box,pts,LABEL[p]+f"; rho32 = {assoc['architecture_spearman']:.3f}",
            'Nearest training distance, standardized 8D (log)','Architecture MAPE (%, log)',logx=True,logy=True)
    export(d,'08_distance_error',['Source: saved 32-CNN family-excluded forecasts. Distances use training-family-only scaling on b1 static features.',
        'Exploratory associations only; no cutoff, calibrated uncertainty or validated detector. Eight test CNNs did not tune a threshold.'],['h6-reliability.json'])

    d=canvas('Pi thermal boundaries and prediction residuals',1000,430)
    legend(d,[('Development','#999999'),('Original eight test CNNs','#0072B2')],y=372)
    for f,box,title in [('before_warmup',(65,85,380,230),'Pre-warm-up admission boundary'),('after_measured',(570,85,380,230),'After-measurement boundary')]:
        pts=[dict(x=r[f],y=r['ape_percent'],color='#0072B2' if r['cohort']=='test' else '#999999') for r in thermal['cells']]
        scatter(d,box,pts,title,'Boundary temperature (degrees C)','Original primary absolute error (%)')
    export(d,'09_thermal_associations',['Source: 360 saved Pi boundary records, averaged into 120 conditions; original predictor errors. Data are not interval maxima.',
        'Temperature, architecture and duration are confounded. No reliable throttle observation or causal thermal effect is claimed.'],['q10-thermal.json'])

    decomp=load('h2-convnext-extrapolation.json')['decomposition'][0]
    d=canvas('SHORT ConvNeXt extrapolation in the saved cost equation',1000,480)
    components=decomp['components'];colors=['#888888','#0072B2','#56B4E9','#009E73','#D55E00','#E69F00','#CC79A7','#6B5AA6'];y0=95;scale=300/max(decomp['predicted'],decomp['actual']);yy=y0
    for (label,v),color in zip(components.items(),colors):
        height=v*scale
        if height>0:d.add(Rect(160,yy,150,height,fillColor=HexColor(color),strokeColor=white,strokeWidth=.4))
        yy+=height
    d.add(Rect(400,y0,150,decomp['actual']*scale,fillColor=HexColor('#555555'),strokeColor=None))
    text(d,235,yy+10,f"{decomp['predicted']:.4f}",11,anchor='middle',bold=True)
    text(d,475,y0+decomp['actual']*scale+10,f"{decomp['actual']:.4f}",11,anchor='middle',bold=True)
    text(d,235,73,'Saved prediction',11,anchor='middle');text(d,475,73,'Observed NVML label',11,anchor='middle')
    for i,((label,v),color) in enumerate(zip(components.items(),colors)):
        d.add(Rect(650,390-i*32,12,12,fillColor=HexColor(color),strokeColor=None));text(d,670,391-i*32,label.replace('_',' ')+f': {v:.4f}',10)
    text(d,650,101,'Linear MACs / training maximum: '+f"{decomp['linear_macs_to_training_max']:.2f}x",10,bold=True)
    export(d,'10_saved_cost_extrapolation',['Source: saved family-excluded B_F4_1 state fit-00792, ConvNeXt Tiny b1. All terms in J/image; no refitting.',
        'Stack segments are statistical contributions of the saved equation, not physical layer-energy measurements or hardware mechanisms.'],['h2-convnext-extrapolation.json'])
    save(OUT/'figure-manifest-final.json',manifest)
    print(json.dumps(dict(figures=len(manifest),formats=['svg','png'],plot_library='bundled ReportLab',package_installations=0)))

if __name__=='__main__':main()
