"""Illustrative annual scaling of audited conditional software energy estimates."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SCENARIOS=(100_000,1_000_000,10_000_000)
SELECTED=('mobilenet_v3_small','shufflenet_v2_x1_0','efficientnet_b0','convnext_tiny')
LABELS={'resnet18':'ResNet18','resnet50':'ResNet50','mobilenet_v3_small':'MobileNetV3 Small',
'mobilenet_v3_large':'MobileNetV3 Large','shufflenet_v2_x1_0':'ShuffleNetV2 x1.0',
'efficientnet_b0':'EfficientNet B0','efficientnet_b2':'EfficientNet B2','convnext_tiny':'ConvNeXt Tiny'}


def annual_kwh(j_per_image: float, images_per_day: int) -> float:
    if not math.isfinite(j_per_image) or j_per_image<=0:
        raise ValueError('Energy must be finite and positive')
    if isinstance(images_per_day,bool) or not isinstance(images_per_day,int) or images_per_day<=0:
        raise ValueError('Workload must be a positive integer')
    return j_per_image*images_per_day*365/3_600_000


def compare(small: dict, large: dict) -> dict:
    low=small['estimated_j_per_image'];high=large['estimated_j_per_image']
    annual_kwh(low,1);annual_kwh(high,1)
    return {'comparison':'ConvNeXt Tiny versus MobileNetV3 Small, batch one',
      'accuracy_difference_percentage_points':large['local_accuracy_pct']-small['local_accuracy_pct'],
      'estimated_energy_ratio_convnext_over_mobilenet':high/low,
      'estimated_percentage_energy_reduction_mobilenet_relative_to_convnext':100*(1-low/high),
      'pipeline_time_ratio_convnext_over_mobilenet':large['pipeline_ms_per_image']/small['pipeline_ms_per_image'],
      'annual_projected_difference_kwh':{str(n):annual_kwh(high-low,n) for n in SCENARIOS}}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(source: Path, output: Path, figures: Path) -> dict:
    if output.exists() or figures.exists():raise ValueError('Choose absent output directories')
    saved=json.loads(source.read_text())
    for path,sha in saved['source_hashes'].items():
        if digest(Path(path))!=sha:raise ValueError('Changed audited source: '+path)
    rows=[]
    for r in saved['rows']:
        if r['batch_size']!=1 or r['cost_repeat_count']!=3 or r['evaluated_images']!=4050:
            raise ValueError('Unexpected source protocol')
        row={'model':r['model'],'local_accuracy_pct':r['accuracy']*100,
             'estimated_j_per_image':r['estimated_energy_per_image_j'],
             'estimated_j_per_image_sample_sd':r['estimated_energy_per_image_j_sample_sd'],
             'pipeline_ms_per_image':r['pipeline_ms_per_image'],
             'accuracy_file':r['accuracy_file'],'cost_run_ids':r['cost_run_ids']}
        for n in SCENARIOS:row[f'projected_kwh_year_{n}_images_day']=annual_kwh(row['estimated_j_per_image'],n)
        rows.append(row)
    if len(rows)!=8 or len({r['model'] for r in rows})!=8:raise ValueError('Expected eight unique models')
    byname={r['model']:r for r in rows}
    comparison=compare(byname['mobilenet_v3_small'],byname['convnext_tiny'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(3,1,figsize=(6.2,7.1))
    colors=('#0072B2','#CC79A7','#009E73','#D55E00')
    for ax,n in zip(axes,SCENARIOS,strict=True):
        values=[annual_kwh(byname[name]['estimated_j_per_image'],n) for name in SELECTED]
        for i,(name,value,color) in enumerate(zip(SELECTED,values,colors,strict=True)):
            ax.bar((i-1.5)*.19,value,width=.16,color=color,label=LABELS[name])
            ax.text((i-1.5)*.19,value+max(values)*.025,f'{value:,.2f}',ha='center',fontsize=9)
        ax.set_xticks([0],[f'{n:,} images/day']);ax.set_ylim(0,max(values)*1.22)
        ax.set_xlim(-.5,.5);ax.set_ylabel('Projected kWh/year');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=2,fontsize=9)
    fig.tight_layout(rect=(0,0,1,.94))
    output.mkdir(parents=True);figures.mkdir(parents=True)
    outputs=[]
    for ext in ('png','pdf','svg'):
        path=figures/('deployment_scenarios.'+ext);fig.savefig(path,dpi=300);outputs.append(path)
    plt.close(fig)
    with (output/'scenarios.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()} for r in rows)
    result={'schema_version':'1.0','result_type':'illustrative_deployment_energy_projection',
      'interpretation':'scenario-based projection from conditional software-estimated energy',
      'formula':'annual_kWh = J_per_image * images_per_day * 365 / 3_600_000',
      'units':{'input_energy':'conditional estimated J/image','workload':'images/day',
               'output_energy':'projected kWh/year','year':'365 days'},
      'batch_size':1,'scenarios_images_per_day':list(SCENARIOS),'rows':rows,'tradeoff':comparison,
      'local_physical_validation':False,
      'assumptions':['Constant recorded batch-one per-image cost and checkpoint throughout each scenario.',
        'Linear arithmetic scaling only; no measured long-duration or workload-dependent cost model.',
        'No idle, startup, cooling, storage, networking or whole-deployment/fleet energy added.',
        'Workloads are illustrative counts, not achievable one-Pi service rates.',
        'Accuracy and cost have separate dates/coverage; SD is run variation, not estimator accuracy.',
        'No carbon, electricity cost, physical energy saving or battery-lifetime inference.'],
      'source_paths':{'audited_accuracy_cost':str(source),
                      'underlying_sources':list(saved['source_hashes'])},
      'source_hashes':{str(source):digest(source),**saved['source_hashes']},
      'script_sha256':digest(Path(__file__)), 'matplotlib_version':matplotlib.__version__,
      'output_hashes':{str(p):digest(p) for p in [output/'scenarios.csv',*outputs]}}
    (output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('docs/analysis/pi5-local-accuracy-pareto-20261007/results/summary.json'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--figures',type=Path,required=True)
    a=p.parse_args();r=build(a.source,a.output,a.figures);print(json.dumps(r['tradeoff'],indent=2))
