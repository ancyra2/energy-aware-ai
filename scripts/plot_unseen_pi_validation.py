"""Plot audited, sealed-prediction comparisons without fitting or inference."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(evaluation: Path, output: Path) -> None:
    if output.exists():raise ValueError('Plot output exists; preserve prior figures')
    data=json.loads(evaluation.read_text())
    for filename,expected in data['source_hashes'].items():
        if digest(Path(filename))!=expected:raise ValueError('Analysis source changed: '+filename)
    for filename,expected in data['output_hashes'].items():
        if digest(evaluation.parent/filename)!=expected:raise ValueError('Derived CSV changed')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    styles={'densenet':('DenseNet121','#0072B2','o'),'regnet':('RegNetY-400MF','#D55E00','s'),'squeezenet':('SqueezeNet1.1','#009E73','^')}
    fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    for col,(target,title,unit) in enumerate([
        ('estimated_energy_per_image_j','Conditional software-estimated energy','J/image'),
        ('pipeline_ms_per_image','Measured pipeline wall time','ms/image')]):
        selected=[r for r in data['compared_predictions'] if r['target']==target]
        ax=axes[0,col];res=axes[1,col]
        limit=max(max(r['actual']+r['repeat_sample_sd'],r['predicted']) for r in selected)*1.14
        ax.plot([0,limit],[0,limit],color='#555555',linestyle='--',linewidth=1,label='Identity (y = x)')
        res.axhline(0,color='#555555',linestyle='--',linewidth=1)
        for family,(label,color,marker) in styles.items():
            group=[r for r in selected if r['family']==family]
            ax.errorbar([r['actual'] for r in group],[r['predicted'] for r in group],
                        xerr=[r['repeat_sample_sd'] for r in group],linestyle='none',marker=marker,
                        color=color,capsize=3,markersize=6,label=label)
            res.scatter([r['actual'] for r in group],[r['residual_predicted_minus_actual'] for r in group],marker=marker,color=color,s=35)
            for r in group:
                ax.annotate('b'+str(r['batch_size']),(r['actual'],r['predicted']),xytext={1:(7,-14),2:(-20,18),4:(9,7)}[r['batch_size']],textcoords='offset points',fontsize=8,color=color)
                res.annotate('b'+str(r['batch_size']),(r['actual'],r['residual_predicted_minus_actual']),xytext={1:(7,-14),2:(-20,18),4:(9,7)}[r['batch_size']],textcoords='offset points',fontsize=8,color=color)
        ax.set(xlim=(0,limit),ylim=(0,limit),title=title,xlabel=f'Observed three-repeat mean ({unit})',ylabel=f'Locked V3 prediction ({unit})')
        res.set(xlabel=f'Observed three-repeat mean ({unit})',ylabel=f'Predicted − observed ({unit})')
        ax.grid(alpha=.15);res.grid(alpha=.15);res.margins(y=.18)
    axes[0,0].legend(loc='upper left',fontsize=8)
    fig.suptitle('Prospective validation: three fixed new-family checkpoints',fontsize=13)
    output.mkdir(parents=True)
    for ext in ('png','pdf','svg'):fig.savefig(output/('observed_predicted_residuals.'+ext),dpi=200)
    plt.close(fig)
    record={'schema_version':'1.0','matplotlib_version':matplotlib.__version__,
            'source_hashes':{str(evaluation.resolve()):digest(evaluation),str(Path(__file__).resolve()):digest(Path(__file__))},
            'caption':'Locked predictions versus nine condition means from three additional architectures. Horizontal error bars show sample SD of three repeats, not confidence intervals; labels denote batch size. Energy observations are conditional PowerJoular software estimates, not physical measurements. Residuals are predicted minus observed; no refitting.',
            'outputs':{p.name:digest(p) for p in output.iterdir()}}
    (output/'provenance.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();build(args.evaluation,args.output)
