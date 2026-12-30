"""Plot audited batch-one accuracy/cost means without fitting or inference."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from analyze_pi_accuracy_pareto import digest, require

LABELS = {'resnet18':'ResNet18', 'resnet50':'ResNet50',
          'mobilenet_v3_small':'MobileNetV3-Small', 'mobilenet_v3_large':'MobileNetV3-Large',
          'shufflenet_v2_x1_0':'ShuffleNetV2', 'efficientnet_b0':'EfficientNet-B0',
          'efficientnet_b2':'EfficientNet-B2', 'convnext_tiny':'ConvNeXt-Tiny'}
# Label offsets only; points remain at their exact recorded coordinates.
OFFSETS = {'resnet18':(9,16), 'resnet50':(-92,8), 'mobilenet_v3_small':(9,-20),
           'mobilenet_v3_large':(9,-14), 'shufflenet_v2_x1_0':(9,-16),
           'efficientnet_b0':(9,2), 'efficientnet_b2':(9,-15), 'convnext_tiny':(-100,10)}


def build(source: Path, output: Path) -> dict:
    require(not output.exists(), 'Figure output exists')
    summary = json.loads(source.read_text())
    for name, sha in summary['source_hashes'].items():
        require(digest(Path(name)) == sha, 'Analysis source changed: '+name)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                         'pdf.fonttype':42, 'svg.fonttype':'none'})
    fig, axes = plt.subplots(1,2,figsize=(14,5.7), sharey=True)
    for ax, cost, frontier, xlabel in zip(axes,
        ('estimated_energy_per_image_j','pipeline_ms_per_image'),
        ('accuracy_energy_frontier','accuracy_time_frontier'),
        ('Conditional software-estimated energy (J/image)','Measured pipeline time (ms/image)'), strict=True):
        rows=summary['rows']
        for row in rows:
            ax.errorbar(row[cost], row['accuracy']*100,
                        xerr=row[cost+'_sample_sd'], fmt='o', capsize=3,
                        color='#0072B2' if row[frontier] else '#999999', zorder=3)
            ax.annotate(LABELS[row['model']], (row[cost],row['accuracy']*100),
                        xytext=OFFSETS[row['model']], textcoords='offset points', fontsize=9)
        points=sorted((r for r in rows if r[frontier]),key=lambda r:r[cost])
        ax.plot([r[cost] for r in points],[r['accuracy']*100 for r in points],
                '--',color='#0072B2',linewidth=1, label='Descriptive 2-objective frontier')
        ax.set_xlabel(xlabel); ax.grid(alpha=.2); ax.legend(loc='lower left',fontsize=8)
        ax.set_ylim(97.70,98.49); ax.set_xlim(left=0)
    axes[0].set_ylabel('Local full-test accuracy (%)')
    fig.suptitle('Raspberry Pi 5: eight fixed EuroSAT checkpoints, CPU FP32, batch 1')
    fig.text(.5,.015,'Accuracy: 4,050 test images. Cost: three run means; bars show sample SD, not confidence intervals.\n'
             'Separate collection dates; energy estimates are not physically validated. Frontier lines do not imply interpolation.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.075,1,.95)); output.mkdir(parents=True)
    files=[]
    for extension in ('png','pdf','svg'):
        path=output/('accuracy_cost_pareto.'+extension)
        fig.savefig(path,dpi=200); files.append(path)
    plt.close(fig)
    provenance={'source':str(source),'source_sha256':digest(source),'script_sha256':digest(Path(__file__)),
                'matplotlib_version':matplotlib.__version__,
                'outputs':{str(p):digest(p) for p in files}}
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return provenance


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(); build(args.source,args.output)
