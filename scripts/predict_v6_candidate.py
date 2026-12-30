#!/usr/bin/env python3
"""Static-only prediction using an exported frozen candidate; no training."""
import argparse
import json
from pathlib import Path
from energy_benchmark.models.v6_candidates import predict_candidate

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=ROOT/'artifacts/models/v6-timing-candidates-v1-20261103')
    p.add_argument('--dataset',required=True,choices=['pi','intel','gpu_short','gpu_long','gpu_large'])
    p.add_argument('--target',required=True,choices=['forward_ms_per_image','pipeline_ms_per_image'])
    p.add_argument('--variant',choices=['primary','physics','hybrid','v5'],default='primary')
    p.add_argument('--features',type=Path,help='One saved static feature row; must carry matching rule_version and features.batch_size')
    p.add_argument('--feature-key',help='Alternatively choose one known descriptor from the frozen catalog, e.g. resnet18:batch=4')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if bool(a.features)==bool(a.feature_key):p.error('Choose exactly --features or --feature-key')
    if a.features:descriptor=json.loads(a.features.read_text())
    else:
        catalog=json.loads((a.bundle/'descriptor-catalog.json').read_text())
        matches=[r for r in catalog['rows'] if r['feature_key']==a.feature_key]
        if len(matches)!=1:p.error('Unknown feature key')
        descriptor=matches[0]
    result=predict_candidate(a.bundle,a.dataset,a.target,descriptor,a.variant)
    text=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if a.output:
        with a.output.open('x') as f:f.write(text)
    print(text,end='')


if __name__=='__main__':main()
