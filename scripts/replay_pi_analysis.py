"""Verify/replay Pi numeric studies using archived sources, not Pi binaries."""
import argparse
import json
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--view', type=Path, default=ROOT / 'artifacts/portability/pi5-audit-view')
    p.add_argument('--action', choices=('verify', 'methods', 'v5'), default='verify')
    args = p.parse_args(); view = args.view.resolve()
    if not (view/'AUDIT_VIEW.json').is_file(): raise ValueError('Prepare the historical audit view first')
    if args.action == 'verify':
        from verify_pi_reusable_dataset import verify as data_verify
        from verify_pi_prediction_v5 import verify as v5_verify
        from verify_pi_method_comparison import verify as methods_verify
        result = {'dataset':data_verify(view/'docs/analysis/pi5-reusable-dataset-20261014/manifest.json',view),
                  'v5':v5_verify(view/'docs/analysis/pi5-prediction-v5-20261014',view),
                  'methods':methods_verify(view/'docs/analysis/pi5-method-comparison-v1-20261014',view)}
    else:
        output = view/'artifacts/analysis'/('laptop-numeric-replay-'+uuid4().hex)
        if args.action == 'methods':
            from compare_pi_prediction_methods import run
            result=run(view,output,output.parent/(output.name+'-fits.jsonl.gz'))
        else:
            from evaluate_pi_prediction_v5 import run
            result=run(view,output)
    print(json.dumps({'historical_source_view':str(view),'acquisition_performed':False,'result':result},indent=2))
