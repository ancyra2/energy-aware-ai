"""Separate JSON/flat CSV estimate records; never modify inference results."""
import csv
from datetime import datetime, timezone
from pathlib import Path

from energy_benchmark.results.writer import write_document


def write_estimate(document: dict, directory: Path) -> tuple[Path,Path]:
    if document.get('result_type')!='model_energy_estimate' or document.get('schema_version') not in ('1.0','1.1'):
        raise ValueError('Expected model_energy_estimate schema 1.0 or 1.1')
    json_path=write_document(document,directory,datetime.now(timezone.utc).isoformat(),'model_energy_estimate')
    csv_path=json_path.with_suffix('.csv')
    row={'run_id':document['run_id'],'signal':document['source']['signal'],'schema_version':document['schema_version'],'source_kind':document['source_kind'],
         'status':document['status'],'reason':document['reason'],
         'timing_mode':document['policy'].get('timing_mode','strict'),
         'local_physical_validation':document['local_physical_validation'],
         'estimator':document['source']['name'],'estimator_version':document['source']['version'],
         'model_id':document['source']['model_id'],
         'raw_artifact_sha256':document['source']['raw_artifact_sha256'],
         'calibration_scope':document['source']['calibration_scope'],
         'alignment_status':document['window']['alignment_status'],
         'timing_uncertainty_s':document['window']['timing_uncertainty_s'],
         'measured_images':document['window']['measured_images'],
         'measured_batches':document['window']['measured_batches'],**document['metrics']}
    with csv_path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(row),lineterminator='\n')
        writer.writeheader();writer.writerow(row)
    return json_path,csv_path
