"""Canonical nested JSON and an atomic, flat per-run CSV companion."""
import csv
import os
from pathlib import Path
import tempfile

from energy_benchmark.results.writer import write_document


def write_real_result(document: dict, directory: Path) -> tuple[Path, Path]:
    runtime = document['runtime_metadata']
    path = write_document(document, directory, document['started_at_utc'], runtime['model_name'])
    csv_path = path.with_suffix('.csv')
    row = {'schema_version': document['schema_version'], 'result_type': document['result_type'],
           'run_id': document['run_id'], 'started_at_utc': document['started_at_utc'],
           'model_name': runtime['model_name'], 'device': runtime['device'], 'dtype': runtime['dtype'],
           'checkpoint_sha256': runtime['checkpoint_sha256'],
           'manifest_sha256': document['dataset']['manifest_sha256'],
           **runtime['config'], **document['statistics']}
    if 'pilot_id' in document:
        row.update(pilot_id=document['pilot_id'], **document['execution'])
    write_csv_row(row, csv_path)
    return path, csv_path


def write_csv_row(row: dict, csv_path: Path) -> None:
    """Atomically publish one summary row without replacing an existing file."""
    directory = csv_path.parent
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=directory,
                                         prefix='.real-data-', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, csv_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    # The canonical JSON remains intact if this companion publication fails.


def write_accuracy_result(document: dict, directory: Path) -> tuple[Path, Path]:
    runtime = document['runtime_metadata']
    path = write_document(document, directory, document['started_at_utc'], runtime['model_name'] + '_accuracy')
    row = {'schema_version': document['schema_version'], 'result_type': document['result_type'],
           'run_id': document['run_id'], 'model_name': runtime['model_name'],
           'device': runtime['device'], 'dtype': runtime['dtype'], 'autocast': runtime['autocast'],
           'checkpoint_sha256': runtime['checkpoint_sha256'],
           'manifest_sha256': document['dataset']['manifest_sha256'], **runtime['config'],
           **{k: document['metrics'][k] for k in ('evaluated_images','correct_images','accuracy','macro_f1')},
           **{k: document['colab_comparison'][k] for k in ('accuracy_difference_percentage_points','macro_f1_difference')}}
    csv_path = path.with_suffix('.csv')
    write_csv_row(row, csv_path)
    return path, csv_path
