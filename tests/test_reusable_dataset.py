"""Small saved-file fixtures; no sensors, model execution, fitting or network."""
import copy
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from energy_benchmark.results.reusable import (
    SourceStore, ENERGY, TIME, condition_rows, export_run, timestamp_ns, write_csv,
)

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    import export_pi_reusable_dataset as driver


def fixture(root):
    run = root / 'run'; run.mkdir()
    batches = [{'iteration': 1, 'test_start_position': 0, 'sample_ids': ['one'], 'batch_size_actual': 1,
                'preparation_ns': 2, 'transfer_ns': 1, 'forward_latency_ns': 10},
               {'iteration': 2, 'test_start_position': 1, 'sample_ids': ['two'], 'batch_size_actual': 1,
                'preparation_ns': 3, 'transfer_ns': 1, 'forward_latency_ns': 20}]
    telemetry = {'phase': 'after_measured', 'snapshot': {'timestamp_utc': '2026-01-01T00:00:02+00:00',
                  'cpu_temperature_c': None, 'throttled': None},
                 'capabilities': {'cpu_temperature': {'available': False, 'reason': 'fixture missing'}}}
    meta = {'model_name': 'tiny', 'checkpoint_sha256': 'hash', 'parameter_count': 10,
            'dtype': 'float32', 'device': 'cpu', 'torch_num_threads': 4,
            'torch_version': 'fixture', 'torchvision_version': 'fixture',
            'input_shape_requested': [1,3,2,2], 'system': {'kernel': 'fixture-kernel'}}
    stats = {'measured_images': 2, 'measured_batches': 2, 'summed_inference_duration_s': 3e-8,
             'wall_clock_measured_duration_s': 2.0}
    inference = {'run_id': 'r', 'runtime_metadata': meta, 'statistics': stats,
                 'batches': batches, 'telemetry': [telemetry], 'started_at_utc': '2026-01-01T00:00:00+00:00',
                 'dataset': {}, 'preprocessing': {}}
    raw_power = b'Date,CPU Utilization,Total Power,CPU Power,GPU Power\r\n2026-01-01 00:00:00,0.1,2,2,0\r\n2026-01-01 00:00:01,0.2,3,3,0\r\n2026-01-01 00:00:02,0.3,4,4,0\r\n'
    (run / 'raw.csv').write_bytes(raw_power)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    observer = {'run_id': 'r', 'raw_files': {'raw.csv': {'path': str(run/'raw.csv'), 'sha256': sha(run/'raw.csv')}}}
    start = timestamp_ns('2026-01-01 00:00:00')
    estimate = {'run_id': 'r', 'window': {'start_ns': start+500_000_000, 'end_ns': start+1_500_000_000}, 'adapter': {}}
    files = {}
    for key, value in [('inference_json', inference), ('observer_json', observer), ('estimate_json', estimate)]:
        p=run/(key+'.json'); p.write_text(json.dumps(value)); files[key]=str(p)
    summary = {'run_id': 'r', 'status': 'completed', 'local_physical_validation': False,
               'files': files, 'file_hashes': {k: sha(Path(p)) for k,p in files.items()},
               'config': {'warmup_images': 1}, 'source_kind': 'model_estimate',
               'timing_mode': 'nominal_write_time', 'timing_uncertainty_s': None,
               'metrics': {'estimated_energy_per_image_j': 3.0, 'estimated_total_energy_j': 6.0,
                           'estimated_average_power_w': 3.0}}
    (run/'summary.json').write_text(json.dumps(summary))
    window = {'run_id': 'r','window_start_ns': 10,'window_end_ns': 2_000_000_010}
    (run/'window.json').write_text(json.dumps(window))
    ledger = {'run_id':'r','model':'tiny','batch_size':'1','repeat_index':'1','round':'1','sequence_index':'1',
              'summary_file':str(run/'summary.json')}
    static = {'checkpoint_sha256':'hash','prediction_role':'development','family_group':'fixture'}
    return ledger, static, summary


class ReusableSourceTests(unittest.TestCase):
    def test_lossless_compressed_source_round_trip_keeps_crlf_and_decimal_text(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); original=b'number,text\r\n1.00000000000001,hello\r\n'
            (root/'source.csv').write_bytes(original); store=SourceStore(root); store.read('source.csv')
            self.assertEqual(store.archive(root/'archive.gz'),1)
            with gzip.open(root/'archive.gz','rt') as stream: row=json.loads(stream.read())
            self.assertEqual(row['original_text'].encode('utf-8'),original)
            self.assertEqual(row['sha256'],hashlib.sha256(original).hexdigest())

    def test_changed_pinned_source_fails(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); (root/'a.json').write_text('{}'); store=SourceStore(root); store.read('a.json')
            (root/'a.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'changed'):store.read('a.json')

    def test_source_outside_repository_fails(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); (root/'inside').mkdir(); (root/'outside.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'escapes'):SourceStore(root/'inside').read(root/'outside.json')

    def test_csv_null_is_empty_and_nested_list_is_json(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'data.csv'; write_csv(p,[{'none':None,'zero':0,'nested':['a','b']}])
            with p.open() as stream: row=next(csv.DictReader(stream))
            self.assertEqual(row['none'],'');self.assertEqual(row['zero'],'0')
            self.assertEqual(json.loads(row['nested']),['a','b'])

    def test_utc_locations_preserve_resolution_and_reject_non_utc(self):
        self.assertEqual(timestamp_ns('1970-01-01 00:00:01'),1_000_000_000)
        self.assertEqual(timestamp_ns('1970-01-01T00:00:00.000001+00:00'),1000)
        with self.assertRaises(ValueError):timestamp_ns('2026-01-01T00:00:00+03:00')


class ReusableRunTests(unittest.TestCase):
    def test_detailed_run_preserves_batches_power_window_and_unavailable_sensor(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); ledger,static,_=fixture(root)
            flat,b,p,s=export_run(SourceStore(root),ledger,static,'fixture')
            self.assertEqual([r['forward_latency_ns'] for r in b],[10,20])
            self.assertIsNone(b[0]['absolute_forward_start_ns'])
            self.assertEqual([r['in_measured_interval_nominal'] for r in p],[False,True,False])
            self.assertEqual(p[0]['source_cpu_utilization_native'],'0.1')
            self.assertEqual([r['source_cpu_power_w'] for r in p],['2','3','4'])
            self.assertIsNone(s[0]['cpu_temperature_c']);self.assertIsNone(s[0]['throttled'])
            self.assertEqual(s[0]['capabilities_json']['cpu_temperature']['reason'],'fixture missing')
            self.assertEqual(flat[TIME],1000);self.assertEqual(flat[ENERGY],3.0)

    def test_changed_raw_bytes_fail_before_export(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); ledger,static,_=fixture(root)
            (root/'run/raw.csv').write_text('broken')
            with self.assertRaisesRegex(ValueError,'changed'):export_run(SourceStore(root),ledger,static,'fixture')

    def test_wrong_checkpoint_fails(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); ledger,static,_=fixture(root); static['checkpoint_sha256']='different'
            with self.assertRaisesRegex(ValueError,'Checkpoint'):export_run(SourceStore(root),ledger,static,'fixture')

    def test_bridge_explicitly_labelled_diagnostic(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); ledger,static,_=fixture(root)
            result=export_run(SourceStore(root),ledger,static,'bridge',diagnostic=True)
            self.assertEqual(result[0]['v4_role'],'diagnostic_bridge_only')
            self.assertTrue(all(r['v4_role']=='diagnostic_bridge_only' for r in result[1]))


class ReusableConditionTests(unittest.TestCase):
    def values(self):
        feature={'condition_id':'tiny:batch=1','model':'tiny','batch_size':1,'prediction_role':'development'}
        runs=[{'condition_id':'tiny:batch=1','repeat_index':index,'run_id':str(index),'v4_role':'development',
               'source_campaign':'one','kernel':'fixture',ENERGY:v,TIME:v*10,'amortized_forward_ms_per_image':v*8}
              for index,v in enumerate([1.,2.,3.],1)]
        return runs,[feature],{'tiny':{'local_accuracy':.9,'local_macro_f1':.89}}

    def test_all_three_repeats_preserved_with_mean_sd_and_role(self):
        r,f,m=self.values(); row=condition_rows(r,f,m)[0]
        self.assertEqual(row[ENERGY],2.0);self.assertEqual(row[ENERGY+'_sample_sd'],1.0)
        self.assertEqual(row[ENERGY+'_repeat_values'],[1.,2.,3.]);self.assertEqual(row['run_ids'],['1','2','3'])
        self.assertEqual(row['v4_role'],'development')

    def test_missing_duplicate_or_bridge_repeat_fails(self):
        for kind in ('missing','duplicate','bridge'):
            r,f,m=self.values()
            if kind=='missing':r.pop()
            elif kind=='duplicate':r[2]['repeat_index']=2
            else:r[2]['v4_role']='diagnostic_bridge_only'
            with self.subTest(kind=kind),self.assertRaises(ValueError):condition_rows(r,f,m)

    def test_dictionary_distinguishes_static_targets_and_observed_signals(self):
        d=driver.field_definition
        self.assertEqual(d('ln_macs','conditions.csv')['availability_role'],'static_descriptor_available_without_numeric_inference')
        self.assertEqual(d(ENERGY,'runs.csv')['availability_role'],'energy_target_or_target_derived')
        self.assertEqual(d('forward_latency_ns','forward_batches.csv')['availability_role'],'post_execution_observation')
        self.assertEqual(d('source_cpu_power_w','power_samples.csv')['availability_role'],'estimator_signal_not_independent_static_feature')
        self.assertEqual(d('cpu_frequency_hz','telemetry_snapshots.csv')['availability_role'],'boundary_observation_not_interval_average')
        self.assertEqual(d('local_physical_validation','runs.csv')['availability_role'],'source_qualification')
        self.assertEqual(d('amortized_forward_ms_per_image','conditions.csv')['availability_role'],'post_execution_observation')

    def test_existing_output_fails_without_touching_files(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); tables=root/'docs/analysis/existing';tables.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'fresh'):driver.build(root,tables,root/'artifacts/analysis/new')
            self.assertEqual(list(tables.iterdir()),[])


if __name__=='__main__':unittest.main()
