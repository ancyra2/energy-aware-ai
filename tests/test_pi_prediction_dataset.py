"""Offline prediction audit fixtures; no torch, checkpoints, sensors or inference."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    'prepare_pi_prediction', Path(__file__).resolve().parents[1] / 'scripts/prepare_pi_prediction.py')
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = []
        self.inferences = []
        attempts, schedule = [], []
        for model in m.FAMILIES:
            for batch in (1, 2, 4):
                for repeat in (1, 2, 3):
                    i = len(attempts) + 1
                    run_id = str(i)
                    stats = {'measured_images': 300, 'measured_batches': 300 // batch,
                             'wall_clock_measured_duration_s': float(repeat),
                             'pipeline_images_per_s': 300 / repeat}
                    metrics = {'estimated_total_energy_j': repeat * 300.,
                               'estimated_energy_per_image_j': float(repeat)}
                    q = {'source_kind': 'model_estimate', 'local_physical_validation': False}
                    meta = {'model_name': model, 'parameter_count': 100, 'checkpoint_sha256': 'a' * 64,
                            'device': 'cpu', 'dtype': 'float32', 'torch_num_threads': 4,
                            'autocast': False, 'input_shape_requested': [batch, 3, 224, 224],
                            'config': {'batch_size': batch, 'warmup': 40 // batch, 'iterations': 300 // batch}}
                    samples = list(range(100)) * 3
                    inf = {'status': 'completed', 'run_id': 'inference-' + run_id,
                           'runtime_metadata': meta, 'preprocessing': {'resize': [224, 224]},
                           'dataset': {'manifest_sha256': 'b' * 64, 'assignment_sha256': 'c' * 64,
                                       'split_sha256': 'd' * 64, 'panel_images': 100,
                                       'unique_measured_images': 100, 'completed_panel_cycles': 3},
                           'statistics': stats,
                           'batches': [{'batch_size_actual': batch, 'sample_ids': samples[j:j+batch]}
                                       for j in range(0, 300, batch)]}
                    inf_path = self.write(f'inf{i}.json', inf)
                    self.inferences.append(inf_path)
                    est = {**q, 'run_id': run_id, 'status': 'estimated_under_assumptions',
                           'policy': {'timing_mode': 'nominal_write_time'}, 'source': {'name': 'fixture'},
                           'boundary': 'real_image_pipeline_wall', 'method': 'fixture',
                           'metrics': metrics, 'window': {'measured_images': 300, 'measured_batches': 300 // batch}}
                    est_path = self.write(f'est{i}.json', est)
                    run = {**q, 'run_id': run_id, 'status': 'completed',
                           'estimation_status': 'estimated_under_assumptions', 'timing_mode': 'nominal_write_time',
                           'config': {'model': model, 'batch_size': batch, 'warmup_images': 40},
                           'files': {'inference_json': str(inf_path), 'estimate_json': str(est_path)},
                           'statistics': stats, 'metrics': metrics}
                    run_path = self.write(f'run{i}.json', run)
                    s = {'sequence_index': i, 'model': model, 'batch_size': batch,
                         'repeat_index': repeat, 'round': repeat}
                    schedule.append(s)
                    attempts.append({**s, **q, 'run_id': run_id, 'summary_file': str(run_path),
                                     'status': 'completed', 'estimation_status': 'estimated_under_assumptions',
                                     'timing_mode': 'nominal_write_time', 'statistics': stats, 'metrics': metrics})
        self.campaign = {**q, 'schema_version': '1.0', 'result_type': 'nominal_energy_campaign',
                         'status': 'completed', 'timing_mode': 'nominal_write_time',
                         'attempts': attempts, 'schedule': schedule}
        self.path = self.write('summary.json', self.campaign)

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def mutate_inference(self, change):
        path = self.inferences[0]
        data = json.loads(path.read_text())
        change(data)
        path.write_text(json.dumps(data))

    def test_means_sd_and_raw_denominators(self):
        rows, conditions, manifest = m.build(self.path)
        self.assertEqual((len(rows), len(conditions)), (72, 24))
        self.assertEqual(conditions[0]['estimated_energy_per_image_j'], 2)
        self.assertEqual(conditions[0]['estimated_energy_per_image_j_sample_sd'], 1)
        self.assertAlmostEqual(conditions[0]['pipeline_ms_per_image'], 20 / 3)
        self.assertEqual(manifest['feature_columns'], ['parameter_count', 'batch_size'])
        self.assertEqual(len(manifest['source_hashes']), 217)

    def test_folds_are_disjoint_and_cover_each_condition_once(self):
        _, conditions, manifest = m.build(self.path)
        tests = []
        for fold in manifest['folds']:
            train, test = set(fold['train_condition_ids']), set(fold['test_condition_ids'])
            self.assertFalse(train & test)
            self.assertEqual(len(train | test), 24)
            expected = {r['condition_id'] for r in conditions if r['family'] == fold['held_out_family']}
            self.assertEqual(test, expected)
            tests.extend(test)
        self.assertEqual(len(tests), len(set(tests)))
        self.assertEqual(sorted(len(f['test_condition_ids']) for f in manifest['folds']), [3, 3, 6, 6, 6])

    def test_missing_repeat_fails(self):
        self.campaign['attempts'].pop()
        self.write('summary.json', self.campaign)
        with self.assertRaisesRegex(ValueError, '72'):
            m.build(self.path)

    def test_duplicate_identity_fails(self):
        self.campaign['attempts'][1]['run_id'] = '1'
        self.write('summary.json', self.campaign)
        with self.assertRaisesRegex(ValueError, 'identity'):
            m.build(self.path)

    def test_checkpoint_change_fails(self):
        self.mutate_inference(lambda d: d['runtime_metadata'].update(checkpoint_sha256='f' * 64))
        with self.assertRaisesRegex(ValueError, 'Checkpoint'):
            m.build(self.path)

    def test_split_change_fails(self):
        self.mutate_inference(lambda d: d['dataset'].update(split_sha256='f' * 64))
        with self.assertRaisesRegex(ValueError, 'split'):
            m.build(self.path)

    def test_nonfinite_target_fails(self):
        rows, _, _ = m.build(self.path)
        rows[0]['pipeline_ms_per_image'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'target'):
            m.aggregate(rows)

    def test_changed_batch_coverage_fails(self):
        self.mutate_inference(lambda d: d['batches'].pop())
        with self.assertRaisesRegex(ValueError, 'Batch records'):
            m.build(self.path)

    def test_runtime_change_fails(self):
        self.mutate_inference(lambda d: d['runtime_metadata'].update(torch_num_threads=2))
        with self.assertRaisesRegex(ValueError, 'Runtime'):
            m.build(self.path)

    def test_export_hashes_and_no_overwrite(self):
        spec = self.root / 'spec.md'
        spec.write_text('fixture protocol')
        out = self.root / 'output'
        manifest = m.export(self.path, spec, out)
        self.assertEqual(manifest['spec_sha256'], m.digest(spec))
        out2 = self.root / 'output2'
        m.export(self.path, spec, out2)
        self.assertEqual((out / 'manifest.json').read_bytes(), (out2 / 'manifest.json').read_bytes())
        for name, digest in manifest['output_hashes'].items():
            self.assertEqual(m.digest(out / name), digest)
        with self.assertRaisesRegex(ValueError, 'already exists'):
            m.export(self.path, spec, out)


if __name__ == '__main__':
    unittest.main()
