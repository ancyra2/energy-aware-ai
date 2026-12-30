"""Temporary files and fake workers; no CNN execution or Pi sensors."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('v4_accuracy_operator', ROOT / 'scripts/run_pi_v4_validation.py')
operator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operator)


class V4AccuracyStageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

        def write(relative, value):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value if isinstance(value, str) else json.dumps(value))
            return path

        self.write = write
        settings = yaml.safe_load((ROOT / operator.CONFIG).read_text())
        self.settings = settings
        write(operator.CONFIG, yaml.safe_dump(settings))
        self.bundle = write('artifacts/eurosat_thesis_v4_models/input.txt', 'fixed')
        self.classes = ['a', 'b']
        self.manifest = write('artifacts/data-manifests/20260921T110537572387_colab_bound_manifest_ad8f873ad29140aea89ae103b4bb4114.json',
                              {'split_sha256': 'split', 'counts': {'test': 4050},
                               'samples': [{'sample_id': i, 'split': 'test', 'split_position': i}
                                           for i in range(4050)]})
        write('docs/analysis/colab-binding-20260921.json',
              {'split_sha256': 'split', 'counts': {'test': 4050},
               'manifest_sha256': operator.digest(self.manifest), 'class_to_index': {'a': 0, 'b': 1}})
        write('protected.txt', 'frozen')
        write('design-input.txt', 'registered')
        write(operator.DESIGN, {'source_hashes': {'design-input.txt': operator.digest(self.root / 'design-input.txt')},
                                'config': {'new_models': [{'model': m} for m in operator.MODELS]}})
        self.audit = {'status': 'verified_metadata', 'split': {'sha256': 'split', 'classes': self.classes},
                      'training_contract_sha256': 'contract',
                      'source_hashes': {'artifacts/eurosat_thesis_v4_models/input.txt': operator.digest(self.bundle)},
                      'protected_v3_source_hashes': {'protected.txt': operator.digest(self.root / 'protected.txt')},
                      'models': [{'model': m, 'checkpoint_path': f'checkpoints/{m}.pt',
                                  'checkpoint_sha256': f'hash-{m}', 'prediction_role': 'development' if i < 6 else 'prospective_test',
                                  'state_keys_shapes_dtypes_verified': True, 'strict_meta_state_load': True}
                                 for i, m in enumerate(operator.MODELS)]}
        write(operator.AUDIT, self.audit)
        write('scripts/run_pi_v4_validation.py', 'operator source')
        write('pyproject.toml', 'dependencies')
        write('src/energy_benchmark/checkpoint.py', 'loader source')
        operator.register(self.root)

    def result(self, model):
        return {'schema_version': '1.0', 'result_type': 'checkpoint_accuracy', 'status': 'completed',
                'run_id': f'run-{model}', 'class_names': self.classes,
                'runtime_metadata': {'model_name': model, 'checkpoint_sha256': f'hash-{model}',
                                     'device': 'cpu', 'dtype': 'float32', 'autocast': False,
                                     'torch_num_threads': 4,
                                     'config': {'batch_size': 1, 'threads': 4, 'device': 'cpu',
                                                'environment_label': self.settings['environment_label']}},
                'dataset': {'split_sha256': 'split', 'test_images': 4050,
                            'manifest_sha256': operator.digest(self.manifest)},
                'metrics': {'evaluated_images': 4050, 'accuracy': 0.1, 'macro_f1': 0.09},
                'training_metadata': {'training_contract_sha256': 'contract'},
                'predictions': [{'sample_id': i, 'test_position': i} for i in range(4050)]}

    def fake_worker(self, command, **kwargs):
        model = command[-1]
        path = self.root / 'artifacts/results/v4-accuracy-v1' / f'{model}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.result(model)))
        csv_path = path.with_suffix('.csv')
        csv_path.write_text('model,accuracy\n' + model + ',0.1\n')
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps({'result_file': str(path), 'csv_file': str(csv_path),
                                                                        'run_id': f'run-{model}'}))

    def test_commands_all_nine_and_accuracy_only(self):
        commands = operator.operator_commands()
        self.assertEqual([c[-1] for c in commands], list(operator.MODELS))
        self.assertTrue(all('evaluate-images' in c and '--run' not in c for c in commands))
        with self.assertRaises(ValueError):
            operator.operator_commands(('resnet18',))
        with self.assertRaises(ValueError):
            operator.operator_commands((operator.MODELS[0],) * 2)

    def test_default_mode_never_launches_workers(self):
        with patch.object(operator, 'ROOT', self.root), patch.object(operator, 'check', return_value=operator.check(self.root)), \
                patch.object(operator.subprocess, 'run') as worker, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(operator.main([]), 0)
        worker.assert_not_called()

    def test_cost_stage_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            operator.main(['--stage', 'campaign'])
        self.assertEqual(error.exception.code, 2)

    def test_single_model_requires_explicit_accuracy_stage(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            operator.main(['--model', 'alexnet'])
        self.assertEqual(error.exception.code, 2)

    def test_meta_reference_has_no_numerical_validation_claim(self):
        reference = operator.checkpoint_reference(self.audit, self.root)
        self.assertTrue(all(row['strict_state_load'] is None for row in reference['checkpoints']))
        self.assertTrue(all(row['strict_meta_state_load'] for row in reference['checkpoints']))

    def test_incomplete_meta_audit_rejected(self):
        self.audit['models'][0]['strict_meta_state_load'] = False
        with self.assertRaises(ValueError):
            operator.checkpoint_reference(self.audit, self.root)

    def test_reordered_catalog_rejected(self):
        self.audit['models'].reverse()
        with self.assertRaises(ValueError):
            operator.checkpoint_reference(self.audit, self.root)

    def test_registered_sources_and_bundle_tamper_fail_closed(self):
        for path in ('artifacts/eurosat_thesis_v4_models/input.txt', 'protected.txt',
                     'design-input.txt', 'src/energy_benchmark/checkpoint.py', str(operator.CONFIG)):
            with self.subTest(path=path):
                original = (self.root / path).read_text()
                (self.root / path).write_text('changed')
                with self.assertRaises(ValueError):
                    operator.check(self.root)
                (self.root / path).write_text(original)

    def test_registration_cannot_overwrite_changed_record(self):
        self.write('src/energy_benchmark/checkpoint.py', 'new source')
        with self.assertRaisesRegex(ValueError, 'Registered file differs'):
            operator.register(self.root)

    def test_full_result_and_low_accuracy_are_retained(self):
        operator.validate_result(self.result('alexnet'), 'alexnet', self.audit, operator.accuracy_settings(self.root))

    def test_wrong_result_identity_or_protocol_rejected(self):
        mutations = [lambda d: d['runtime_metadata'].update(checkpoint_sha256='wrong'),
                     lambda d: d['dataset'].update(split_sha256='wrong'),
                     lambda d: d['runtime_metadata'].update(device='cuda'),
                     lambda d: d['runtime_metadata'].update(dtype='float16'),
                     lambda d: d['runtime_metadata'].update(torch_num_threads=2),
                     lambda d: d['runtime_metadata']['config'].update(batch_size=2),
                     lambda d: d['metrics'].update(evaluated_images=4049),
                     lambda d: d.update(statistics={}),
                     lambda d: d['training_metadata'].update(training_contract_sha256='wrong')]
        for mutate in mutations:
            document = self.result('alexnet')
            mutate(document)
            with self.subTest(document=document['runtime_metadata']), self.assertRaises(ValueError):
                operator.validate_result(document, 'alexnet', self.audit, operator.accuracy_settings(self.root))

    def test_duplicate_or_partial_test_coverage_rejected(self):
        for size in (4049, 4050):
            document = self.result('alexnet')
            document['predictions'] = document['predictions'][:size]
            document['predictions'][-1]['sample_id'] = 0
            with self.assertRaises(ValueError):
                operator.validate_result(document, 'alexnet', self.audit, operator.accuracy_settings(self.root))

    def test_wrong_ordered_sample_ids_rejected(self):
        document = self.result('alexnet')
        document['predictions'][0]['sample_id'], document['predictions'][1]['sample_id'] = 1, 0
        with self.assertRaisesRegex(ValueError, 'Ordered test image IDs'):
            operator.validate_result(document, 'alexnet', self.audit, operator.accuracy_settings(self.root))

    def test_invalid_metrics_rejected_before_completed_status(self):
        for key in ('accuracy', 'macro_f1'):
            for value in (float('nan'), float('inf'), -.1, 1.1, True, '0.9'):
                with self.subTest(key=key, value=value):
                    document = self.result('alexnet')
                    document['metrics'][key] = value
                    with self.assertRaisesRegex(ValueError, 'finite fraction'):
                        operator.validate_result(document, 'alexnet', self.audit, operator.accuracy_settings(self.root))

    def test_all_workers_complete_with_hashed_progress_summary(self):
        with patch.object(operator.subprocess, 'run', side_effect=self.fake_worker) as worker, contextlib.redirect_stdout(io.StringIO()):
            result = operator.run_accuracy(root=self.root)
        self.assertEqual(worker.call_count, 9)
        self.assertEqual(result['completed_count'], 9)
        self.assertEqual(result['aborted_count'], 0)
        summary = json.loads(Path(result['summary_file']).read_text())
        self.assertFalse(summary['cost_targets_collected'])
        self.assertTrue(all(r['accuracy'] == .1 for r in summary['models']))
        for row in summary['models']:
            self.assertEqual(row['result_sha256'], operator.digest(Path(row['result_file'])))

    def test_first_worker_failure_preserves_completed_and_not_run(self):
        calls = []
        def fail_second(command, **kwargs):
            calls.append(command[-1])
            if len(calls) == 2:
                raise subprocess.CalledProcessError(1, command)
            return self.fake_worker(command, **kwargs)
        with patch.object(operator.subprocess, 'run', side_effect=fail_second), contextlib.redirect_stdout(io.StringIO()):
            result = operator.run_accuracy(root=self.root)
        self.assertEqual((result['completed_count'], result['aborted_count'], result['not_run_count']), (1, 1, 7))
        summary = json.loads(Path(result['summary_file']).read_text())
        self.assertEqual([r['status'] for r in summary['models']], ['completed', 'aborted'] + ['not_run'] * 7)
        self.assertTrue(Path(summary['models'][0]['result_file']).exists())

    def test_unique_invocations_and_single_model_scope(self):
        with patch.object(operator.subprocess, 'run', side_effect=self.fake_worker), contextlib.redirect_stdout(io.StringIO()):
            a = operator.run_accuracy(('alexnet',), self.root)
            b = operator.run_accuracy(('alexnet',), self.root)
        self.assertNotEqual(a['summary_file'], b['summary_file'])
        self.assertEqual(a['completed_count'], 1)

    def test_invalid_worker_metrics_run_id_or_json_abort_cleanly(self):
        for issue in ('metric', 'run_id', 'json'):
            def invalid(command, **kwargs):
                result = self.fake_worker(command, **kwargs)
                returned = json.loads(result.stdout)
                if issue == 'json':
                    result.stdout = 'not JSON'
                elif issue == 'run_id':
                    returned['run_id'] = 'different'
                    result.stdout = json.dumps(returned)
                else:
                    path = Path(returned['result_file'])
                    document = json.loads(path.read_text())
                    document['metrics']['accuracy'] = float('nan')
                    path.write_text(json.dumps(document))
                return result
            with self.subTest(issue=issue), patch.object(operator.subprocess, 'run', side_effect=invalid), \
                    contextlib.redirect_stdout(io.StringIO()):
                result = operator.run_accuracy(root=self.root)
            self.assertEqual((result['completed_count'], result['aborted_count'], result['not_run_count']), (0, 1, 8))
            self.assertEqual(json.loads(Path(result['summary_file']).read_text())['status'], 'aborted')

    def test_tampered_source_between_workers_stops_before_next_inference(self):
        def modify_after_first(command, **kwargs):
            result = self.fake_worker(command, **kwargs)
            self.write('src/energy_benchmark/checkpoint.py', 'changed between workers')
            return result
        with patch.object(operator.subprocess, 'run', side_effect=modify_after_first) as worker, \
                contextlib.redirect_stdout(io.StringIO()):
            result = operator.run_accuracy(root=self.root)
        self.assertEqual(worker.call_count, 1)
        self.assertEqual((result['completed_count'], result['aborted_count'], result['not_run_count']), (1, 1, 7))


if __name__ == '__main__':
    unittest.main()
