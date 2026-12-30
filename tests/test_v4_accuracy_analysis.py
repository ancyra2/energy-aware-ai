"""Saved-record fixtures only: no CNN forwards, model loads or real benchmarks."""
from __future__ import annotations

import copy
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    import analyze_v4_local_accuracy as analysis


def registration() -> dict:
    return {'schema_version': '1.0', 'result_type': 'pi_v4_accuracy_registration',
            'status': 'registered_before_local_accuracy', 'execution_performed': False,
            'cost_execution_enabled': False, 'accuracy_protocol': {
                'models': list(analysis.runner.MODELS), 'images_per_model': 4050, 'batch_size': 1,
                'threads': 4, 'device': 'cpu', 'dtype': 'float32', 'autocast': False,
                'warmup': None, 'test_traversals': 1}}


def stage() -> dict:
    return {'schema_version': '1.0', 'result_type': 'pi_v4_local_accuracy_stage',
            'stage_id': 'a' * 32, 'status': 'completed', 'registration_sha256': 'registration',
            'completed_count': 9, 'aborted_count': 0, 'not_run_count': 0,
            'cost_targets_collected': False, 'models': [
                {'model': name, 'status': 'completed', 'run_id': f'{i:032x}',
                 'result_file': f'{name}.json', 'result_sha256': 'json-fixture',
                 'csv_file': f'{name}.csv', 'csv_sha256': 'csv-fixture',
                 'accuracy': .5, 'macro_f1': .5} for i, name in enumerate(analysis.runner.MODELS)]}


def prediction_fixture() -> tuple[dict, list[dict], list[str]]:
    classes = ['a', 'b']
    samples = [{'sample_id': f'image-{i}', 'split_position': i, 'class_index': target,
                'class_name': classes[target]} for i, target in enumerate([0, 0, 1, 1])]
    predictions = [{'sample_id': row['sample_id'], 'test_position': i, 'target': row['class_index'],
                    'prediction': label} for i, (row, label) in enumerate(zip(samples, [0, 1, 1, 1]))]
    metrics = analysis.classification_metrics([[1, 1], [0, 2]], classes)
    return {'predictions': predictions, 'metrics': metrics}, samples, classes


def runtime() -> dict:
    return {'system': {'architecture': 'aarch64', 'cpu_model': 'Cortex-A76',
            'logical_cpu_count': 4, 'physical_core_count': 4, 'os': 'Ubuntu',
            'os_version': 'fixture', 'kernel': 'fixture-raspi', 'python_version': 'fixture'},
            'config': {'batch_size': 1, 'threads': 4, 'device': 'cpu',
                       'environment_label': 'pi5-v4-local-accuracy-v1'},
            'model_name': 'mobilenet_v2', 'checkpoint_sha256': 'checkpoint-fixture',
            'torch_version': 'fixture+cpu', 'torchvision_version': 'fixture+cpu',
            'pillow_version': 'fixture', 'device': 'cpu', 'device_name': 'cpu',
            'dtype': 'float32', 'autocast': False, 'torch_num_threads': 4,
            'torch_num_interop_threads': 4}


def csv_document() -> dict:
    document, _, _ = prediction_fixture()
    document.update(schema_version='1.0', result_type='checkpoint_accuracy', run_id='a' * 32,
                    runtime_metadata=runtime(), dataset={'manifest_sha256': 'manifest-fixture'},
                    colab_comparison={'accuracy_difference_percentage_points': 25.0,
                                      'macro_f1_difference': .1})
    return document


class StageTests(unittest.TestCase):
    def test_complete_exact_registered_nine_model_order(self) -> None:
        analysis.validate_stage(stage(), registration(), 'registration')

    def test_subset_reordered_duplicate_or_incomplete_stage_fails(self) -> None:
        for corruption in ('subset', 'order', 'duplicate_id', 'duplicate_path', 'status', 'registration', 'counts'):
            with self.subTest(corruption=corruption):
                document = stage()
                if corruption == 'subset':
                    document['models'].pop()
                elif corruption == 'order':
                    document['models'].reverse()
                elif corruption == 'duplicate_id':
                    document['models'][1]['run_id'] = document['models'][0]['run_id']
                elif corruption == 'duplicate_path':
                    document['models'][1]['result_file'] = document['models'][0]['result_file']
                elif corruption == 'status':
                    document['models'][0]['status'] = 'aborted'
                elif corruption == 'registration':
                    document['registration_sha256'] = 'changed'
                else:
                    document['completed_count'] = 8
                with self.assertRaises(ValueError):
                    analysis.validate_stage(document, registration(), 'registration')

    def test_cost_flag_or_boolean_count_cannot_substitute_for_protocol(self) -> None:
        document = stage()
        document['cost_targets_collected'] = True
        with self.assertRaises(ValueError):
            analysis.validate_stage(document, registration(), 'registration')
        registered = registration()
        registered['accuracy_protocol']['batch_size'] = True
        with self.assertRaises(ValueError):
            analysis.validate_stage(stage(), registered, 'registration')


class PredictionTests(unittest.TestCase):
    def test_metrics_per_class_and_confusion_recomputed_without_model_load(self) -> None:
        document, samples, classes = prediction_fixture()
        with patch('energy_benchmark.models.checkpoint.load_checkpoint', side_effect=AssertionError('no model load')):
            metrics = analysis.recompute_predictions(document, samples, classes)
        self.assertEqual(metrics['correct_images'], 3)
        self.assertEqual(metrics['confusion_matrix'], [[1, 1], [0, 2]])
        self.assertEqual([row['support'] for row in metrics['per_class']], [2, 2])

    def test_wrong_true_target_or_class_name_fails(self) -> None:
        document, samples, classes = prediction_fixture()
        document['predictions'][0]['target'] = 1
        with self.assertRaisesRegex(ValueError, 'True target'):
            analysis.recompute_predictions(document, samples, classes)
        document, samples, classes = prediction_fixture()
        samples[0]['class_name'] = 'b'
        with self.assertRaisesRegex(ValueError, 'True target'):
            analysis.recompute_predictions(document, samples, classes)

    def test_bounded_integer_labels_reject_bool_float_negative_and_outside(self) -> None:
        for value in (True, 1.0, -1, 2, None):
            with self.subTest(label=value):
                document, samples, classes = prediction_fixture()
                document['predictions'][0]['prediction'] = value
                with self.assertRaisesRegex(ValueError, 'Invalid target/prediction'):
                    analysis.recompute_predictions(document, samples, classes)

    def test_reordering_duplicate_missing_or_wrong_position_fails(self) -> None:
        for corruption in ('order', 'duplicate', 'missing', 'position'):
            with self.subTest(corruption=corruption):
                document, samples, classes = prediction_fixture()
                if corruption == 'order':
                    document['predictions'].reverse()
                elif corruption == 'duplicate':
                    document['predictions'][1]['sample_id'] = document['predictions'][0]['sample_id']
                elif corruption == 'missing':
                    document['predictions'].pop()
                else:
                    document['predictions'][1]['test_position'] = True
                with self.assertRaises(ValueError):
                    analysis.recompute_predictions(document, samples, classes)

    def test_corrupt_saved_per_class_matrix_count_or_metric_fails(self) -> None:
        for corruption in ('per_class', 'matrix', 'count', 'accuracy', 'nan'):
            with self.subTest(corruption=corruption):
                document, samples, classes = prediction_fixture()
                if corruption == 'per_class':
                    document['metrics']['per_class'][0]['recall'] = .75
                elif corruption == 'matrix':
                    document['metrics']['confusion_matrix'][0][0] = 2
                elif corruption == 'count':
                    document['metrics']['correct_images'] = True
                else:
                    document['metrics']['accuracy'] = float('nan') if corruption == 'nan' else .5
                with self.assertRaises(ValueError):
                    analysis.recompute_predictions(document, samples, classes)


class ComparisonTests(unittest.TestCase):
    def test_correct_total_difference_is_not_paired_image_disagreement(self) -> None:
        document, _, _ = prediction_fixture()
        result = analysis.colab_comparison(document['metrics'], {'colab_test_accuracy': .5,
                                           'colab_test_macro_f1': .5})
        self.assertEqual(result['colab_correct_images'], 2)
        self.assertEqual(result['net_correct_image_change'], 1)
        self.assertEqual(result['accuracy_change_percentage_points'], 25.0)
        self.assertNotIn('image_disagreements', result)
        self.assertNotIn('pass', result)

    def test_noninteger_colab_correct_count_or_nonfinite_reference_fails(self) -> None:
        document, _, _ = prediction_fixture()
        for accuracy in (.7, float('nan'), True, -1):
            with self.subTest(accuracy=accuracy), self.assertRaises(ValueError):
                analysis.colab_comparison(document['metrics'], {'colab_test_accuracy': accuracy,
                                           'colab_test_macro_f1': .5})

    def test_runtime_must_be_consistent_cpu_fp32_pi_signature(self) -> None:
        signature = analysis.runtime_signature(runtime())
        changed = runtime()
        changed['torch_num_interop_threads'] = 1
        with self.assertRaisesRegex(ValueError, 'value/type differs'):
            analysis.same_values(analysis.runtime_signature(changed), signature, 'cross-model runtime')
        for key, value in [('device', 'cuda'), ('dtype', 'float16'), ('autocast', True), ('torch_num_threads', True)]:
            with self.subTest(key=key):
                changed = runtime()
                changed[key] = value
                with self.assertRaises(ValueError):
                    analysis.runtime_signature(changed)

    def test_csv_exact_record_and_single_row_are_required(self) -> None:
        document = csv_document()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'result.csv'
            def write(rows):
                with path.open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=analysis.CSV_FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
            expected = analysis.expected_csv(document)
            write([expected])
            analysis.validate_csv(path, document)
            changed = dict(expected, correct_images=2)
            write([changed])
            with self.assertRaisesRegex(ValueError, 'Saved CSV differs'):
                analysis.validate_csv(path, document)
            write([expected, expected])
            with self.assertRaisesRegex(ValueError, 'one saved'):
                analysis.validate_csv(path, document)

    def test_nonfinite_json_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'result.json'
            path.write_text('{"accuracy":NaN}')
            with self.assertRaisesRegex(ValueError, 'Nonfinite JSON'):
                analysis.read_json(path)


class OutputPreservationTests(unittest.TestCase):
    def test_output_cannot_be_written_inside_supplied_results(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / 'raw'
            result = {'summary_file': str(raw / 'stage/summary.json'), 'models': []}
            with self.assertRaisesRegex(ValueError, 'must not modify supplied'):
                analysis.write_outputs(result, raw / 'analysis')
            self.assertFalse(raw.exists())

    def test_checkpoint_dataset_and_manifest_directories_are_protected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directories = {key: str(root / key) for key in ('checkpoint_root', 'dataset_root', 'manifest_parent')}
            result = {'summary_file': str(root / 'raw/stage/summary.json'), 'models': [],
                      'source_directories': directories}
            for key, path in directories.items():
                with self.subTest(directory=key), self.assertRaisesRegex(ValueError, 'source directories'):
                    analysis.write_outputs(result, Path(path) / 'analysis')
                self.assertFalse(Path(path).exists())

    def test_known_input_file_cannot_be_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'docs'
            output.mkdir()
            source = output / 'REPORT.md'
            source.write_text('preserved source')
            result = {'summary_file': str(root / 'raw/stage/summary.json'), 'models': [],
                      'source_hashes': {str(source): 'fixture'}, 'repository_root': str(root)}
            with self.assertRaisesRegex(ValueError, 'known input file'):
                analysis.write_outputs(result, output)
            self.assertEqual(source.read_text(), 'preserved source')


if __name__ == '__main__':
    unittest.main()
