"""Fixture-only runtime support and prospective-plan guards; no CNN forward."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from energy_benchmark.models.checkpoint import (
    load_checkpoint, inspect_bundle, LoadedCheckpoint, ORIGINAL_CHECKPOINT_MODELS,
    UNSEEN_CHECKPOINT_MODELS,
)
from energy_benchmark.benchmark.image_pilot import ImagePilotOptions
from energy_benchmark.benchmark.batch_pilot import MultiModelBatchScenario
from test_checkpoint import metadata

spec = importlib.util.spec_from_file_location('unseen_runtime', Path(__file__).resolve().parents[1] / 'scripts/run_unseen_pi_validation.py')
operator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operator)


class UnseenRuntimeTests(unittest.TestCase):
    def test_three_model_builders_strict_load_without_download(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in UNSEEN_CHECKPOINT_MODELS:
                with self.subTest(model=name):
                    tiny = torch.nn.Linear(3, 2)
                    path = Path(folder) / (name + '.pt')
                    data = dict(metadata(), model_name=name, state_dict=tiny.state_dict(),
                                split_sha256='split', training_protocol_id='protocol',
                                dataset_enumeration_sha256='enumeration', initial_weights='IMAGENET1K_V1')
                    torch.save(data, path)
                    with patch('torchvision.models.get_model', return_value=tiny) as factory:
                        loaded = load_checkpoint(path)
                    factory.assert_called_once_with(name, weights=None, num_classes=2)
                    self.assertEqual(loaded.metadata['training_protocol_id'], 'protocol')
                    self.assertEqual(loaded.metadata['split_sha256'], 'split')
                    self.assertFalse(loaded.model.training)

    def test_existing_pilot_default_stays_eight(self):
        self.assertEqual(ImagePilotOptions().models, ORIGINAL_CHECKPOINT_MODELS)
        self.assertEqual(len(ImagePilotOptions().models), 8)

    def test_existing_bundle_inspection_stays_eight(self):
        def fake(path):
            return LoadedCheckpoint(None, dict(metadata(), model_name=path.parent.name,
                                               split_file='split_seed_42.json', seed=42), 'hash', 'cpu')
        with patch('energy_benchmark.models.checkpoint.inspect_split', return_value={'classes': ['a','b'], 'seed':42}), \
             patch('energy_benchmark.models.checkpoint.load_checkpoint', side_effect=fake) as loader:
            result = inspect_bundle(Path('/fixture'))
        self.assertEqual(len(result['checkpoints']), 8)
        self.assertEqual([c.args[0].parent.name for c in loader.call_args_list], list(ORIGINAL_CHECKPOINT_MODELS))

    def test_27_conditions_balanced_and_fixed_work(self):
        options = ImagePilotOptions(models=UNSEEN_CHECKPOINT_MODELS, panel_cycles=3)
        schedule = MultiModelBatchScenario().plan(options)
        self.assertEqual(len(schedule), 27)
        self.assertEqual(schedule, MultiModelBatchScenario().plan(options))
        for round_number in (1, 2, 3):
            entries = [e for e in schedule if e['round'] == round_number]
            self.assertEqual({(e['model'], e['batch_size']) for e in entries},
                             {(m,b) for m in UNSEEN_CHECKPOINT_MODELS for b in (1,2,4)})
            self.assertEqual(len(entries), 9)
        for e in schedule:
            self.assertEqual(e['warmup'] * e['batch_size'], 40)
            self.assertEqual(e['iterations'] * e['batch_size'], 300)

    def test_hash_change_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'x').write_text('original')
            hashes = {'x': operator.digest(root/'x')}
            operator.verify_hashes(root, hashes)
            (root/'x').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'Pinned input changed'):
                operator.verify_hashes(root, hashes)

    def test_reference_is_not_numeric_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / operator.AUDIT.relative_to(operator.ROOT)
            path.parent.mkdir(parents=True)
            path.write_text('{}')
            audit = {'status':'verified_metadata', 'source_hashes':{
                'artifacts/eurosat_thesis_unseen_models/split_seed_42.json': 'split'},
                'models':[{'model':m, 'checkpoint_path':m+'.pt', 'checkpoint_sha256':m,
                           'state_keys_shapes_dtypes_verified':True} for m in UNSEEN_CHECKPOINT_MODELS]}
            reference = operator.checkpoint_reference(audit, root)
            self.assertEqual(reference['split']['sha256'], 'split')
            self.assertTrue(all(r['strict_state_load'] is None for r in reference['checkpoints']))
            audit['models'][0]['state_keys_shapes_dtypes_verified'] = False
            with self.assertRaises(ValueError):
                operator.checkpoint_reference(audit, root)

    def test_operator_commands_are_explicit_and_separate(self):
        accuracy = operator.operator_commands('accuracy')
        self.assertEqual(len(accuracy), 3)
        self.assertEqual([c[-1] for c in accuracy], list(UNSEEN_CHECKPOINT_MODELS))
        self.assertTrue(all('evaluate-images' in c and '--run' not in c for c in accuracy))
        campaign = operator.operator_commands('campaign')
        self.assertEqual(len(campaign), 1)
        self.assertIn('--run', campaign[0])
        with self.assertRaises(ValueError):
            operator.operator_commands('unknown')

    def test_registration_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'registration.json'
            operator.write_new(path, {'original': True})
            with self.assertRaises(FileExistsError):
                operator.write_new(path, {'changed': True})
            self.assertEqual(json.loads(path.read_text()), {'original': True})

    def test_plan_drift_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output/'registration.json').write_text(json.dumps({'input_hashes':{}, 'campaign_plan':{'original': True}}))
            audit = output / 'audit.json'
            audit.write_text(json.dumps({'source_hashes': {}}))
            with patch.object(operator, 'OUTPUT', output), \
                 patch.object(operator, 'AUDIT', audit), \
                 patch.object(operator, 'verify_predictor'), patch.object(operator, 'verify_hashes'), \
                 patch.object(operator, 'prepare', return_value={'changed':True}):
                with self.assertRaisesRegex(ValueError, 'execution order differ'):
                    operator.check()
