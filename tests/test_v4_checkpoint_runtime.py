"""Tiny fixtures and meta-only V4 reconstruction; no CNN forward or downloads."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torchvision import models
import yaml

from energy_benchmark.models.checkpoint import (
    CHECKPOINT_MODELS, ORIGINAL_CHECKPOINT_MODELS, UNSEEN_CHECKPOINT_MODELS,
    V4_CHECKPOINT_MODELS, V4_CHECKPOINT_SPECS, checkpoint_builder_kwargs,
    load_checkpoint, validate_metadata,
)
from energy_benchmark.models.registry import MODEL_NAMES


def seal_contract(data):
    encoded = json.dumps(data['training_config'], sort_keys=True, separators=(',', ':'),
                         allow_nan=False).encode()
    data['training_contract_sha256'] = hashlib.sha256(encoded).hexdigest()


def v4_metadata(name='googlenet'):
    spec = deepcopy(V4_CHECKPOINT_SPECS[name])
    data = {
        'checkpoint_schema_version': '1.1', 'model_name': name,
        'num_classes': 10, 'class_names': [f'class_{number}' for number in range(10)],
        'image_size': 224, 'imagenet_mean': [0.485, 0.456, 0.406],
        'imagenet_std': [0.229, 0.224, 0.225], 'seed': 42,
        'split_file': 'split_seed_42.json', 'split_sha256': 'a' * 64,
        'dataset_enumeration_sha256': 'b' * 64,
        'training_protocol_id': 'eurosat-v4-extension-colab-v1',
        'model_specification': spec, 'head_path': spec['head'],
        'model_builder_kwargs': checkpoint_builder_kwargs(name),
        'initial_weights_enum': spec['weights'], 'initial_weights': spec['weights'].split('.')[1],
        'best_val_macro_f1': 0.8, 'test_accuracy': 0.8, 'test_macro_f1': 0.7,
        'torch_version': 'fixture-torch', 'torchvision_version': 'fixture-vision',
        'runtime_metadata': {'torch_version': 'fixture-torch', 'torchvision_version': 'fixture-vision'},
    }
    data['training_config'] = {
        'protocol_id': data['training_protocol_id'], 'model_order': list(V4_CHECKPOINT_MODELS),
        'model_specifications': deepcopy(V4_CHECKPOINT_SPECS), 'seed': data['seed'],
        'image_size': data['image_size'], 'class_names': data['class_names'],
        'imagenet_mean': data['imagenet_mean'], 'imagenet_std': data['imagenet_std'],
        'split_sha256': data['split_sha256'],
        'enumeration_sha256': data['dataset_enumeration_sha256'],
    }
    seal_contract(data)
    return data


def legacy_metadata(name):
    return {'model_name': name, 'num_classes': 2, 'class_names': ['a', 'b'], 'image_size': 4,
            'imagenet_mean': [0.1] * 3, 'imagenet_std': [0.2] * 3,
            'test_accuracy': 0.8, 'test_macro_f1': 0.7}


class V4CheckpointRuntimeTests(unittest.TestCase):
    def test_runtime_registry_matches_registered_design(self):
        path = Path(__file__).resolve().parents[1] / 'configs/pi_prediction_v4_design.yaml'
        design = yaml.safe_load(path.read_text())
        expected = {row['model']: row for row in design['new_models']}
        self.assertEqual(V4_CHECKPOINT_SPECS, expected)
        self.assertEqual(V4_CHECKPOINT_MODELS, tuple(expected))
        self.assertEqual(CHECKPOINT_MODELS,
                         ORIGINAL_CHECKPOINT_MODELS + UNSEEN_CHECKPOINT_MODELS + V4_CHECKPOINT_MODELS)
        self.assertEqual(len(set(CHECKPOINT_MODELS)), 20)

    def test_original_defaults_and_eleven_legacy_models_remain_supported(self):
        from energy_benchmark.benchmark.image_pilot import ImagePilotOptions
        self.assertEqual(len(ORIGINAL_CHECKPOINT_MODELS), 8)
        self.assertEqual(ImagePilotOptions().models, ORIGINAL_CHECKPOINT_MODELS)
        self.assertEqual(MODEL_NAMES, ('resnet18', 'resnet50', 'mobilenet_v3_small', 'efficientnet_b0'))
        for name in ORIGINAL_CHECKPOINT_MODELS + UNSEEN_CHECKPOINT_MODELS:
            with self.subTest(model=name):
                data = legacy_metadata(name)
                validate_metadata(data)
                validate_metadata(dict(data, checkpoint_schema_version='1.0'))
                self.assertEqual(checkpoint_builder_kwargs(name), {})

    def test_all_nine_load_tiny_state_strictly_without_pretrained_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in V4_CHECKPOINT_MODELS:
                with self.subTest(model=name):
                    data = v4_metadata(name)
                    tiny = torch.nn.Linear(3, 10)
                    data['state_dict'] = tiny.state_dict()
                    path = Path(folder) / f'{name}.pt'
                    torch.save(data, path)
                    rng = torch.random.get_rng_state().clone()
                    with patch.object(models, 'get_model', side_effect=lambda *a, **k: torch.nn.Linear(3, 10)) as factory:
                        loaded = load_checkpoint(path)
                    factory.assert_called_once_with(name, weights=None, num_classes=10,
                                                    **checkpoint_builder_kwargs(name))
                    self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
                    self.assertFalse(loaded.model.training)
                    self.assertTrue(torch.equal(loaded.model.weight, tiny.weight))
                    self.assertEqual(loaded.metadata['parameter_count'], 40)
                    self.assertEqual(loaded.sha256, hashlib.sha256(path.read_bytes()).hexdigest())
                    for key in ('checkpoint_schema_version', 'model_builder_kwargs', 'head_path',
                                'model_specification', 'initial_weights_enum', 'training_config',
                                'training_contract_sha256', 'runtime_metadata'):
                        self.assertEqual(loaded.metadata[key], data[key])

    def test_wrong_state_and_auxiliary_state_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for state in ({'bad': torch.ones(1)},
                          dict(torch.nn.Linear(3, 10).state_dict(), **{'aux1.fc2.weight': torch.ones(1)})):
                path = Path(folder) / 'invalid.pt'
                torch.save(dict(v4_metadata(), state_dict=state), path)
                with patch.object(models, 'get_model', return_value=torch.nn.Linear(3, 10)):
                    with self.assertRaises(RuntimeError):
                        load_checkpoint(path)

    def test_invalid_metadata_fails_before_model_construction(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'invalid.pt'
            data = v4_metadata()
            data['model_builder_kwargs']['aux_logits'] = True
            data['state_dict'] = torch.nn.Linear(3, 10).state_dict()
            torch.save(data, path)
            with patch.object(models, 'get_model') as factory:
                with self.assertRaisesRegex(ValueError, 'model_builder_kwargs'):
                    load_checkpoint(path)
            factory.assert_not_called()

    def test_schema_reconstruction_provenance_and_common_contract_are_required(self):
        valid = v4_metadata()
        changes = [
            ('checkpoint_schema_version', '1.0'), ('checkpoint_schema_version', '2.0'),
            ('model_builder_kwargs', {}),
            ('model_builder_kwargs', {'aux_logits': 0, 'transform_input': False, 'init_weights': False}),
            ('model_builder_kwargs', {'aux_logits': False, 'transform_input': False, 'init_weights': False, 'weights': 'DEFAULT'}),
            ('head_path', 'aux2.fc2'), ('initial_weights_enum', 'GoogLeNet_Weights.DEFAULT'),
            ('initial_weights', 'IMAGENET1K_V2'), ('model_specification', {}),
            ('image_size', 299), ('imagenet_mean', [0.5] * 3),
            ('imagenet_std', [0.5] * 3), ('training_protocol_id', 'changed'),
            ('seed', 43), ('split_file', 'new.json'), ('split_sha256', 'invalid'),
            ('dataset_enumeration_sha256', 'C' * 64), ('training_contract_sha256', 'f' * 64),
            ('training_config', None), ('runtime_metadata', None),
            ('torch_version', 'mismatched'), ('torchvision_version', ''),
            ('best_val_macro_f1', float('nan')),
        ]
        for key, value in changes:
            with self.subTest(field=key, value=value):
                data = deepcopy(valid)
                data[key] = value
                with self.assertRaises(ValueError):
                    validate_metadata(data)
        for key in ('checkpoint_schema_version', 'model_builder_kwargs', 'model_specification',
                    'head_path', 'initial_weights_enum', 'training_config', 'runtime_metadata',
                    'split_sha256', 'dataset_enumeration_sha256', 'training_contract_sha256'):
            with self.subTest(missing=key):
                data = deepcopy(valid)
                del data[key]
                with self.assertRaises(ValueError):
                    validate_metadata(data)

    def test_contract_hash_and_cross_field_bindings_are_checked(self):
        for key, value in [('model_order', ['googlenet']), ('seed', 43),
                           ('split_sha256', 'f' * 64), ('model_specifications', {})]:
            data = v4_metadata()
            data['training_config'][key] = value
            with self.subTest(field=key, hash='unchanged'):
                with self.assertRaisesRegex(ValueError, 'contract hash'):
                    validate_metadata(data)
            seal_contract(data)
            with self.subTest(field=key, hash='recomputed'):
                with self.assertRaisesRegex(ValueError, 'contract metadata'):
                    validate_metadata(data)
        for value in (float('nan'), object()):
            data = v4_metadata()
            data['training_config']['invalid_json'] = value
            with self.assertRaisesRegex(ValueError, 'finite JSON'):
                validate_metadata(data)

    def test_pinned_builder_options_are_copied_and_arbitrary_names_rejected(self):
        options = checkpoint_builder_kwargs('googlenet')
        options['aux_logits'] = True
        self.assertFalse(checkpoint_builder_kwargs('googlenet')['aux_logits'])
        with self.assertRaises(ValueError):
            checkpoint_builder_kwargs('unknown')
        with self.assertRaises(ValueError):
            validate_metadata(dict(legacy_metadata('resnet18'), checkpoint_schema_version='1.1'))
        with self.assertRaises(ValueError):
            validate_metadata(dict(legacy_metadata('resnet18'), checkpoint_schema_version='unknown'))

    def test_official_googlenet_reconstruction_has_no_auxiliary_state_on_meta(self):
        with torch.random.fork_rng(devices=[]), torch.device('meta'):
            model = models.get_model('googlenet', weights=None, num_classes=10,
                                     **checkpoint_builder_kwargs('googlenet'))
        self.assertEqual(model.fc.out_features, 10)
        self.assertFalse(model.aux_logits)
        self.assertFalse(model.transform_input)
        self.assertIsNone(model.aux1)
        self.assertIsNone(model.aux2)
        self.assertFalse(any(key.startswith(('aux1.', 'aux2.')) for key in model.state_dict()))
        self.assertTrue(all(parameter.device.type == 'meta' for parameter in model.parameters()))


if __name__ == '__main__':
    unittest.main()
