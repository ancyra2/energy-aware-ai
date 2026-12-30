import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from energy_benchmark.models.checkpoint import load_checkpoint, inspect_split, validate_metadata


def metadata():
    return dict(model_name='resnet18', num_classes=2, class_names=['a', 'b'], image_size=4,
                imagenet_mean=[0.1]*3, imagenet_std=[0.2]*3, test_accuracy=0.8, test_macro_f1=0.7)


class CheckpointTests(unittest.TestCase):
    def test_metadata(self):
        validate_metadata(metadata())

    def test_invalid_metadata(self):
        for key,value in [('model_name','unknown'), ('num_classes',3), ('class_names',['a','a']),
                          ('image_size',0), ('imagenet_std',[0,1,1]), ('test_accuracy',float('nan'))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_metadata(dict(metadata(), **{key:value}))

    def test_strict_load_eval_rng_and_no_download(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.pt'
            tiny=torch.nn.Linear(3,2)
            torch.save(dict(metadata(), state_dict=tiny.state_dict(), torch_version=torch.__version__),path)
            rng=torch.random.get_rng_state().clone()
            with patch('torchvision.models.get_model', side_effect=lambda *a,**k: torch.nn.Linear(3,2)) as factory:
                loaded=load_checkpoint(path)
            factory.assert_called_once_with('resnet18', weights=None, num_classes=2)
            self.assertFalse(loaded.model.training)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertTrue(torch.equal(tiny.weight, loaded.model.weight))
            self.assertEqual(len(loaded.sha256),64)

    def test_wrong_state_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.pt'
            torch.save(dict(metadata(),state_dict={'bad':torch.ones(1)}),p)
            with patch('torchvision.models.get_model',return_value=torch.nn.Linear(3,2)), self.assertRaises(RuntimeError):
                load_checkpoint(p)

    def test_cuda_unavailable(self):
        with patch('torch.cuda.is_available',return_value=False), self.assertRaises(ValueError):
            load_checkpoint(Path('unused'),device='cuda')

    def test_split_membership_and_mapping_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'split.json'
            p.write_text(json.dumps(dict(dataset_size=3,classes=['a','b'],train=[0],val=[1],test=[2],seed=42)))
            result=inspect_split(p)
            self.assertFalse(result['index_to_file_mapping_verified'])
            self.assertEqual(result['counts'],{'train':1,'val':1,'test':1})

    def test_split_overlap_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'split.json'
            for test,n in [([1],3),([2],4),([3],3),([True],3)]:
                p.write_text(json.dumps(dict(dataset_size=n,classes=['a','b'],train=[0],val=[1],test=test)))
                with self.assertRaises(ValueError): inspect_split(p)
