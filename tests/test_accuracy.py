import csv
import io
import json
import unittest
from unittest.mock import patch
import torch
import test_real_data as fixtures
from energy_benchmark.benchmark.accuracy import AccuracyConfig, classification_metrics, evaluate_accuracy
from energy_benchmark.results.real_data import write_accuracy_result


class AccuracyTests(unittest.TestCase):
    setUp = fixtures.RealDataTests.setUp

    def evaluate(self):
        with patch('energy_benchmark.benchmark.accuracy.load_checkpoint',return_value=self.loaded):
            return evaluate_accuracy(AccuracyConfig(batch_size=2,threads=1),self.root/'checkpoint',
                                     self.audit,self.manifest,self.binding,self.root,self.system)

    def test_metrics_known_matrix(self):
        m=classification_metrics([[2,1],[1,0]],['a','b'])
        self.assertEqual(m['accuracy'],.5)
        self.assertAlmostEqual(m['macro_f1'],1/3)
        self.assertEqual(m['per_class'][0]['support'],3)

    def test_zero_division(self):
        m=classification_metrics([[0,0],[0,2]],['a','b'])
        self.assertEqual(m['macro_f1'],.5)
        self.assertEqual(m['per_class'][0]['precision'],0)
        with self.assertRaises(ValueError): classification_metrics([[0]],['a'])

    def test_once_partial_batch_no_warmup(self):
        calls=[]
        class Known(torch.nn.Module):
            def forward(self,x):
                self.assertion = not torch.is_grad_enabled() and not self.training
                calls.append(len(x))
                # First three targets a, last two b; produce one mistake.
                labels = [[0,0],[1,1],[1]][len(calls)-1]
                return torch.nn.functional.one_hot(torch.tensor(labels),2).float()
        model=Known();self.loaded.model=model
        old=torch.get_num_threads()
        result=self.evaluate()
        self.assertEqual(calls,[2,2,1])
        self.assertTrue(model.assertion)
        self.assertEqual(torch.get_num_threads(),old)
        self.assertEqual(result['metrics']['confusion_matrix'],[[2,1],[0,2]])
        self.assertEqual(result['metrics']['accuracy'],.8)
        self.assertEqual(len({p['sample_id'] for p in result['predictions']}),5)
        self.assertEqual(result['colab_comparison']['accuracy_difference_percentage_points'],0)
        self.assertNotIn('statistics',result)
        self.assertNotIn('telemetry',result)

    def test_nonfinite_rejected_and_threads_restored(self):
        class Invalid(torch.nn.Module):
            def forward(self,x): return torch.full((len(x),2),float('nan'))
        self.loaded.model=Invalid();old=torch.get_num_threads()
        with self.assertRaisesRegex(ValueError,'non-finite'): self.evaluate()
        self.assertEqual(torch.get_num_threads(),old)

    def test_checkpoint_and_image_integrity(self):
        self.loaded.sha256='bad'
        with self.assertRaisesRegex(ValueError,'fixed-model audit'): self.evaluate()
        self.loaded.sha256='checkpoint'
        (self.root/'a/0.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Image changed'): self.evaluate()

    def test_writer(self):
        result=self.evaluate()
        a,b=write_accuracy_result(result,self.root/'results')
        c,d=write_accuracy_result(result,self.root/'results')
        self.assertNotEqual(a,c)
        with b.open() as f: row=next(csv.DictReader(f))
        self.assertEqual(float(row['accuracy']),result['metrics']['accuracy'])
        self.assertEqual(json.loads(a.read_text())['predictions'],result['predictions'])

    def test_cli_rejects_iteration_limit(self):
        from energy_benchmark.cli import main
        with patch('sys.stderr',io.StringIO()),self.assertRaises(SystemExit) as error:
            main(['evaluate-images','--iterations','3'])
        self.assertEqual(error.exception.code,2)

    def test_invalid_config(self):
        for kwargs in ({'batch_size':0},{'threads':False},{'device':'mps'}):
            with self.assertRaises(ValueError): AccuracyConfig(**kwargs)
