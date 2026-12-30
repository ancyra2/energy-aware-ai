"""Tiny offline fixtures; no model or hardware access."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1]/'scripts'), *sys.path]):
    import analyze_pi_accuracy_pareto as m


class ParetoTests(unittest.TestCase):
    def test_tradeoffs_and_dominance(self):
        rows = [{'model':'a','accuracy':.9,'energy':1.,'time':2.},
                {'model':'b','accuracy':.8,'energy':2.,'time':3.},
                {'model':'c','accuracy':.95,'energy':3.,'time':1.}]
        self.assertEqual(m.dominators(rows, ('energy','time')), {'a':[], 'b':['a'], 'c':[]})
        self.assertEqual(m.dominators(rows, ('time',))['a'], ['c'])

    def test_identical_points_do_not_dominate(self):
        rows = [{'model':x,'accuracy':.9,'energy':1.} for x in ('a','b')]
        self.assertEqual(m.dominators(rows, ('energy',)), {'a':[], 'b':[]})

    def test_invalid_objectives_fail(self):
        for rows in ([], [{'model':'a','accuracy':float('nan'),'energy':1.}],
                     [{'model':'a','accuracy':.9,'energy':0.}],
                     [{'model':'a','accuracy':.9,'energy':1.}]*2):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                m.dominators(rows, ('energy',))

    def fixture(self):
        test = [{'sample_id':'x','class_index':0}, {'sample_id':'y','class_index':1}]
        classes = ['a','b']
        result = {'class_names':classes, 'predictions':[
            {'sample_id':'x','test_position':0,'target':0,'prediction':0},
            {'sample_id':'y','test_position':1,'target':1,'prediction':0}],
            'metrics':m.classification_metrics([[1,0],[1,0]], classes)}
        return result, test, classes

    def test_predictions_recompute_metrics(self):
        m.verify_predictions(*self.fixture())

    def test_incomplete_duplicate_order_and_metric_mismatch(self):
        for mode in ('incomplete','duplicate','order','metric','classes'):
            r,t,c = deepcopy(self.fixture())
            if mode == 'incomplete': r['predictions'].pop()
            if mode == 'duplicate': r['predictions'][1]['sample_id']='x'
            if mode == 'order': r['predictions'].reverse()
            if mode == 'metric': r['metrics']['accuracy']=1.
            if mode == 'classes': r['class_names'].reverse()
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                m.verify_predictions(r,t,c)
