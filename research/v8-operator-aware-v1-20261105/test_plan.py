import unittest
import numpy as np
from modeling import matrix,ood_reference,ood_check,fit_candidate
class PlanTests(unittest.TestCase):
 def test_training_disabled_before_data_access(self):
  with self.assertRaises(PermissionError):fit_candidate([],[],{})
 def test_six_never_train(self):
  with self.assertRaises(ValueError):fit_candidate([{'role':'known_transfer6'}],[1],{},authorized=True)
 def test_grid_bounded(self):
  m=matrix();self.assertEqual(len(m),14);self.assertEqual(len({c['id'] for c in m}),14)
 def test_ood_constant_range_unseen_and_no_mutation(self):
  r=ood_reference([[1,2],[2,2],[3,2]],['a']);before=repr(r)
  q=ood_check(r,[100,3],['b']);self.assertEqual(q['out_of_range_columns'],[0,1]);self.assertTrue(q['distance_warning']);self.assertEqual(q['unseen_operator_configurations'],['b']);self.assertEqual(repr(r),before)
  q=ood_check(r,[2,2],['a']);self.assertFalse(q['distance_warning']);self.assertEqual(q['out_of_range_columns'],[])
 def test_threshold_training_only(self):
  r=ood_reference([[0],[1],[2]],[])
  self.assertAlmostEqual(r['threshold'],1/np.std([0,1,2]))
  self.assertEqual(ood_check(r,[100],[])['distance_threshold'],r['threshold'])
if __name__=='__main__':unittest.main()
