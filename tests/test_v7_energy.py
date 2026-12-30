import unittest
from energy_benchmark.benchmark import v7_energy as v

class EnergyTests(unittest.TestCase):
 def test_units(self):
  self.assertEqual(v.combine([50.,20.],[.002,.03]),[.1,.6])
  with self.assertRaises(ValueError):v.combine([50.],[0.])
 def test_context_rejects_label_leak(self):
  tr=[dict(condition_id='a',model='m1',family_group='f1')]
  te=[dict(condition_id='b',model='m2',family_group='f2')]
  v.assert_timing_context({'training_condition_ids':['a']},tr,te)
  with self.assertRaises(ValueError):v.assert_timing_context({'training_condition_ids':['a','b']},tr,te)
  with self.assertRaises(ValueError):v.assert_timing_context({'training_condition_ids':['a']},tr,tr)
 def test_no_timing_refit(self):
  with self.assertRaises(ValueError):v.fit([],v.matrix()[0],'pipeline_ms_per_image')
 def test_reserved_and_anomaly_fail_closed(self):
  for cohort,eligible in [('additional6_retrospective',True),('historical20',False)]:
   with self.assertRaises(ValueError):v.fit([dict(cohort=cohort,energy_fit_eligible=eligible)],v.matrix()[0],v.ENERGY)
 def test_fixed_static_matrix(self):
  self.assertEqual(len(v.matrix()),28)
  for c in v.matrix()+v.references():
   cols=v.assert_static(c)
   self.assertLessEqual(len(cols),8)
   self.assertFalse(any('energy' in k or 'temperature' in k or 'measured' in k for k in cols))
 def test_family_weighted_metrics(self):
  pp=[dict(actual=1.,predicted=2.,family_group='a')]*3+[dict(actual=10.,predicted=14.,family_group='b')]
  s=v.scores(pp)
  self.assertEqual(s['equal_family_mae'],2.5)
  self.assertEqual(s['worst_family_mape_percent'],100.)

if __name__=='__main__':unittest.main()
