import unittest,copy
from collections import Counter
import isolation as m
class Tests(unittest.TestCase):
 def test_schedule_72_and_three_repeats(self):
  jobs=m.schedule();self.assertEqual(len(jobs),72)
  counts=Counter((j['entry']['model'],j['entry']['batch_size']) for j in jobs)
  self.assertEqual(len(counts),24);self.assertEqual(set(counts.values()),{3})
  self.assertEqual({b for _,b in counts},{8,16,32,64})
 def test_train_test_disjoint_and_forecasts_null(self):
  seal=m.read(m.HERE/'forecast-seal.json');self.assertEqual(len(seal['training_models']),20);self.assertEqual(len(seal['test_models']),6)
  self.assertFalse(set(seal['training_models'])&set(seal['test_models']))
  p=m.read(m.HERE/'frozen-predictions.json');self.assertEqual(len(p),2592);self.assertTrue(all(x['actual'] is None and x['predicted']>0 for x in p))
 def test_original_72_workloads_validate(self):
  for r in m.read(m.SIX_EVALUATION)['runs']:
   raw=m.read(m.ROOT/r['inference_json']);config=copy.deepcopy(raw['runtime_metadata']['config'])
   ref={'config':config,'checkpoint':{'sha256':r['checkpoint_sha256']},'panel_sample_ids':raw['dataset']['panel_sample_ids']}
   raw['runtime_metadata']['config']['environment_label']=m.VERSION
   m.validate_result(raw,{'reference_job':ref})
 def test_strict_adapter_and_no_energy_probe(self):
  source=(m.HERE/'worker_impl.py').read_text();self.assertIn('real_data_adapter()',source);self.assertNotIn('counter.read()',source)
 def test_only_registered_stage(self):
  with self.assertRaises(ValueError):m.choose_stage({'schedule':m.schedule()},'extension')
if __name__=='__main__':unittest.main()
