import ctypes,sqlite3,tempfile,unittest
from pathlib import Path
from analyze import integrate_power,sqlite_summary,controls
from diagnostic import available_metrics,Sampler,verify

class Tests(unittest.TestCase):
 def test_interpolation_and_no_extrapolation(self):
  rows=[{'power_mw':{'value':v,'before_ns':t,'after_ns':t}} for t,v in [(0,10000),(1_000_000_000,20000),(2_000_000_000,30000)]]
  self.assertEqual(integrate_power(rows,500_000_000,1_500_000_000)['energy_j'],20)
  self.assertIsNone(integrate_power(rows,-1,1_500_000_000)['energy_j'])
 def test_metric_exact_support(self):
  self.assertEqual(available_metrics('sm__foo.avg.pct other', ['sm__foo.avg','sm__foo.avg.pct']),['sm__foo.avg.pct'])
 def test_schema_missing_is_unavailable(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.sqlite';sqlite3.connect(p).close();x=sqlite_summary(p)
   self.assertEqual(x['kernels']['status'],'unavailable')
 def test_kernel_aggregation_and_copy_kind(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.sqlite';c=sqlite3.connect(p)
   c.executescript('CREATE TABLE StringIds(id INTEGER,value TEXT); INSERT INTO StringIds VALUES(1,"conv"); CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,demangledName INTEGER); INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(10,30,1),(20,40,1); CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,end INTEGER,copyKind INTEGER,bytes INTEGER); INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(1,3,1,128);');c.commit();c.close()
   x=sqlite_summary(p);self.assertEqual(x['kernels'][0]['groups']['conv'],{'count':2,'summed_duration_ns':40});self.assertEqual(x['memcpy'][0]['bytes_by_copyKind'],[[1,128,1]])
 def test_sensor_missing_no_guess(self):
  class Fake:
   def _call(self,*args):raise OSError('unsupported')
   handle=None
  f=Sampler(Fake()).sample();self.assertTrue(all(x['value'] is None and x['reason']=='unsupported' for x in f.values()))
 def test_empty_controls_not_success(self):
  with tempfile.TemporaryDirectory() as d:self.assertEqual(controls(Path(d))['pairs'],[])
 def test_reject_changed_plan(self):
  with self.assertRaises(ValueError):verify({'version':'old'})
if __name__=='__main__':unittest.main()
