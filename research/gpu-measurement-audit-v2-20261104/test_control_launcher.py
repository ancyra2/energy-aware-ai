import unittest
from run_controls import select,sequence
from audit import HERE,read
class Tests(unittest.TestCase):
 def test_registered_order(self):
  jobs=select(read(HERE/'plan.json'));self.assertEqual(len(jobs),12);self.assertEqual(jobs[0]['id'],'control-convnext_tiny-pair1-off');self.assertEqual(jobs[-1]['id'],'control-convmixer_1024_20_ks9_p14-pair3-on')
 def test_stops_after_failure(self):
  called=[]
  def fake(j):called.append(j['id']);return 1 if len(called)==2 else 0
  result=sequence([{'id':str(i)} for i in range(12)],fake,lambda _:None)
  self.assertEqual(called,['0','1']);self.assertEqual(len(result),2)
 def test_no_profiler_selected(self):
  for j in select(read(HERE/'plan.json')):self.assertEqual(j['mode'],'control')
 def test_rejects_reordering(self):
  p=read(HERE/'plan.json');p['jobs'].reverse()
  with self.assertRaises(ValueError):select(p)
if __name__=='__main__':unittest.main()
