import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('stability',Path(__file__).with_name('review.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class IntegralTests(unittest.TestCase):
    def test_clipped_linear_antiderivative(self):
        self.assertAlmostEqual(m.integral([(0,10),(2e9,30),(4e9,10)],1e9,3e9),50)
    def test_no_extrapolation_or_duplicate_time(self):
        for points,lo,hi in [([(0,10),(1e9,10)],0,2e9), ([(0,10),(0,20)],0,1)]:
            with self.assertRaises(ValueError):m.integral(points,lo,hi)
    def test_cv_uses_sample_sd(self):
        self.assertEqual(m.stats([1,2,3])['sample_cv_percent'],50)
if __name__=='__main__':unittest.main()
