"""Exact unit conversions, ratios and invalid-input checks; no model execution."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
with patch.object(sys,'path',[str(Path(__file__).resolve().parents[1]/'scripts'),*sys.path]):
    import project_pi_deployment_energy as m

class ScenarioTests(unittest.TestCase):
    def test_joule_to_kwh(self):
        self.assertEqual(m.annual_kwh(3_600_000,1),365)
        self.assertAlmostEqual(m.annual_kwh(1,100_000),365/36)
    def test_linear_workload_scaling(self):
        self.assertAlmostEqual(m.annual_kwh(.2,1_000_000),10*m.annual_kwh(.2,100_000))
    def test_tradeoff_denominators(self):
        a={'estimated_j_per_image':1.,'local_accuracy_pct':98.,'pipeline_ms_per_image':10.}
        b={'estimated_j_per_image':4.,'local_accuracy_pct':98.5,'pipeline_ms_per_image':20.}
        r=m.compare(a,b)
        self.assertEqual(r['accuracy_difference_percentage_points'],.5)
        self.assertEqual(r['estimated_energy_ratio_convnext_over_mobilenet'],4)
        self.assertEqual(r['estimated_percentage_energy_reduction_mobilenet_relative_to_convnext'],75)
        self.assertEqual(r['pipeline_time_ratio_convnext_over_mobilenet'],2)
        self.assertAlmostEqual(r['annual_projected_difference_kwh']['100000'],m.annual_kwh(3,100_000))
    def test_invalid_inputs(self):
        for energy,n in [(0,1),(-1,1),(float('nan'),1),(float('inf'),1),(1,0),(1,True),(1,1.5)]:
            with self.subTest(energy=energy,n=n),self.assertRaises(ValueError):m.annual_kwh(energy,n)
