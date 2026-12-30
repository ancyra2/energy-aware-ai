import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('synthesis',ROOT/'scripts/synthesize_v6_timing.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)


class TimingSynthesisTests(unittest.TestCase):
    def test_relative_changes_keep_direction_and_missing_reference(self):
        self.assertAlmostEqual(s.change(8,10),-20.)
        self.assertAlmostEqual(s.change(12,10),20.)
        self.assertIsNone(s.change(8,None))
        with self.assertRaises(ValueError):s.change(8,0)

    def test_relative_changes_are_unit_invariant(self):
        self.assertAlmostEqual(s.change(.0025,.003),s.change(2.5,3.))

    def test_hash_check_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source.json';p.write_text('original');h=s.sha(p)
            s.verify({str(p):h});p.write_text('changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):s.verify({str(p):h})

    def test_reporting_scope_is_fixed_and_does_not_import_estimators(self):
        self.assertEqual(s.FOCUS,('nested_v5_procedure','nested_joint','nested_physics_proxy','nested_hybrid'))
        body=(ROOT/'scripts/synthesize_v6_timing.py').read_text()
        self.assertNotIn('energy_benchmark',body)
        self.assertNotIn('import torch',body)


if __name__=='__main__':unittest.main()
