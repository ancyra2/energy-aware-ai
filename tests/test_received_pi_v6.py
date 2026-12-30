"""Offline receiver path/metric fixtures; no inference or sensors."""
import copy
from pathlib import Path
import tempfile
import unittest

import audit_received_pi_v6_v1 as received


class ReceiverTests(unittest.TestCase):
    def test_exact_prefix_mapping_preserves_source_object_and_external_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader=received.PiReader(tmp,'/original/pi');source={'path':'/original/pi/artifacts/raw.json',
                'python':'/usr/bin/python3.14','not_prefix':'/original/pi-other/file','nested':['/original/pi']}
            before=copy.deepcopy(source);mapped=reader.map_value(source)
            self.assertEqual(source,before)
            self.assertEqual(mapped['path'],str(Path(tmp)/'artifacts/raw.json'))
            self.assertEqual(mapped['python'],source['python']);self.assertEqual(mapped['not_prefix'],source['not_prefix'])

    def test_escape_and_unrelated_external_read_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            reader=received.PiReader(tmp,'/original/pi')
            for value in ('/original/pi/../../escape','/etc/passwd'):
                with self.assertRaises(ValueError):reader.path(value)

    def test_external_interpreter_symlink_is_metadata_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'.venv/bin').mkdir(parents=True)
            (root/'.venv/bin/python').symlink_to('/usr/bin/python3')
            reader=received.PiReader(root,'/original/pi')
            self.assertEqual(reader.map_value('/original/pi/.venv/bin/python'),str(root/'.venv/bin/python'))
            with self.assertRaises(ValueError):reader.path('/original/pi/.venv/bin/python')

    def test_metric_recomputation_preserves_negative_r2(self):
        actual=[float(i) for i in range(1,19)];predicted=[x+20 for x in actual]
        result=received.recompute_metrics(actual,predicted)
        self.assertEqual(result['mae_ms_per_image'],20.)
        self.assertLess(result['r2'],0.)
        self.assertEqual(result['mean_signed_error_ms_per_image'],20.)

    def test_incomplete_or_nonfinite_conditions_rejected(self):
        for actual,predicted in [([1.]*17,[1.]*17),([1.]*18,[float('nan')]*18),([0.]*18,[1.]*18)]:
            with self.assertRaises(ValueError):received.recompute_metrics(actual,predicted)


if __name__=='__main__':unittest.main()
