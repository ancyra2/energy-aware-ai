"""Regression coverage for the observed legacy/new taxonomy mismatch."""
import unittest
from common import joined, train_guard
from resume import joined_adapter

class TransferAdapterTests(unittest.TestCase):
    def test_adapter_preserves_historical_rows_and_transfer_role(self):
        self.assertEqual(joined_adapter('historical20'), joined('historical20'))
        rows = joined_adapter('additional6_retrospective')
        self.assertEqual(len(rows), 36)
        self.assertEqual(len({r['model'] for r in rows}), 6)
        self.assertTrue(all(r['family_group'] != r['v7_reporting_family'] for r in rows))
        with self.assertRaises(ValueError):
            train_guard([rows[0]], [1.])

if __name__ == '__main__':
    unittest.main()
