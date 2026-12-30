import unittest
from common import *
from run_v2 import adapt
from study import reference_matrix

class V5AdapterTests(unittest.TestCase):
    def test_every_reference_column_available_and_targets_preserved(self):
        before = joined('historical20')
        after = adapt(before)
        for a, b in zip(before, after, strict=True):
            self.assertEqual(a['targets'], b['targets'])
            self.assertEqual(a['v6_features'], b['v6_features'])
            self.assertEqual(b['features']['batch_is_2'], int(b['batch_size'] == 2))
            self.assertEqual(b['features']['batch_is_4'], int(b['batch_size'] == 4))
        for c in reference_matrix()+timing.reference_matrix():
            self.assertTrue(np.isfinite(timing.array(after, timing.columns(c))).all())
        self.assertTrue(all('batch_is_2' not in r['features'] for r in before))

if __name__ == '__main__':
    unittest.main()
