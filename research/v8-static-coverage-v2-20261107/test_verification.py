from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify as v
from test_features import resize_graph
from test_v4_static_features import mixed_graph

class IndependentArithmeticTests(unittest.TestCase):
    def test_hand_counted_legacy_mac_visits_path_liveness(self):
        c=v.recount(mixed_graph())
        self.assertEqual(c['macs'],136);self.assertEqual(c['legacy_visits'],194)
        self.assertEqual(c['tensor_path'],6);self.assertEqual(c['live_bytes'],256)
    def test_hand_counted_resize_extension_and_event_sweep(self):
        g,_=v.f.resolve(resize_graph());c=v.recount(g)
        self.assertEqual(c['macs'],30);self.assertEqual(c['legacy_visits'],28)
        self.assertEqual(c['extra_visits'],15);self.assertEqual(c['expanded_visits'],43)
        self.assertEqual(c['live_bytes'],60)
    def test_independent_macs_reject_wrong_recorded_value(self):
        g=mixed_graph();g['nodes'][0]['conv_linear_macs']+=1
        with self.assertRaises(ValueError):v.recount(g)
    def test_no_framework_imports(self):self.assertFalse({'torch','torchvision','timm'}&set(sys.modules))
if __name__=='__main__':unittest.main()
