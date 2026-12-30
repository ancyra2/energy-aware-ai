"""Saved-metadata/hand-counted fixtures; no framework or target acquisition."""
from copy import deepcopy
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import features as f
from test_v4_static_features import graph,call,linear,dependency,tensor,mixed_graph

def bn():
    n=call('bn','unclassified',[dependency('x',[1,3])],[1,3],module_type='BatchNorm1d',config={'num_features':3,'eps':1e-5});n['concrete_module_type']='torch.nn.modules.batchnorm.BatchNorm1d';return n
def div():
    n=call('divide','unclassified',[dependency('fc',[1,10])],[1,10],target='_operator.truediv');n['concrete_module_type']=None;n['args']=[{'node':'fc'},2];return n
def up():
    n=call('up','unclassified',[dependency('x',[1,3,1,1])],[1,3,2,2],module_type='Upsample');n['concrete_module_type']='torch.nn.modules.upsampling.Upsample';return n
def resize_graph():
    return graph([up(),call('pool','pooling',[dependency('up',[1,3,2,2])],[1,3,1,1]),call('flat','layout',[dependency('pool',[1,3,1,1])],[1,3]),linear(source='flat')])

class CoverageTests(unittest.TestCase):
    def test_legacy_values_and_original_globals_unchanged(self):
        before=f.v4.EXCLUDED_CATEGORIES;g=mixed_graph();original=f.original.derive(g,100,400);new=f.derive(g,100,400)
        self.assertEqual(new['base'],original[0]);self.assertEqual(new['new_features'],original[1]);self.assertEqual(f.v4.EXCLUDED_CATEGORIES,before)
        self.assertNotIn('division',before);self.assertIs(f.legacy_derive.__code__,f.original.derive.__code__)
    def test_batchnorm1d_has_existing_normalization_visits(self):
        r=f.derive(graph([bn(),linear(source='bn')]),100,400)
        self.assertEqual(r['base']['features']['normalization_calls'],1);self.assertEqual(r['new_features']['batchnorm_calls'],1)
        self.assertEqual(r['base']['features']['other_tensor_visits_per_image'],6)
    def test_true_division_stays_separate_and_preserves_legacy_scope(self):
        r=f.derive(graph([linear(),div()]),100,400)
        self.assertEqual(r['base']['features']['logical_activation_visits_per_image'],13)
        self.assertEqual(r['scope_features']['division_logical_visits_per_image'],20)
        self.assertEqual(r['scope_features']['expanded_logical_visits_per_image'],33)
        self.assertEqual(r['new_features']['multiplication_calls'],0)
    def test_interpolation_has_separate_known_visits_and_unknown_mode(self):
        r=f.derive(resize_graph(),100,400)
        self.assertEqual(r['scope_features']['interpolation_logical_visits_per_image'],15)
        self.assertEqual(r['base']['features']['logical_activation_visits_per_image'],28)
        self.assertEqual(r['scope_features']['expanded_logical_visits_per_image'],43)
        self.assertIn('mode',r['changes'][0]['unavailable_configuration'])
    def test_activation_shape_preservation(self):
        n=call('act','unclassified',[dependency('x',[1,3])],[1,3],module_type='LeakyReLU');n['concrete_module_type']='torch.nn.modules.activation.LeakyReLU'
        r=f.derive(graph([n,linear(source='act')]),100,400);self.assertEqual(r['base']['features']['activation_calls'],1)
        self.assertIn('negative_slope',r['changes'][0]['unavailable_configuration'])
    def test_literal_split_and_alias_strides_preserved(self):
        n=call('split','unclassified',[dependency('x',[1,6])],[1,3],target='split');n['graph_kind']='call_method';n['concrete_module_type']=None;n['args']=[{'node':'x'},3];n['kwargs']={'dim':1}
        first=tensor([1,3]);first['stride']=[6,1];n['outputs']=[first,deepcopy(first)]
        pick=call('part','layout',[{'node':'split','tensors':deepcopy(n['outputs']),'parameter_or_constant':False}],[1,3]);pick['outputs'][0]['stride']=[6,1]
        fc=linear(source='part');fc['inputs'][0]['tensors'][0]['stride']=[6,1]
        r=f.derive(graph([n,pick,fc]),100,400);self.assertEqual(r['new_features']['split_calls'],1)
        self.assertEqual(r['base']['features']['other_tensor_visits_per_image'],0)
        bad=deepcopy(n);bad['outputs'][1]['shape']=[1,4]
        with self.assertRaises(ValueError):f.resolve(graph([bad,pick,fc]))
    def test_input_graph_immutable(self):
        g=resize_graph();before=deepcopy(g);f.derive(g,100,400);self.assertEqual(g,before)
    def test_unsupported_tensor_still_fails(self):
        g=graph([call('unknown','unclassified',[dependency('x',[1,3])],[1,3]),linear(source='unknown')])
        with self.assertRaises(ValueError):f.derive(g,100,400)
    def test_invalid_divisor_denominator_form_or_dtype_rejected(self):
        for value in [0,False,float('nan'),{'node':'another_tensor'}]:
            n=div();n['args'][1]=value
            with self.assertRaises(ValueError):f.derive(graph([linear(),n]),100,400)
        n=div();n['outputs'][0]['dtype']='torch.float16'
        with self.assertRaises(ValueError):f.derive(graph([linear(),n]),100,400)
    def test_invalid_batchnorm_or_interpolation_shapes_rejected(self):
        n=bn();n['module_config']['num_features']=4
        with self.assertRaises(ValueError):f.derive(graph([n,linear(source='bn')]),100,400)
        g=resize_graph();g['nodes'][0]['outputs'][0]['shape'][1]=4
        with self.assertRaises(ValueError):f.derive(g,100,400)
    def test_recorded_macs_not_relaxed(self):
        g=resize_graph();g['nodes'][-1]['conv_linear_macs']+=1
        with self.assertRaises(ValueError):f.derive(g,100,400)
    def test_original_unknown_graph_still_rejected_by_original_validator(self):
        with self.assertRaises(ValueError):f.v4.summarize_graph(resize_graph())
    def test_no_framework(self):self.assertFalse({'torch','torchvision','timm'}&set(sys.modules))
if __name__=='__main__':unittest.main()
