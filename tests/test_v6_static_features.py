"""Hand-counted saved-graph fixtures; no framework import or numeric inference."""
from copy import deepcopy
import math,unittest
from test_v4_static_features import graph,linear,call,dependency,convolution,mixed_graph
from energy_benchmark.models import static_v6 as v

class V6StaticTests(unittest.TestCase):
    def architecture(self):return v.architecture_features(mixed_graph(),100,400)
    def test_known_macs_partition_visits_counts(self):
        f=self.architecture()['features']
        self.assertEqual(f['total_macs_per_image'],136)
        self.assertEqual(f['conv_macs_per_image'],96);self.assertEqual(f['linear_macs_per_image'],40)
        self.assertEqual(f['depthwise_conv_macs_per_image'],32);self.assertEqual(f['other_grouped_conv_macs_per_image'],64)
        self.assertEqual(f['standard_conv_macs_per_image'],0)
        self.assertEqual(f['logical_activation_visits_per_image'],110+84)
        self.assertEqual(f['conv_linear_equivalent_flops_per_image'],272)
        self.assertEqual(f['eligible_tensor_calls'],5);self.assertEqual(f['eligible_data_path_depth'],5)
        self.assertEqual(f['max_eligible_node_output_elements'],32)
    def test_pointwise_is_a_standard_conv_subset_not_extra_work(self):
        g=graph([convolution('point','x',3,4,1),linear(source='external')])
        f=v.architecture_features(g,100,400)['features']
        self.assertEqual(f['pointwise_conv_macs_per_image'],48)
        self.assertEqual(f['standard_conv_macs_per_image'],48)
        self.assertEqual(f['conv_macs_per_image'],48)
    def test_batch_bytes_weight_amortization_and_intensity(self):
        a=self.architecture()
        for b in v.BATCHES:
            f=v.batch_features(a,b)
            self.assertEqual(f['macs_per_batch'],136*b)
            self.assertEqual(f['logical_activation_visit_bytes_per_batch'],776*b)
            self.assertEqual(f['single_weight_read_plus_visits_bytes_per_batch'],400+776*b)
            self.assertEqual(f['amortized_weight_plus_visits_bytes_per_image'],400/b+776)
            self.assertAlmostEqual(f['logical_intensity_proxy_flops_per_byte'],272*b/(400+776*b))
            self.assertEqual(f['fp32_weight_storage_bytes'],400)
        self.assertGreater(v.batch_features(a,64)['logical_intensity_proxy_flops_per_byte'],v.batch_features(a,1)['logical_intensity_proxy_flops_per_byte'])
    def test_branch_depth_is_longest_path_not_sum(self):
        x=dependency('x',[1,3])
        g=graph([call('a','activation',[x],[1,3]),call('b','activation',[x],[1,3]),
            call('merge','addition',[dependency('a',[1,3]),dependency('b',[1,3])],[1,3]),linear(source='merge')])
        f=v.architecture_features(g,100,400)['features']
        self.assertEqual(f['eligible_tensor_calls'],4);self.assertEqual(f['eligible_data_path_depth'],3)
        self.assertEqual(f['addition_calls'],1)
    def test_shared_dependency_count_and_layout_depth(self):
        x=dependency('x',[1,3])
        g=graph([call('same','addition',[x,deepcopy(x)],[1,3]),call('view','layout',[dependency('same',[1,3])],[1,3]),linear(source='view')])
        f=v.architecture_features(g,100,400)['features']
        self.assertEqual(f['other_tensor_visits_per_image'],6)
        self.assertEqual(f['eligible_data_path_depth'],2)
    def test_unknown_tensor_and_wrong_macs_fail_closed(self):
        for category,macs in [('unclassified',0),('linear',1234)]:
            g=graph([linear()]);g['nodes'][0]['category']=category;g['nodes'][0]['conv_linear_macs']=macs
            with self.assertRaises(ValueError):v.architecture_features(g,100,400)
    def test_parameter_integrity_invalid_batch_and_immutability(self):
        g=mixed_graph();before=deepcopy(g);a=v.architecture_features(g,100,400)
        self.assertEqual(g,before)
        for p,w in [(True,4),(0,0),(100,401),(100.,400)]:
            with self.assertRaises(ValueError):v.architecture_features(g,p,w)
        for b in [True,0,3,2.,None]:
            with self.assertRaises(ValueError):v.batch_features(a,b)
    def test_representations_are_allowlists_and_no_outcome_features(self):
        a=self.architecture();f=v.batch_features(a,16);f.update(energy_j=999,model='hidden',temperature_c=80,pipeline_ms=999)
        for name,keys in v.FEATURE_SETS.items():
            row=v.representation(f,name)
            self.assertEqual(tuple(row),keys);self.assertLessEqual(len(row),8)
            self.assertFalse(set(row)&{'energy_j','model','temperature_c','pipeline_ms'})
        altered=mixed_graph();altered['pipeline_ms']=999
        self.assertEqual(v.architecture_features(altered,100,400),a)
    def test_missing_memory_and_hardware_values_are_not_zero(self):
        a=self.architecture()
        for key in ['peak_activation_memory_bytes','actual_dram_traffic_bytes','full_network_flops','residual_block_count','hardware_memory_bandwidth']:
            self.assertIn(key,a['unavailable']);self.assertNotIn(key,a['features'])
    def test_zero_linear_work_has_finite_log1p(self):
        g=graph([convolution('point','x',3,4,1)])
        f=v.batch_features(v.architecture_features(g,100,400),1)
        self.assertEqual(f['ln1p_linear_macs'],0.);self.assertTrue(all(math.isfinite(x) for x in f.values()))

if __name__=='__main__':unittest.main()
