from copy import deepcopy
import unittest,sys
from test_v4_static_features import graph,linear,call,dependency,mixed_graph
from extract import derive
class FeatureTests(unittest.TestCase):
 def test_partition_and_immutability(self):
  g=mixed_graph();before=deepcopy(g);b,n,ls,ops=derive(g,100,400)
  self.assertEqual(g,before);self.assertEqual(sum(x['macs_per_image'] for x in ops.values()),136)
  self.assertEqual(sum(x['logical_visits_per_image'] for x in ops.values()),194)
  self.assertEqual(n['saved_call_node_count'],len(g['nodes']))
 def test_branch_not_residual(self):
  x=dependency('x',[1,3]);g=graph([call('a','activation',[x],[1,3]),call('b','activation',[x],[1,3]),call('c','addition',[dependency('a',[1,3]),dependency('b',[1,3])],[1,3]),linear(source='c')])
  _,n,_,_=derive(g,100,400)
  self.assertEqual(n['data_branch_node_count'],1);self.assertEqual(n['data_merge_node_count'],1)
  self.assertEqual(n['tensor_path_call_depth'],3);self.assertEqual(n['residual_like_add_count'],0)
  self.assertEqual(n['data_tensor_edge_count'],5)
 def test_ancestor_add_residual_motif_and_live_bytes(self):
  x=dependency('x',[1,3]);g=graph([call('a','activation',[x],[1,3]),call('c','addition',[x,dependency('a',[1,3])],[1,3]),linear(source='c')])
  _,n,_,_=derive(g,100,400);self.assertEqual(n['residual_like_add_count'],1)
  self.assertEqual(n['abstract_out_of_place_live_bytes_batch1'],52) # linear input3+output10 floats
 def test_duplicate_inputs_not_duplicate_edges(self):
  x=dependency('x',[1,3]);g=graph([call('a','addition',[x,deepcopy(x)],[1,3]),linear(source='a')])
  _,n,_,_=derive(g,100,400);self.assertEqual(n['data_tensor_edge_count'],2)
 def test_unknown_tensor_rejected(self):
  g=graph([call('u','unclassified',[dependency('x',[1,3])],[1,3]),linear(source='u')])
  with self.assertRaises(ValueError):derive(g,100,400)
 def test_bad_macs_and_forward_dependencies_rejected(self):
  g=mixed_graph();g['nodes'][0]['conv_linear_macs']+=1
  with self.assertRaises(ValueError):derive(g,100,400)
  g=mixed_graph();g['nodes'].reverse()
  with self.assertRaises(ValueError):derive(g,100,400)
 def test_no_framework(self):self.assertFalse({'torch','timm','torchvision'}&set(sys.modules))
if __name__=='__main__':unittest.main()
