import unittest,json,copy
import numpy as np
from common import m,assert_split
from energy_benchmark.benchmark.v6_timing import nnls_faces

def rows():
 out=[]
 for i in range(8):
  f=dict(total_macs_per_image=100+i*30,fp32_weight_storage_bytes=40+i*8,depthwise_mac_fraction=.1,pointwise_mac_fraction=.4,linear_mac_fraction=.1,eligible_tensor_calls=10+i,standard_conv_macs_per_image=60+i*18,pointwise_conv_macs_per_image=40+i*12,other_grouped_conv_macs_per_image=0,depthwise_conv_macs_per_image=10+i*3,linear_macs_per_image=10+i*3,other_tensor_visits_per_image=20+i,logical_activation_visits_per_image=40+i*4)
  n=dict(conv_kernel_area_mac_weighted=3+i,conv_output_channels_mac_weighted=10+i,conv_output_spatial_area_mac_weighted=16,large_kernel_depthwise_mac_fraction=.1,tensor_path_call_depth=10+i,extra_tensor_consumer_edges=i,residual_like_add_count=2,abstract_out_of_place_live_bytes_batch1=400+i*4,conv_spatial_logical_visits_per_image=4+i,conv_grouped_logical_visits_per_image=0,conv_depthwise_logical_visits_per_image=5+i,conv_pointwise_logical_visits_per_image=8+i,linear_logical_visits_per_image=3)
  out.append(dict(model=str(i),family_group=str(i),condition_id=str(i),role='development20',batch_size=1+i%2,v6_features=f,new_features=n))
 return out
class NumericTests(unittest.TestCase):
 def test_ridge_augmented_lstsq(self):
  rr=rows();y=np.arange(1,9.);c=dict(method='ridge',group='F2',alpha=1.)
  state=m.fit_candidate(rr,y,c,authorized=True);x=np.array([m.vector(r,'F2') for r in rr]);sd=x.std(0);sd[sd==0]=1;z=(x-x.mean(0))/sd;ly=np.log(y)
  beta=np.linalg.lstsq(np.vstack([z,np.eye(8)]),np.r_[ly-ly.mean(),np.zeros(8)],rcond=None)[0]
  np.testing.assert_allclose(state['beta'],beta,atol=1e-10)
  np.testing.assert_allclose(m.predict(state,rr),np.exp(ly.mean()+z@beta),rtol=1e-10)
 def test_nnls_kkt(self):
  x=np.array([[1,0],[1,1],[1,2.]]);y=np.array([3,2,1.]);_,b,_=nnls_faces(x,y);np.testing.assert_allclose(b,[2,0],atol=1e-12)
  grad=x.T@(x@b-y);self.assertTrue((grad>=-1e-10).all());np.testing.assert_allclose(b*grad,0,atol=1e-10)
 def test_all_new_costs_roundtrip_nonnegative(self):
  rr=rows();y=np.arange(1,9.)
  for c in m.matrix():
   if c['group']=='F0':continue
   state=m.fit_candidate(rr,y,c,authorized=True);p=m.predict(state,rr)
   self.assertTrue(np.isfinite(p).all());self.assertTrue((np.array(p)>=0).all())
   np.testing.assert_array_equal(p,m.predict(json.loads(json.dumps(state)),rr))
 def test_hybrid_constant_correction_matches_base(self):
  rr=rows()
  for r in rr:r['new_features']['conv_kernel_area_mac_weighted']=3
  y=np.arange(1,9.);p=m.fit_candidate(rr,y,dict(method='physics',group='F4',shape='sum'),authorized=True);h=m.fit_candidate(rr,y,dict(method='hybrid',group='F4',shape='sum',alpha=100),authorized=True)
  self.assertEqual(h['residual_beta'],0);np.testing.assert_allclose(m.predict(p,rr),m.predict(h,rr))
 def test_no_mutation_and_training_only_scale(self):
  rr=rows();before=copy.deepcopy(rr);c=dict(method='ridge',group='F2',alpha=1);state=m.fit_candidate(rr[:6],np.arange(1,7.),c,authorized=True)
  extreme=copy.deepcopy(rr[6:]);extreme[0]['v6_features']['total_macs_per_image']=1e12;m.predict(state,extreme)
  np.testing.assert_allclose(state['mean'],np.mean([m.vector(r,'F2') for r in rr[:6]],0));self.assertEqual(rr,before)
 def test_cohort_target_and_split_guards(self):
  rr=rows();rr[0]['role']='known_transfer6'
  with self.assertRaises(ValueError):m.fit_candidate(rr,np.ones(8),m.matrix()[0],authorized=True)
  with self.assertRaises(AssertionError):assert_split(rr[:2],rr[1:])
  rr=rows()
  with self.assertRaises(ValueError):m.fit_candidate(rr,np.zeros(8),m.matrix()[0],authorized=True)
if __name__=='__main__':unittest.main()
