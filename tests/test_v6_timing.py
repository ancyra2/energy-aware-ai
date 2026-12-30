import copy
import math
import unittest
import numpy as np
from energy_benchmark.benchmark import v6_timing as v


def fixture():
    rows=[]
    for i in range(8):
        for b in (1,2,4):
            f={k:math.log(2+i)+.03*j for j,k in enumerate(sorted(set(sum(v.FEATURE_SETS.values(),()))))}
            f.update(ln_batch=math.log(b),inverse_batch=1/b,batch_is_2=int(b==2),batch_is_4=int(b==4),
                     ln_total_macs=math.log((i+1)*100),ln_amortized_proxy_bytes=math.log(300+100*(i+1)/b))
            f['ln_batch_x_ln_macs']=f['ln_batch']*f['ln_total_macs']
            f['ln_batch_x_ln_proxy_bytes']=f['ln_batch']*f['ln_amortized_proxy_bytes']
            rows.append(dict(condition_id=f'm{i}:{b}',model=f'm{i}',family_group=f'f{i//2}',batch_size=b,
                             features=f,targets={t:dict(mean=(i+1)*.3+2/b) for t in v.TARGETS}))
    return rows


class V6TimingTests(unittest.TestCase):
    def test_bounds(self):
        m=v.matrix();self.assertEqual(len(m),32);self.assertEqual(sum(c['status']=='available' for c in m),28)
        self.assertEqual(len({c['representation'] for c in m}),3)
        for method in {c['method'] for c in m}:self.assertEqual(sum(c['method']==method for c in m),4)
        for c in m:self.assertLessEqual(len(v.columns(c))+(3 if c['method']=='additive_spline' else 2 if c['method']=='hybrid' else 0),8)

    def test_all_available_and_no_test_label_leakage(self):
        rows=fixture();train=rows[6:];test=rows[:6];changed=copy.deepcopy(test)
        for r in changed:
            for t in r['targets']:r['targets'][t]['mean']*=1e12
        for c in v.matrix():
            if c['status']!='available':continue
            with self.subTest(c=c['id']):
                s=v.fit(train,c,v.TARGETS[0]);a=v.predict(s,test);b=v.predict(s,changed)
                self.assertEqual(a,b);self.assertTrue(all(x>0 for x in a['values']))
                self.assertTrue(set(s['training_condition_ids']).isdisjoint(r['condition_id'] for r in test))
                if c['method']=='hybrid':self.assertEqual(len(s['physics']['rate_trials']),17)

    def test_ridge_closed_form_and_scaler(self):
        rows=fixture();c=v.matrix()[0];s=v.fit(rows,c,v.TARGETS[0]);x=v.array(rows,v.columns(c));z=(x-x.mean(0))/x.std(0)
        y=np.log([r['targets'][v.TARGETS[0]]['mean'] for r in rows]);z=np.nan_to_num(z)
        expected=np.linalg.lstsq(np.vstack((z,np.eye(z.shape[1]))),np.r_[y-y.mean(),np.zeros(z.shape[1])],rcond=None)[0]
        np.testing.assert_allclose(s['coefficients'],expected,atol=1e-11)
        self.assertEqual(s['means'],x.mean(0).tolist())

    def test_elastic_kkt_and_orthogonal_solution(self):
        z=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
        b,d=v.elastic(z,z@np.array([2.,-.3]),.1,.5)
        np.testing.assert_allclose(b,np.array([1.95,-.25])/1.05,atol=1e-10)
        self.assertLessEqual(d['kkt_max'],1e-9)

    def test_nnls_active_faces(self):
        x=np.array([[1.,0.],[0.,1.],[1.,1.]])
        _,b,_=v.nnls_faces(x,np.array([-1.,2.,1.]));np.testing.assert_allclose(b,[0.,1.5])
        _,b,_=v.nnls_faces(x,np.array([-1.,-1.,-1.]));np.testing.assert_allclose(b,[0.,0.])

    def test_knots_training_only_and_basis_size(self):
        c=next(c for c in v.matrix() if c['method']=='additive_spline');x=np.arange(25.).reshape(5,5)
        a,k=v.basis(x,c);b,k2=v.basis(x+1000,c,k)
        self.assertEqual(k,k2);self.assertEqual(a.shape,(5,8));np.testing.assert_allclose(k,np.quantile(x[:,:3],.25,axis=0))

    def test_kernel_gp_against_inverse(self):
        rows=fixture()
        for method in ('kernel_ridge','gaussian_process'):
            c=next(c for c in v.matrix() if c['method']==method);s=v.fit(rows,c,v.TARGETS[0]);z=np.array(s['z_train'])
            k=v.kernel(z,z,s['gamma']);yc=np.log([r['targets'][v.TARGETS[0]]['mean'] for r in rows])-s['intercept']
            if method=='kernel_ridge': k=k-k.mean(0)[None,:]-k.mean(1)[:,None]+k.mean()
            a=k+np.eye(len(rows))*c['parameters'].get('alpha',c['parameters'].get('noise_variance'))
            np.testing.assert_allclose(s['coefficients'],np.linalg.inv(a)@yc,atol=1e-10)
            result=v.predict(s,rows)
            if method=='gaussian_process':
                var=1-np.einsum('ij,ji->i',k,np.linalg.inv(a)@k.T)+c['parameters']['noise_variance']
                expected=np.exp(np.log(result['values'])-1.6448536269514722*np.sqrt(var))
                np.testing.assert_allclose(np.array(result['interval90'])[:,0],expected,atol=1e-9)

    def test_range_and_rejection(self):
        rows=fixture();s=v.fit(rows,v.matrix()[0],v.TARGETS[0]);test=copy.deepcopy(rows[:1]);test[0]['features']['ln_weight_bytes']+=100
        self.assertIn('ln_weight_bytes',v.predict(s,test)['range_violations'][0])
        rows[0]['targets'][v.TARGETS[0]]['mean']=0
        with self.assertRaises(ValueError):v.fit(rows,v.matrix()[0],v.TARGETS[0])
        with self.assertRaises(ValueError):v.fit(fixture(),v.matrix()[-1],v.TARGETS[0])

    def test_selection_and_regret_ties(self):
        cs=v.matrix()[:2];self.assertEqual(v.select({c['id']:{'equal_family_mae':1} for c in cs},cs),cs[0])
        rows=fixture();pred=[dict(model='held',family_group='held',batch_size=b,actual=a,predicted=1.) for b,a in ((1,3.),(2,1.),(4,2.))]
        result=v.regret(pred,rows,v.TARGETS[0])[0]
        self.assertEqual(result['predicted_ties'],[1,2,4]);self.assertEqual(result['choices']['predicted'],4)
        self.assertEqual(result['regret']['predicted'],1.);self.assertEqual(result['actual_ties'],[2])


if __name__=='__main__':unittest.main()
