from copy import deepcopy
import unittest
from energy_benchmark.benchmark import v6_dataset as d
from energy_benchmark.models import static_v6 as f
from test_v4_static_features import mixed_graph

class V6DatasetTests(unittest.TestCase):
    def fixture(self,ds='gpu_large'):
        families={f'm{i}':f'g{i}' for i in range(3)};static={};runs=[]
        for m in families:
            for b in d.DATASET_BATCHES[ds]:
                static[f'{m}:batch={b}']=dict(checkpoint_sha256='cp',features=f.batch_features(f.architecture_features(mixed_graph(),100,400),b))
                for rep in [1,2,3]:
                    n=128 if rep!=2 else 256
                    runs.append(dict(model=m,batch_size=b,run_id=f'{m}-{b}-{rep}',repeat_index=rep,processed_images=n,
                     pipeline_s=n*.002,forward_s=n*.001,energy_target_name=d.ENERGY_TARGETS[ds],energy_j_per_image=.1,
                     checkpoint_sha256='cp',source_reference='fixture'))
        return runs,static,families
    def test_correct_per_run_normalization_not_average_duration(self):
        runs,static,fam=self.fixture();rows=d.build_conditions('gpu_large',runs,static,fam,d.DATASET_BATCHES['gpu_large'],3)
        self.assertEqual(len(rows),12)
        for r in rows:
            self.assertEqual(r['targets']['pipeline_ms_per_image']['values'],[2.,2.,2.])
            self.assertEqual(r['targets']['forward_ms_per_image']['mean'],1.)
            self.assertEqual(len(r['repeat_run_ids']),3);self.assertFalse(r['energy_fit_eligible'])
            self.assertNotIn('features',r);self.assertEqual(r['family_group'],fam[r['model']])
    def test_no_shared_energy_target_between_source_domains(self):
        self.assertNotEqual(d.ENERGY_TARGETS['pi'],d.ENERGY_TARGETS['intel'])
        self.assertNotEqual(d.ENERGY_TARGETS['intel'],d.ENERGY_TARGETS['gpu_short'])
        runs,static,fam=self.fixture('gpu_short')
        rows=d.build_conditions('gpu_short',runs,static,fam,d.DATASET_BATCHES['gpu_short'],3)
        self.assertTrue(all(r['energy_fit_eligible'] for r in rows))
    def test_bad_identity_repeat_checkpoint_denominator_or_source_rejected(self):
        runs,static,fam=self.fixture()
        for key,value in [('run_id',runs[1]['run_id']),('repeat_index',2),('checkpoint_sha256','other'),
                          ('processed_images',0),('energy_target_name',d.ENERGY_TARGETS['intel']),('forward_s',10.)]:
            r=deepcopy(runs);r[0][key]=value
            with self.assertRaises(ValueError):d.build_conditions('gpu_large',r,static,fam,d.DATASET_BATCHES['gpu_large'],3)
        with self.assertRaises(ValueError):d.build_conditions('gpu_large',runs[:-1],static,fam,d.DATASET_BATCHES['gpu_large'],3)
    def test_family_folds_hold_all_batches_repeats_and_campaigns_together(self):
        runs,static,fam=self.fixture();rows=d.build_conditions('gpu_large',runs,static,fam,d.DATASET_BATCHES['gpu_large'],3)
        combined=rows+[dict(r,condition_id='other::'+r['condition_id'],dataset_id='other') for r in rows]
        folds=d.nested_manifests(combined)
        for fold in folds:
            by={r['condition_id']:r for r in combined};tr=set(fold['training_condition_ids']);te=set(fold['held_out_condition_ids'])
            self.assertFalse({by[k]['model'] for k in tr}&{by[k]['model'] for k in te})
            self.assertEqual(tr|te,set(by))
            for inner in fold['inner']:
                a=set(inner['training_condition_ids']);b=set(inner['validation_condition_ids'])
                self.assertEqual(a|b,tr);self.assertFalse(a&b)
    def test_unknown_or_inconsistent_family_and_empty_percentages_fail(self):
        with self.assertRaises(ValueError):d.describe([0.,1.,2.])
        with self.assertRaises(ValueError):d.nested_manifests([dict(condition_id='a',model='m',family_group='x'),dict(condition_id='b',model='m',family_group='y')])

if __name__=='__main__':unittest.main()
