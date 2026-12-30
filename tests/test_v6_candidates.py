import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from energy_benchmark.models.v6_candidates import predict_candidate,sha


class FrozenCandidateTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.base=Path(self.temp.name)
        state=dict(candidate=dict(id='fixture',method='physics_proxy'),columns=['ln_total_macs','ln_amortized_proxy_bytes','inverse_batch'],
            raw_min=[math.log(100),math.log(100),.25],raw_max=[math.log(400),math.log(400),1],
            physics=dict(medians=[100,100],shape='sum',rate=1,inverse_overhead=True,coefficients=[1,2,3]))
        p=self.base/'state.json';p.write_text(json.dumps(state))
        self.index=dict(version='fixture-only',runtime_code_hashes={},feature_rule='fixture-rule',primary_procedures={'intel':'nested_physics_proxy'},
            variants={'physics':'nested_physics_proxy','v5':'nested_v5_procedure'},targets=['pipeline_ms_per_image'],allowed_batches={'intel':[1,2,4]},
            models=[dict(dataset='intel',target='pipeline_ms_per_image',procedure='nested_physics_proxy',path='state.json',sha256=sha(p))])
        self.save_index()
        self.row=dict(rule_version='fixture-rule',features=dict(batch_size=4,ln_total_macs=math.log(200),ln_amortized_proxy_bytes=math.log(300),inverse_batch=.25))

    def save_index(self):(self.base/'bundle.json').write_text(json.dumps(self.index))
    def call(self,row=None,**kwargs):return predict_candidate(self.base,'intel','pipeline_ms_per_image',row or self.row,**kwargs)

    def test_explicit_physics_prediction_and_metadata(self):
        p=self.call();self.assertAlmostEqual(p['predicted_ms_per_image'],11.75)
        self.assertEqual(p['unit'],'ms/image');self.assertEqual(p['range_violations'],[])
        self.assertEqual(p['status'],'exploratory_candidate_not_prospectively_validated')

    def test_invalid_batch_is_rejected(self):
        for b in (8,True,4.):
            row=copy.deepcopy(self.row);row['features']['batch_size']=b
            with self.assertRaisesRegex(ValueError,'Batch outside'):self.call(row)

    def test_missing_nonfinite_features_are_rejected(self):
        for val in (None,float('nan'),float('inf')):
            row=copy.deepcopy(self.row);row['features']['ln_total_macs']=val
            with self.assertRaisesRegex(ValueError,'static feature'):self.call(row)

    def test_wrong_rule_and_unavailable_reference(self):
        row=dict(self.row,rule_version='wrong')
        with self.assertRaisesRegex(ValueError,'rule differs'):self.call(row)
        with self.assertRaisesRegex(ValueError,'reference is unavailable'):self.call(variant='v5')

    def test_altered_state_is_rejected(self):
        (self.base/'state.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'model content differs'):self.call()

    def test_runtime_code_change_is_rejected(self):
        p=self.base/'runtime.py';p.write_text('original');self.index['runtime_code_hashes']={str(p):sha(p)};self.save_index();p.write_text('changed')
        with self.assertRaisesRegex(ValueError,'Runtime code differs'):self.call()

    def test_range_extrapolation_is_reported_without_clipping(self):
        row=copy.deepcopy(self.row);row['features']['ln_total_macs']=math.log(800)
        p=self.call(row);self.assertIn('ln_total_macs',p['range_violations']);self.assertGreater(p['predicted_ms_per_image'],11.75)


if __name__=='__main__':unittest.main()
