"""Synthetic CSV and clock fixtures, never hardware observations."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import tempfile
import unittest

from energy_benchmark.measurement.estimation import EstimationPolicy
from energy_benchmark.measurement.powerjoular_adapter import (
    PINNED_BINARY_SHA256, TimingQualification, adapt_estimate, capture_anchor, map_window)


class PowerJoularAdapterTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.path=Path(tmp.name)/'fixture.csv'
        self.data=('Date,CPU Utilization,Total Power,CPU Power,GPU Power\n'+''.join(
            f'2026-01-01 00:00:{i:02},0.5,99,2,97\n' for i in range(5))).encode()
        self.path.write_bytes(self.data)
        self.run={'schema_version':'1.0','result_type':'prospective_model_energy_window',
            'estimation_requested':True,'run_id':'synthetic-fixture','status':'completed',
            'window_start_ns':1000000000,'window_end_ns':3000000000,'measured_images':4,'measured_batches':2,
            'start_anchor':{'clock':'perf_counter_ns','before_ns':0,'after_ns':0,'utc':'2026-01-01T00:00:00+00:00'},
            'end_anchor':{'clock':'perf_counter_ns','before_ns':4000000000,'after_ns':4000000000,'utc':'2026-01-01T00:00:04+00:00'}}
        self.observer={'run_id':'synthetic-fixture','status':'completed','binary_sha256':PINNED_BINARY_SHA256,
            'raw_csv_sha256':hashlib.sha256(self.data).hexdigest(),'version':'1.1.1','model_id':'rbp5b1.0-64','timezone':'UTC'}

    def adapt(self,**changes):
        args=dict(run=self.run,observer=self.observer,policy=EstimationPolicy(2,True),
                  timing=TimingQualification(1.1,'Synthetic clock/latency fixture only'),max_clock_disagreement_s=.05)
        args.update(changes)
        return adapt_estimate(self.path,**args)

    def test_end_to_end_qualified_fixture_selects_cpu_once(self):
        result=self.adapt()
        self.assertEqual(result['status'],'estimated')
        self.assertEqual(result['metrics']['estimated_total_energy_j'],4)
        self.assertEqual(result['metrics']['estimated_energy_per_image_j'],1)
        self.assertEqual(result['source']['signal'],'CPU Power')
        self.assertEqual(result['window']['alignment_status'],'approximate')
        self.assertFalse(result['local_physical_validation'])

    def test_unknown_uncertainty_produces_null_not_guessed_bound(self):
        result=self.adapt(timing=TimingQualification(None,None))
        self.assertEqual(result['status'],'unavailable')
        self.assertTrue(all(x is None for x in result['metrics'].values()))

    def test_approximate_alignment_needs_opt_in(self):
        self.assertEqual(self.adapt(policy=EstimationPolicy(2))['status'],'unavailable')

    def test_clock_step_rejected(self):
        self.run['end_anchor']['utc']='2026-01-01T00:00:06+00:00'
        self.assertIn('clock-offset',self.adapt()['reason'])

    def test_hash_mismatch_rejected(self):
        self.path.write_bytes(self.data+b'changed')
        self.assertEqual(self.adapt()['reason'],'raw CSV hash mismatch')

    def test_historical_run_is_rejected(self):
        self.run['result_type']='observer_pilot_attempt'
        with self.assertRaisesRegex(ValueError,'historical'):self.adapt()

    def test_identity_and_opt_in_required(self):
        original=deepcopy(self.run)
        for change in ({'estimation_requested':False},{'run_id':'other'}):
            self.run={**original,**change}
            with self.assertRaises(ValueError):self.adapt()

    def test_aborted_unpinned_and_wrong_timezone_are_unavailable(self):
        for change in ({'status':'aborted'},{'version':'2'},{'binary_sha256':'f'*64},{'model_id':'other'},{'timezone':'local'}):
            with self.subTest(change=change):
                self.assertEqual(self.adapt(observer={**self.observer,**change})['status'],'unavailable')

    def test_timestamp_format_and_nonfinite_values_rejected(self):
        for data in (self.data.replace(b'CPU Utilization',b'CPU Usage'),self.data[:-1],
                     self.data.replace(b',2,',b',nan,'),self.data.replace(b'00:00:02',b'00:00:01')):
            self.path.write_bytes(data)
            result=self.adapt(observer={**self.observer,'raw_csv_sha256':hashlib.sha256(data).hexdigest()})
            self.assertEqual(result['status'],'unavailable')

    def test_claimed_bound_cannot_be_smaller_than_known_components(self):
        self.assertIn('known timing',self.adapt(timing=TimingQualification(.1,'fixture'))['reason'])
        with self.assertRaises(ValueError):TimingQualification(1,None)

    def test_anchor_capture_uses_same_clock_bracket(self):
        ticks=iter([10,20])
        a=capture_anchor(clock_ns=lambda:next(ticks),utc_now=lambda:datetime(2026,1,1,tzinfo=timezone.utc))
        self.assertEqual((a['before_ns'],a['after_ns']),(10,20))

    def test_invalid_anchors_rejected(self):
        original=deepcopy(self.run)
        for change in ({'after_ns':2000000000},{'clock':'monotonic'},{'utc':'2026-01-01T00:00:00'}):
            self.run=deepcopy(original);self.run['start_anchor'].update(change)
            with self.assertRaises(ValueError):map_window(self.run,max_clock_disagreement_s=.05)
