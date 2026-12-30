"""Synthetic arithmetic fixtures only. Values are not Pi measurements or estimates."""
from dataclasses import replace
import csv
import json
from pathlib import Path
import tempfile
import unittest

from energy_benchmark.measurement.estimation import (
    PowerEstimate, EstimatorSource, EstimateWindow, EstimationPolicy, estimate_interval)
from energy_benchmark.results.estimation import write_estimate


class EnergyEstimationTests(unittest.TestCase):
    def setUp(self):
        self.source=EstimatorSource('synthetic-fixture','test','a'*64,'b'*64,'fixture','synthetic watts')
        self.window=EstimateWindow(0,2000000000,4,2,'fixture-clock','mapped','Synthetic shared clock',0)
        self.policy=EstimationPolicy(2)
        self.samples=[PowerEstimate(0,2),PowerEstimate(1000000000,2),PowerEstimate(2000000000,2)]

    def estimate(self, samples=None, window=None, policy=None):
        return estimate_interval(self.samples if samples is None else samples, run_id='fixture-run',
                                 source=self.source,sample_clock_id='fixture-clock',
                                 window=window or self.window,policy=policy or self.policy)

    def test_constant_signal_and_actual_denominators(self):
        d=self.estimate()
        self.assertEqual(d['status'],'estimated')
        self.assertEqual(d['metrics'],{'estimated_total_energy_j':4,'estimated_energy_per_image_j':1,
            'estimated_energy_per_batch_j':2,'estimated_average_power_w':2})
        self.assertFalse(d['local_physical_validation'])

    def test_linear_signal_clips_boundaries(self):
        d=self.estimate([PowerEstimate(0,0),PowerEstimate(2000000000,4)],
                        replace(self.window,start_ns=500000000,end_ns=1500000000))
        self.assertEqual(d['metrics']['estimated_total_energy_j'],2)
        self.assertEqual(d['quality']['covered_duration_s'],1)

    def test_nonuniform_sampling_uses_actual_durations(self):
        d=self.estimate([PowerEstimate(0,1),PowerEstimate(500000000,3),PowerEstimate(2000000000,3)])
        self.assertEqual(d['metrics']['estimated_total_energy_j'],5.5)

    def test_missing_brackets_no_extrapolation(self):
        for samples in ([],self.samples[:1],self.samples[:-1],self.samples[1:]):
            d=self.estimate(samples)
            self.assertEqual(d['status'],'unavailable')
            self.assertTrue(all(v is None for v in d['metrics'].values()))

    def test_missing_power_is_not_zero(self):
        for power in (None,-1,float('nan'),float('inf'),True):
            with self.subTest(power=power):
                d=self.estimate([PowerEstimate(0,power),PowerEstimate(2000000000,2)])
                self.assertEqual(d['status'],'unavailable')

    def test_zero_is_allowed_when_explicitly_supplied(self):
        d=self.estimate([PowerEstimate(0,0),PowerEstimate(2000000000,0)])
        self.assertEqual(d['metrics']['estimated_total_energy_j'],0)
        self.assertEqual(d['status'],'estimated')

    def test_duplicate_or_reversed_timestamps_rejected(self):
        for samples in ([self.samples[0],self.samples[0],self.samples[-1]],self.samples[::-1]):
            self.assertEqual(self.estimate(samples)['status'],'unavailable')

    def test_gap_rejection(self):
        d=self.estimate([self.samples[0],self.samples[-1]],policy=EstimationPolicy(1))
        self.assertIn('gap',d['reason'])
        self.assertIsNone(d['metrics']['estimated_total_energy_j'])

    def test_approximation_requires_explicit_opt_in(self):
        window=replace(self.window,alignment_status='approximate',timing_uncertainty_s=1)
        self.assertEqual(self.estimate(window=window)['status'],'unavailable')
        d=self.estimate(window=window,policy=EstimationPolicy(2,True))
        self.assertEqual(d['status'],'estimated')
        self.assertEqual(d['window']['timing_uncertainty_s'],1)

    def test_unknown_alignment_or_uncertainty_unavailable(self):
        for window in (replace(self.window,alignment_status='unavailable'),replace(self.window,timing_uncertainty_s=None)):
            self.assertEqual(self.estimate(window=window)['status'],'unavailable')

    def test_mixed_clock_rejected(self):
        d=self.estimate(window=replace(self.window,clock_id='different'))
        self.assertEqual(d['status'],'unavailable')

    def test_invalid_parameters(self):
        for changes in ({'measured_images':0},{'measured_batches':5},{'end_ns':0},{'start_ns':True},
                        {'timing_uncertainty_s':float('nan')},{'alignment_status':'guessed'}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                replace(self.window,**changes)
        for value in (0,-1,float('inf'),True):
            with self.assertRaises(ValueError):EstimationPolicy(value)
        with self.assertRaises(ValueError):replace(self.source,binary_sha256='unknown')

    def test_json_csv_serialization_and_unique_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            d=self.estimate()
            first,flat=write_estimate(d,directory)
            second,_=write_estimate(d,directory)
            self.assertNotEqual(first,second)
            self.assertEqual(json.loads(first.read_text()),d)
            with flat.open() as stream:row=next(csv.DictReader(stream))
            self.assertEqual(row['source_kind'],'model_estimate')
            self.assertEqual(row['run_id'],'fixture-run')
            self.assertEqual(float(row['estimated_energy_per_image_j']),1)
            unavailable=self.estimate([])
            p,c=write_estimate(unavailable,directory)
            self.assertIsNone(json.loads(p.read_text())['metrics']['estimated_total_energy_j'])
            with c.open() as stream:self.assertEqual(next(csv.DictReader(stream))['estimated_total_energy_j'],'')

    def test_yaml_policy_is_explicit_and_strict(self):
        from energy_benchmark.measurement.estimation import load_policy
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'policy.yaml'
            p.write_text('max_sample_gap_s: 2\nallow_approximate_alignment: false\n')
            self.assertFalse(load_policy(p).allow_approximate_alignment)
            p.write_text('max_sample_gap_s: 2\nallow_approximate_alignment: false\ntypo: true\n')
            with self.assertRaises(ValueError):load_policy(p)

    def test_nominal_mode_keeps_unknown_uncertainty_explicit(self):
        window=replace(self.window,alignment_status='approximate',timing_uncertainty_s=None)
        d=self.estimate(window=window,policy=EstimationPolicy(2,True,'nominal_write_time'))
        self.assertEqual(d['schema_version'],'1.1')
        self.assertEqual(d['status'],'estimated_under_assumptions')
        self.assertIsNone(d['window']['timing_uncertainty_s'])
        self.assertEqual(d['metrics']['estimated_total_energy_j'],4)
        self.assertEqual(self.estimate(window=window,policy=EstimationPolicy(2,True))['status'],'unavailable')
        with self.assertRaises(ValueError):EstimationPolicy(2,False,'nominal_write_time')
