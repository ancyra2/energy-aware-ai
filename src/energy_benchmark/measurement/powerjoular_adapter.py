"""Prospective PowerJoular 1.1.1 CSV adapter; no collection or historical backfill.

Write timestamps are approximate observation locations, not sampling boundaries.
Caller-supplied timing qualification is recorded, never inferred from a clean CSV.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import io
import math
from pathlib import Path
import time

from energy_benchmark.measurement.estimation import (
    EstimateWindow, EstimationPolicy, EstimatorSource, PowerEstimate, estimate_interval)
from energy_benchmark.measurement.observer import HEADER

PINNED_BINARY_SHA256 = 'd57fd5de6d729c1c17ca57ad8efed4daf6de391b90efca8c00735c05e11e0533'
EPOCH = datetime(1970,1,1,tzinfo=timezone.utc)


def utc_ns(value: str) -> int:
    stamp=datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError('UTC anchor must include timezone')
    delta=stamp.astimezone(timezone.utc)-EPOCH
    return ((delta.days*86400+delta.seconds)*1000000+delta.microseconds)*1000


def capture_anchor(*, clock_ns=time.perf_counter_ns,
                   utc_now=lambda: datetime.now(timezone.utc)) -> dict:
    """Capture outside inference wall timing; does not read any sensor."""
    before=clock_ns()
    wall=utc_now().isoformat()
    return {'clock':'perf_counter_ns','before_ns':before,'utc':wall,'after_ns':clock_ns()}


@dataclass(frozen=True)
class TimingQualification:
    """Explicit characterization, not an assertion of physical estimator accuracy."""
    total_uncertainty_s: float | None
    evidence: str | None

    def __post_init__(self):
        if self.total_uncertainty_s is not None:
            if type(self.total_uncertainty_s) not in (int,float) or not math.isfinite(self.total_uncertainty_s) or self.total_uncertainty_s<0:
                raise ValueError('timing uncertainty must be finite and nonnegative')
            if not isinstance(self.evidence,str) or not self.evidence.strip():
                raise ValueError('a characterized bound requires evidence')


def parse_cpu_power(data: bytes) -> list[PowerEstimate]:
    """Select CPU Power once; do not add Total Power or infer GPU availability."""
    text=data.decode('utf-8')
    if not text.endswith('\n'):
        raise ValueError('missing final newline or truncated CSV')
    rows=csv.reader(io.StringIO(text))
    if next(rows,None)!=HEADER:
        raise ValueError('CSV does not match pinned 1.1.1 system format')
    samples=[]
    for row in rows:
        if len(row)!=5:
            raise ValueError('malformed CSV row')
        stamp=datetime.strptime(row[0].strip(),'%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc)
        power=float(row[3])
        usage=float(row[1])
        if not math.isfinite(power) or power<0 or not math.isfinite(usage) or not 0<=usage<=1:
            raise ValueError('invalid CPU power/utilization reading')
        sample=PowerEstimate(utc_ns(stamp.isoformat()),power)
        if samples and sample.timestamp_ns<=samples[-1].timestamp_ns:
            raise ValueError('duplicate or backwards CSV timestamps')
        samples.append(sample)
    return samples


def map_window(run: dict, *, max_clock_disagreement_s: float) -> tuple[int,int,dict]:
    """Translate endpoints using two clock anchors; do not assume clock equality."""
    if type(max_clock_disagreement_s) not in (int,float) or not math.isfinite(max_clock_disagreement_s) or max_clock_disagreement_s<0:
        raise ValueError('clock disagreement limit must be finite and nonnegative')
    start,end=run['window_start_ns'],run['window_end_ns']
    if any(type(v) is not int or v<0 for v in (start,end)) or end<=start:
        raise ValueError('invalid inference clock interval')
    anchors=[]
    for key in ('start_anchor','end_anchor'):
        anchor=run[key]
        lo,hi=anchor['before_ns'],anchor['after_ns']
        if anchor['clock']!='perf_counter_ns' or any(type(v) is not int or v<0 for v in (lo,hi)) or hi<lo:
            raise ValueError('invalid perf_counter anchor')
        anchors.append((lo,hi,utc_ns(anchor['utc'])))
    first,last=anchors
    if first[1]>start or last[0]<end:
        raise ValueError('anchors must bracket the inference interval')
    offsets=[wall-(lo+hi)//2 for lo,hi,wall in anchors]
    disagreement=abs(offsets[1]-offsets[0])/1e9
    start_utc=start+offsets[0]
    end_utc=end+offsets[1]
    if start_utc<0 or end_utc<=start_utc:
        raise ValueError('mapped wall-clock interval is invalid')
    return start_utc,end_utc,{
        'clock_offset_disagreement_s':disagreement,
        'max_clock_disagreement_s':max_clock_disagreement_s,
        'clock_check_passed':disagreement<=max_clock_disagreement_s,
        'max_anchor_half_width_s':max((hi-lo)/2e9 for lo,hi,_ in anchors),
        'csv_timestamp_resolution_s':1.0,
        'internal_sample_boundaries_available':False,
        'source_write_delay_verified_by_adapter':False,
        'runner_duration_s':(end-start)/1e9,
        'mapped_duration_s':(end_utc-start_utc)/1e9,
        'note':'No observed clock-offset disagreement does not prove absence of intervening wall-clock changes.'}


def adapt_estimate(csv_path: Path, *, run: dict, observer: dict,
                   policy: EstimationPolicy, timing: TimingQualification,
                   max_clock_disagreement_s: float) -> dict:
    """Adapt only a future explicitly opted-in estimation run.

    Old observer_pilot_attempt records lack this contract and are rejected. Caller
    errors raise; source failures return null metrics and a diagnostic reason.
    """
    if run.get('result_type')!='prospective_model_energy_window' or run.get('schema_version')!='1.0':
        raise ValueError('requires prospective estimation contract; historical pilots are not backfilled')
    if run.get('estimation_requested') is not True:
        raise ValueError('energy estimation must be explicitly requested before collection')
    if not run.get('run_id') or observer.get('run_id')!=run['run_id']:
        raise ValueError('observer/inference run identity mismatch')
    start,end,alignment=map_window(run,max_clock_disagreement_s=max_clock_disagreement_s)
    source=EstimatorSource('PowerJoular','1.1.1',observer['binary_sha256'],observer['raw_csv_sha256'],
                           'rbp5b1.0-64','CPU Power','unknown')
    window=EstimateWindow(start,end,run['measured_images'],run['measured_batches'],'UTC_epoch_ns',
        'approximate','Piecewise-linear estimator output located at UTC CSV write timestamps; not internal sampling boundaries.',
        timing.total_uncertainty_s)
    def finish(samples,reason=None):
        result=estimate_interval(samples,run_id=run['run_id'],source=source,
                                 sample_clock_id='UTC_epoch_ns',window=window,policy=policy)
        result['adapter']={'name':'powerjoular_csv_1.1.1_v1','alignment':alignment,
                           'timing_qualification':asdict(timing),
                           'run_contract':run,'observer_contract':observer}
        if reason:
            result.update(status='unavailable',reason=reason)
            result['metrics']={k:None for k in result['metrics']}
        return result
    if run.get('status')!='completed' or observer.get('status')!='completed':
        return finish([],'inference or observer did not complete')
    if observer.get('version')!='1.1.1' or source.binary_sha256!=PINNED_BINARY_SHA256 or observer.get('model_id')!='rbp5b1.0-64':
        return finish([],'observer does not match pinned Pi 5 source')
    if observer.get('timezone')!='UTC':
        return finish([],'CSV timezone is not confirmed UTC')
    if not alignment['clock_check_passed']:
        return finish([],'clock-offset disagreement exceeds configured limit')
    # One-second timestamp quantization and anchor widths are known components,
    # not a full bound on source write delay or preceding utilization intervals.
    known_component=1.0+alignment['max_anchor_half_width_s']+alignment['clock_offset_disagreement_s']
    if timing.total_uncertainty_s is not None and timing.total_uncertainty_s<known_component:
        return finish([],'supplied uncertainty is below conservative known timing components')
    try:
        data=csv_path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=source.raw_artifact_sha256:
            return finish([],'raw CSV hash mismatch')
        samples=parse_cpu_power(data)
    except (OSError,ValueError,UnicodeError) as error:
        return finish([],f'CSV unavailable: {error}')
    return finish(samples)
