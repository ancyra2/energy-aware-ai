"""Pure model-output interval accounting; no sensors, processes or hardware claims."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal


@dataclass(frozen=True)
class PowerEstimate:
    """Normalized estimator observation, not a hardware power measurement."""
    timestamp_ns: int
    estimated_power_w: float


@dataclass(frozen=True)
class EstimatorSource:
    name: str
    version: str
    binary_sha256: str
    raw_artifact_sha256: str
    model_id: str
    signal: str
    calibration_scope: str = 'unknown'

    def __post_init__(self):
        for name in ('name', 'version', 'model_id', 'signal', 'calibration_scope'):
            if not isinstance(getattr(self,name),str) or not getattr(self,name).strip():
                raise ValueError(f'{name} must be nonempty')
        for name in ('binary_sha256','raw_artifact_sha256'):
            value=getattr(self,name)
            if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError(f'{name} must be a lowercase SHA-256 digest')


@dataclass(frozen=True)
class EstimateWindow:
    start_ns: int
    end_ns: int
    measured_images: int
    measured_batches: int
    clock_id: str
    alignment_status: Literal['mapped', 'approximate', 'unavailable']
    alignment_assumption: str
    timing_uncertainty_s: float | None

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.start_ns,self.end_ns)) or self.end_ns<=self.start_ns:
            raise ValueError('window must have increasing nonnegative integer timestamps')
        if any(type(v) is not int or v<=0 for v in (self.measured_images,self.measured_batches)):
            raise ValueError('actual measured image/batch counts must be positive integers')
        if self.measured_batches>self.measured_images:
            raise ValueError('batch count cannot exceed image count')
        if any(not isinstance(v,str) or not v.strip() for v in (self.clock_id,self.alignment_assumption)):
            raise ValueError('clock identity and alignment assumption are required')
        if self.alignment_status not in ('mapped','approximate','unavailable'):
            raise ValueError('invalid alignment status')
        if self.timing_uncertainty_s is not None and (
            type(self.timing_uncertainty_s) not in (int,float) or
            not math.isfinite(self.timing_uncertainty_s) or self.timing_uncertainty_s<0):
            raise ValueError('timing uncertainty must be finite and nonnegative, or null')


@dataclass(frozen=True)
class EstimationPolicy:
    max_sample_gap_s: float
    allow_approximate_alignment: bool = False
    timing_mode: str = 'strict'

    def __post_init__(self):
        if self.timing_mode not in ('strict','nominal_write_time'):
            raise ValueError('unknown timing mode')
        if self.timing_mode == 'nominal_write_time' and not self.allow_approximate_alignment:
            raise ValueError('nominal timing requires explicit approximate alignment')
        if type(self.max_sample_gap_s) not in (int,float) or not math.isfinite(self.max_sample_gap_s) or self.max_sample_gap_s<=0:
            raise ValueError('maximum sample gap must be positive and finite')
        if type(self.allow_approximate_alignment) is not bool:
            raise ValueError('allow_approximate_alignment must be boolean')


def estimate_interval(samples: list[PowerEstimate], *, run_id: str, source: EstimatorSource,
                      sample_clock_id: str, window: EstimateWindow,
                      policy: EstimationPolicy) -> dict:
    """Integrate piecewise-linear model output, clipping to the requested interval.

    Never extrapolate, reorder, deduplicate, infer a time mapping, or substitute a
    constant Watt value. Counts refer to actual images, including repeated ones.
    Timing qualification is caller-supplied provenance, not physical validation.
    """
    if not isinstance(run_id,str) or not run_id.strip():
        raise ValueError('run_id must link the estimate to its inference run')
    result={'run_id':run_id,'schema_version':'1.1' if policy.timing_mode=='nominal_write_time' else '1.0','result_type':'model_energy_estimate',
        'status':'unavailable','reason':None,'source_kind':'model_estimate',
        'source':asdict(source),'local_physical_validation':False,
        'domain':'estimator_output; physical calibration scope not established locally',
        'window':asdict(window),'sample_clock_id':sample_clock_id,'policy':asdict(policy),
        'method':'piecewise_linear_trapezoid_v1','boundary':'real_image_pipeline_wall',
        'quality':{'input_sample_count':len(samples),'used_segment_count':0,
                   'covered_duration_s':0.0,'maximum_used_gap_s':None},
        'metrics':{'estimated_total_energy_j':None,'estimated_energy_per_image_j':None,
                   'estimated_energy_per_batch_j':None,'estimated_average_power_w':None},
        'notes':['These are integrated software estimates, not measured whole-device energy.',
                 'Pipeline scope includes preparation, transfer and forward; no forward-only attribution.',
                 'No idle subtraction, observer-overhead correction or overlapping-domain summation.',
                 'Timing uncertainty is not a power/energy accuracy confidence interval.',
                 'Estimator-generated labels cannot independently validate physical energy prediction.']}
    def unavailable(reason):
        result['reason']=reason
        return result
    if sample_clock_id!=window.clock_id:
        return unavailable('sample and window clock identities differ')
    if window.alignment_status=='unavailable':
        return unavailable('source-to-window time mapping unavailable')
    if window.alignment_status=='approximate' and not policy.allow_approximate_alignment:
        return unavailable('approximate alignment requires explicit policy opt-in')
    if window.timing_uncertainty_s is None and policy.timing_mode=='strict':
        return unavailable('timing uncertainty has not been characterized')
    if len(samples)<2:
        return unavailable('at least two bracketing observations required')
    for i,sample in enumerate(samples):
        if type(sample.timestamp_ns) is not int or sample.timestamp_ns<0:
            return unavailable('invalid sample timestamp')
        power=sample.estimated_power_w
        if type(power) not in (int,float) or not math.isfinite(power) or power<0:
            return unavailable('missing, negative or nonfinite power estimate')
        if i and sample.timestamp_ns<=samples[i-1].timestamp_ns:
            return unavailable('timestamps must increase strictly; duplicates are not repaired')
    if samples[0].timestamp_ns>window.start_ns or samples[-1].timestamp_ns<window.end_ns:
        return unavailable('observations do not bracket the complete window; no extrapolation')
    segments=[]
    for left,right in zip(samples,samples[1:]):
        start=max(left.timestamp_ns,window.start_ns)
        end=min(right.timestamp_ns,window.end_ns)
        if end<=start:
            continue
        gap_ns=right.timestamp_ns-left.timestamp_ns
        if gap_ns/1e9>policy.max_sample_gap_s:
            return unavailable('sample gap exceeds configured policy inside window')
        fraction_start=(start-left.timestamp_ns)/gap_ns
        fraction_end=(end-left.timestamp_ns)/gap_ns
        p0=left.estimated_power_w*(1-fraction_start)+right.estimated_power_w*fraction_start
        p1=left.estimated_power_w*(1-fraction_end)+right.estimated_power_w*fraction_end
        area=(p0/2+p1/2)*((end-start)/1e9)
        segments.append((area,end-start,gap_ns/1e9))
    try:
        total=math.fsum(s[0] for s in segments)
    except OverflowError:
        return unavailable('integration overflow')
    duration=(window.end_ns-window.start_ns)/1e9
    average=total/duration
    if not math.isfinite(total) or not math.isfinite(average):
        return unavailable('integration produced nonfinite output')
    result.update(status='estimated_under_assumptions' if policy.timing_mode=='nominal_write_time' else 'estimated',reason=None)
    if policy.timing_mode=='nominal_write_time':
        result['notes'].append('Nominal write-time reconstruction only; total timing error is unbounded/unknown when null, not validated or negligible.')
    result['quality'].update(used_segment_count=len(segments),
        covered_duration_s=sum(s[1] for s in segments)/1e9,maximum_used_gap_s=max(s[2] for s in segments))
    result['metrics'].update(estimated_total_energy_j=total,
        estimated_energy_per_image_j=total/window.measured_images,
        estimated_energy_per_batch_j=total/window.measured_batches,estimated_average_power_w=average)
    return result


def load_policy(path) -> EstimationPolicy:
    """Read only the explicit numerical policy; no collector is enabled."""
    from pathlib import Path
    import yaml
    values=yaml.safe_load(Path(path).read_text())
    if not isinstance(values,dict) or set(values) not in ({'max_sample_gap_s','allow_approximate_alignment'}, {'max_sample_gap_s','allow_approximate_alignment','timing_mode'}):
        raise ValueError('Estimation YAML must contain exactly the two documented policy keys')
    return EstimationPolicy(**values)
