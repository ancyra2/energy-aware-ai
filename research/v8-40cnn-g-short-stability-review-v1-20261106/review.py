"""Offline descriptive review of all 72 audited bridge/path-diagnostic records."""
from pathlib import Path
from collections import Counter
import csv, hashlib, json, math, statistics as st

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
VERSION = HERE.name
OUT = ROOT / 'artifacts/analysis' / VERSION
INPUTS = [ROOT / 'artifacts/analysis' / v for v in (
    'v8-40cnn-g-short-bridge-review-v1-20261106',
    'v8-40cnn-g-short-source-parity-v1-20261106')]

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(x, message):
    if not x: raise ValueError(message)
def save(p, x):
    with p.open('x') as f: json.dump(x, f, indent=2, allow_nan=False); f.write('\n')
def stats(xs):
    require(bool(xs) and all(math.isfinite(x) for x in xs), 'Missing/nonfinite observations')
    mean = st.mean(xs)
    return dict(n=len(xs), mean=mean, min=min(xs), max=max(xs), median=st.median(xs),
                sample_cv_percent=100*st.stdev(xs)/mean if len(xs)>1 and mean else None)

def integral(points, lo, hi):
    """Independent segment-antiderivative replay; no shift or extrapolation."""
    require(len(points)>1 and all(a[0]<b[0] for a,b in zip(points, points[1:])), 'Unordered/insufficient samples')
    require(points[0][0]<=lo<hi<=points[-1][0], 'Unbracketed window')
    total=0.0
    for (x,p),(y,q) in zip(points,points[1:]):
        a,b=max(x,lo),min(y,hi)
        if a<b:
            slope=(q-p)/(y-x)
            total += p*(b-a)+slope*((b-x)**2-(a-x)**2)/2
    return total/1e9

def main():
    require(not OUT.exists(), 'Preserve existing review; use another version')
    files={}; records=[]; folders=set()
    for directory, name in zip(INPUTS, ['review.json','audit.json'],strict=True):
        seal=read(directory/'seal.json')
        for rel,digest in seal['files'].items():
            path=(ROOT/rel).resolve()
            require(path.is_relative_to(ROOT) and sha(path)==digest, 'Changed sealed evidence: '+rel)
            files[rel]=digest
        files[str((directory/'seal.json').relative_to(ROOT))]=sha(directory/'seal.json')
        for source in read(directory/name)['runs']:
            folder=ROOT/source['folder']; require(str(folder) not in folders,'Duplicate evidence'); folders.add(str(folder))
            def load(path):
                files[str(path.relative_to(ROOT))]=sha(path); return read(path)
            o=load(folder/'outcome.json'); obs=load(folder/'observer.json'); calls=load(folder/'api-calls.json')['calls']
            raw=load(Path(o['inference_json'])); e=o['energy']; lo,hi=o['pipeline_anchors_ns']
            require(len([c for c in calls if c['api']=='nvmlDeviceGetTotalEnergyConsumption'])==2,'Extra energy query')
            require(not obs['interval_energy_queries'] and obs['completed'] and obs['failure'] is None,'Incomplete/changed observer')
            require((e['end']['energy_mj']-e['start']['energy_mj'])/1000==source['energy_j'],'Counter arithmetic differs')
            points=[]; phases={'before':[], 'pipeline':[], 'tail':[]}; telemetry={}
            for row in obs['rows']:
                for key,f in row['fields'].items():
                    mid=(f['before_ns']+f['after_ns'])/2
                    if lo<=mid<=hi: telemetry.setdefault(key,[]).append(f['value'])
                f=row['fields']['power_mw']; mid=(f['before_ns']+f['after_ns'])/2
                if f['value'] is not None:
                    require(type(f['value']) in (int,float) and math.isfinite(f['value']) and f['value']>=0,'Invalid nominal power')
                    watts=f['value']/1000; points.append((mid,watts))
                    phases['before' if mid<lo else 'pipeline' if mid<=hi else 'tail'].append(watts)
            value=integral(points,lo,hi)
            require(math.isclose(value,source['power_integral']['energy_j'],rel_tol=1e-12,abs_tol=1e-9),'Independent integral mismatch')
            boundary=source['before']; gpu=boundary['gpu_rows']; temperatures=[v for v in telemetry.get('temperature_c',[]) if v is not None]
            cohort=source.get('arm', 'archived_historical_G' if source['cohort']=='historical_G' else 'expansion_bridge')
            records.append(dict(cohort=cohort,model=source['model'],batch_size=source['batch_size'],repeat_index=source['repeat_index'],
                folder=source['folder'],started_at_utc=source['started_at_utc'],energy_j=e['energy_j'],j_per_image=e['energy_j']/300,
                pipeline_s=(hi-lo)/1e9,forward_s=raw['statistics']['summed_inference_duration_s'],nominal_power_integral_j=value,
                counter_over_nominal_integral=e['energy_j']/value,boundary_extra_percent=100*e['boundary_gap_upper_bound_s']/((hi-lo)/1e9),
                before_pstate=gpu[0].get('pstate') if len(gpu)==1 else None,before_compute_apps=len(boundary['compute_app_rows']),
                before_power_w=st.mean(phases['before']) if phases['before'] else None,
                pipeline_power_w=st.mean(phases['pipeline']) if phases['pipeline'] else None,
                tail_power_w=st.mean(phases['tail']) if phases['tail'] else None,
                pipeline_power_observations=len(phases['pipeline']),temperature_c_min=min(temperatures) if temperatures else None,
                temperature_c_max=max(temperatures) if temperatures else None,
                pipeline_pstates=dict(Counter(str(v) for v in telemetry.get('pstate',[]))),
                power_limit_null_count=sum(v is None for v in telemetry.get('power_limit_mw',[])),
                pipeline_sm_clock_mhz=stats([v for v in telemetry.get('sm_clock_mhz',[]) if v is not None]),
                counter_start=e['start'],counter_end=e['end']))
    require(len(records)==72,'All 72 records required')
    groups=[]
    for key in sorted({(r['cohort'],r['model'],r['batch_size']) for r in records}):
        rows=[r for r in records if (r['cohort'],r['model'],r['batch_size'])==key]
        require(len(rows)==3 and {r['repeat_index'] for r in rows}=={1,2,3},'Missing/duplicate repeats')
        groups.append(dict(cohort=key[0],model=key[1],batch_size=key[2],
            **{field:stats([r[field] for r in rows]) for field in ['j_per_image','pipeline_s','forward_s','nominal_power_integral_j','counter_over_nominal_integral','boundary_extra_percent']}))
    chronology=[]; ordered=sorted(records,key=lambda r:r['counter_start']['read_before_ns'])
    for a,b in zip(ordered,ordered[1:]):
        dt=(b['counter_start']['read_before_ns']-a['counter_end']['read_after_ns'])/1e9
        require(dt>0,'Overlapping windows/clock discontinuity')
        same=(a['counter_end']['device_uuid'],a['counter_end']['driver_version'])==(b['counter_start']['device_uuid'],b['counter_start']['driver_version'])
        chronology.append(dict(previous_folder=a['folder'],next_folder=b['folder'],same_device_driver=same,
            endpoint_gap_s=dt,counter_delta_mj=b['counter_start']['energy_mj']-a['counter_end']['energy_mj'],
            counter_decrease=b['counter_start']['energy_mj']<a['counter_end']['energy_mj'],
            interpretation='Unmeasured inter-worker interval includes model loading/warmup/idle; never an idle-energy or measured-work label. Absolute clocks alone do not prove boot continuity.'))
    summary=dict(version=VERSION,status='saved_data_review_only',runs=72,groups=24,
        pipeline_s_range=[min(r['pipeline_s'] for r in records),max(r['pipeline_s'] for r in records)],
        energy_group_cv_percent_range=[min(g['j_per_image']['sample_cv_percent'] for g in groups),max(g['j_per_image']['sample_cv_percent'] for g in groups)],
        time_group_cv_percent_range=[min(g['pipeline_s']['sample_cv_percent'] for g in groups),max(g['pipeline_s']['sample_cv_percent'] for g in groups)],
        counter_over_integral_range=[min(r['counter_over_nominal_integral'] for r in records),max(r['counter_over_nominal_integral'] for r in records)],
        endpoint_gap_percent_max=max(r['boundary_extra_percent'] for r in records),
        inter_run_counter_decreases=sum(r['counter_decrease'] for r in chronology),
        missing_energy_interval_observations=True,physical_validation=False,new_workloads=0,model_fits=0,
        main_accepted=False,conclusion='Timing is much more repeatable than energy in several short cells. Current records cannot identify counter update cadence/lag because they deliberately have only two energy reads. Longer fixed-work comparisons are a distinct diagnostic, not correction of the original SHORT target.')
    trigger=ROOT/'artifacts/analysis/v8-40cnn-expansion-v1-20261106/preparation/receipts/g_short-bridge.json'
    require(read(trigger)['status']=='review_required','Bridge cannot be waived')
    require(not (trigger.parents[1]/'claims/g_short-main.json').exists(),'Main must remain unstarted')
    files[str(trigger.relative_to(ROOT))]=sha(trigger)
    OUT.mkdir(parents=True); save(OUT/'summary.json',summary);save(OUT/'groups.json',groups);save(OUT/'runs.json',records);save(OUT/'chronology.json',chronology)
    flat=[{k:g[k] for k in ['cohort','model','batch_size']}|{field+'_'+stat:g[field][stat] for field in ['j_per_image','pipeline_s','forward_s','nominal_power_integral_j','counter_over_nominal_integral','boundary_extra_percent'] for stat in ['mean','sample_cv_percent','min','max']} for g in groups]
    with (OUT/'groups.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    lines=['# G SHORT stability review — saved data only','','All72 audited records retained:18 archived historical G,18 expansion bridge,36 current source-path diagnostic. Cohorts stay separate; no pooled label, correction, exclusion or model fit. Each cohort/condition retains three independent process repeats.','','| Cohort | Model | Batch | Mean pipeline seconds | Energy CV % | Time CV % | Median counter / nominal power integral |','| --- | --- | --- | --- | --- | --- | --- |']
    for g in groups: lines.append(f"| {g['cohort']} | {g['model']} | {g['batch_size']} | {g['pipeline_s']['mean']:.4f} | {g['j_per_image']['sample_cv_percent']:.2f} | {g['pipeline_s']['sample_cv_percent']:.2f} | {g['counter_over_nominal_integral']['median']:.3f} |")
    lines+=['',summary['conclusion'],'',f"Pipeline windows range{summary['pipeline_s_range']}; maximum recorded external endpoint-envelope gap is{summary['endpoint_gap_percent_max']:.3f}% of pipeline time. This is an API envelope diagnostic, not a bound on internal latency or physical power. Counter/integral ratios range{summary['counter_over_integral_range']}; the integral is independently replayed without extrapolation/shift and is not an independently calibrated reference.",'',f"Chronology records{summary['inter_run_counter_decreases']} endpoint-counter decreases between sorted saved windows. Preserve those as continuity warnings rather than modifying arithmetic or inferring a mechanism. Gaps contain unmeasured model loading, warm-up and idle; they are not idle-energy observations. Boundary processes, clocks, temperatures, Pstates, null unsupported power limits and before/pipeline/tail nominal power remain in runs.json. Boundary-only observations cannot establish absence of all external activity.",'','The existing confirmed NVML source/window qualifications and prior G-versus-F query-isolation findings remain. Do not reintroduce interval energy polling to estimate cadence: it was previously associated with a roughly twofold regime in that separate context. A duration-only diagnostic can check whether per-image counter labels and their repeat variability depend on fixed work length with unchanged G instrumentation. It cannot prove a sensor mechanism or retroactively validate old data. Long windows also change sustained workload/thermal state; any effect is not uniquely counter lag. Main and independent holdouts remain blocked/excluded.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    for p in HERE.glob('*'):
        if p.is_file(): files[str(p.relative_to(ROOT))]=sha(p)
    for p in OUT.iterdir():files[str(p.relative_to(ROOT))]=sha(p)
    save(OUT/'seal.json',dict(version=VERSION,files=files));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
