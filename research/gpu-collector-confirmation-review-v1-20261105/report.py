"""Independent saved-record confirmation review; no device or fit."""
import ast,csv,io,math,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
PREP=ROOT/'research/gpu-collector-confirmation-v1-20261105';sys.path.insert(0,str(PREP))
import isolation as m
A=ROOT/'artifacts/analysis/gpu-collector-confirmation-review-v1-20261105'

def independent_integral(rows,lo,hi):
    pts=[((f['before_ns']+f['after_ns'])/2/1e9,f['value']/1000) for row in rows if (f:=row['fields'].get('power_mw')) and f['value'] is not None]
    assert pts[0][0]<=lo/1e9<hi/1e9<=pts[-1][0];energy=0
    for (a,p),(b,q) in zip(pts,pts[1:]):
        assert b>a;l=max(a,lo/1e9);r=min(b,hi/1e9)
        if r>l:energy+=p*(r-l)+(q-p)/(b-a)*((r-a)**2-(l-a)**2)/2
    return energy

def main():
    plan=m.check();m.verify_protection();runs=m.read(A/'runs.json');contrasts=m.read(A/'contrasts.json');sources=m.read(A/'source-hashes.json');checks=Counter();additional=[]
    def load(p):
        p=Path(p);sources[str(p.relative_to(ROOT))]=m.sha(p);return m.read(p)
    summary=load(m.RESULTS/'confirmation-summary.json');claim=load(m.RESULTS/'confirmation-claim.json')
    assert summary['status']=='completed' and summary['completed_count']==6 and summary['not_attempted_count']==0
    assert summary['attempts']==[{'job':j['id'],'returncode':0} for j in plan['schedule']]
    assert [r['job'] for r in runs]==plan['schedule'];assert claim['plan_sha256']==m.sha(PREP/'plan.json')
    assert not (m.RESULTS/'extension-claim.json').exists();background=[]
    for r in runs:
        job=r['job'];folder=m.RESULTS/job['id'];rawout=load(folder/'outcome.json');jc=load(folder/'claim.json');raw=load(Path(rawout['inference_json']));m.validate_result(raw,plan)
        assert raw['runtime_metadata']['config']['warmup']==32 and raw['runtime_metadata']['config']['batch_size']==8
        assert raw['runtime_metadata']['torch_version']=='2.14.0+cu126' and raw['runtime_metadata']['cuda_version']=='12.6'
        assert raw['dataset']['completed_panel_cycles']==96 and len(raw['batches'])==1536
        for key,stat in [('forward_latency_ns','summed_inference_duration_s'),('preparation_ns','preparation_duration_s'),('transfer_ns','transfer_duration_s')]:
            assert math.isclose(sum(b[key] for b in raw['batches'])/1e9,rawout['statistics'][stat],abs_tol=1e-9)
        assert math.isclose(rawout['statistics']['mean_latency_ms'],rawout['statistics']['summed_inference_duration_s']*1000/1536,abs_tol=1e-9)
        assert math.isclose(rawout['energy']['energy_j_per_processed_image'],r['energy_j']/12288,abs_tol=1e-12)
        calls=load(folder/'api-calls.json')['calls'];eps=[c for c in calls if c['role']=='main_endpoint'];interval=[c for c in calls if c['role']=='interval_observer']
        assert len(eps)==2 and [c['raw_value'] for c in eps]==[r['raw_start']['energy_mj'],r['raw_end']['energy_mj']]
        assert all(c['native_thread_id']==jc['worker_pid'] for c in eps)
        assert all(c['native_thread_id']!=jc['worker_pid'] for c in interval)
        obs=load(folder/'observer.json') if job['arm']!='A' else None;rows=obs['rows'] if obs else []
        cursor=0
        for row in rows:
            assert list(row['fields'])==m.ARMS[job['arm']]
            for q in m.QUERIES:
                if q[0] not in m.ARMS[job['arm']]:continue
                field=row['fields'][q[0]];call=interval[cursor];cursor+=1
                assert call['api']==q[1] and call['scalar_arguments']==list(q[3])
                assert call['raw_value']==field['value']
                assert field['before_ns']<=call['before_ns']<=call['after_ns']<=field['after_ns']
                if field['reason']:assert field['reason'] in call['reason']
                else:assert call['reason'] is None
                checks['field_to_API_matches']+=1
        assert cursor==len(interval)
        if job['arm']=='G':assert not any(c['api']=='nvmlDeviceGetTotalEnergyConsumption' for c in interval)
        if job['arm']=='A':assert not rows and not interval
        lo,hi=r['pipeline_anchors_ns']
        assert all(not (c['before_ns']<ep['after_ns'] and ep['before_ns']<c['after_ns']) for ep in eps for c in interval)
        if r['power_api_integral']['energy_j'] is not None:
            energy=independent_integral(rows,lo,hi)
            assert math.isclose(energy,r['power_api_integral']['energy_j'],rel_tol=1e-9,abs_tol=1e-6)
            checks['independent_integrals']+=1
        for phase in ['before','after']:
            b=load(folder/f'boundary-{phase}.json');assert b['status']=='available'
            ps=[{k.strip():v.strip() for k,v in p.items()} for p in csv.DictReader(io.StringIO(b['commands'][1]['stdout']))]
            assert len(ps)==(0 if phase=='before' else 1)
            if ps:assert int(ps[0]['pid'])==jc['worker_pid']
            background.append({'job':job['id'],'phase':phase,'compute_processes':ps,'snapshot_only':True})
        checks['raw_runs']+=1;checks['forward_batches']+=1536;checks['main_endpoint_values']+=2
    for block in [1,2]:
        rs={r['job']['arm']:r for r in runs if r['job']['block']==block};g,f=rs['G'],rs['F']
        additional.append({'block':block,'F_over_G_energy_ratio':f['energy_j']/g['energy_j'],
             'F_over_G_quotient_ratio':f['counter_over_pipeline_quotient_j_per_s']/g['counter_over_pipeline_quotient_j_per_s'],
             'G_power_API_mean_w':g['power_api_integral']['energy_j']/g['pipeline_s'],'F_power_API_mean_w':f['power_api_integral']['energy_j']/f['pipeline_s']})
    m.save(A/'independent-verification.json',{'status':'passed','checks':dict(checks),'pinned_inputs':len(plan['input_hashes']),
              'protected_evidence_files':len(m.read(PREP/'protection-before.json')),'new_agent_GPU_runs':0,'V17_V6_V7_preserved':True})
    m.save(A/'additional-comparisons.json',additional);m.save(A/'background-process-snapshots.json',background);m.save(A/'review-source-hashes.json',sources)
    text='''# A–G–F collector confirmation: completed review

Date: 2026-11-05. The owner completed all six registered ConvNeXt Tiny batch-8 jobs in A–G–F / F–G–A order. This review performs saved-file analysis only. No additional GPU run, profiler, fitting, permission/clock change, historical correction or thesis update occurred. Immutable preparation documents describe the earlier unexecuted state; this separate report records later acquisition.

## Decision

**Removing only interval total-energy polling from the full collector eliminates the roughly doubled counter-energy regime in both repetitions of this registered setting, while fresh F controls reproduce it.** G is therefore a candidate lower-perturbation collector for this workload/context, not an independently calibrated energy method or proof of a driver/sensor mechanism. The two common main-thread endpoint reads are still present in all arms. Do not describe this as removal of all energy measurement.

## Complete saved results

| Block | Arm | Counter energy J | Pipeline s | Counter E/T J/s | Counter / power-API integral |
|---:|---|---:|---:|---:|---:|
'''
    for r in runs:
        ratio=f"{r['counter_to_power_integral_ratio']:.6f}" if r['counter_to_power_integral_ratio'] is not None else 'unavailable (no interval power)'
        text+=f"| {r['job']['block']} | {r['job']['arm']} | {r['energy_j']:.3f} | {r['pipeline_s']:.6f} | {r['counter_over_pipeline_quotient_j_per_s']:.3f} | {ratio} |\n"
    text+='''
| Arm | Block 1 energy change vs A % | Block 2 energy change vs A % | Block 1 pipeline change vs A % | Block 2 pipeline change vs A % |
|---|---:|---:|---:|---:|
'''
    for arm in ['G','F']:
        x,y=[next(c for c in contrasts if c['block']==b and c['arm']==arm) for b in [1,2]]
        text+=f"| {arm} | {x['versus_A_energy_percent']:+.5f} | {y['versus_A_energy_percent']:+.5f} | {x['versus_A_pipeline_percent']:+.5f} | {y['versus_A_pipeline_percent']:+.5f} |\n"
    text+='''
G's counter energy is −0.28252% / −0.04856% versus A; normalized E/T is −1.17342% / −0.18865%. Pipeline duration is +0.90148% / +0.14035%. These are descriptive contrasts, **not a statistical equivalence claim**. G remains in the middle position of both reversed blocks, so full period/carryover balance is absent. Positive F reproduces +104.57727% / +102.34694% energy versus A. The recorded large regime is therefore still present during this confirmation; it did not merely disappear in every arm.

Together with the previous A–F screen, this supports the **repeated total-energy-query treatment under the registered cadence, shared-session/background-thread context and ConvNeXt workload** as the narrowly associated condition. G tests the previously unobserved combination of power plus other seven telemetry calls. It does not establish that this eight-call combination will be source-neutral at every rate, duration, architecture or driver. Added query/driver CPU cost, internal asynchronous counter updates and source-domain behavior are not separated by this ablation.

## Residual power-source discrepancy

G's cumulative-counter energy is **12.10906% / 12.44561% above** its nominal same-pipeline power-API integral. F is **2.29580 / 2.27929 times** its integral. Thus the large observer-associated regime is absent in G, while physical accuracy remains unresolved. A has no interior power trace; it is not ground truth. Do not average the two sources, substitute one without qualification, divide old energies by two, or assert that G is accurate because it agrees with A.

Power integrals were clipped/interpolated to saved pipeline bounds without extrapolation, time shifting or idle subtraction and independently recomputed with the segment antiderivative. Ampere GA10x power usage is documented as a one-second average; requested 100 ms polling is not independent 100 ms physical-power resolution. Counter read envelopes slightly exceed the pipeline interval, and internal sensor lag/averaging/domain behavior is unknown. Both source channels share NVML/driver provenance. The existing [vendor semantics](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) do not physically calibrate this laptop.

## Query and raw-record audit

G has eight interval calls per cycle in the full collector's original relative order and **zero interval total-energy calls**. F retains all nine. A creates no interval collector. All groups retain exactly two main-thread total-energy endpoint calls and three common temperature boundaries. Query selectors, raw values, errors and field read envelopes match the buffered API traces. No endpoint/interval call-envelope overlap was recorded. This does not exclude internal asynchronous state, other-process calls or persistent shared-session effects.

The unsupported power-limit attempt remains in G/F by design. Missing fields retain their raw error rather than becoming zero or an assumed TDP. Stage/job/plan hashes, checkpoint, exact ordered image identities, batch/warm-up, FP32/autocast/TF32/cuDNN policy, raw unsigned endpoint values, time brackets, subtraction and image denominator agree. All 9,216 measured forward batches and forward/preparation/transfer sums were independently checked. Four power integrals were replayed. Boundary process snapshots showed no compute process at admission and only the registered worker afterward; they cannot exclude transient or graphics activity inside the interval.

All protected earlier preparations, raw A–F studies, V17 and V6/V7 payloads remain unchanged. Original six records and partial/error policy remain intact; no filtering or correction occurred. Machine-readable source hashes and independent-verification.json link every checked input. These remain diagnostic results, not new predictive labels or thesis edits.

## Next research step

Use G only as an **explicitly qualified candidate**, and keep interval total-energy polling out of a future accepted collector until the condition is understood. Do not silently change an old acquisition protocol or rerun/replace historical labels. The large-regime finding is sufficiently narrowed that an automatic 24-job all-arm extension is not the immediate priority.

For energy-method validation, next check candidate behavior in a targeted second workload or duration/rate setting with separate registration and approval, retaining the roughly 12% source disagreement. If physical joule accuracy is required, use a separately approved independent matched-domain/window reference; whole-laptop wall energy cannot silently validate GPU-only energy. If the immediate goal returns to architecture timing errors, the prepared Nsight Systems work can proceed as a separately approved instrumented study with diagnostic-only costs. Nsight Compute performance-counter permissions are still a separate prerequisite, not changed here.

No next run has been started by this review. The earlier historical GPU anomaly is not retrospectively explained simply by a similar ratio: old campaigns' external polling and source state were not observed. All 312 large-GPU records retain their existing qualification/exclusion and are not corrected.
'''
    with (HERE/'REPORT.md').open('x') as f:f.write(text)
    m.save(HERE/'DECISION.json',{'status':'confirmation_reviewed','large_counter_regime':'absent_in_G_reproduced_in_F_for_both_registered_repetitions',
          'candidate_collector':'G: original F minus interval total-energy query, same endpoints','physical_energy_accuracy_validated':False,
          'G_counter_above_power_integral_percent':[100*(r['counter_to_power_integral_ratio']-1) for r in runs if r['job']['arm']=='G'],
          'new_agent_GPU_runs':0,'historical_or_V17_V6_V7_changes':False,'automatic_next_stage':False})
    with (HERE/'DECISIONS.md').open('x') as f:f.write('# Confirmation research decision — 2026-11-05\n\nThe missing-query G condition removes the large regime while fresh F controls reproduce it. Treat G as a candidate only for this registered context, not physical calibration or cross-workload equivalence. Preserve its 12.1–12.45% nominal source discrepancy and all raw evidence. Keep historical protocols/results and V17/V6/V7 untouched; no correction, training or automatic next experiment. Further energy validation or independent profiling needs a separate approved study.\n')
    files={str(p.relative_to(ROOT)):m.sha(p) for folder in [HERE,A] for p in folder.iterdir() if p.is_file()}
    m.save(HERE/'seal.json',{'status':'offline_review_complete','files':files,'new_agent_GPU_runs':0,'physical_validation':False})
    for n,h in sources.items():assert m.sha(ROOT/n)==h,n
    for n,h in files.items():assert m.sha(ROOT/n)==h,n
    for folder in [HERE,A]:
        for p in folder.iterdir():
            if p.is_file():p.chmod(0o444)
    print({'checks':dict(checks),'report':str(HERE/'REPORT.md'),'new_agent_GPU_runs':0})
if __name__=='__main__':main()
