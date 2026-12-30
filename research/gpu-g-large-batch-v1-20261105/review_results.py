"""File-only review for the 240 production G campaign jobs, never automatic."""
import argparse,importlib.util,math,statistics as st
from pathlib import Path
import isolation as m
spec=importlib.util.spec_from_file_location('frozen_query_review',m.BASE/'review_results.py')
helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    plan=m.check();m.verify_protection();summary=m.read(m.RESULTS/'confirmation-summary.json')
    m.require(summary['status']=='completed' and summary['completed_count']==240,'Confirmation incomplete: no exclusions')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);sources={};records=[]
    def load(p):
        p=Path(p);sources[str(p.relative_to(m.ROOT))]=m.sha(p);return m.read(p)
    claim=load(m.RESULTS/'confirmation-claim.json');m.require(claim['plan_sha256']==m.sha(m.HERE/'plan.json') and claim['jobs']==[j['id'] for j in plan['schedule']],'Stage linkage differs')
    for job in plan['schedule']:
        plan={**plan,'reference_job':plan['references'][job['id']]}
        folder=m.RESULTS/job['id'];o=load(folder/'outcome.json');jc=load(folder/'claim.json');raw=load(Path(o['inference_json']))
        m.require(o['job']==jc['job']==job and jc['plan_sha256']==m.sha(m.HERE/'plan.json'),'Job linkage differs')
        m.validate_result(raw,plan);m.require(raw['statistics']==o['statistics'],'Statistics differ')
        csvp=Path(o['inference_csv']);sources[str(csvp.relative_to(m.ROOT))]=m.sha(csvp)
        bounds=load(folder/'boundaries.json');calls=load(folder/'api-calls.json')['calls'];observer=load(folder/'observer.json') if job['arm']!='A' else None
        m.require(observer['protocol']=='nvml-g-collector-v1' and observer['completed'] is True and observer['interval_energy_queries'] is False,'Production adapter metadata differs')
        rows=observer['rows'] if observer else [];m.require(not observer or observer['failure'] is None,'Observer failed')
        m.require(job['arm']=='A' or rows,'Observer had no cycles')
        m.require(not observer or all(list(r['fields'])==m.ARMS[job['arm']] for r in rows),'Field mask differs')
        e=o['energy'];s,t=e['start'],e['end'];lo,hi=o['pipeline_anchors_ns'];duration=(hi-lo)/1e9
        m.require(bounds['start']==s and bounds['end']==t and bounds['pipeline_anchors_ns']==[lo,hi],'Boundary sidecar differs')
        m.require(s['device_uuid']==t['device_uuid']==plan['gpu_uuid'] and s['driver_version']==t['driver_version']==plan['driver'],'Counter identity differs')
        m.require(s['read_before_ns']<=s['read_after_ns']<=lo<hi<=t['read_before_ns']<=t['read_after_ns'],'Read window differs')
        energy=(t['energy_mj']-s['energy_mj'])/1000;m.require(energy>0 and math.isclose(energy,e['energy_j'],abs_tol=1e-9),'Energy arithmetic differs')
        m.require(math.isclose(duration,o['statistics']['wall_clock_measured_duration_s'],abs_tol=1e-9),'Pipeline differs')
        m.require(math.isclose(energy/duration,o['counter_energy_over_pipeline_quotient_j_per_s'],abs_tol=1e-9),'E/T differs')
        m.require(math.isclose(sum(b['forward_latency_ns'] for b in raw['batches'])/1e9,o['statistics']['summed_inference_duration_s'],abs_tol=1e-9),'Forward sum differs')
        audit=helpers.audit_calls(calls,rows,job['arm'],lo,hi)
        main=[c for c in calls if c['role']=='main_endpoint'];m.require([c['raw_value'] for c in main]==[s['energy_mj'],t['energy_mj']],'Raw endpoint call values differ')
        interval=[c for c in calls if c['role']=='interval_observer']
        specs=[q for q in m.QUERIES if q[0] in m.ARMS['G']]
        for call,(field,q) in zip(interval,[(row['fields'][q[0]],q) for row in rows for q in specs],strict=True):
            m.require(call['raw_value']==field['value'] and call['scalar_arguments']==list(q[3]),'Raw field/API mismatch')
            m.require(field['before_ns']<=call['before_ns']<=call['after_ns']<=field['after_ns'],'Field/API envelope mismatch')
        power=helpers.power_integral(rows,lo,hi)
        before=load(folder/'boundary-before.json');after=load(folder/'boundary-after.json')
        records.append({'job':job,'raw_start':s,'raw_end':t,'pipeline_anchors_ns':[lo,hi],'energy_j':energy,'pipeline_s':duration,
            'counter_over_pipeline_quotient_j_per_s':energy/duration,'power_api_integral':power,
            'counter_to_power_integral_ratio':energy/power['energy_j'] if power['energy_j'] else None,
            'api_audit':audit,'background_boundaries':{'before':before,'after':after},'no_physical_calibration':True})
    summary_metrics=[]
    for model in sorted({r['job']['entry']['model'] for r in records}):
        for batch in [8,16,32,64]:
            group=[r for r in records if r['job']['entry']['model']==model and r['job']['entry']['batch_size']==batch]
            m.require(len(group)==3,'Expected three repeats per condition')
            metrics={}
            for key in ['energy_j','pipeline_s','counter_over_pipeline_quotient_j_per_s','counter_to_power_integral_ratio']:
                values=[r[key] for r in group if r[key] is not None]
                metrics[key]={'n':len(values),'min':min(values) if values else None,'max':max(values) if values else None,
                    'mean':st.mean(values) if values else None,'sample_cv_percent':100*st.stdev(values)/st.mean(values) if len(values)>1 and st.mean(values) else None}
            summary_metrics.append({'model':model,'batch_size':batch,'metrics':metrics})
    m.save(out/'condition-summary.json',summary_metrics)
    m.save(out/'runs.json',records);m.save(out/'source-hashes.json',sources)
    m.save(out/'scope.json',{'runs':240,'protocol_audit':'passed','physical_validation':False,
        'new_GPU_workloads':0,'automatic_followup':False,
        'interpretation':'New G campaign; all repeats retained. Physical calibration and historical causal attribution remain unresolved.'})
    print(out)
if __name__=='__main__':main()
