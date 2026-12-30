"""Explicit post-fit constant-power reference; no new fit/selection or replacement."""
import statistics as st
from v7_energy_audit import OUT,PUBLIC,read,save
from verify_v7_energy import metrics
from report_v7_energy import table,write

def run():
 output=[];comparison=[];power_metrics=[];power_ranges=[]
 for ds in ['pi','intel','gpu_short','gpu_long']:
  folder=OUT/ds;power=[p for p in read(folder/'power-predictions.json') if p['method']=='P_power_selected']
  energy=read(folder/'predictions.json');events=read(folder/'timing-contexts.json')
  actuals={p['condition_id']:p['actual'] for p in energy}
  for p in power:
   train=[r for r in power if r['cohort']=='historical_oof' and (p['cohort']!='historical_oof' or r['family_group']!=p['family_group'])]
   event=next(e for e in events if e['context']==('outer' if p['cohort']=='historical_oof' else 'reserved_six') and p['condition_id'] in e['evaluation_condition_ids'])
   assert {r['condition_id'] for r in train}==set(event['training_condition_ids'])
   constant=st.median(r['actual'] for r in train)
   t=event['seconds_per_image'][event['evaluation_condition_ids'].index(p['condition_id'])]
   output.append({**p,'dataset':ds,'method':'postfit_training_median_power_times_V6',
    'actual':actuals[p['condition_id']],'predicted':constant*t,'constant_training_power_or_quotient_w':constant,
    'training_ids':event['training_condition_ids'],'context':'post-fit descriptive control, never selected or substituted'})
  for cohort in ['historical_oof','additional6_retrospective']:
   comparison.append(dict(dataset=ds,cohort=cohort,**metrics([r for r in output if r['dataset']==ds and r['cohort']==cohort])))
   for method in ['P_power_selected','B_energy_selected']:
    m=next(m for m in read(folder/'power-metrics.json') if m['scope']=='pooled' and m['cohort']==cohort and m['method']==method)
    power_metrics.append(dict(dataset=ds,**m))
   values=[r['actual'] for r in power if r['cohort']==cohort]
   power_ranges.append(dict(dataset=ds,cohort=cohort,min=min(values),median=st.median(values),max=max(values)))
 save(OUT/'postfit-constant-power-control.json',dict(status='exploratory_postfit_control_not_in_prefit_selector',predictions=output,metrics=comparison))
 save(PUBLIC/'power-model-metrics.json',power_metrics)
 text='''# Power / source-quotient model assessment

Pi values represent nominal-window conditional software power. Other datasets represent counter-energy/pipeline-duration quotients, **not** same-window physical average power. At the condition level the target is the ratio of mean energy/image to mean matching nominal duration/image (Pi) or pipeline duration/image (hardware diagnostic), not the mean of run-level ratios. This prevents an unjustified product-of-means identity. No physical calibration or process attribution is established.

The power-MAE selector and energy-product-MAE selector are different registered procedures. Power R² can remain negative even when energy R² looks good because the duration dominates energy variation; neither score should be substituted for the other. Measured-time diagnostics are retained separately in the complete comparisons and never used at deployment.

'''
 text+=table(power_ranges,[('Dataset','dataset'),('Cohort','cohort'),('Min source power/quotient','min'),('Median','median'),('Max','max')])+'\n'
 text+=table(power_metrics,[('Dataset','dataset'),('Cohort','cohort'),('Procedure','method'),('Power/quotient MAE','mae'),('R²','r2'),('MAPE %','mape_percent')])
 text+='''
## Post-fit descriptive constant-power control

After reviewing the registered results, a training-median power × identical frozen V6 time control was computed without fitting a model, tuning a parameter, accessing held-out power in the constant, or changing any sealed selection. This was **not preregistered** and is explicitly post-fit/exploratory. All four datasets and both cohorts are reported; it cannot replace the registered B result or establish a new winner.

'''
 text+=table(comparison,[('Dataset','dataset'),('Cohort','cohort'),('MAE J/image','mae'),('R²','r2'),('MAPE %','mape_percent')])
 text+='''
Pi B MAE (0.31749 historical, 0.28846 reserved-six) improves modestly over the constant control (0.34432, 0.29979), rather than demonstrating that elaborate power prediction is indispensable. Intel's constant quotient control is numerically better historically than learned B (0.09858 versus 0.10384), but both remain interval-mismatched diagnostics. Long GPU's constant control likewise has lower historical MAE than learned B (0.05109 versus 0.05370). These limitations are retained and motivate an independent test; no score-driven expansion follows.
'''
 write(PUBLIC/'POWER_MODELS.md',text)
 print('Power model report and explicitly post-fit constant control saved')

if __name__=='__main__':run()
