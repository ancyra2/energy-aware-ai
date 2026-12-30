"""Only the 12 registered observer controls; no profiler or automatic next stage."""
import argparse,json,subprocess,time
from pathlib import Path
from audit import ROOT,HERE,read,save,sha
from diagnostic import VERSION,verify

def select(plan):
 jobs=[j for j in plan['jobs'] if j['mode']=='control']
 if len(jobs)!=12:raise ValueError('Expected exactly twelve controls')
 expected=[]
 for repeat in [1,2,3]:
  for model in ['convnext_tiny','convmixer_1024_20_ks9_p14']:
   for arm in (['off','on'] if repeat%2 else ['on','off']):expected.append(f'control-{model}-pair{repeat}-{arm}')
 if [j['id'] for j in jobs]!=expected:raise ValueError('Registered control order differs')
 return jobs

def sequence(jobs,launch,notify=print):
 outcomes=[]
 for i,job in enumerate(jobs,1):
  notify(f'[{i}/{len(jobs)}] {job["id"]}')
  code=launch(job)
  outcomes.append({'job':job['id'],'returncode':code})
  notify(f'[{i}/{len(jobs)}] '+('completed' if code==0 else 'FAILED; stopping, no retry'))
  if code!=0:break
 return outcomes

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--applications-closed',action='store_true');a=p.parse_args()
 if a.applications_closed and not a.run:p.error('Acknowledgement applies only to --run')
 if a.run and not a.applications_closed:p.error('--run requires --applications-closed')
 plan=read(HERE/'plan.json')
 if sha(HERE/'plan.json')!=read(HERE/'plan-seal.json')['plan_sha256']:raise ValueError('Plan seal changed')
 verify(plan);jobs=select(plan)
 if not a.run:
  print(json.dumps({'status':'prepared_only','jobs':[j['id'] for j in jobs],'historical_pipeline_reference_s':sum(j['historical_pipeline_s'] for j in jobs),'workload_launched':False},indent=2));return
 folder=ROOT/'artifacts/diagnostics'/VERSION;folder.mkdir(parents=True,exist_ok=True)
 if any((folder/j['id']).exists() for j in jobs):raise ValueError('A control folder already exists: retain evidence and inspect before preparing a new version')
 save(folder/'observer-controls-stage-claim.json',{'plan_sha256':sha(HERE/'plan.json'),'launcher_sha256':sha(Path(__file__)),'jobs':[j['id'] for j in jobs],'owner_run_requested':True})
 def launch(job):
  args=[str(ROOT/'.venv-cuda/bin/python'),str(HERE/'diagnostic.py'),'run-job','--job',job['id'],'--approved','--applications-closed']
  start=time.monotonic();proc=subprocess.Popen(args,cwd=ROOT)
  try:
   while True:
    try:
     code=proc.wait(timeout=20)
     if code==0:
      outcome=read(folder/job['id']/'outcome.json');energy=outcome.get('energy',{})
      if not isinstance(energy.get('energy_j'),(int,float)) or energy['energy_j']<=0:
       print('Energy unavailable; stopping without retry: '+str(energy.get('reason')),flush=True);return 65
     return code
    except subprocess.TimeoutExpired:
     elapsed=time.monotonic()-start;print(f'  {job["id"]}: running, {elapsed:.0f} s elapsed',flush=True)
     if elapsed>1800:
      proc.terminate()
      try:proc.wait(timeout=15)
      except subprocess.TimeoutExpired:proc.kill();proc.wait()
      return 124
  except BaseException:
   proc.terminate()
   try:proc.wait(timeout=15)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
   raise
 try:
  rows=sequence(jobs,launch,lambda message:print(message,flush=True))
  success=len(rows)==12 and all(r['returncode']==0 for r in rows)
  save(folder/'observer-controls-stage-summary.json',{'status':'completed' if success else 'stopped','attempts':rows,'completed_count':sum(r['returncode']==0 for r in rows),'not_attempted_count':12-len(rows),'next_stage_started':False})
  print('Controls complete; manual analysis required, no profiler launched.' if success else 'Controls stopped; retain all partial files and inspect.')
 except BaseException as e:
  save(folder/'observer-controls-stage-interrupted.json',{'type':type(e).__name__,'reason':str(e),'retained_job_folders':[j['id'] for j in jobs if (folder/j['id']).exists()]});raise
if __name__=='__main__':main()
