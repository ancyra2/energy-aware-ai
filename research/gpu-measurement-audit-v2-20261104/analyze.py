"""Read-only post-collection analysis. Missing tables/fields remain unavailable."""
import argparse,csv,io,json,sqlite3,statistics as st
from pathlib import Path
from audit import read,save

def integrate_power(rows,start,end):
 points=[]
 for r in rows:
  f=r['power_mw']
  if f['value'] is not None:points.append(((f['before_ns']+f['after_ns'])/2,f['value']/1000))
 points.sort()
 if len(points)<2 or points[0][0]>start or points[-1][0]<end:return {'energy_j':None,'reason':'Samples do not bracket pipeline; no extrapolation'}
 total=0
 for (a,p),(b,q) in zip(points,points[1:]):
  if b<=a:raise ValueError('Non-increasing sample time')
  l=max(a,start);r=min(b,end)
  if r<=l:continue
  pl=p+(q-p)*(l-a)/(b-a);pr=p+(q-p)*(r-a)/(b-a)
  total+=(pl+pr)/2*(r-l)/1e9
 return {'energy_j':total,'reason':None,'qualification':'Trapezoids of API power averages; sensor averaging lag unknown locally. Same-driver consistency comparison, not physical validation.'}

def sqlite_summary(path):
 con=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
 try:
  tables={r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
  result={'tables':sorted(tables),'scope':'Entire exported capture; capture is bounded by cudaProfilerStart/Stop. No unverified cross-process timestamp conversion.'}
  strings={}
  if 'StringIds' in tables:strings=dict(con.execute('SELECT id,value FROM StringIds'))
  for tag,candidates in {'kernels':['CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL'],'memcpy':['CUPTI_ACTIVITY_KIND_MEMCPY'],'cuda_api':['CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER']}.items():
   found=[t for t in candidates if t in tables]
   if not found:result[tag]={'status':'unavailable','reason':'No supported table present'};continue
   per=[]
   for t in found:
    cols={x[1] for x in con.execute('PRAGMA table_info("'+t+'")')}
    if not {'start','end'}<=cols:per.append({'table':t,'status':'unavailable','columns':sorted(cols)});continue
    name=next((n for n in ['demangledName','shortName','nameId','copyKind'] if n in cols),None)
    extra=',"'+name+'"' if name else ''
    raw=con.execute('SELECT start,end'+extra+' FROM "'+t+'"').fetchall();groups={}
    for row in raw:
     key=str(strings.get(row[2],row[2])) if name and name!='copyKind' else str(row[2]) if name else 'unlabelled'
     g=groups.setdefault(key,{'count':0,'summed_duration_ns':0});g['count']+=1;g['summed_duration_ns']+=row[1]-row[0]
    entry={'table':t,'status':'available','count':len(raw),'groups':groups,'duration_semantics':'Summed activity durations; overlapping kernels are not elapsed pipeline time'}
    if 'bytes' in cols:entry['bytes_by_copyKind']=[list(r) for r in con.execute('SELECT copyKind,SUM(bytes),COUNT(*) FROM "'+t+'" GROUP BY copyKind')] if 'copyKind' in cols else None
    per.append(entry)
   result[tag]=per
  result['timeline_note']='Open .nsys-rep for CPU/GPU alignment and correlation IDs. CUDA API durations can overlap GPU work; do not add categories as disjoint overhead.'
  return result
 finally:con.close()

def controls(folder):
 groups={};runs=[]
 for p in folder.glob('control-*/outcome.json'):
  x=read(p);j=x['job'];runs.append(x);groups.setdefault((j['model'],j['pair']),{})['on' if j['collector'] else 'off']=x
 paired=[]
 for (model,pair),g in groups.items():
  if set(g)!={'off','on'}:paired.append({'model':model,'pair':pair,'status':'incomplete'});continue
  row={'model':model,'pair':pair,'status':'complete'}
  for k in ['wall_clock_measured_duration_s','mean_latency_ms']:
   row[k+'_change_percent']=100*(g['on']['statistics'][k]/g['off']['statistics'][k]-1)
  es=[g[t]['energy'].get('energy_j') for t in ['off','on']];row['energy_change_percent']=100*(es[1]/es[0]-1) if all(v is not None and v>0 for v in es) else None
  tp=folder/g['on']['job']['id']/'telemetry.json'
  row['power_trace_integral']=integrate_power(read(tp)['rows'],*g['on']['pipeline_anchors_ns']) if tp.exists() else {'energy_j':None,'reason':'No telemetry file'}
  paired.append(row)
 return {'pairs':paired,'decision':'Manual review required. Three pairs are descriptive, not a proof of negligible overhead. If median absolute pipeline change >2% or any pair >5%, do not deploy this collector in main measurement; reduce query set/rate in a new plan and re-evaluate. Always retain all pairs.'}

def main():
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['sqlite','controls','ncu-csv']);a.add_argument('input',type=Path);a.add_argument('output',type=Path);x=a.parse_args()
 if x.mode=='sqlite':result=sqlite_summary(x.input)
 elif x.mode=='controls':result=controls(x.input)
 else:
  text=x.input.read_text();lines=text.splitlines();first=next((i for i,l in enumerate(lines) if '"ID"' in l and '"Metric Name"' in l),None)
  result={'status':'unavailable','reason':'No supported raw Nsight Compute CSV header'} if first is None else {'status':'available','rows':list(csv.DictReader(io.StringIO('\n'.join(lines[first:])))),'qualification':'Profiler kernel replay metrics; units retained from file, no merge with historical costs'}
 save(x.output,result)
if __name__=='__main__':main()
