"""Compare ranks and magnitudes of recorded device-specific J/image targets."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import statistics as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT/'artifacts'
OUT = ART/'analysis'/HERE.name
REG = ART/'registrations'
ANA = ART/'analysis'
LOCAL_DEV = REG/'v9-dev32-intel-g-long-v1-20261107'
SHORT_DEV = REG/'v9-g-short300-dev32-modeling-v1-20261107'
PI_DEV = REG/'v9-pi32-modeling-v1-20261107'
GPUS = ANA/'v9-local-blind8-gpu-test-v1-20261107'
PROTOCOLS = {
    'intel': (LOCAL_DEV,'intel',ANA/'v9-local-blind8-intel-test-v1-20261107',(1,2,4),'RAPL package-0'),
    'g_short': (SHORT_DEV,'g_short_300_latest26_plus6_dev32',GPUS/'g_short',(1,2,4),'NVML device, 300 images'),
    'pi': (PI_DEV,'pi',ANA/'v9-pi-direct-v1-20261107/test',(1,2,4),'PowerJoular conditional software estimate'),
    'g_long': (LOCAL_DEV,'g_long',GPUS/'g_long',(8,16,32,64),'NVML device, 12288 images'),
}
MATCHED = ('intel','g_short','pi')


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def save(path, obj):
    with path.open('x') as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)
        stream.write('\n')


def check(path, expected):
    require(sha(path)==expected,f'Changed source {path}')


def load_protocol(dev_dir, dataset, audit_dir, batches, source):
    dev_file=dev_dir/'rows.json'
    audit_file=audit_dir/'audit.json'
    check(dev_file,read(dev_dir/'seal.json')['files']['rows.json'])
    check(audit_file,read(audit_dir/'seal.json')['files'][str(audit_file.relative_to(ROOT))])
    train=[r for r in read(dev_file) if r['dataset_id']==dataset]
    audit=read(audit_file)
    runs={r['run_id']:r for r in audit['runs']}
    data={}
    for r in train:
        target=r['targets']['energy_j_per_image']
        data[r['model'],r['batch_size']]=dict(
            model=r['model'],batch_size=r['batch_size'],cohort='development',
            checkpoint_sha256=r['checkpoint_sha256'],energy=target['mean'],
            repeat_values=target['values'],energy_cv_percent=target['sample_cv_percent'],
            time_ms_per_image=r['targets']['pipeline_ms_per_image']['mean'],run_ids=r['repeat_run_ids'])
    train_names={m for m,_ in data}
    held_names={r['model'] for r in audit['condition_means']}
    require(len(train_names)==32 and len(held_names)==8 and not train_names&held_names,
            'Expected original 32 and 8 CNN identities')
    for r in audit['condition_means']:
        run_list=[runs[i] for i in r['run_ids']]
        hashes={x['checkpoint_sha256'] for x in run_list}
        require(len(hashes)==1 and all((x['model'],x['batch_size'])==(r['model'],r['batch_size'])
                                       for x in run_list),'Test run identity mismatch')
        require([x['energy_j_per_image'] for x in run_list]==r['energy_values_j_per_image'],
                'Test energy repeat mismatch')
        data[r['model'],r['batch_size']]=dict(model=r['model'],batch_size=r['batch_size'],cohort='test',
            checkpoint_sha256=next(iter(hashes)),energy=r['mean_j_per_image'],run_ids=r['run_ids'],
            repeat_values=r['energy_values_j_per_image'],energy_cv_percent=r['energy_cv_percent'],
            time_ms_per_image=r['mean_pipeline_ms_per_image'])
    require(len(data)==40*len(batches) and set(data)=={(m,b) for m in train_names|held_names for b in batches},
            'Incomplete platform grid')
    ids=[i for r in data.values() for i in r['run_ids']]
    require(len(ids)==len(set(ids))==3*len(data),'Repeated run IDs')
    for r in data.values():
        require(len(r['repeat_values'])==3 and all(math.isfinite(v) and v>0 for v in r['repeat_values'])
                and math.isclose(r['energy'],st.mean(r['repeat_values']),rel_tol=1e-12)
                and r['time_ms_per_image']>0,'Invalid condition mean')
    return dict(source=source,batches=batches,rows=data,train=train_names,test=held_names,
                sources={str(p.relative_to(ROOT)):sha(p) for p in
                         (dev_file,audit_file,dev_dir/'seal.json',audit_dir/'seal.json')})


def ranks(values):
    sorted_names=sorted(values,key=lambda m:(values[m],m))
    result={}
    i=0
    while i<len(sorted_names):
        j=i+1
        while j<len(sorted_names) and values[sorted_names[j]]==values[sorted_names[i]]:
            j+=1
        for name in sorted_names[i:j]:
            result[name]=(i+1+j)/2
        i=j
    return result


def pair_summary(x,y):
    names=sorted(x)
    require(x.keys()==y.keys(),'Nonmatching rank rows')
    rx,ry=ranks(x),ranks(y)
    counts=Counter()
    for i,j in combinations(names,2):
        dx=x[i]-x[j]
        dy=y[i]-y[j]
        if dx==0 or dy==0:
            counts['tied']+=1
        elif (dx>0)==(dy>0):
            counts['same']+=1
        else:
            counts['reversed']+=1
    return dict(spearman=st.correlation([rx[m] for m in names],[ry[m] for m in names]),
                total_pairs=math.comb(len(names),2),same_pairs=counts['same'],
                reversed_pairs=counts['reversed'],tied_pairs=counts['tied'],
                largest_rank_moves=[dict(model=m,first=rx[m],second=ry[m])
                    for m in sorted(names,key=lambda n:(-abs(rx[n]-ry[n]),n))[:5]])


def ordered(x):
    rank=ranks(x)
    return [dict(model=m,energy=x[m],rank=rank[m]) for m in sorted(x,key=lambda m:(rank[m],m))]


def main():
    data={label:load_protocol(*args) for label,args in PROTOCOLS.items()}
    expected=data['intel']
    for d in data.values():
        require(d['train']==expected['train'] and d['test']==expected['test'],'Architecture cohort differs')
    for name in expected['train']|expected['test']:
        hashes={row['checkpoint_sha256'] for d in data.values() for (m,_),row in d['rows'].items() if m==name}
        require(len(hashes)==1,f'Checkpoint mismatch across platforms: {name}')
    all_ids=[i for d in data.values() for r in d['rows'].values() for i in r['run_ids']]
    require(len(all_ids)==len(set(all_ids))==1560,'Raw run count or identity differs')
    scopes={'all40':expected['train']|expected['test'],'test8':expected['test'],'dev32':expected['train']}
    output={}
    for scope,names in scopes.items():
        names=sorted(names)
        averages={}
        per_batch={}
        for b in (1,2,4):
            values={k:{m:data[k]['rows'][m,b]['energy'] for m in names} for k in MATCHED}
            per_batch[b]=dict(
                rank={k:ordered(x) for k,x in values.items()},
                medians={k:st.median(x.values()) for k,x in values.items()},
                comparisons={f'{a}_vs_{b0}':pair_summary(values[a],values[b0]) for a,b0 in combinations(MATCHED,2)},
                lower_short_count=sum(values['g_short'][m]<values['intel'][m] for m in names),
                lower_intel_count=sum(values['intel'][m]<values['pi'][m] for m in names),
                lower_short_than_pi_count=sum(values['g_short'][m]<values['pi'][m] for m in names),
                lower_short_on_all_three_count=sum(values['g_short'][m]<min(values['intel'][m],values['pi'][m]) for m in names),
                median_gpu_to_intel_ratio=st.median(values['g_short'][m]/values['intel'][m] for m in names),
                median_pi_to_intel_ratio=st.median(values['pi'][m]/values['intel'][m] for m in names))
        for k,d in data.items():
            averages[k]={m:st.mean(d['rows'][m,b]['energy'] for b in d['batches']) for m in names}
        output[scope]=dict(
            matched_batches=per_batch,
            average_rank={k:ordered(x) for k,x in averages.items()},
            average_rank_pairs={f'{a}_vs_{b}':pair_summary(averages[a],averages[b]) for a,b in combinations(averages,2)},
            gpu_long_by_batch={b:ordered({m:data['g_long']['rows'][m,b]['energy'] for m in names})
                               for b in (8,16,32,64)})
    OUT.mkdir(parents=True,exist_ok=False)
    save(OUT/'comparison.json',dict(scopes=output,hardware_runs=0,model_fits=0,run_count=1560,
          protocols={k:dict(source=d['source'],batches=d['batches'],sources=d['sources']) for k,d in data.items()}))
    save(OUT/'conditions.json',{k:[d['rows'][i] for i in sorted(d['rows'])] for k,d in data.items()})
    print('Verified 1560 unique runs and 520 means across 40 identical CNN checkpoints')
    for scope in ('all40','test8'):
        d=output[scope]
        print(scope,'mean-batch rank comparisons')
        for k,r in d['average_rank_pairs'].items():
            print(k,round(r['spearman'],4),r['reversed_pairs'],r['total_pairs'],r['largest_rank_moves'][:2])
        for b,t in d['matched_batches'].items():
            print('batch',b,t['medians'],'low counts',
                  t['lower_short_count'],t['lower_intel_count'],t['lower_short_than_pi_count'],
                  t['lower_short_on_all_three_count'],'ratios',t['median_gpu_to_intel_ratio'],t['median_pi_to_intel_ratio'],
                  {k:round(v['spearman'],3) for k,v in t['comparisons'].items()})
        print('first 8 by averaged cost', {k:[(r['model'],round(r['energy'],4)) for r in v[:8]]
                                          for k,v in d['average_rank'].items()})


if __name__=='__main__':
    main()
