"""Independent saved-shape arithmetic/path/batch and compatibility replay."""
from collections import Counter,defaultdict
from pathlib import Path
import math,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build as b
f=b.f

def recount(graph):
    const={};parents={};sizes={};last={};born={};mac=legacy_visits=extra_visits=0
    depth={};summaries={};calls=Counter();extra_by_type=Counter()
    for i,n in enumerate(graph['nodes']):
        unique={d['node']:d for d in n['inputs']};flags=[];inputs=0;ps=[]
        for name,d in unique.items():
            derived=const.get(name,d['parameter_or_constant']);elems=sum(t['elements'] for t in d['tensors'])
            if d['tensors']:flags.append(derived)
            if not derived:
                inputs+=elems
                if elems:
                    ps.append(name);last[name]=i
                    if name not in born:born[name]=-1;sizes[name]=4*elems
        name=n['node'];out=sum(t['elements'] for t in n['outputs']);constant=bool(n['outputs'] and flags and all(flags));const[name]=constant
        parents[name]=ps;born[name]=i;sizes[name]=4*out if n['outputs'] and not constant else 0
        category=n['category'];calls[category]+=1
        if category.startswith('conv_'):
            cfg=n['module_config'];m=out*cfg['in_channels']//cfg['groups']*math.prod(cfg['kernel_size']);v=inputs+out
        elif category=='linear':m=out*n['module_config']['in_features'];v=inputs+out
        else:m=0;v=inputs+out if category in f.v4.OTHER_TENSOR_CATEGORIES else 0
        extra=inputs+out if category in f.EXTRA else 0
        b.require(m==n['conv_linear_macs'],'Independent node MACs differ')
        mac+=m;legacy_visits+=v;extra_visits+=extra;extra_by_type[category]+=extra
        summaries[name]=dict(macs=m,legacy_visits=v,extra_visits=extra)
    nodes={n['node']:n for n in graph['nodes']}
    def path(name):
        if name not in nodes:return 0
        if name not in depth:depth[name]=max((path(p) for p in parents[name]),default=0)+int(bool(nodes[name]['outputs']) and not const[name])
        return depth[name]
    maximum_depth=max(path(name) for name in nodes)
    # Event sweep, independent of the original all-live-tensors nested loop.
    events=defaultdict(int)
    for name,size in sizes.items():events[born[name]]+=size;events[last.get(name,len(nodes))+1]-=size
    live=0;peak=0
    for i in sorted(events):
        live+=events[i]
        if 0<=i<len(nodes):peak=max(peak,live)
    return dict(macs=mac,legacy_visits=legacy_visits,extra_visits=extra_visits,expanded_visits=legacy_visits+extra_visits,
        extra_by_type=dict(extra_by_type),calls=dict(calls),tensor_path=maximum_depth,live_bytes=peak,node_counts=summaries)

def main():
    b.check();b.require(not (b.OUT/'independent-verification.json').exists(),'Preserve existing verification')
    for n,h in b.read(b.OUT/'seal.json')['files'].items():b.require(b.sha(b.ROOT/n)==h,'Sealed input/output changed: '+n)
    aa=b.read(b.OUT/'development-architectures.json')+b.read(b.OUT/'holdout-static-architectures.json')
    bb=b.read(b.OUT/'development-model-batch.json')+b.read(b.OUT/'holdout-static-model-batch.json')
    layers=b.read(b.OUT/'layers.json');old={r['model']:r for r in b.read(b.OLD/'architectures.json')+b.read(b.EXP/'architectures.json')}
    oldbatch={(r['model'],r['batch_size']):r for r in b.read(b.OLD/'model-batch.json')+b.read(b.EXP/'model-batch.json')};checks=[];legacy_models=legacy_batches=0
    for row in aa:
        graph=b.read(b.OUT/'graphs'/f"{row['model']}.json")['graph'];c=recount(graph);v=row['v6_features'];n=row['new_features'];extra=row['scope_features']
        b.require(c['macs']==v['total_macs_per_image'] and c['legacy_visits']==v['logical_activation_visits_per_image'],'Independent architecture MAC/visits mismatch')
        b.require(c['tensor_path']==n['tensor_path_call_depth'] and c['live_bytes']==n['abstract_out_of_place_live_bytes_batch1'],'Independent path/liveness mismatch')
        b.require(c['expanded_visits']==extra['expanded_logical_visits_per_image'],'Expanded total mismatch')
        for category in f.EXTRA:
            b.require(c['extra_by_type'].get(category,0)==extra[category+'_logical_visits_per_image'] and c['calls'].get(category,0)==extra[category+'_calls'],'Supplementary operator mismatch')
        ls=[r for r in layers if r['model']==row['model']]
        b.require(len(ls)==len(graph['nodes']),'Layer coverage differs')
        for l in ls:
            count=c['node_counts'][l['node']]
            b.require(l['macs_per_image']==count['macs'] and l['logical_visits_per_image']==count['legacy_visits'] and l['supplementary_logical_visits_per_image']==count['extra_visits'],'Independent per-node counts mismatch')
        rows=[r for r in bb if r['model']==row['model']];b.require(len(rows)==7 and {r['batch_size'] for r in rows}==set(b.BATCHES),'Seven static batch rows required')
        for r in rows:
            batch=r['batch_size'];bf=r['v6_features'];expected_activation=4*c['legacy_visits']*batch;weight=v['fp32_weight_storage_bytes']
            b.require(bf['macs_per_batch']==c['macs']*batch and bf['logical_activation_visit_bytes_per_batch']==expected_activation,'Independent batch MAC/visit scaling differs')
            b.require(bf['single_weight_read_plus_visits_bytes_per_batch']==weight+expected_activation and math.isclose(bf['amortized_weight_plus_visits_bytes_per_image'],weight/batch+4*c['legacy_visits'],rel_tol=1e-14),'Independent weight/batch scaling differs')
            b.require(r['expanded_logical_visit_bytes_per_batch']==4*c['expanded_visits']*batch and r['abstract_out_of_place_live_bytes_batch_proxy']==c['live_bytes']*batch,'Expanded/live batch scaling differs')
            if (row['model'],batch) in oldbatch:
                ref=oldbatch[row['model'],batch];b.require(bf==ref['v6_features'] and r['new_features']==ref['new_features'],'Legacy batch exact comparison differs');legacy_batches+=1
        if row['model'] in old:
            ref=old[row['model']];b.require(v==ref['v6_features'] and n==ref['new_features'],'Legacy69 architecture comparison differs');legacy_models+=1
        checks.append(dict(model=row['model'],role=row['role'],nodes=len(graph['nodes']),macs=True,legacy_visits=True,supplementary_visits=True,path=True,abstract_liveness=True,batch_scaling=True))
    b.require(len(checks)==40 and legacy_models==36 and legacy_batches==252,'Full independent coverage required')
    result=dict(status='passed_static_only',models=checks,architecture_count=40,development_models=32,development_batch_rows=224,holdout_static_models=8,holdout_static_batch_rows=56,
        old69_field_models_exact=legacy_models,legacy_batch_rows_exact=legacy_batches,total_saved_call_nodes=sum(r['nodes'] for r in checks),framework_imports=False,
        parameter_count_qualification='Existing checkpoint audits and current byte hashes; not an independent state-tensor recount',target_values_read=False,model_fits=0,holdout_costs_used=False)
    b.save(b.OUT/'independent-verification.json',result)
    coverage=b.read(b.OUT/'coverage.json');lines=['# Static feature coverage completed —2026-11-07','','32 development architectures have complete static catalogs and224 model/batch rows. The eight holdouts have separate technical static catalogs/56 rows,with no numerical forward,time,energy,model selection or forecasts. All40 saved graphs pass independent arithmetic/path/liveness/scaling replay. No new model fitting or R².','','## Backward compatibility and scope','','All69 original architecture fields match exactly for36 previously complete models; all252 previously available batch vectors match. Five supplementary scope diagnostics expose interpolation/division counts/visits and their expanded total. Legacy13-type eligibility remains unchanged; old visit totals do not silently acquire those new types. These operators are not physically free,and supplementary values are not energy or measured traffic. Future fitting must explicitly declare its feature allowlist; the extra diagnostics are not automatically selected.','','## Resolved graph records','','| Model | Role | Resolved tensor calls | Saved calls |','| --- | --- | --- | --- |']
    for c in coverage:
        if c['resolved_tensor_nodes']:lines.append(f"| {c['model']} | {c['role']} | {c['resolved_tensor_nodes']} | {c['saved_call_nodes']} |")
    lines+=['','BatchNorm1d/LeakyReLU use existing normalization/activation categories. Method split follows the existing view/layout exclusion. Upsample and scalar true division retain distinct categories and supplementary visits. Saved interpolation mode and missing LeakyReLU slope stay unavailable; no kernel,FLOP,traffic or physical-cost implementation is guessed. Every original failed coverage record/source/checkpoint remains preserved.','',f"Independent checks cover{result['total_saved_call_nodes']} saved calls. Conv/Linear MAC formulas,legacy and supplementary visits,recursive tensor paths,event-sweep abstract liveness and all280 batch scalings match. Parameter counts reuse previous byte-linked audits; no weights object or framework was loaded.",'','## Current gates','','Feature completion enables planning a32-DEV study; it does not fit a predictor,change the original candidate dictionary,clear SHORT review flags or unlock holdout acquisition. Intel and G LONG labels remain separate source/protocol domains; SHORT original300-image bridge and12000-image qualification remainreview_required. Pi5 and independent holdout costs remain deferred. Next is a separate frozen Intel/G LONG training/evaluation/data-adapter plan,using complete families and training-only preprocessing/selection. No current artifact is an independent energy test result.','','See FEATURE_SPEC.md for exact legacy/supplementary meanings,SOURCES.md for primary API semantics,and role-separated development/holdout-static JSON/CSV files. Schema/source/input/output hashes are pinned in the registration and two analysis seals.']
    (b.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    files={str(p.relative_to(b.ROOT)):b.sha(p) for p in [b.OUT/'independent-verification.json',b.OUT/'REPORT.md',b.OUT/'seal.json']}
    b.save(b.OUT/'verification-seal.json',dict(version=b.VERSION,files=files))
    print(json.dumps({k:v for k,v in result.items() if k!='models'},indent=2))
if __name__=='__main__':main()
