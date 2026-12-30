"""Seal this separate offline investigation; never changes historical sources."""
from common import *
from datetime import datetime,timezone

def main():
    verified=json.loads((OUT/'verification.json').read_text())
    assert verified['status']=='PASS'
    sources={}
    for p in sorted((OUT/'source-hashes').glob('*.json')):
        for key,value in json.loads(p.read_text()).items():
            if key in sources:assert sources[key]==value
            sources[key]=value
    for key,value in sources.items():assert sha(ROOT/key)==value,('Source changed',key)
    historical={k:v for k,v in sources.items() if not k.startswith(str(OUT.relative_to(ROOT))+'/')}
    save(OUT/'source-manifest.json',dict(sha256=sources,pinned_files=len(sources),
        historical_files=len(historical),historical_files_unchanged=True,
        note='Stage inputs include a few newly derived artifacts as well as historical evidence; source file hashes establish identity, not physical validity'))
    files={}
    for directory in [HERE,OUT,DOC]:
        for p in sorted(directory.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.name!='seal.json':files[str(p.relative_to(ROOT))]=sha(p)
    save(OUT/'seal.json',dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        investigation=NAMESPACE,status='complete',question_count=12,final_figure_count=10,
        verification_status='PASS',files=files,source_count=len(sources),historical_source_count=len(historical),
        v19_sha256=verified['v19_sha256'],new_cnn_runs=0,new_energy_fits=0,
        original_test_status='frozen pre-acquisition predictions within documented protocol',later_pi_gp_status='retrospective',
        physical_source_equivalence_claimed=False))
    print(json.dumps(dict(status='sealed',pinned_sources=len(sources),historical_sources=len(historical),delivery_files=len(files))))

if __name__=='__main__':main()
