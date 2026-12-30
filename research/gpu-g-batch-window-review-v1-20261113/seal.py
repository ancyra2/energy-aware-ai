"""Finish the saved-record review without touching the campaign or V19."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/analysis'/HERE.name;DOC=ROOT/'docs/analysis'/HERE.name
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    verification=json.loads((OUT/'verification.json').read_text());assert verification['status']=='PASS'
    for path,h in json.loads((OUT/'source-hashes.json').read_text()).items():assert sha(ROOT/path)==h,path
    figure=json.loads((OUT/'figure-manifest.json').read_text());visual=json.loads((OUT/'visual-review.json').read_text())
    for ext in ['svg','png']:assert sha(ROOT/figure[ext])==figure[ext+'_sha256']
    assert visual['status']=='PASS' and visual['png_sha256']==figure['png_sha256']
    files={str(p.relative_to(ROOT)):sha(p) for folder in [HERE,OUT,DOC] for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='seal.json' and '__pycache__' not in p.parts}
    with (OUT/'seal.json').open('x') as f:
        json.dump(dict(version=HERE.name,status='complete_saved_file_review',files=files,
            completed_runs=48,architectures=4,conditions=16,contrasts=16,new_hardware_runs=0,new_energy_fits=0,
            physical_validation=False,original_32_plus_8_unchanged=True,v19_sha256=verification['v19_sha256']),f,indent=2);f.write('\n')
    print(json.dumps(dict(status='sealed',files=len(files),raw_runs=48,conditions=16,contrasts=16)))
if __name__=='__main__':main()
