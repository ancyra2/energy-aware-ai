"""Read-only final manifest verification; no modeling or hardware."""
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent;R=H.parents[1]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
m=json.loads((H/'manifest.json').read_text())
for section in ['inputs','outputs','protected_context']:
 for name,h in m[section].items():
  p=(R/name).resolve()
  if not p.is_relative_to(R) or sha(p)!=h:raise ValueError('Changed: '+name)
print(json.dumps({'status':'verified_files_only','hash_entries':sum(len(m[k]) for k in ['inputs','outputs','protected_context']),'GPU_runs':0,'model_fits':0}))
