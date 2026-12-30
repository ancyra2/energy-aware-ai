"""File-only identities and protocol definitions for the isolated expansion."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
VERSION='v8-40cnn-expansion-v1-20261106'
DATA=ROOT/'artifacts/analysis'/VERSION
PREP=DATA/'preparation'
RESULTS=Path('artifacts/results')/VERSION
DEV=('convnext_nano','dpn68','rexnet_100','hrnet_w18','ese_vovnet19b_dw','repvit_m0_9')
HOLD=('convnext_atto','mobilenetv4_conv_small','resnet34','regnety_008','dla34','cspresnet50','res2net50_48w_2s','repvit_m1_1')
BRIDGE=('resnet18','mobilenet_v3_small','convnext_tiny')
DATASETS=('pi','intel','g_short','g_long')
LEGACY={'pi':'pi','intel':'intel','g_short':'gpu_short','g_long':'gpu_large'}
def require(ok,reason):
 if not ok:raise ValueError(reason)
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def verify_files(files,root=ROOT):
 for n,h in files.items():
  p=(Path(root)/n).resolve();require(p.is_relative_to(Path(root).resolve()) and sha(p)==h,'Pinned file changed: '+n)
def validate_roles(names,stage):
 expected=BRIDGE if stage=='bridge' else DEV
 require(tuple(names)==expected and not set(names)&set(HOLD),'Only the fixed development grid or three bridge CNNs are executable')

