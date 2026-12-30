"""Saved-data audit rejection tests; never run a model or device counter."""
from copy import deepcopy
import csv,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit_intel_main as audit

class ReviewTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.review=audit.read(audit.OUTPUT/'audit.json')
  cls.raw=audit.read(audit.ROOT/cls.review['runs'][0]['inference_json'])
  cls.outcome=audit.read((audit.ROOT/cls.review['runs'][0]['inference_json']).parent/'outcome.json')

 def test_real_completed_run_matches_statistics_and_csv(self):
  audit.check_statistics(self.raw,self.outcome['pipeline_anchors_ns'])
  audit.check_csv(self.raw,Path(self.outcome['inference_csv']))

 def test_reported_latency_tampering_is_rejected(self):
  raw=deepcopy(self.raw);raw['statistics']['mean_latency_ms']*=1.01
  with self.assertRaisesRegex(ValueError,'Raw batch timing mismatch'):audit.check_statistics(raw,self.outcome['pipeline_anchors_ns'])

 def test_negative_input_timing_is_rejected(self):
  raw=deepcopy(self.raw);raw['batches'][0]['preparation_ns']=-1
  with self.assertRaisesRegex(ValueError,'Invalid input timing'):audit.check_statistics(raw,self.outcome['pipeline_anchors_ns'])

 def test_changed_csv_is_rejected(self):
  with Path(self.outcome['inference_csv']).open(newline='') as f:rows=list(csv.DictReader(f))
  rows[0]['measured_images']='301'
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'fixture.csv'
   with path.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
   with self.assertRaisesRegex(ValueError,'CSV value mismatch'):audit.check_csv(self.raw,path)

 def test_duplicate_repeat_is_rejected(self):
  runs=deepcopy(self.review['runs']);key=(runs[0]['model'],runs[0]['batch_size']);rows=[r for r in runs if (r['model'],r['batch_size'])==key];rows[1]['repeat_index']=rows[0]['repeat_index']
  with self.assertRaisesRegex(ValueError,'three unique repeats'):audit.group_runs(runs)

if __name__=='__main__':unittest.main()
