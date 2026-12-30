"""Small synthetic return archives;no native Pi check or execution."""
from pathlib import Path
from unittest.mock import patch
import json,tempfile,unittest
import pi_v9_results_transfer as t

class ReturnTests(unittest.TestCase):
    def fixture(self,root):
        source=root/'source';path=source/'artifacts/results/v9-pi-direct-v1-20261107/main/summary.json';t.s.save(path,{'fixture':True})
        with patch.object(t.s,'ROOT',source):t.packet.pack(root/'packet',[path],'pi-direct-results')
        return root/'packet'
    def test_valid_byte_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=self.fixture(Path(tmp));r=t.verify(folder);self.assertEqual(r['files'],1);self.assertEqual(r['hardware_runs'],0);self.assertEqual(r['model_fits'],0)
    def test_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=self.fixture(Path(tmp));(folder/'support.tar.gz').write_bytes(b'bad')
            with self.assertRaises(ValueError):t.verify(folder)
    def test_duplicate_wrong_kind_or_weight_payload_rejected(self):
        for kind in ['duplicate','wrong_kind','weight']:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                folder=self.fixture(Path(tmp));m=t.s.read(folder/'manifest.json')
                if kind=='duplicate':m['members'].append(m['members'][0])
                elif kind=='wrong_kind':m['kind']='pi-direct-support'
                else:m['members'][0]['path']='artifacts/results/v9-pi-direct-v1-20261107/model.pt'
                (folder/'manifest.json').write_text(json.dumps(m))
                with self.assertRaises(ValueError):t.verify(folder)
    def test_registered_payload_change_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);t.s.save(root/'rows.json',{});t.s.save(root/'seal.json',{'files':{'rows.json':t.s.sha(root/'rows.json')}})
            self.assertEqual(t.registration(root),1);(root/'rows.json').write_text('changed')
            with self.assertRaises(ValueError):t.registration(root)
if __name__=='__main__':unittest.main()
