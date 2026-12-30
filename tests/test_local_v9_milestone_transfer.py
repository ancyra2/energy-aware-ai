"""Synthetic split evidence packets;no real research mutation or device use."""
from pathlib import Path
from contextlib import ExitStack,redirect_stdout
from unittest.mock import patch
import io,tempfile,unittest
import local_v9_milestone_transfer as t

class MilestoneTests(unittest.TestCase):
    def fixture(self,root,stack):
        source=root/'source';folder=root/'packet';scratch=root/'scratch';p=source/'artifacts/analysis/example.json';p.parent.mkdir(parents=True);p.write_text('{"test":'+('1'*200)+'}')
        for k,v in [('ROOT',source),('FOLDER',folder),('SCRATCH',scratch),('GROUPS',{'analysis':('artifacts/analysis',)}),('CHUNK',30)]:stack.enter_context(patch.object(t,k,v))
        t.build_group('analysis');t.finalize();return source,folder
    def test_split_verify_restore_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack,redirect_stdout(io.StringIO()):
            root=Path(tmp);source,folder=self.fixture(root,stack);self.assertGreater(len(t.read(folder/'analysis/manifest.json')['chunks']),1)
            self.assertEqual(t.check(folder,source)['files'],1);receiver=root/'receiver';self.assertEqual(t.check(folder,receiver,True)['new_files'],1)
            self.assertEqual(t.check(folder,receiver,True)['new_files'],0);(receiver/'artifacts/analysis/example.json').write_text('conflict')
            with self.assertRaises(ValueError):t.check(folder,receiver,True)
    def test_chunk_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack,redirect_stdout(io.StringIO()):
            source,folder=self.fixture(Path(tmp),stack);part=next((folder/'analysis').glob('*.part*'));part.write_bytes(b'changed')
            with self.assertRaises(ValueError):t.check(folder,source)
    def test_manifest_escape_and_duplicate_groups_rejected(self):
        for kind in ('escape','duplicate'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp,ExitStack() as stack,redirect_stdout(io.StringIO()):
                source,folder=self.fixture(Path(tmp),stack);m=t.read(folder/'manifest.json')
                if kind=='escape':m['groups'][0]['manifest']='../outside.json'
                else:m['groups'].append(m['groups'][0])
                import json
                (folder/'manifest.json').write_text(json.dumps(m))
                with self.assertRaises(ValueError):t.check(folder,source)
if __name__=='__main__':unittest.main()
