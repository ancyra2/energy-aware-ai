"""Archive path/hash/collision fixtures; no network or model loading."""
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

import pi_v6_transfer as transfer


class TransferTests(unittest.TestCase):
    def archive(self,root,pairs):
        seal_name=str(transfer.pi.REG/'seal.json');seal=b'{"fixture":true}'
        pairs=[*pairs,(seal_name,seal)];path=root/transfer.ARCHIVE;path.parent.mkdir(parents=True)
        records=[]
        with tarfile.open(path,'w:gz') as tar:
            for name,data in pairs:
                item=tarfile.TarInfo(name);item.size=len(data);tar.addfile(item,io.BytesIO(data))
                records.append({'path':name,'size_bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'executable':False})
        transfer.pi.save(root/transfer.MANIFEST,{'version':'v6-pi-support-v1-20261104','archive':str(transfer.ARCHIVE),
            'sha256':transfer.digest(path),'pi_registration_seal_sha256':hashlib.sha256(seal).hexdigest(),'members':records})

    def test_identical_restore_is_safe_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.archive(root,[('artifacts/fixture.txt',b'fixture')])
            first=transfer.restore(root);second=transfer.restore(root)
            self.assertEqual(first['new_files'],2);self.assertEqual(second['new_files'],0)
            self.assertEqual((root/'artifacts/fixture.txt').read_bytes(),b'fixture')

    def test_conflict_rejects_before_any_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.archive(root,[('artifacts/new.txt',b'new'),('artifacts/conflict.txt',b'expected')])
            p=root/'artifacts/conflict.txt';p.parent.mkdir();p.write_bytes(b'owner data')
            with self.assertRaisesRegex(ValueError,'no overwrite'):transfer.restore(root)
            self.assertFalse((root/'artifacts/new.txt').exists());self.assertEqual(p.read_bytes(),b'owner data')

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.archive(root,[('artifacts/../../escape.txt',b'escape')])
            with self.assertRaisesRegex(ValueError,'Unsafe transfer'):transfer.restore(root)

    def test_archive_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.archive(root,[])
            with (root/transfer.ARCHIVE).open('ab') as f:f.write(b'corruption')
            with self.assertRaisesRegex(ValueError,'SHA-256 mismatch'):transfer.restore(root)


if __name__=='__main__':unittest.main()
