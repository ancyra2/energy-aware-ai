"""Small transfer fixtures; no models, sensors or measured workloads."""
import json
from pathlib import Path
import tempfile
import unittest

import pi_v6_results_transfer as transfer


class PiResultsTransferTests(unittest.TestCase):
    def fixture(self, root):
        def put(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
        for stage, count in (('readiness', 18), ('main', 54)):
            folder = root/transfer.RESULTS/stage
            put(folder/'summary.json', {'status': 'completed', 'completed_count': count,
                'failed_count': 0, 'not_attempted_count': 0, 'forecast_seal_sha256': transfer.FORECAST})
            output = folder/'audit-output.json'
            put(output, {'fixture': True})
            put(folder/'audit-v2-provenance.json', {'stage': stage,
                'forecast_seal_sha256': transfer.FORECAST,
                'audit_output': str(output.relative_to(root)), 'audit_output_sha256': transfer.digest(output)})
        put(root/transfer.REGISTRATION/'target.json', {'fixture': True})

    def test_roundtrip_preserves_bytes_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as other:
            root = Path(tmp); target = Path(other)
            self.fixture(root)
            result = transfer.build(root)
            self.assertEqual(result['files'], 7)
            import shutil
            shutil.copytree(root/transfer.DIRECTORY, target/transfer.DIRECTORY)
            self.assertEqual(transfer.transfer('restore', target)['new_files'], 7)
            self.assertEqual(transfer.transfer('restore', target)['new_files'], 0)
            self.assertEqual(transfer.transfer('verify', target)['files'], 7)

    def test_conflicting_existing_result_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root); transfer.build(root)
            path = root/transfer.REGISTRATION/'target.json'; path.write_text('owner evidence')
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                transfer.transfer('restore', root)
            self.assertEqual(path.read_text(), 'owner evidence')

    def test_incomplete_stage_is_not_packaged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            p = root/transfer.RESULTS/'main/summary.json'
            data = json.loads(p.read_text()); data['completed_count'] = 53; p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                transfer.build(root)
            self.assertFalse((root/transfer.DIRECTORY).exists())

    def test_changed_audit_output_is_not_packaged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            (root/transfer.RESULTS/'main/audit-output.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'audit output changed'):
                transfer.build(root)


if __name__ == '__main__':
    unittest.main()
