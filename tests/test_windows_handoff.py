"""Synthetic restore checks only; no research files, models or devices loaded."""
import copy
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

import bootstrap_windows as bootstrap
import windows_transfer as transfer


class WindowsTransferTests(unittest.TestCase):
    def fixture(self, directory, name='artifacts/results/example.json', content=b'{"energy":null}'):
        asset = directory / 'windows-fixture-001.tar.gz'
        with tarfile.open(asset, 'w:gz') as archive:
            info = tarfile.TarInfo(name); info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
        member = dict(path=name, size_bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
        data = dict(schema_version='1.0', assets=[dict(asset=asset.name, group='results',
                    size_bytes=asset.stat().st_size, sha256=transfer.digest(asset), members=[member])])
        return data, asset, name

    def test_roundtrip_resume_verify_and_conflicting_file(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base = Path(tmp); root = base / 'checkout'; root.mkdir()
            data, _, name = self.fixture(base)
            self.assertEqual(transfer.restore(root, base, data, [])['restored'], 1)
            self.assertEqual(transfer.restore(root, base, data, [])['identical_existing'], 1)
            self.assertEqual(transfer.verify(root, data, [])['files'], 1)
            (root / name).write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                transfer.restore(root, base, data, [])
            self.assertEqual((root / name).read_text(), 'changed')

    def test_corrupt_download_rejected_before_any_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); root = base / 'checkout'; root.mkdir()
            data, asset, _ = self.fixture(base)
            asset.write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, 'corrupted'):
                transfer.restore(root, base, data, [])
            self.assertEqual(list(root.iterdir()), [])

    def test_member_digest_mismatch_leaves_no_partial_file(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base = Path(tmp); root = base / 'checkout'; root.mkdir()
            data, _, name = self.fixture(base)
            data['assets'][0]['members'][0]['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                transfer.restore(root, base, data, [])
            self.assertFalse((root / name).exists())
            self.assertEqual(list(root.rglob('.windows-restore-*')), [])

    def test_manifest_path_validation_and_case_collisions(self):
        for name in ('../escape', '/absolute', 'artifacts/../escape', 'artifacts/CON.txt',
                     'artifacts/a\\b', 'artifacts/end.', 'artifacts/C:drive', 'other/file'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                transfer.relative_name(name)
        with tempfile.TemporaryDirectory() as tmp:
            data, _, _ = self.fixture(Path(tmp))
            other = copy.deepcopy(data['assets'][0]['members'][0])
            other['path'] = other['path'].upper()
            # Keep a permitted payload root while colliding on the rest of the path.
            other['path'] = 'artifacts/' + other['path'].split('/', 1)[1]
            data['assets'][0]['members'].append(other)
            with self.assertRaisesRegex(ValueError, 'case-colliding'):
                transfer.validated(data)

    def test_tar_symlink_and_unexpected_member_rejected(self):
        for link in (True, False):
            with self.subTest(link=link), tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                base = Path(tmp); root = base / 'checkout'; root.mkdir()
                data, asset, name = self.fixture(base)
                with tarfile.open(asset, 'w:gz') as archive:
                    info = tarfile.TarInfo(name if link else 'artifacts/extra')
                    if link: info.type = tarfile.SYMTYPE; info.linkname = '../../escape'
                    archive.addfile(info)
                data['assets'][0].update(size_bytes=asset.stat().st_size, sha256=transfer.digest(asset))
                with self.assertRaisesRegex(ValueError, 'Unexpected/nonregular'):
                    transfer.restore(root, base, data, [])
                self.assertEqual(list(root.iterdir()), [])

    def test_symlink_parent_escape_and_unknown_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); root = base / 'checkout'; root.mkdir()
            (root / 'artifacts').symlink_to(base, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'escapes'):
                transfer.target(root, 'artifacts/file')
            data, _, _ = self.fixture(base)
            with self.assertRaisesRegex(ValueError, 'Unknown groups'):
                transfer.chosen_assets(data, ['typo'])

    def test_historical_path_mapping_keeps_source_unchanged(self):
        root = Path('/new/checkout')
        value = '/old/linux/checkout/artifacts/results/example.json'
        result = transfer.resolve_saved_path(root, value, '/old/linux/checkout')
        self.assertEqual(result, root / 'artifacts/results/example.json')
        self.assertEqual(value, '/old/linux/checkout/artifacts/results/example.json')
        with self.assertRaises(ValueError):
            transfer.resolve_saved_path(root, '/unregistered/file', '/old/linux/checkout')


class WindowsBootstrapTests(unittest.TestCase):
    def test_plan_uses_separate_environment_and_no_hardware_extras(self):
        root = Path('/project with spaces')
        commands = bootstrap.commands(root, 'python', False)
        self.assertEqual(commands[0], ['python', '-m', 'venv', str(root / '.venv-windows')])
        self.assertIn('--only-binary=:all:', commands[1])
        self.assertIn('--no-deps', commands[2])
        self.assertTrue(commands[1][-1].endswith('windows-analysis.txt'))
        self.assertNotIn('torch', repr(commands))
        self.assertNotIn('powershell', repr(commands).lower())

    def test_optional_authoring_reuses_existing_environment(self):
        commands = bootstrap.commands(Path('/project'), 'python', True, existing=True)
        self.assertEqual(len(commands), 2)
        self.assertTrue(commands[0][-1].endswith('windows-authoring.txt'))


if __name__ == '__main__':
    unittest.main()
