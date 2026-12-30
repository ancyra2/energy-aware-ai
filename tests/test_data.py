"""Tiny local image fixtures; no dataset/network/torch or hardware needed."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import hashlib
from io import StringIO
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, PngImagePlugin

from energy_benchmark.cli import main
from energy_benchmark.data.config import DatasetPolicy, load_policy
from energy_benchmark.data.manifest import audit_dataset, assign_splits, validate_no_leakage, canonical_hash


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'images'
        self.root.mkdir()
        self.policy = DatasetPolicy(('Forest', 'River'), 4, 4, 10000, 42, (.6, .2, .2), 'fixture:local')
        for c, name in enumerate(self.policy.classes):
            (self.root / name).mkdir()
            for i in range(10):
                Image.new('RGB', (4, 4), (c*100+i, 20, 30)).save(self.root/name/f'{i}.png')
        self.config = self.base/'policy.yaml'
        self.config.write_text('classes: [Forest, River]\nwidth: 4\nheight: 4\nmax_file_bytes: 10000\nseed: 42\nratios: [0.6, 0.2, 0.2]\nsource_reference: fixture:local\n')

    def split(self, doc=None, policy=None):
        return assign_splits(doc or audit_dataset(self.root, self.policy), policy or self.policy, acknowledge_image_level=True)

    def test_audit_hashes_mapping_and_source_untouched(self):
        before = {p: p.read_bytes() for p in self.root.rglob('*.png')}
        result = audit_dataset(self.root, self.policy)
        self.assertEqual(result['status'], 'audited')
        self.assertEqual(result['class_to_index'], {'Forest': 0, 'River': 1})
        self.assertEqual(result['class_counts'], {'Forest': 10, 'River': 10})
        self.assertEqual(result['dimension_counts'], {'4x4': 20})
        self.assertFalse(result['source']['archive_verified'])
        self.assertFalse(result['capabilities']['geographic_groups']['available'])
        for row in result['samples']:
            self.assertEqual(row['file_sha256'], hashlib.sha256(before[self.root/row['relative_path']]).hexdigest())
            self.assertIsNone(row['split'])
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_determinism_stratification_rng_and_no_mutation(self):
        doc = audit_dataset(self.root, self.policy)
        original = json.dumps(doc)
        rng = random.getstate()
        a, b = self.split(doc), self.split(doc)
        self.assertEqual(a['samples'], b['samples'])
        self.assertEqual(random.getstate(), rng)
        self.assertEqual(original, json.dumps(doc))
        validate_no_leakage(a['samples'])
        for counts in a['split_metadata']['allocation'].values():
            self.assertEqual([counts[k]['count'] for k in ('train', 'validation', 'test')], [6, 2, 2])

    def test_different_seed_changes_assignment(self):
        a = self.split()
        policy = replace(self.policy, seed=7)
        b = self.split(audit_dataset(self.root, policy), policy)
        self.assertNotEqual(a['samples'], b['samples'])

    def test_relocation_preserves_inventory_and_assignments(self):
        first = self.split()
        moved = self.base/'moved'
        self.root.rename(moved)
        second = assign_splits(audit_dataset(moved, self.policy), self.policy, acknowledge_image_level=True)
        self.assertEqual(first['inventory_sha256'], second['inventory_sha256'])
        self.assertEqual(first['split_metadata']['assignment_sha256'], second['split_metadata']['assignment_sha256'])

    def test_pixel_duplicates_with_different_file_hashes_stay_together(self):
        with Image.open(self.root/'Forest/0.png') as img:
            info = PngImagePlugin.PngInfo(); info.add_text('note', 'different encoding metadata')
            img.save(self.root/'Forest/copy.png', pnginfo=info)
        result = self.split()
        rows = [r for r in result['samples'] if r['relative_path'] in ('Forest/0.png','Forest/copy.png')]
        self.assertNotEqual(rows[0]['file_sha256'], rows[1]['file_sha256'])
        self.assertEqual(rows[0]['decoded_pixel_sha256'], rows[1]['decoded_pixel_sha256'])
        self.assertEqual(rows[0]['split'], rows[1]['split'])
        self.assertTrue(result['duplicate_groups'])
        self.assertTrue(result['split_metadata']['warnings'])

    def test_conflicting_labels_block_split(self):
        (self.root/'River/copy.png').write_bytes((self.root/'Forest/0.png').read_bytes())
        doc = audit_dataset(self.root, self.policy)
        self.assertIn('conflicting_labels', [i['code'] for i in doc['issues']])
        with self.assertRaises(ValueError): self.split(doc)

    def test_byte_identical_copies_remain_in_one_split(self):
        (self.root/'Forest/copy.png').write_bytes((self.root/'Forest/0.png').read_bytes())
        doc = self.split()
        rows = [r for r in doc['samples'] if r['relative_path'] in ('Forest/0.png', 'Forest/copy.png')]
        self.assertEqual(rows[0]['file_sha256'], rows[1]['file_sha256'])
        self.assertEqual(rows[0]['split'], rows[1]['split'])
        validate_no_leakage(doc['samples'])

    def test_cli_fresh_process_does_not_import_torch(self):
        code = ('import sys; from energy_benchmark.cli import main; '
                'result=main(sys.argv[1:]); '
                'assert "torch" not in sys.modules and "torchvision" not in sys.modules; '
                'raise SystemExit(result)')
        result = subprocess.run([sys.executable, '-c', code, 'dataset', '--root', str(self.root),
                                 '--config', str(self.config), '--output-directory', str(self.base/'output')],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['status'], 'audited')

    def test_corrupt_wrong_dimensions_and_grayscale_reported(self):
        (self.root/'Forest/broken.jpg').write_bytes(b'not image')
        Image.new('RGB',(5,4)).save(self.root/'Forest/size.png')
        Image.new('L',(4,4)).save(self.root/'Forest/gray.png')
        doc = audit_dataset(self.root, self.policy)
        self.assertEqual(doc['status'],'invalid')
        self.assertEqual(len(doc['issues']),3)
        self.assertEqual(doc['valid_sample_count'],20)
        with self.assertRaises(ValueError): self.split(doc)

    def test_byte_limit(self):
        doc = audit_dataset(self.root,replace(self.policy,max_file_bytes=10))
        self.assertEqual(doc['valid_sample_count'],0)
        self.assertEqual(len(doc['issues']),20)

    def test_symlinks_nested_and_unknown_entries_rejected(self):
        (self.root/'Forest/link.png').symlink_to(self.root/'Forest/0.png')
        (self.root/'Forest/nested').mkdir()
        (self.root/'unknown').mkdir()
        doc = audit_dataset(self.root,self.policy)
        self.assertEqual(len(doc['issues']),3)
        link = self.base/'alias'; link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError): audit_dataset(link,self.policy)

    def test_missing_empty_class(self):
        for p in (self.root/'River').iterdir(): p.unlink()
        doc = audit_dataset(self.root,self.policy)
        self.assertIn('empty_class',[i['code'] for i in doc['issues']])
        (self.root/'River').rmdir()
        doc = audit_dataset(self.root,self.policy)
        self.assertIn('missing_class',[i['code'] for i in doc['issues']])

    def test_too_few_unique_groups_fail_without_mutation(self):
        for p in (self.root/'Forest').iterdir(): p.write_bytes((self.root/'River/0.png').read_bytes())
        # Remove conflict by using distinct colour for this entire class.
        for p in (self.root/'Forest').iterdir(): Image.new('RGB',(4,4),(250,0,0)).save(p)
        doc = audit_dataset(self.root,self.policy)
        self.assertEqual(doc['status'],'audited')
        with self.assertRaisesRegex(ValueError,'three distinct'): self.split(doc)
        self.assertTrue(all(r['split'] is None for r in doc['samples']))

    def test_explicit_acknowledgement_and_policy_match(self):
        doc = audit_dataset(self.root,self.policy)
        with self.assertRaises(ValueError): assign_splits(doc,self.policy,acknowledge_image_level=False)
        with self.assertRaisesRegex(ValueError,'policies differ'): self.split(doc,replace(self.policy,seed=9))
        doc['samples'][0]['relative_path']='tampered'
        with self.assertRaisesRegex(ValueError,'hash mismatch'): self.split(doc)

    def test_leakage_validator_rejects_duplicate_path_and_hash(self):
        rows=self.split()['samples']
        with self.assertRaises(ValueError): validate_no_leakage(rows+[dict(rows[0])])
        other=next(r for r in rows if r['split']!=rows[0]['split'])
        other['decoded_pixel_sha256']=rows[0]['decoded_pixel_sha256']
        with self.assertRaises(ValueError): validate_no_leakage(rows)

    def test_config_validation(self):
        self.assertEqual(load_policy(self.config),self.policy)
        for change in ({'seed':True},{'ratios':(.5,.2,.2)},{'ratios':(float('nan'),.2,.8)},
                       {'width':0},{'classes':('Forest','Forest')},{'classes':('../Forest',)}):
            with self.subTest(change=change), self.assertRaises(ValueError): replace(self.policy,**change)
        self.config.write_text('unexpected: 1\n')
        with self.assertRaises(ValueError): load_policy(self.config)

    def invoke(self, *flags):
        with redirect_stdout(StringIO()) as out:
            code=main(['dataset','--root',str(self.root),'--config',str(self.config),
                       '--output-directory',str(self.base/'output'),*flags])
        return code,json.loads(out.getvalue())

    def test_cli_audit_split_serialization_and_collision_safe_files(self):
        code, first=self.invoke()
        self.assertEqual(code,0)
        self.assertEqual(first['status'],'audited')
        code, second=self.invoke('--split','--acknowledge-image-level')
        self.assertEqual(code,0)
        doc=json.loads(Path(second['manifest_file']).read_text())
        validate_no_leakage(doc['samples'])
        self.assertEqual(doc['split_metadata']['assignment_sha256'],canonical_hash(doc['samples']))
        self.assertNotEqual(first['manifest_file'],second['manifest_file'])
        self.assertTrue(Path(first['manifest_file']).exists())

    def test_cli_invalid_audit_saved_and_returns_two(self):
        (self.root/'Forest/bad.png').write_bytes(b'bad')
        code, result=self.invoke('--split','--acknowledge-image-level')
        self.assertEqual(code,2)
        doc=json.loads(Path(result['manifest_file']).read_text())
        self.assertIsNone(doc['split_metadata'])
        self.assertEqual(doc['status'],'invalid')

    def test_cli_validation_and_output_inside_source(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit): self.invoke('--split')
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.invoke('--output-directory',str(self.root/'output'))
        self.assertFalse((self.root/'output').exists())

    def test_cli_split_failure_preserves_audit(self):
        for p in (self.root/'Forest').iterdir(): Image.new('RGB',(4,4),(250,0,0)).save(p)
        code, result=self.invoke('--split','--acknowledge-image-level')
        self.assertEqual(code,2)
        doc=json.loads(Path(result['manifest_file']).read_text())
        self.assertEqual(doc['status'],'split_failed')
        self.assertIsNone(doc['split_metadata'])
        self.assertTrue(all(r['split'] is None for r in doc['samples']))
