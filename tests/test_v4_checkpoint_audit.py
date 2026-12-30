"""Fixture/tiny-meta tests for the V4 read-only checkpoint audit boundaries."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    import audit_v4_checkpoints as audit


def specs() -> dict:
    return {row['model']: row for row in yaml.safe_load((ROOT / audit.DESIGN).read_text())['new_models']}


def history(full_scores: list[float] | None = None, head_score: float = .8) -> list[dict[str, str]]:
    scores = [.81 + i / 100 for i in range(8)] if full_scores is None else full_scores
    rows = []
    for phase, epoch, score in [('head', 1, head_score)] + [('full', i + 1, s) for i, s in enumerate(scores)]:
        values = [phase, str(epoch), '0.1', '0.8', '0.8', '0.1', '0.8', str(score),
                  '0.001' if phase == 'head' else '0.0001', '1.0']
        rows.append(dict(zip(audit.HISTORY_FIELDS, values)))
    return rows


class ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.expected = audit.expected_contract(specs(), {'source': 'fixture'}, ['a', 'b'])
        self.document = {'training_contract_sha256': audit.canonical_hash(self.expected),
                         'contract': copy.deepcopy(self.expected)}

    def test_registered_full_contract_and_split_are_required(self) -> None:
        self.assertEqual(audit.validate_contract(self.document, self.expected),
                         audit.canonical_hash(self.expected))
        for key, value in [('batch_size', 16), ('finetune_epochs', 1), ('quick_test', True),
                           ('enumeration_sha256', 'changed'), ('source_hashes', {'source': 'changed'})]:
            with self.subTest(key=key):
                document = copy.deepcopy(self.document)
                document['contract'][key] = value
                document['training_contract_sha256'] = audit.canonical_hash(document['contract'])
                with self.assertRaisesRegex(ValueError, 'Registered training'):
                    audit.validate_contract(document, self.expected)

    def test_boolean_cannot_substitute_for_one_head_epoch(self) -> None:
        document = copy.deepcopy(self.document)
        document['contract']['head_epochs'] = True
        document['training_contract_sha256'] = audit.canonical_hash(document['contract'])
        with self.assertRaisesRegex(ValueError, 'Registered training'):
            audit.validate_contract(document, self.expected)

    def test_model_role_and_order_cannot_be_rewritten(self) -> None:
        for mutation in ('role', 'order'):
            with self.subTest(mutation=mutation):
                document = copy.deepcopy(self.document)
                if mutation == 'role':
                    document['contract']['model_specifications']['alexnet']['role'] = 'development'
                else:
                    document['contract']['model_order'].reverse()
                document['training_contract_sha256'] = audit.canonical_hash(document['contract'])
                with self.assertRaisesRegex(ValueError, 'Registered training'):
                    audit.validate_contract(document, self.expected)

    def test_inconsistent_root_digest_fails(self) -> None:
        self.document['training_contract_sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            audit.validate_contract(self.document, self.expected)

    def test_runtime_versions_recorded_without_forcing_local_version(self) -> None:
        runtime = {key: 'fixture' for key in audit.RUNTIME_FIELDS}
        runtime.update(device='cuda', amp_enabled=True,
                       reference_precision='CUDA FP16 autocast; FP32 parameter storage',
                       torch_version='2.11.0+cu130', torchvision_version='0.26.0+cu130')
        audit.validate_runtime(runtime)
        runtime['amp_enabled'] = False
        with self.assertRaisesRegex(ValueError, 'CUDA AMP'):
            audit.validate_runtime(runtime)

    def test_missing_changed_and_outside_sources_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            path = repo / 'registered.json'
            path.write_text('{}')
            fingerprint = audit.digest(path)
            self.assertEqual(audit.verify_hashes(repo, {'registered.json': fingerprint}),
                             {'registered.json': fingerprint})
            path.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                audit.verify_hashes(repo, {'registered.json': fingerprint})
            with self.assertRaisesRegex(ValueError, 'Missing source'):
                audit.verify_hashes(repo, {'missing.json': fingerprint})
            with self.assertRaisesRegex(ValueError, 'outside repository'):
                audit.verify_hashes(repo, {'../outside.json': fingerprint})

    def test_nonfinite_json_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'bad.json'
            path.write_text('{"metric":NaN}')
            with self.assertRaisesRegex(ValueError, 'Nonfinite JSON'):
                audit.load_json(path)


class RecordConsistencyTests(unittest.TestCase):
    def test_complete_history_matches_best_validation_epoch(self) -> None:
        result = audit.validate_history(history(), .88)
        self.assertEqual(result['full_epochs_completed'], 8)
        self.assertEqual(result['selected_validation_epoch'], {'phase': 'full', 'epoch': 8})

    def test_early_stopping_retains_best_head_and_fresh_phase_scheduler(self) -> None:
        result = audit.validate_history(history([.80, .81, .82], head_score=.9), .9)
        self.assertEqual(result['full_epochs_completed'], 3)
        self.assertEqual(result['selected_validation_epoch'], {'phase': 'head', 'epoch': 1})

    def test_scheduler_reduction_is_verified_after_second_bad_epoch(self) -> None:
        rows = history([.81, .80, .79], head_score=.9)
        rows[-1]['lr'] = '.00005'
        audit.validate_history(rows, .9)
        rows[-1]['lr'] = '.0001'
        with self.assertRaisesRegex(ValueError, 'scheduler LR'):
            audit.validate_history(rows, .9)

    def test_short_wrong_selected_nonfinite_or_reordered_history_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, 'stopping condition'):
            audit.validate_history(history([.81]), .81)
        with self.assertRaisesRegex(ValueError, 'selection'):
            audit.validate_history(history(), .99)
        rows = history()
        rows[1]['train_loss'] = 'nan'
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            audit.validate_history(rows, .88)
        rows = history()
        rows[2]['epoch'] = '1'
        with self.assertRaisesRegex(ValueError, 'order mismatch'):
            audit.validate_history(rows, .88)

    def test_class_report_support_and_aggregates_are_checked(self) -> None:
        report = {name: {'precision': .5, 'recall': .5, 'f1-score': .5, 'support': 2}
                  for name in ('a', 'b')}
        report.update({'accuracy': .5, 'macro avg': {'precision': .5, 'recall': .5,
                       'f1-score': .5, 'support': 4}, 'weighted avg': {'precision': .5,
                       'recall': .5, 'f1-score': .5, 'support': 4}})
        audit.validate_report(report, {'a': 2, 'b': 2}, .5, .5)
        report['a']['support'] = 3
        with self.assertRaisesRegex(ValueError, 'class support'):
            audit.validate_report(report, {'a': 2, 'b': 2}, .5, .5)
        report['a']['support'] = 2
        report['macro avg']['f1-score'] = .6
        with self.assertRaisesRegex(ValueError, 'macro avg f1'):
            audit.validate_report(report, {'a': 2, 'b': 2}, .5, .5)


class MetaStateTests(unittest.TestCase):
    def model(self):
        with torch.device('meta'):
            return torch.nn.Linear(3, 10)

    def test_strict_meta_load_reports_storage_proxy_without_forward(self) -> None:
        model = self.model()
        with patch.object(model, 'forward', side_effect=AssertionError('no numerical forward')):
            result = audit.verify_meta_state(model.state_dict(), model)
        self.assertEqual(result['parameter_count'], 40)
        self.assertEqual(result['fp32_parameter_storage_bytes'], 160)
        self.assertTrue(result['strict_meta_state_load'])
        self.assertFalse(result['numeric_tensor_contents_verified'])

    def test_missing_keys_bad_shapes_dtypes_and_numeric_storage_are_rejected(self) -> None:
        for corruption in ('key', 'shape', 'dtype', 'cpu'):
            with self.subTest(corruption=corruption):
                model = self.model()
                state = model.state_dict()
                if corruption == 'key':
                    state.pop('bias')
                elif corruption == 'shape':
                    state['weight'] = torch.empty((10, 4), device='meta')
                elif corruption == 'dtype':
                    state['weight'] = torch.empty((10, 3), device='meta', dtype=torch.float16)
                else:
                    state['weight'] = torch.empty((10, 3), device='cpu')
                with self.assertRaises(ValueError):
                    audit.verify_meta_state(state, model)

    def test_meta_builder_disallows_pretrained_weights(self) -> None:
        helper_spec = importlib.util.spec_from_file_location('v4_audit_test_helpers', ROOT / audit.SUPPORT)
        helpers = importlib.util.module_from_spec(helper_spec)
        helper_spec.loader.exec_module(helpers)
        tiny = self.model()
        with patch.object(helpers, 'build_model', return_value=tiny) as factory:
            result = audit.meta_model('googlenet', specs(), helpers)
        self.assertIs(result, tiny)
        self.assertFalse(factory.call_args.kwargs['pretrained'])
        self.assertFalse(result.training)


if __name__ == '__main__':
    unittest.main()
