"""Regression tests for merged Week 1 packaging and evidence checks, without GPU or network."""

import ast
import copy
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import torch
from safetensors.torch import save_file

from quant.checkpoint import validate_checkpoint, validate_handoff
from quant.manifest_adapter import load_quant_config
from scripts.audit_week1 import audit
from scripts.build_week1_bundle import build_bundle
from vi_typo_calib.data import write_json

ROOT = Path(__file__).resolve().parents[1]


class HandoffTests(unittest.TestCase):
    def make_checkpoint(self, root):
        cfg = load_quant_config()
        q = cfg['quantization']
        qc = {'quant_method': 'compressed-tensors', 'quantization_status': 'compressed',
              'format': 'pack-quantized', 'ignore': q['ignore'], 'config_groups': {'group_0': {
                  'targets': q['targets'], 'weights': {'num_bits': 4, 'type': 'int', 'strategy': 'group',
                                                      'group_size': 128, 'symmetric': True},
                  'input_activations': None, 'output_activations': None}}}
        write_json(root / 'config.json', {'quantization_config': qc})
        save_file({'layer.weight_packed': torch.zeros((2, 2), dtype=torch.int32),
                   'layer.weight_scale': torch.ones((2, 1), dtype=torch.float16)}, str(root / 'model.safetensors'))
        return cfg, qc

    def test_checkpoint_requires_packed_int4_and_matching_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, qc = self.make_checkpoint(root)
            valid = validate_checkpoint(root, cfg['quantization'])
            hashes = valid['checkpoint_files_sha256']
            save_file({'layer.weight': torch.zeros((2, 2))}, str(root / 'model.safetensors'))
            with self.assertRaisesRegex(ValueError, 'no packed weights'):
                validate_checkpoint(root, cfg['quantization'])
            self.make_checkpoint(root)
            write_json(root / 'tokenizer_config.json', {'changed': True})
            with self.assertRaisesRegex(ValueError, 'hashes changed'):
                validate_checkpoint(root, cfg['quantization'], hashes)

    def test_checkpoint_rejects_wrong_bitwidth_group_or_activation_quantization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, qc = self.make_checkpoint(root)
            for key, value in [('num_bits', 8), ('group_size', 64), ('symmetric', False)]:
                wrong = copy.deepcopy(qc)
                wrong['config_groups']['group_0']['weights'][key] = value
                write_json(root / 'config.json', {'quantization_config': wrong})
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'differs'):
                    validate_checkpoint(root, cfg['quantization'])
            qc['config_groups']['group_0']['input_activations'] = {'num_bits': 8}
            write_json(root / 'config.json', {'quantization_config': qc})
            with self.assertRaisesRegex(ValueError, 'activations'):
                validate_checkpoint(root, cfg['quantization'])

    def test_handoff_requires_verified_reload_and_same_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'checkpoint'
            cfg, _ = self.make_checkpoint(root)
            hashes = validate_checkpoint(root, cfg['quantization'])['checkpoint_files_sha256']
            meta = {'status': 'complete', 'run_id': 'test', 'method': 'mixed_sensitive', 'seed': 17,
                    'model_id': cfg['model_id'], 'model_revision': cfg['model_revision'],
                    'quantization': cfg['quantization'], 'checkpoint_files_sha256': hashes,
                    'audit': {'synthetic_run': False, 'trial_run': True},
                    'reload_verification': {'reload_verified': True}}
            write_json(root.parent / 'run_meta.json', meta)
            self.assertTrue(validate_handoff(root, cfg['model_id'], cfg['model_revision'])['trial_run'])
            with self.assertRaisesRegex(ValueError, 'revision'):
                validate_handoff(root, cfg['model_id'], '0' * 40)
            with self.assertRaisesRegex(ValueError, 'trial'):
                validate_handoff(root, cfg['model_id'], cfg['model_revision'], allow_trial=False)
            meta['status'] = 'unverified'
            write_json(root.parent / 'run_meta.json', meta)
            with self.assertRaisesRegex(ValueError, 'verified reload'):
                validate_handoff(root, cfg['model_id'], cfg['model_revision'])

    def test_missing_gpu_artifacts_never_count_as_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = audit(Path(tmp))
            self.assertFalse(result['week1_complete'])
            self.assertFalse(result['end_to_end_evidence_complete'])
            self.assertTrue(result['data_integrity_ok'])

    def test_bundle_has_all_members_and_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = build_bundle(Path(tmp) / 'bundle.zip')
            with ZipFile(bundle) as archive:
                names = set(archive.namelist())
                for rel in ('quant/awq_runner.py', 'eval/src/run_eval.py', 'configs/tv1_week1.json',
                            'data/tv2/version.json', 'examples/smoke_results/selections/clean_random.seed-17.json',
                            'notebooks/week1_acceptance_kaggle.ipynb'):
                    self.assertIn('vi-typo-calib/' + rel, names)
                self.assertFalse(any('/.cache/' in n or '/.venv/' in n or n.endswith('.safetensors') for n in names))

    def test_all_notebooks_have_python_syntax_and_no_saved_model_outputs(self):
        for path in [*ROOT.glob('notebooks/*.ipynb'), *ROOT.glob('eval/notebooks/*.ipynb')]:
            nb = json.loads(path.read_text(encoding='utf-8'))
            for cell in nb['cells']:
                if cell['cell_type'] == 'code':
                    with self.subTest(path=path):
                        ast.parse(''.join(cell['source']))
                        self.assertEqual(cell['outputs'], [])


if __name__ == '__main__':
    unittest.main()
