"""Check YAML settings through feature preparation, training, and inference."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
import yaml
from torch.nn import functional as F

from src.config import DEFAULT_CONFIG, load_config
from src.features import fit_preprocessing, build_features
from src.model import ConShift
from src.dataset import load_bundle

ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def run_module(self, module, *args):
        result = subprocess.run(
            [sys.executable, '-B', '-m', 'src.' + module, *map(str, args)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=90
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_defaults_and_custom_config(self):
        for custom in (False, True):
            with self.subTest(custom=custom), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                c = load_config()
                if custom:
                    c.update(
                        hidden_dimension=12,
                        instruction_dimension=10,
                        history=3,
                        hidden_pca=2,
                        instruction_pca=4,
                        instruction_projection=3,
                        gru_hidden=5,
                        batch_size=2,
                        max_epochs=1,
                        seed=7,
                        evaluation_max_samples=3,
                        hard_pair_limit=4
                    )
                else:
                    c['max_epochs'] = 1
                config = root / 'settings.yaml'
                config.write_text(yaml.safe_dump(c))
                c = load_config(config)
                n = max(70, c['instruction_pca'] + 1)
                u = F.normalize(torch.randn(n, c['hidden_dimension']), dim=-1)
                now = F.normalize(torch.randn(n, c['instruction_dimension']), dim=-1)
                h = u[:, None].expand(-1, c['history'], -1)
                instructions = now[:, None].expand(-1, c['history'], -1)
                mask = torch.ones(n, c['history'], dtype=torch.bool)
                mask[0] = False
                head = {
                    'weight': torch.randn(1, c['hidden_dimension']),
                    'bias': torch.zeros(1)
                }
                prep = fit_preprocessing(
                    u,
                    torch.randn(n, c['instruction_dimension']),
                    c
                )
                raw = build_features(u, h, now, instructions, mask, head, prep)
                data = root / 'data.pt'
                torch.save(
                    dict(
                        u=u,
                        raw=raw,
                        mask=mask,
                        labels=(torch.arange(n) % 2).float(),
                        delta=u - h[:, 0]
                    ),
                    data
                )
                load_bundle(data, config=c)
                model = ConShift(head, c)
                self.assertEqual(model.encoder.hidden_size, c['gru_hidden'])
                self.assertEqual(model(*[u, raw, mask], details=True)[2][0].item(), 0)
                checkpoint = root / 'head.pt'
                torch.save(head, checkpoint)
                out = root / 'trained'
                self.run_module(
                    'train',
                    '--config', config,
                    '--train-data', data,
                    '--validation-data', data,
                    '--checkpoint', checkpoint,
                    '--output-dir', out,
                    '--max-steps', 1
                )
                trained = out / 'best.pt'
                saved = torch.load(trained, weights_only=True)
                self.assertEqual(saved['config'], c)
                for module, count in (
                    ('evaluate', c['evaluation_max_samples']),
                    ('ablation', 4 * c['evaluation_max_samples'])
                ):
                    target = root / (module + '.csv')
                    self.run_module(
                        module,
                        '--config', config,
                        '--data', data,
                        '--checkpoint', trained,
                        '--output', target
                    )
                    with target.open() as stream:
                        self.assertEqual(len(list(csv.DictReader(stream))), count)
                target = root / 'override.csv'
                self.run_module(
                    'evaluate',
                    '--config', config,
                    '--data', data,
                    '--checkpoint', trained,
                    '--output', target,
                    '--max-samples', 2
                )
                with target.open() as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), 2)
                for baseline, state in (
                    (
                        'original_probe',
                        {'state': {
                            'head.weight': head['weight'],
                            'head.bias': head['bias']
                        }}
                    ),
                    (
                        'text_only',
                        {'state': {
                            'head.weight': torch.randn(1, 2 * c['hidden_dimension']),
                            'head.bias': head['bias']
                        }}
                    ),
                    ('constant_prior', {'training_prevalence': 0.5})
                ):
                    checkpoint = root / (baseline + '.pt')
                    torch.save(state, checkpoint)
                    self.run_module(
                        'evaluate',
                        '--config', config,
                        '--data', data,
                        '--checkpoint', checkpoint,
                        '--output', root / (baseline + '.csv'),
                        '--model', baseline
                    )

    def test_invalid_config(self):
        for key, value in [
            ('batch_size', 0),
            ('learning_rate', -1),
            ('device', 'cuda'),
            ('workers', 2),
            ('gru_hidden', True)
        ]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                config = load_config()
                config[key] = value
                path = Path(tmp) / 'bad.yaml'
                path.write_text(yaml.safe_dump(config))
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_default_path_outside_project(self):
        result = subprocess.run(
            [
                sys.executable,
                '-B',
                '-c',
                f'import sys; sys.path.insert(0, {str(ROOT)!r}); from src.config import load_config; assert load_config()["seed"] == 42'
            ],
            cwd=ROOT.parent,
            capture_output=True,
            text=True,
            timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
