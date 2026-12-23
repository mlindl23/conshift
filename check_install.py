"""Check Python syntax, model and data imports, and command-line help."""

import ast
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    from src.config import load_config
    load_config()
    print('CONFIG OK', flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
    env.pop('PYTHONPATH', None)
    for path in sorted((root / 'src').glob('*.py')):
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        print('SYNTAX ' + path.name, flush=True)
    subprocess.run(
        [
            sys.executable,
            '-B',
            '-c',
            'import src.model, src.baselines, src.features, src.dataset; print("IMPORT OK")'
        ],
        cwd=root,
        env=env,
        check=True,
        timeout=60
    )
    for module in ('train', 'evaluate', 'ablation'):
        subprocess.run(
            [sys.executable, '-B', '-m', 'src.' + module, '--help'],
            cwd=root,
            env=env,
            check=True,
            timeout=30
        )
    print('DONE installation checks; no training or inference performed', flush=True)


if __name__ == '__main__':
    main()
