"""Load cached tensors and check their shapes, labels, and hidden-state norms."""

import torch

from .config import load_config


def load_bundle(path, max_samples=None, config=None):
    c = load_config() if config is None else config
    raw_dim = c['hidden_pca'] + 3 + c['instruction_pca'] + 1
    data = torch.load(path, map_location='cpu', weights_only=True)
    for key in ('u', 'raw', 'mask', 'labels'):
        if key not in data:
            raise ValueError('Missing bundle field: ' + key)
    n = len(data['u'])
    if (
        data['u'].shape != (n, c['hidden_dimension'])
        or data['raw'].shape != (n, c['history'], raw_dim)
        or data['mask'].shape != (n, c['history'])
    ):
        raise ValueError(
            f"Expected u[N,{c['hidden_dimension']}], "
            f"raw[N,{c['history']},{raw_dim}], mask[N,{c['history']}]"
        )
    if data['mask'].dtype != torch.bool:
        raise ValueError('mask must be boolean')
    if (
        data['labels'].shape != (n,)
        or not ((data['labels'] == 0) | (data['labels'] == 1)).all()
    ):
        raise ValueError('Invalid labels')
    for key in ('u', 'raw', 'labels'):
        if not torch.isfinite(data[key]).all():
            raise ValueError('Nonfinite ' + key)
    norms = data['u'].norm(dim=-1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=1e-05):
        raise ValueError('u must be L2 normalized')
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError('max_samples must be positive')
        data = {k: x[:max_samples] for k, x in data.items()}
    return data


def inputs(data, indices=slice(None)):
    return tuple(data[key][indices] for key in ('u', 'raw', 'mask'))
