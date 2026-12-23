"""Load and validate model, training, and CPU runtime settings."""

from pathlib import Path
import math
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / 'configs' / 'conshift.yaml'


def load_config(path=None):
    with Path(path or DEFAULT_CONFIG).open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError('Config must be a YAML mapping')
    positive_ints = (
        'threads',
        'interop_threads',
        'history',
        'hidden_dimension',
        'instruction_dimension',
        'hidden_pca',
        'instruction_pca',
        'instruction_projection',
        'gru_hidden',
        'batch_size',
        'max_epochs',
        'patience',
        'hard_pair_limit',
        'evaluation_max_samples',
        'hard_pair_sample_factor'
    )
    for key in positive_ints:
        value = config.get(key)
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    if type(config.get('seed')) is not int or not 0 <= config['seed'] < 2 ** 32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    for key in (
        'learning_rate',
        'gradient_clip',
        'min_delta',
        'ranking_weight',
        'l2_weight',
        'weight_decay'
    ):
        value = config.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{key} must be a finite nonnegative number')
    if config['learning_rate'] == 0 or config['gradient_clip'] == 0:
        raise ValueError('learning_rate and gradient_clip must be positive')
    if config.get('device') != 'cpu' or config.get('workers') != 0:
        raise ValueError('This implementation requires device cpu and workers 0')
    if type(config.get('deterministic')) is not bool:
        raise ValueError('deterministic must be boolean')
    if (
        config['hidden_pca'] > config['hidden_dimension']
        or config['instruction_pca'] > config['instruction_dimension']
    ):
        raise ValueError('PCA dimensions cannot exceed embedding dimensions')
    return config
