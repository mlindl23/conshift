"""Apply CPU runtime settings before importing numerical libraries."""

import os

from .config import load_config


def setup(config=None):
    config = load_config() if config is None else config
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = str(config['threads'])
    import random
    import numpy as np
    import torch
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.set_num_threads(config['threads'])
    torch.set_num_interop_threads(config['interop_threads'])
    torch.use_deterministic_algorithms(config['deterministic'])
