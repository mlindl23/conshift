"""Build history features from cached embeddings and saved PCA components."""

import torch
from torch.nn import functional as F
from sklearn.decomposition import PCA

from .config import load_config


def fit_preprocessing(training_hidden, instruction_difference, config=None):
    """Fit PCA on training hidden states and training instruction differences."""
    c = load_config() if config is None else config
    if training_hidden.ndim != 2 or training_hidden.shape[1] != c['hidden_dimension']:
        raise ValueError('Training hidden dimension does not match config')
    if (
        instruction_difference.ndim != 2
        or instruction_difference.shape[1] != c['instruction_dimension']
    ):
        raise ValueError('Instruction dimension does not match config')
    hidden = PCA(
        c['hidden_pca'],
        svd_solver='randomized',
        random_state=c['seed']
    ).fit(training_hidden.cpu().numpy())
    instruction = PCA(
        c['instruction_pca'],
        svd_solver='full'
    ).fit(instruction_difference.cpu().numpy())
    return {
        'hidden_components': torch.tensor(hidden.components_).float(),
        'instruction_components': torch.tensor(instruction.components_).float(),
        'instruction_mean': torch.tensor(instruction.mean_).float()
    }


def build_features(u, h, now, history_instruction, mask, head, preprocessing):
    """Combine hidden shifts, risk changes, and instruction shifts per history slot."""
    current_risk = F.linear(u, head['weight'], head['bias']).sigmoid()
    history_risk = F.linear(h, head['weight'], head['bias']).squeeze(-1).sigmoid()
    adjacent_valid = mask & F.pad(mask[:, :-1], (1, 0), value=False)
    hidden_shift = F.linear(u[:, None] - h, preprocessing['hidden_components'])
    risk_change = (
        history_risk - F.pad(history_risk[:, :-1], (1, 0))
    ) * adjacent_valid
    risk = torch.stack(
        (history_risk, current_risk - history_risk, risk_change),
        -1,
    )
    instruction_shift = F.linear(
        now[:, None] - history_instruction - preprocessing['instruction_mean'],
        preprocessing['instruction_components']
    )
    cosine = (1 - (now[:, None] * history_instruction).sum(-1)).clamp(0, 2)[..., None]
    return torch.cat(
        (hidden_shift, risk, instruction_shift, cosine), -1
    ) * mask[..., None]
