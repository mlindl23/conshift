"""Add a GRU correction from valid history slots to a frozen current-turn logit."""

import torch
from torch import nn
from torch.nn import functional as F

from .config import load_config


def hard_pairs(current, labels, generator, limit=None, sample_factor=None):
    """Sample positive-negative pairs and keep those with the lowest current-logit margins."""
    if limit is None or sample_factor is None:
        config = load_config()
        limit = config['hard_pair_limit'] if limit is None else limit
        if sample_factor is None:
            sample_factor = config['hard_pair_sample_factor']
    pos = torch.where(labels == 1)[0]
    neg = torch.where(labels == 0)[0]
    if not len(pos) or not len(neg):
        return (pos[:0], neg[:0])
    size = min(limit * sample_factor, max(len(pos), len(neg)) * sample_factor)
    p = pos[torch.randint(len(pos), (size,), generator=generator)]
    n = neg[torch.randint(len(neg), (size,), generator=generator)]
    order = torch.argsort(current[p] - current[n], stable=True)[:limit]
    return (p[order], n[order])


class ConShift(nn.Module):
    def __init__(self, head, config=None):
        super().__init__()
        self.config = load_config() if config is None else config
        c = self.config
        if head['weight'].shape[1] != c['hidden_dimension']:
            raise ValueError('Head dimension does not match config')
        self.head = nn.Linear(head['weight'].shape[1], 1)
        self.head.load_state_dict(head)
        self.head.requires_grad_(False)
        self.instruction_projection = nn.Linear(
            c['instruction_pca'],
            c['instruction_projection'],
            bias=False
        )
        self.encoder = nn.GRU(
            c['hidden_pca'] + 3 + c['instruction_projection'] + 1,
            c['gru_hidden'],
            batch_first=True
        )
        self.correction = nn.Linear(c['gru_hidden'], 1, bias=False)
        nn.init.zeros_(self.correction.weight)

    def forward(self, u, raw, mask, mode='full', details=False):
        if mode not in (
            'full',
            'without_history',
            'without_instruction_shift',
            'without_learned_projection'
        ):
            raise ValueError(mode)
        current = self.head(u).flatten()
        hidden_shift, risk, instruction_shift, cosine = torch.split(
            raw,
            (self.config['hidden_pca'], 3, self.config['instruction_pca'], 1),
            -1
        )
        semantic = self.instruction_projection(instruction_shift)
        if mode == 'without_learned_projection':
            semantic = torch.zeros_like(semantic)
        instruction = torch.cat((semantic, cosine), -1)
        if mode == 'without_instruction_shift':
            instruction = torch.zeros_like(instruction)
        history_features = torch.cat((hidden_shift, risk, instruction), -1) * mask[..., None]
        state = u.new_zeros(1, len(u), self.config['gru_hidden'])
        for slot in range(mask.shape[1]):
            _, proposed = self.encoder(history_features[:, slot:slot + 1], state)
            state = torch.where(mask[:, slot][None, :, None], proposed, state)
        correction = self.correction(state[0]).flatten() * mask.any(1)
        if mode == 'without_history':
            correction = correction * 0
        if details:
            return current + correction, current, correction
        return current + correction

    def objective(self, inputs, labels, generator):
        logits, current, _ = self(*inputs, details=True)
        positive, negative = hard_pairs(
            current.detach(),
            labels,
            generator,
            self.config['hard_pair_limit'],
            self.config['hard_pair_sample_factor']
        )
        if len(positive):
            ranking = F.softplus(logits[negative] - logits[positive]).mean()
        else:
            ranking = logits.sum() * 0

        classification = F.binary_cross_entropy_with_logits(logits, labels)
        regularization = sum(
            parameter.square().sum()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        return (
            classification
            + self.config['ranking_weight'] * ranking
            + self.config['l2_weight'] * regularization
        )
