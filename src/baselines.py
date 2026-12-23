"""Linear baselines using frozen hidden states and a constant training prior."""

import torch
from torch import nn

from .config import load_config


class OriginalProbe(nn.Module):
    def __init__(self, hidden_dim=None):
        super().__init__()
        hidden_dim = load_config()['hidden_dimension'] if hidden_dim is None else hidden_dim
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, u, delta=None, distance=None):
        return self.head(u).squeeze(-1)


class TextOnlyBaseline(OriginalProbe):
    """Combine the current hidden state with its difference from the previous turn."""

    def __init__(self, hidden_dim=None):
        hidden_dim = load_config()['hidden_dimension'] if hidden_dim is None else hidden_dim
        super().__init__(2 * hidden_dim)

    def forward(self, u, delta, distance=None):
        return self.head(torch.cat((u, delta), -1)).squeeze(-1)


class ConstantPrior(nn.Module):
    def __init__(self, training_prevalence):
        super().__init__()
        if not 0 <= training_prevalence <= 1:
            raise ValueError('Invalid training prevalence')
        self.register_buffer('probability', torch.tensor(float(training_prevalence)))

    def forward(self, u):
        return self.probability.expand(len(u))
