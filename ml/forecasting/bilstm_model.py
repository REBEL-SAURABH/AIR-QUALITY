"""The BI-LSTM network, in PyTorch. Only training needs it.

The live service runs the same weights with NumPy (BiLSTMForecaster in forecaster.py).
"""

import torch
import torch.nn as nn

import data  # noqa: F401  (makes forecaster.py importable)
from forecaster import BiLSTMForecaster


class BiLSTM(nn.Module):

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, bidirectional=True, dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, 32), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(32, 1),
        )
        # Start from "no change", i.e. the persistence forecast
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        # Last layer's final state in each direction: both have read all 24 steps
        return self.head(torch.cat([hidden[-2], hidden[-1]], dim=1)).squeeze(1)


def to_forecaster(state, stats):
    """Turn trained weights and sensor statistics into the forecaster the service uses."""
    return BiLSTMForecaster({
        **{name: tensor.detach().numpy().copy() for name, tensor in state.items()},
        **{f"stats_{name}": value for name, value in stats.items()},
    })
