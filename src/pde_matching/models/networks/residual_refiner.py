"""One-shot residual refinement on decoded matching windows."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.utils import scatter


class ResidualRefiner(nn.Module):
    """Correct a decoded (T, N, C) window with one edge-aware residual step.

    Zero-initialized output layer keeps warm-started predictions unchanged at
    step 0. Intended for frozen-backbone fine-tuning of the residual only.
    """

    def __init__(self, channels: int, hidden: int = 64):
        super().__init__()
        self.node_encode = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.out = nn.Linear(2 * hidden, channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, predictions: Tensor, edge_index: Tensor) -> Tensor:
        if predictions.ndim != 3:
            raise ValueError("ResidualRefiner expects (T, N, C) predictions")
        src, dst = edge_index
        frames = []
        for step in range(predictions.size(0)):
            state = predictions[step]
            encoded = self.node_encode(state)
            messages = self.edge_mlp(torch.cat((encoded[src], encoded[dst]), dim=-1))
            agg = scatter(messages, dst, dim=0, dim_size=state.size(0), reduce="mean")
            frames.append(state + self.out(torch.cat((encoded, agg), dim=-1)))
        return torch.stack(frames, dim=0)
