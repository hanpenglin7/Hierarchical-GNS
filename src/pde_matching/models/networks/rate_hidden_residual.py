"""Zero-init rate correction from frozen matching hidden."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RateHiddenResidual(nn.Module):
    """Add a hidden-driven residual onto Cyl rate channels after the residual stack.

    Last layer is zero so a warm-started checkpoint stays identity at load.
    Only channels [3, 4] move; velocity and pressure stay unchanged.
    """

    def __init__(self, hidden_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, hidden: Tensor, output: Tensor) -> Tensor:
        if hidden.ndim == 4 and hidden.size(1) == 1:
            hidden = hidden[:, 0]
        if output.ndim == 4 and output.size(1) == 1:
            output = output[:, 0]
        if hidden.ndim != 3 or output.ndim != 3:
            raise ValueError(
                f"RateHiddenResidual expects (T, N, H) hidden and (T, N, C) output, "
                f"got hidden={tuple(hidden.shape)} output={tuple(output.shape)}"
            )
        if hidden.size(0) != output.size(0) or hidden.size(1) != output.size(1):
            raise ValueError(
                f"Hidden/output node mismatch: hidden={tuple(hidden.shape)} "
                f"output={tuple(output.shape)}"
            )
        if output.size(-1) < 5:
            raise ValueError("RateHiddenResidual requires Cyl 6-channel output")
        delta = self.net(hidden)
        corrected = output.clone()
        corrected[..., 3:5] = output[..., 3:5] + delta
        return corrected
