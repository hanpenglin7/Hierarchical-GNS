"""Train-time low-rank modal residual on a scored support (Sphere cloth).

Oracle capacity screens show rank-48 all-channel Laplacian residuals clear the
Sphere bar when coefficients come from the true residual. This module keeps the
same modal structure, predicts coefficients from the decoded window, and stays
identity at init via a zero output scale.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _cloth_support(properties: Tensor | None, n: int, device, dtype) -> Tensor:
    if properties is not None and properties.size(-1) >= 3:
        role = properties[:, :3].argmax(dim=-1)
        return role == 0
    return torch.ones(n, device=device, dtype=torch.bool)


def _laplacian_modes(n: int, edge_index: Tensor, support: Tensor, rank: int) -> Tensor:
    """Build spectrally weighted interior Laplacian modes on `support` nodes."""
    src, dst = edge_index
    keep = support[src] & support[dst] & (src != dst)
    src, dst = src[keep], dst[keep]
    device = edge_index.device
    dtype = torch.float64
    degree = torch.zeros(n, device=device, dtype=dtype)
    if src.numel():
        ones = torch.ones(src.numel(), device=device, dtype=dtype)
        degree.scatter_add_(0, src.long(), ones)
        degree.scatter_add_(0, dst.long(), ones)
    idx = support.nonzero(as_tuple=False).view(-1)
    m = int(idx.numel())
    if m == 0:
        return torch.zeros(n, 1, device=device, dtype=torch.float32)
    lap = torch.diag(degree[idx])
    remap = torch.full((n,), -1, device=device, dtype=torch.long)
    remap[idx] = torch.arange(m, device=device)
    if src.numel():
        a = remap[src.long()]
        b = remap[dst.long()]
        lap[a, b] -= 1.0
        lap[b, a] -= 1.0
    # eigh on the small cloth Laplacian (m ~ cloth nodes)
    vals, vecs = torch.linalg.eigh(lap)
    rank = max(1, min(rank, m))
    weights = 1.0 / vals[:rank].clamp_min(1e-6).sqrt()
    modes = torch.zeros(n, rank, device=device, dtype=dtype)
    modes[idx] = vecs[:, :rank] * weights
    modes = modes / (modes.norm(dim=0, keepdim=True) + 1e-12)
    return modes.to(dtype=torch.float32)


class ModalResidualRefiner(nn.Module):
    """Add modes @ coeffs(pred) with zero-init scale so warmstarts stay intact.

    If vel_only=True and channels>=6, only velocity channels (last 3) are corrected.
    Lit inspiration: residual-dynamics papers prefer Δv over Δx; Sphere oracle is vel-dom.
    """

    def __init__(
        self,
        channels: int,
        rank: int = 48,
        hidden: int = 128,
        vel_only: bool = False,
        cpu_basis: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.rank = rank
        self.vel_only = bool(vel_only) and channels >= 6
        self.cpu_basis = cpu_basis
        self.out_channels = 3 if self.vel_only else channels
        self.encode = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        # Per-frame pooled features → (rank * out_channels) coefficients
        self.coeff_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, rank * self.out_channels),
        )
        # Zero-init last layer ⇒ identity at start; avoid a global scale gate that
        # collapses to ~0 while the MLP norms grow (soft05 noop failure mode).
        nn.init.zeros_(self.coeff_mlp[-1].weight)
        nn.init.zeros_(self.coeff_mlp[-1].bias)
        # Kept for ckpt compat; unused when use_scale=False.
        self.scale = nn.Parameter(torch.ones(1))
        self.use_scale = False

    def forward(
        self,
        predictions: Tensor,
        edge_index: Tensor,
        properties: Tensor | None = None,
    ) -> Tensor:
        if predictions.ndim != 3:
            raise ValueError("ModalResidualRefiner expects (T, N, C) predictions")
        t, n, c = predictions.shape
        if c != self.channels:
            raise ValueError(f"Expected {self.channels} channels, got {c}")
        support = _cloth_support(properties, n, predictions.device, predictions.dtype)
        if self.cpu_basis and predictions.device.type != "cpu":
            # The learned readout depends on the basis orientation, which an
            # eigensolver may choose differently on each device.
            modes = _laplacian_modes(n, edge_index.cpu(), support.cpu(), self.rank).to(predictions.device)
        else:
            modes = _laplacian_modes(n, edge_index, support, self.rank)
        # Encode nodes, pool over cloth support, predict coeffs per frame.
        encoded = self.encode(predictions)  # (T, N, H)
        mask = support.to(encoded.dtype).view(1, n, 1)
        denom = mask.sum().clamp_min(1.0)
        pooled = (encoded * mask).sum(dim=1) / denom  # (T, H)
        coeffs = self.coeff_mlp(pooled).view(t, self.rank, self.out_channels)
        update_core = torch.einsum("nr,trc->tnc", modes, coeffs)
        update_core = update_core * support.view(1, n, 1).to(update_core.dtype)
        if self.vel_only:
            update = predictions.new_zeros(t, n, c)
            update[..., -3:] = update_core
        else:
            update = update_core
        if self.use_scale:
            update = self.scale * update
        return predictions + update
