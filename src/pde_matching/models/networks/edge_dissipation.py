"""Dissipative, skew, and potential-based graph exchanges."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def prepare_dissipation_edges(
    edge_index: Tensor,
    reference: Tensor,
    batch: Tensor | None = None,
    pos: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Cache unique undirected pairs and symmetric degree and length features."""
    src, dst = edge_index
    keep = src != dst
    if batch is not None:
        keep = keep & (batch[src] == batch[dst])
    src, dst = src[keep], dst[keep]
    pairs = torch.stack((torch.minimum(src, dst), torch.maximum(src, dst)))
    pairs = torch.unique(pairs, dim=1)
    src, dst = pairs
    degree = torch.bincount(pairs.flatten(), minlength=reference.size(0))
    scale = torch.maximum(degree[src], degree[dst]).clamp_min(1).to(reference.dtype).reciprocal()
    length = reference.new_zeros((src.numel(), 1))
    if pos is not None:
        length = (pos[src] - pos[dst]).norm(dim=-1, keepdim=True).log1p().to(reference)
    return pairs, scale.unsqueeze(-1), length


class PairwiseEdgeDissipation(nn.Module):
    """Return a signed graph divergence with nonnegative instantaneous power."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conductance = nn.Sequential(
            nn.Linear(channels + 1, channels),
            nn.Tanh(),
            nn.Linear(channels, channels),
        )
        nn.init.normal_(self.conductance[-1].weight, std=1e-3)
        nn.init.constant_(self.conductance[-1].bias, -5.0)

    def forward(
        self, grad_p: Tensor, edges: tuple[Tensor, Tensor, Tensor]
    ) -> Tensor:
        pairs, scale, length = edges
        src, dst = pairs
        diff = grad_p[src] - grad_p[dst]
        conductance = self.conductance(torch.cat((diff.abs(), length), dim=-1)).sigmoid()
        flux = scale * conductance * diff
        # grad_p · out = sum_edges scale * conductance * (grad_p_i - grad_p_j)^2.
        out = torch.zeros_like(grad_p)
        out.index_add_(0, src, flux)
        out.index_add_(0, dst, -flux)
        return out


class PairwiseSkewExchange(nn.Module):
    """Length-dependent block-skew edge exchange with zero instantaneous work."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("Skew exchange requires at least one effort channel")
        self.channels = channels
        blocks = channels // 2
        # A one-dimensional skew matrix must be zero. In other odd dimensions,
        # the last channel is outside the paired blocks.
        if blocks == 0:
            self.coefficients = None
        else:
            width = min(16, max(2, blocks))
            self.coefficients = nn.Sequential(
                nn.Linear(1, width),
                nn.Tanh(),
                nn.Linear(width, blocks),
            )
            nn.init.zeros_(self.coefficients[-1].weight)
            nn.init.zeros_(self.coefficients[-1].bias)

    def forward(
        self, effort: Tensor, edges: tuple[Tensor, Tensor, Tensor]
    ) -> Tensor:
        pairs, scale, length = edges
        if pairs.numel() == 0 or self.coefficients is None:
            return effort * 0.0

        src, dst = pairs
        diff = effort[src] - effort[dst]
        first = diff[:, 0 : 2 * (self.channels // 2) : 2]
        second = diff[:, 1::2]
        strength = scale * self.coefficients(length).tanh()
        # Each 2 by 2 block maps (a, b) to strength times (b, -a).
        # Thus d · Jd is zero per edge and scatter keeps the node sum zero.
        flux = torch.stack((strength * second, -strength * first), dim=-1).flatten(1)
        if self.channels % 2:
            flux = torch.cat((flux, torch.zeros_like(diff[:, -1:])), dim=-1)
        return torch.zeros_like(effort).index_add(0, src, flux).index_add(0, dst, -flux)


class PairwisePotentialGradient(nn.Module):
    """Gradient of a signed length-conditioned pair potential on fixed edges."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("Pair potential requires at least one configuration channel")
        rank = 16
        self.projection = nn.Linear(channels, rank, bias=False)
        self.coefficients = nn.Sequential(
            nn.Linear(1, rank),
            nn.Tanh(),
            nn.Linear(rank, rank),
        )
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)

    def _edge_terms(
        self, q: Tensor, edges: tuple[Tensor, Tensor, Tensor]
    ) -> tuple[Tensor, Tensor]:
        (src, dst), scale, length = edges
        projected = self.projection(q[src] - q[dst])
        strength = scale.to(projected) * self.coefficients(length.to(q)).tanh()
        return projected, strength

    def forward(self, q: Tensor, edges: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        """Return ∇q V, with equal and opposite contributions at each edge."""
        projected, strength = self._edge_terms(q, edges)
        flux = ((strength * projected.tanh()) @ self.projection.weight).to(q)
        src, dst = edges[0]
        return torch.zeros_like(q).index_add(0, src, flux).index_add(0, dst, -flux)

    def potential(self, q: Tensor, edges: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        """Return V with edge geometry held fixed."""
        projected, strength = self._edge_terms(q, edges)
        log_two = projected.new_tensor(2.0).log()
        log_cosh = torch.logaddexp(projected, -projected) - log_two
        return (strength * log_cosh).sum()
