"""A graph exchange operator for the latent evolution step."""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .trajectory_refiner import _mesh_clusters


class ExchangeGraph(NamedTuple):
    cluster: Tensor
    count: Tensor
    source: Tensor
    target: Tensor
    edge_geometry: Tensor
    direction: Tensor


class CoarseGraphTransport(nn.Module):
    """Exchange latent increments on the fine graph or its geometric quotient."""

    def __init__(self, channels: int, mode: str, kernel: str = "potential", resolution: int = 4) -> None:
        super().__init__()
        if mode not in {"fine", "coarse", "connected"}:
            raise ValueError(f"Unknown graph transport mode: {mode}")
        if kernel not in {"potential", "oriented"}:
            raise ValueError(f"Unknown graph transport kernel: {kernel}")
        if resolution < 1:
            raise ValueError("The graph aggregation resolution must be positive")
        self.mode = mode
        self.kernel = kernel
        self.resolution = resolution
        width = min(channels, 64)
        if kernel == "potential":
            self.potential = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, width), nn.SiLU(),
                                           nn.Linear(width, channels, bias=False))
            nn.init.zeros_(self.potential[-1].weight)
        else:
            self.normalize = nn.LayerNorm(channels)
            self.flux = nn.Sequential(nn.Linear(2 * channels + 3, width), nn.SiLU(),
                                      nn.Linear(width, channels, bias=False))
            nn.init.zeros_(self.flux[-1].weight)
        self.conductance = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, 1), nn.Sigmoid())

    @torch.no_grad()
    def prepare(self, pos: Tensor, edges: Tensor, batch: Tensor) -> ExchangeGraph:
        edges = edges[:, batch[edges[0]] == batch[edges[1]]]
        if self.mode in {"coarse", "connected"}:
            cluster, count = _mesh_clusters(pos.float(), edges, batch, int(batch.max().item()) + 1,
                                            exact=self.mode == "connected", resolution=self.resolution)
        else:
            count = pos.size(0)
            cluster = torch.arange(count, device=pos.device)
        mass = pos.new_zeros(count).index_add_(0, cluster, pos.new_ones(len(cluster)))
        centers = pos.new_zeros((count, pos.size(-1))).index_add_(0, cluster, pos) / mass[:, None]
        low, high = cluster[edges].sort(dim=0).values
        source, target = torch.unique(torch.stack((low[low != high], high[low != high])), dim=1)
        degree = mass.new_zeros(count)
        degree.index_add_(0, source, mass.new_ones(source.numel()))
        degree.index_add_(0, target, mass.new_ones(target.numel()))
        separation = centers[target] - centers[source]
        length = separation.norm(dim=-1)
        direction = separation / length[:, None].clamp_min(1e-8)
        direction = torch.nn.functional.pad(direction, (0, 3 - direction.size(-1)))
        normalization = (degree[source] * degree[target]).rsqrt()
        geometry = torch.stack((length.log1p(), normalization), dim=-1)
        return ExchangeGraph(cluster, mass, source, target, geometry, direction)

    def forward(self, state: Tensor, graph: ExchangeGraph) -> Tensor:
        cluster, mass, source, target, geometry, direction = graph
        values = state.new_zeros((len(mass), state.size(-1))).index_add_(0, cluster, state)
        averages = values / mass[:, None].to(state)
        if self.kernel == "potential":
            potential = self.potential(averages)
            exchange = potential[source] - potential[target]
        else:
            normalized = self.normalize(averages)
            head, tail = normalized[source], normalized[target]
            direction = direction.to(state)
            exchange = 0.5 * (
                self.flux(torch.cat((head, tail, direction), dim=-1))
                - self.flux(torch.cat((tail, head, -direction), dim=-1))
            )
        edge_weights = self.conductance(geometry.to(state)) * geometry[:, 1:2].to(state)
        exchange = edge_weights * exchange
        update = torch.zeros_like(values)
        update.index_add_(0, target, exchange)
        update.index_add_(0, source, -exchange)
        return (update / mass[:, None].to(state))[cluster]
