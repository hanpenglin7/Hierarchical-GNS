"""Predict a space-time field directly from the observed initial mesh."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .trajectory_refiner import _mesh_clusters


class Level(NamedTuple):
    operator: Tensor
    parent: Tensor
    count: Tensor


def _operator(pos: Tensor, edges: Tensor) -> Tensor:
    nodes = len(pos)
    identity = torch.arange(nodes, device=pos.device)
    valid = edges[0] != edges[1]
    edges = torch.unique(torch.cat((edges[:, valid], edges.flip(0)[:, valid]), dim=1), dim=1)
    src, dst = edges
    src, dst = torch.cat((src, identity)), torch.cat((dst, identity))
    offset = pos[src] - pos[dst]
    direction = offset / offset.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    direction = F.pad(direction, (0, 3 - direction.size(-1)))
    inverse_degree = pos.new_zeros(nodes).index_add_(0, dst, pos.new_ones(len(dst))).reciprocal()
    weights = torch.cat((pos.new_ones((len(dst), 1)), direction), dim=-1) * inverse_degree[dst, None]
    indices = torch.stack(((dst[None] + nodes * torch.arange(4, device=pos.device)[:, None]).flatten(),
                           src.repeat(4)))
    return torch.sparse_coo_tensor(indices, weights.T.flatten(), (nodes * 4, nodes)).coalesce()


@torch.no_grad()
def prepare_direct_graph(pos: Tensor, edges: Tensor, multiscale: bool):
    low, high = pos.amin(0), pos.amax(0)
    extent = (high - low).clamp_min(1e-6)
    normalized = 2 * (pos - low) / extent - 1
    extent_features = extent.log1p().expand_as(pos)
    coordinates = torch.cat((F.pad(normalized, (0, 3 - pos.size(-1))),
                             F.pad(extent_features, (0, 3 - pos.size(-1)))), dim=-1)
    operator = _operator(pos, edges)
    levels = []
    for resolution in (16, 8):
        if multiscale:
            nodes = len(pos)
            batch = edges.new_zeros(nodes)
            parent, regions = _mesh_clusters(pos, edges, batch, 1, exact=True, resolution=resolution)
            count = pos.new_zeros(regions).index_add_(0, parent, pos.new_ones(nodes))
            centers = pos.new_zeros((regions, pos.size(-1))).index_add_(0, parent, pos) / count[:, None]
            coarse = _operator(centers, parent[edges])
        else:
            parent = torch.arange(len(pos), device=pos.device)
            count = pos.new_ones(len(pos))
            coarse = operator
        levels.append(Level(coarse, parent, count))
    return coordinates, operator, tuple(levels)


@torch.no_grad()
def symmetric_mesh_operator(pos: Tensor, edges: Tensor) -> Tensor:
    nodes = len(pos)
    links = edges[:, edges[0] != edges[1]]
    source, target = torch.unique(torch.cat((links, links.flip(0)), dim=1), dim=1)
    length = (pos[source] - pos[target]).norm(dim=-1)
    scale = length.median().clamp_min(1e-6) if length.numel() else pos.new_tensor(1)
    weights = (1 + (length / scale).square()).reciprocal()
    degree = pos.new_zeros(nodes).index_add_(0, source, weights)
    normalization = degree.clamp_min(1e-12).rsqrt()
    weights = weights * normalization[source] * normalization[target]
    return torch.sparse_coo_tensor(torch.stack((source, target)), weights, (nodes, nodes)).coalesce()


class MeshBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.update = nn.Sequential(nn.Linear(5 * width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, state: Tensor, operator: Tensor) -> Tensor:
        h = self.norm(state)
        messages = torch.sparse.mm(operator, h).reshape(4, *h.shape).transpose(0, 1).flatten(1)
        return state + self.update(torch.cat((h, messages), dim=-1))


class DirectGraphField(nn.Module):
    """Use the same encoder and temporal decoder on fine or multiscale support."""

    def __init__(self, input_channels: int, channels: int, steps: int, width: int = 64):
        super().__init__()
        self.channels = channels
        self.steps = steps
        self.encoder = nn.Sequential(nn.Linear(input_channels + 7, width), nn.SiLU(), nn.Linear(width, width))
        self.fine = MeshBlock(width)
        self.regional = nn.ModuleList(MeshBlock(width) for _ in range(4))
        self.merge = nn.Sequential(nn.Linear(4 * width, width), nn.SiLU())
        self.final = MeshBlock(width)
        self.decoder = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, steps * channels))

    def encode(self, initial: Tensor, graph, time: float) -> Tensor:
        coordinates, operator, levels = graph
        clock = initial.new_full((len(initial), 1), time)
        local = self.fine(self.encoder(torch.cat((initial, coordinates, clock), dim=-1)), operator)
        branches = [local, local.mean(dim=0, keepdim=True).expand_as(local)]
        for level_index, (coarse, parent, count) in enumerate(levels):
            pooled = local.new_zeros((len(count), local.size(-1))).index_add_(0, parent, local) / count[:, None]
            offset = 2 * level_index
            coarse_state = self.regional[offset + 1](self.regional[offset](pooled, coarse), coarse)
            branches.append(coarse_state[parent])
        return self.final(self.merge(torch.cat(branches, dim=-1)), operator)

    def decode(self, merged: Tensor) -> Tensor:
        forecast = self.decoder(merged).reshape(len(merged), self.steps, self.channels)
        return forecast.transpose(0, 1)

    def forward(self, initial: Tensor, graph, time: float) -> Tensor:
        return self.decode(self.encode(initial, graph, time))


class SpectralGraphField(DirectGraphField):
    """Add a graph-frequency correction without choosing Laplacian eigenvectors."""

    orders = (0, 1, 2, 4, 8, 12)

    def __init__(self, input_channels: int, channels: int, steps: int, width: int = 64):
        super().__init__(input_channels, channels, steps, width)
        spectral_width = 24
        self.spectral_in = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, spectral_width))
        self.spectral_head = nn.Sequential(nn.Linear(len(self.orders) * spectral_width, width), nn.SiLU(),
                                           nn.Linear(width, steps * channels))
        nn.init.zeros_(self.spectral_head[-1].weight)
        nn.init.zeros_(self.spectral_head[-1].bias)

    def decode_spectrum(self, latent: Tensor, symmetric_operator: Tensor) -> Tensor:
        previous = self.spectral_in(latent)
        current = torch.sparse.mm(symmetric_operator, previous)
        responses = [previous, current]
        for order in range(2, self.orders[-1] + 1):
            previous, current = current, 2 * torch.sparse.mm(symmetric_operator, current) - previous
            if order in self.orders:
                responses.append(current)
        delta = self.spectral_head(torch.cat(responses, dim=-1))
        return self.decode(latent) + delta.reshape(len(latent), self.steps, self.channels).transpose(0, 1)

    def forward(self, initial: Tensor, graph, time: float, symmetric_operator: Tensor) -> Tensor:
        return self.decode_spectrum(self.encode(initial, graph, time), symmetric_operator)


def lagged_frames(values: Tensor, lag: int) -> Tensor:
    times = (torch.arange(values.size(1), device=values.device) - lag).clamp_min(0)
    return values[:, times]


class SpaceTimeBlock(nn.Module):
    def __init__(self, width: int, lag: int):
        super().__init__()
        self.lag = lag
        self.norm = nn.LayerNorm(width)
        self.update = nn.Sequential(nn.Linear(5 * width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, field: Tensor, operator: Tensor) -> Tensor:
        local = self.norm(field)
        neighborhood = torch.sparse.mm(operator, local.flatten(1)).reshape_as(local)
        contrast = neighborhood - local
        history = lagged_frames(local, self.lag)
        previous_contrast = lagged_frames(contrast, self.lag)
        counts = torch.arange(1, local.size(1) + 1, device=local.device, dtype=local.dtype)
        prefix = local.cumsum(dim=1) / counts[None, :, None]
        features = torch.cat((local, contrast, local - history, previous_contrast, local - prefix), dim=-1)
        return field + self.update(features)


class SpaceTimeGraphField(SpectralGraphField):
    """Transport latent responses along the mesh and along the reference history."""

    delays = (1, 4, 12)

    def __init__(self, input_channels: int, channels: int, steps: int, width: int = 64):
        super().__init__(input_channels, channels, steps, width)
        response_width = 16
        self.spacetime_initial = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, response_width))
        self.spacetime_frames = nn.Linear(13, response_width)
        self.spacetime_blocks = nn.ModuleList(SpaceTimeBlock(response_width, lag) for lag in self.delays)
        self.spacetime_readout = nn.Sequential(nn.LayerNorm(response_width), nn.Linear(response_width, channels))
        nn.init.zeros_(self.spacetime_readout[-1].weight)
        nn.init.zeros_(self.spacetime_readout[-1].bias)

    def response_features(self, latent, symmetric_operator, frames):
        reference = frames.transpose(0, 1)
        change = reference - lagged_frames(reference, 1)
        clock = torch.linspace(0, 1, self.steps, device=latent.device, dtype=latent.dtype)
        clock = clock[None, :, None].expand(len(latent), -1, -1)
        signal = torch.cat((reference, change, clock), dim=-1)
        response = self.spacetime_initial(latent)[:, None] + self.spacetime_frames(signal)
        for block in self.spacetime_blocks:
            response = block(response, symmetric_operator)
        return response

    def forward(self, initial: Tensor, graph, time: float, symmetric_operator: Tensor, frames: Tensor) -> Tensor:
        latent = self.encode(initial, graph, time)
        response = self.response_features(latent, symmetric_operator, frames)
        return self.decode_spectrum(latent, symmetric_operator) + self.spacetime_readout(response).transpose(0, 1)


class PortResponseGraphField(SpaceTimeGraphField):
    """Lift observed and reference-driven inputs and propagate their local response."""

    def __init__(self, input_channels: int, channels: int, steps: int):
        super().__init__(input_channels, channels, steps)
        width = self.spacetime_frames.out_features
        self.port_lift = nn.Linear(8, width)
        self.port_context = nn.Linear(width, width, bias=False)
        self.port_blocks = nn.ModuleList(SpaceTimeBlock(width, lag) for lag in (1, 8))
        self.port_readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels))
        nn.init.zeros_(self.port_readout[-1].weight)
        nn.init.zeros_(self.port_readout[-1].bias)

    def forward(self, initial: Tensor, graph, time: float, symmetric_operator: Tensor,
                frames: Tensor, port_drivers: Tensor) -> Tensor:
        latent = self.encode(initial, graph, time)
        response = self.response_features(latent, symmetric_operator, frames)
        driven = self.port_lift(port_drivers) + self.port_context(response)
        for block in self.port_blocks:
            driven = block(driven, symmetric_operator)
        correction = self.spacetime_readout(response) + self.port_readout(driven)
        return self.decode_spectrum(latent, symmetric_operator) + correction.transpose(0, 1)


class FrameConditionedGraphField(DirectGraphField):
    """Decode corrections using the PH field and its local variation at each frame."""

    def __init__(self, input_channels: int, channels: int, steps: int, width: int = 64):
        super().__init__(input_channels, channels, steps, width)
        frame_width = 16
        self.frame_spatial = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, frame_width))
        self.frame_context = nn.Linear(19, frame_width)
        self.frame_head = nn.Sequential(nn.SiLU(), nn.Linear(frame_width, channels))
        nn.init.zeros_(self.frame_head[-1].weight)
        nn.init.zeros_(self.frame_head[-1].bias)

    def frame_latents(self, latent: Tensor, graph, frame_fields: Tensor) -> Tensor:
        nodes = len(latent)
        fields = frame_fields.transpose(0, 1).contiguous()
        mean = torch.sparse.mm(graph[1], fields.flatten(1))[:nodes].reshape_as(fields)
        change = F.pad(fields[:, 1:] - fields[:, :-1], (0, 0, 1, 0))
        clock = torch.linspace(0, 1, self.steps, device=fields.device, dtype=fields.dtype)
        clock = clock[None, :, None].expand(nodes, -1, -1)
        context = torch.cat((fields, mean - fields, change, clock), dim=-1)
        return (self.frame_spatial(latent)[:, None] + self.frame_context(context)).transpose(0, 1)

    def forward(self, initial: Tensor, graph, time: float, frame_fields: Tensor) -> Tensor:
        latent = self.encode(initial, graph, time)
        correction = self.frame_head(self.frame_latents(latent, graph, frame_fields))
        return self.decode(latent) + correction


class FeedbackGraphField(FrameConditionedGraphField):
    """Apply a common graph readout to the running displacement and previous rate."""

    def __init__(self, input_channels: int, channels: int, steps: int, feedback: str):
        super().__init__(input_channels, channels, steps)
        self.feedback = feedback
        self.history_context = nn.Linear(4 * channels, self.frame_context.out_features, bias=False)

    def forward(self, initial: Tensor, graph, time: float, frame_fields: Tensor,
                fixed: Tensor, shift_factor: float) -> Tensor:
        latent = self.encode(initial, graph, time)
        proposal = self.decode(latent)
        context = self.frame_latents(latent, graph, frame_fields)
        if self.steps == 1:
            return proposal + self.frame_head(context)

        nodes = len(latent)
        norm = (self.steps - 1) ** 0.5
        state = proposal[0].masked_fill(fixed, 0.0) * (shift_factor / norm)
        previous = torch.zeros_like(state)
        result = [proposal[0]]
        for frame in range(1, self.steps):
            history = torch.cat((state, previous), dim=-1).clamp(-8.0, 8.0)
            neighbors = torch.sparse.mm(graph[1], history)[:nodes]
            local = self.history_context(torch.cat((history, neighbors - history), dim=-1))
            correction = 3.0 * (self.frame_head(context[frame] + local) / 3.0).tanh()
            updated = proposal[frame] + correction
            result.append(updated)
            applied = updated if self.feedback == "corrected" else proposal[frame]
            previous = applied.masked_fill(fixed, 0.0)
            state = state + previous / norm
        return torch.stack(result)
