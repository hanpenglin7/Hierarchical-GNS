"""Data adapters and a shared external input operator for PH matching."""
from enum import IntEnum
from math import log

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.utils import softmax


class PortRole(IntEnum):
    INTERIOR = 0
    LOAD = 1
    CONTACT = 2
    BOUNDARY = 3


# Dataset node-type channels in order. Additional properties are continuous.
_NODE_ROLES = {
    "plate": (0, 1, 3),
    "sphere": (0, 0, 2),
    "wave": (0, 3),
    "cylinder": (0, 3, 3, 3, 3, 0, 3, 3, 3),
}


def physical_port_data(graph, schema: str) -> tuple[Tensor, Tensor]:
    """Translate the dataset's initial graph; never read a future frame."""
    node_roles = _NODE_ROLES[schema]
    properties = graph.properties
    if properties.ndim != 2 or properties.size(1) < len(node_roles):
        raise ValueError(f"Incompatible node properties for port schema {schema}")
    type_id = properties[:, : len(node_roles)].argmax(dim=-1)
    role = type_id.new_tensor(node_roles)[type_id]
    load = properties.new_zeros((properties.size(0), 3))
    if schema == "plate":
        if properties.size(1) < len(node_roles) + 3:
            raise ValueError("Plate node properties must include the three load channels")
        load = properties[:, len(node_roles) : len(node_roles) + 3].asinh()
        load = load * (role == PortRole.LOAD).unsqueeze(-1)
    return role, load


def prescribed_state_channels(properties: Tensor, schema: str) -> Tensor:
    """Identify observed Dirichlet state channels in dynamic matching windows."""
    if schema == "wave":
        return properties[:, :2].argmax(-1, keepdim=True) == 1
    if schema == "cylinder":
        kind = properties[:, :9].argmax(-1)
        velocity = ((kind == 4) | (kind == 6))[:, None]
        # The prescribed channels are the two velocities. Pressure remains free.
        return torch.cat((velocity, velocity, torch.zeros_like(velocity)), dim=-1)
    raise ValueError(f"No verified dynamic Dirichlet channels for {schema}")


class ExternalEdgePort(nn.Module):
    """Predict an input from an observed interface and route it to the mesh.

    Source and receiver states evolve with the rollout. A contact edge is a
    candidate interface, rather than evidence of geometric contact.
    """

    def __init__(self, channels: int, routing: str):
        super().__init__()
        if routing not in {"local", "broadcast"}:
            raise ValueError(f"Unknown external port routing {routing}")
        self.routing = routing
        self.response = nn.Sequential(
            nn.Linear(4 * channels + 10, channels),
            nn.Tanh(),
            nn.Linear(channels, channels, bias=False),
        )
        nn.init.zeros_(self.response[-1].weight)

    def forward(
        self,
        p: Tensor,
        q: Tensor,
        edges: Tensor,
        pos: Tensor,
        role: Tensor,
        load: Tensor,
        batch: Tensor | None,
    ) -> Tensor:
        src, dst = edges
        interior = role == PortRole.INTERIOR
        interface = ~interior[src] & interior[dst]
        if batch is not None:
            interface = interface & (batch[src] == batch[dst])
        src, dst = src[interface], dst[interface]
        if src.numel() == 0:
            return torch.zeros_like(p)

        offset = (pos[src] - pos[dst]).to(p)
        distance = offset.norm(dim=-1, keepdim=True)
        direction = F.pad(offset / distance.clamp_min(1e-6), (0, 3 - pos.size(1)))
        source_kind = F.one_hot(role[src] - 1, num_classes=3).to(p)
        features = torch.cat(
            [p[src], q[src], p[dst], q[dst], direction, distance.log1p(), load[src].to(p), source_kind],
            dim=-1,
        )
        fanout = p.new_zeros(p.size(0)).index_add(0, src, p.new_ones(src.numel()))
        messages = self.response(features) / fanout[src, None]
        if self.routing == "local":
            return torch.zeros_like(p).index_add(0, dst, messages)

        if batch is None:
            return messages.sum(dim=0) * interior.unsqueeze(-1) / interior.sum().clamp_min(1)
        impulses = torch.zeros_like(p).index_add(0, batch[src], messages)
        receivers = p.new_zeros(p.size(0)).index_add(0, batch, interior.to(p))
        return (impulses[batch] / receivers[batch, None].clamp_min(1)) * interior.unsqueeze(-1)


class PredictiveContactExchange(nn.Module):
    """Apply equal-and-opposite latent momentum updates between contact candidates."""

    def __init__(self, channels: int, mode: str, neighbors: int = 4):
        super().__init__()
        if mode not in {"nearest", "fixed"}:
            raise ValueError(f"Unknown predictive contact mode: {mode}")
        if neighbors < 1:
            raise ValueError("Predictive contact requires at least one neighbor")
        self.mode = mode
        self.neighbors = neighbors
        self.raw_distance_scale = nn.Parameter(torch.zeros(()))
        self.response = nn.Sequential(
            nn.Linear(4 * channels + 4, channels),
            nn.Tanh(),
            nn.Linear(channels, channels, bias=False),
        )
        nn.init.zeros_(self.response[-1].weight)

    def prepare(
        self, edge_index: Tensor, role: Tensor, batch: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Prepare immutable role candidates and, when requested, the original edges."""
        contact = role == PortRole.CONTACT
        interior = role == PortRole.INTERIOR
        if self.mode == "fixed":
            src, dst = edge_index
            keep = contact[src] & interior[dst]
            if batch is not None:
                keep = keep & (batch[src] == batch[dst])
            src, dst = torch.unique(edge_index[:, keep], dim=1)
            return src, dst, None

        src = contact.nonzero(as_tuple=True)[0]
        dst = interior.nonzero(as_tuple=True)[0]
        if batch is None:
            eligible = contact.new_ones((src.numel(), dst.numel()))
        else:
            eligible = batch[src, None] == batch[dst][None, :]
        return src, dst, eligible

    def forward(
        self,
        momentum: Tensor,
        configuration: Tensor,
        predicted_positions: Tensor,
        prepared: tuple[Tensor, Tensor, Tensor | None],
    ) -> Tensor:
        src, dst, eligible = prepared
        if src.numel() == 0 or dst.numel() == 0:
            return torch.zeros_like(momentum)
        positions = predicted_positions.float()
        if eligible is not None:
            count = min(self.neighbors, dst.numel())
            # Candidate identity is discrete. Gradients still flow through all
            # selected pair distances and directions below.
            with torch.no_grad():
                distances = torch.cdist(
                    positions[src], positions[dst],
                    compute_mode="donot_use_mm_for_euclid_dist",
                )
                selected = distances.masked_fill(~eligible, torch.inf).topk(
                    count, largest=False,
                ).indices
                valid = eligible.gather(1, selected)
                src = src[:, None].expand_as(selected)[valid]
                dst = dst[selected[valid]]
        if src.numel() == 0:
            return torch.zeros_like(momentum)

        offset = positions[dst] - positions[src]
        distance_sq = offset.square().sum(dim=-1, keepdim=True)
        distance = (distance_sq + 1e-12).sqrt()
        scale = F.softplus(self.raw_distance_scale.float()) / log(2.0)
        weight = (1.0 + distance_sq / scale.clamp_min(1e-4).square()).reciprocal()
        direction = F.pad(offset / distance, (0, 3 - positions.size(-1)))
        features = torch.cat(
            [momentum[src], configuration[src], momentum[dst], configuration[dst],
             direction.to(momentum), distance.log1p().to(momentum)],
            dim=-1,
        )
        fanout = momentum.new_zeros(momentum.size(0)).index_add(
            0, src, momentum.new_ones(src.numel())
        )
        impulse = self.response(features) * weight.to(momentum) / fanout[src, None]
        return torch.zeros_like(momentum).index_add(0, dst, impulse).index_add(0, src, -impulse)


class InitialStateContext(nn.Module):
    """Use mesh-connected context to correct the initial latent state."""

    def __init__(self, channels: int, mode: str):
        super().__init__()
        if mode not in {"topology", "broadcast"}:
            raise ValueError(f"Unknown initial-state context mode {mode}")
        self.mode = mode
        self.correction = nn.Sequential(
            nn.Linear(3 * channels, channels),
            nn.Tanh(),
            nn.Linear(channels, channels, bias=False),
        )
        nn.init.zeros_(self.correction[-1].weight)

    def forward(self, x: Tensor, edge_index: Tensor, batch: Tensor) -> Tensor:
        src, dst = edge_index
        degree = x.new_ones(x.size(0)).index_add(0, dst, x.new_ones(dst.numel()))
        diffused = x
        summaries = []
        for hop in range(1, 9):
            diffused = diffused.index_add(0, dst, diffused[src]) / degree[:, None]
            if hop in (2, 8):
                summaries.append(diffused)

        context = torch.cat(summaries, dim=-1)
        if self.mode == "broadcast":
            sums = torch.zeros_like(context).index_add(0, batch, context)
            counts = x.new_zeros(x.size(0)).index_add(0, batch, x.new_ones(x.size(0)))
            context = sums[batch] / counts[batch, None]
        return x + self.correction(torch.cat([x, context], dim=-1))


class InterfaceRelativeEncoder(nn.Module):
    """Encode the initial relative geometry to observed load, contact and boundary nodes."""

    def __init__(self, channels: int, mode: str):
        super().__init__()
        if mode not in {"relative", "broadcast"}:
            raise ValueError("Interface context must be relative or broadcast")
        self.mode = mode
        self.encoder = nn.Sequential(nn.Linear(24, channels), nn.SiLU(), nn.Linear(channels, channels))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, hidden: Tensor, pos: Tensor, role: Tensor, load: Tensor, batch: Tensor) -> Tensor:
        pos = F.pad(pos.float(), (0, 3 - pos.size(1)))
        count = pos.new_zeros(len(pos)).index_add(0, batch, pos.new_ones(len(pos)))
        centre = pos.new_zeros(pos.shape).index_add(0, batch, pos) / count[:, None].clamp_min(1)
        relative = pos - centre[batch]
        moments = count.new_zeros(count.shape).index_add(0, batch, relative.square().sum(-1))
        scale = (moments / count.clamp_min(1)).clamp_min(1e-6).sqrt()
        positions = relative / scale[batch, None]
        features = []
        for kind in (PortRole.LOAD, PortRole.CONTACT, PortRole.BOUNDARY):
            observed = (role == kind).nonzero(as_tuple=True)[0]
            if observed.numel() == 0:
                features.append(pos.new_zeros((len(pos), 8)))
                continue
            observed_graphs = batch[observed]
            blocks = []
            for query, query_graphs in zip(positions.split(256), batch.split(256)):
                same_graph = query_graphs[:, None] == observed_graphs
                distance = torch.cdist(query, positions[observed]).masked_fill(~same_graph, torch.inf)
                nearest = observed[distance.argmin(dim=1)]
                present = same_graph.any(dim=1)[:, None]
                offset = positions[nearest] - query
                values = torch.cat((offset, offset.norm(dim=-1, keepdim=True), load[nearest].float(),
                                    present.to(pos)), dim=1)
                blocks.append(values.masked_fill(~present, 0))
            features.append(torch.cat(blocks, dim=0))
        contexts = torch.cat(features, dim=-1)
        if self.mode == "broadcast":
            mean = contexts.new_zeros(contexts.shape).index_add(0, batch, contexts)
            contexts = mean[batch] / count[batch, None].clamp_min(1)
        return hidden + self.encoder(contexts.to(hidden))


class WaveSourcePrior(nn.Module):
    """Fixed kernel-regression prior fitted to training source coordinates."""

    def __init__(self, path: str):
        super().__init__()
        with np.load(path, allow_pickle=False) as weights:
            for key in ("geometry", "features", "field_std", "dual", "scale", "field_weight"):
                self.register_buffer(key, torch.from_numpy(weights[key].copy()).float(), persistent=False)

    def forward(self, position, observed_wave, batch, interior, graphs):
        cells = (position[:, :2].float() / 4).clamp(0, 11).floor().long()
        buckets = (cells[:, 1] * 12 + cells[:, 0] + batch * 144)[interior]
        wave = observed_wave[interior].float()
        count = wave.new_zeros(graphs * 144).index_add(0, buckets, torch.ones_like(wave))
        pooled = [
            wave.new_zeros(graphs * 144).index_add(0, buckets, item).reshape(graphs, 144)
            for item in (wave, wave.abs(), wave.square())
        ]
        count = count.reshape(graphs, 144)
        fields = torch.cat([item / count.clamp_min(1) for item in pooled], dim=1) / self.field_std
        geometry = count / 16
        geom_dist = (geometry[:, None] - self.geometry[None]).square().mean(dim=-1)
        field_dist = (fields[:, None] - self.features[None]).square().mean(dim=-1)
        kernel = torch.exp(-self.scale * (geom_dist + self.field_weight * field_dist))
        return (kernel @ self.dual).reshape(graphs, 3, 4)


class MovingSourcePort(nn.Module):
    """Infer compact source paths from the initial field and apply momentum input."""

    def __init__(self, channels: int, mode: str, sources: int = 4, path_prior: list | None = None,
                 conditional_prior: str | None = None):
        super().__init__()
        if mode not in {"transport", "endpoint_blend"}:
            raise ValueError(f"Unknown moving source mode {mode}")
        self.mode = mode
        if path_prior is not None:
            prior = torch.as_tensor(path_prior, dtype=torch.float32)
            if prior.ndim != 2 or prior.size(1) != 4 or not bool(torch.isfinite(prior).all()):
                raise ValueError("A moving source prior needs finite start/end grid coordinates")
            sources = len(prior)
        else:
            prior = None
        if conditional_prior is not None and prior is not None:
            raise ValueError("Use either fixed or conditional source coordinates")
        self.conditional_prior = WaveSourcePrior(conditional_prior) if conditional_prior is not None else None
        if self.conditional_prior is not None:
            sources = 3
        self.register_buffer("path_prior", prior, persistent=False)
        self.attention = nn.Sequential(nn.Linear(channels + 3, channels // 2), nn.SiLU(),
                                       nn.Linear(channels // 2, sources))
        self.displacement = nn.Linear(channels, 3)
        self.amplitude = nn.Linear(channels, channels // 2, bias=False)
        nn.init.zeros_(self.amplitude.weight)

    def prepare(self, state: Tensor, pos: Tensor, batch: Tensor, interior: Tensor, graphs: int,
                observed_wave: Tensor | None = None):
        paths = None if self.path_prior is None else self.path_prior[None]
        if self.conditional_prior is not None:
            if observed_wave is None:
                raise ValueError("Conditional Wave source coordinates require the initial scalar field")
            paths = self.conditional_prior(pos, observed_wave, batch, interior, graphs)
        pos = F.pad(pos.float(), (0, 3 - pos.size(1)))
        counts = pos.new_zeros(graphs).index_add(0, batch, pos.new_ones(pos.size(0)))
        center = pos.new_zeros((graphs, 3)).index_add(0, batch, pos) / counts[:, None].clamp_min(1)
        pos = pos - center[batch]
        spread = counts.new_zeros(graphs).index_add(0, batch, pos.square().sum(-1))
        scale = (spread / counts.clamp_min(1)).clamp_min(1e-6).sqrt()
        pos = pos / scale[batch, None]

        # All candidate anchors use the same inputs and only interior nodes emit force.
        logits = self.attention(torch.cat((state, pos.to(state)), dim=-1)).float()
        if paths is not None:
            start_prior = F.pad(paths[..., :2], (0, 1))
            start_relative = (start_prior - center[:, None]) / scale[:, None, None]
            distance = (pos[:, None] - start_relative[batch]).square().sum(dim=-1)
            logits = logits - distance / (2 * 0.22**2)
        logits = logits.masked_fill(~interior[:, None], -1e4)
        weights = softmax(logits, batch, num_nodes=graphs) * interior[:, None]
        context = weights[:, :, None].to(state) * state[:, None, :]
        context = state.new_zeros((graphs, *context.shape[1:])).index_add(0, batch, context)
        locations = weights[:, :, None] * pos[:, None, :]
        start = pos.new_zeros((graphs, *locations.shape[1:])).index_add(0, batch, locations)
        learned_shift = self.displacement(context).float().tanh()
        if paths is None:
            end = start + 2 * learned_shift
        else:
            prescribed_shift = F.pad(paths[..., 2:] - paths[..., :2], (0, 1))
            end = start + prescribed_shift / scale[:, None, None] + 0.25 * learned_shift
        amplitude = self.amplitude(context)
        return pos, start, end, amplitude, interior, batch, counts

    def forward(self, prepared, phase: float) -> Tensor:
        pos, start, end, amplitude, interior, batch, counts = prepared

        def deposit(center):
            distance_sq = (pos[:, None, :] - center[batch]).square().sum(-1)
            # A smooth distribution of source mass over graph nodes.
            logits = (-distance_sq / (2 * 0.22**2)).masked_fill(~interior[:, None], -1e4)
            kernel = softmax(logits, batch, num_nodes=start.size(0))
            return kernel * interior[:, None]

        if self.mode == "transport":
            weights = deposit(torch.lerp(start, end, phase))
        else:
            weights = torch.lerp(deposit(start), deposit(end), phase)
        force = (weights[:, :, None] * amplitude[batch].float()).sum(1)
        return (force * (0.02 * counts[batch, None])).to(amplitude)
