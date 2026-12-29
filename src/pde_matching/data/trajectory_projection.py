"""Prediction-only kinematic projection for offline matching windows."""
import math

import torch
from torch import Tensor


def project_configuration_displacement(
    state: Tensor, reference: Tensor, fixed: Tensor
) -> Tensor:
    """Project redundant coordinates/displacement onto one clamped configuration."""
    configuration, displacement = state.split(reference.size(-1), dim=-1)
    displacement = 0.5 * (configuration - reference + displacement)
    displacement = displacement.masked_fill(fixed.unsqueeze(-1), 0)
    return torch.cat((reference + displacement, displacement), dim=-1)


def project_forward_difference(
    state: Tensor, derivative: Tensor, dt: float, *, first_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Enforce forward differences while minimizing summed squared adjustment."""
    if state.shape != derivative.shape or state.ndim == 0:
        raise ValueError("State and derivative must have equal non-scalar shapes")
    steps = state.size(0)
    if steps < 2 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Projection requires at least two predictions and a positive time step")
    dtype = torch.float64 if state.dtype == torch.float64 else torch.float32
    identity = torch.eye(steps, device=state.device, dtype=dtype)
    difference = (identity[1:] - identity[:-1]) / dt
    flat_state = state.reshape(steps, -1).to(dtype)
    flat_derivative = derivative.reshape(steps, -1).to(dtype)
    normal = identity + difference.T @ difference
    rhs = flat_state + difference.T @ flat_derivative[:-1]
    if first_state is None:
        corrected = torch.linalg.solve(normal, rhs)
    else:
        if first_state.shape != state.shape[1:]:
            raise ValueError("The first-state anchor must match one state frame")
        anchor = first_state.to(device=state.device, dtype=dtype).reshape(1, -1)
        remaining = torch.linalg.solve(normal[1:, 1:], rhs[1:] - normal[1:, :1] @ anchor)
        corrected = torch.cat((anchor, remaining), dim=0)
    corrected_derivative = torch.cat((difference @ corrected, flat_derivative[-1:]), dim=0)
    return corrected.reshape_as(state).to(state.dtype), corrected_derivative.reshape_as(
        derivative
    ).to(derivative.dtype)


def kinematic_phase_increment(
    state: Tensor, derivative: Tensor, offset: Tensor, dt: float, padding: int,
) -> tuple[Tensor, Tensor]:
    """Sample a displaced trajectory in frame units, then difference the increment."""
    if (state.ndim != 3 or not len(state) or derivative.shape != state.shape
            or offset.shape != (*state.shape[:-1], 1) or padding < 1 or not math.isfinite(dt) or dt <= 0):
        raise ValueError("Phase offsets must provide a scalar per state and stay within the padded support")
    t = torch.arange(1, padding + 1, device=state.device, dtype=state.dtype)[:, None, None]
    before = state[:1] - t.flip(0) * (dt * derivative[:1])
    after = state[-1:] + torch.cat((t, t[-1:] + 1), dim=0) * (dt * derivative[-1:])
    support = torch.cat((before, state, after), dim=0)
    clock = torch.arange(len(state) + 1, device=state.device, dtype=state.dtype)[:, None, None] + padding
    displaced = clock + torch.cat((offset, offset[-1:]), dim=0)
    displaced = displaced.clamp(0, len(support) - 1)
    lower = displaced.to(torch.long).clamp_max(len(support) - 2)
    lower_sample = support.gather(0, lower.expand(-1, -1, state.size(-1)))
    upper_sample = support.gather(0, (lower + 1).expand(-1, -1, state.size(-1)))
    sampled = torch.lerp(lower_sample, upper_sample, displaced - lower)
    delta = sampled - support[padding:padding + len(state) + 1]
    return delta[:-1], torch.diff(delta, dim=0) / dt


def monotone_phase_offsets(logits: Tensor, *, anchored: bool, limit: float = 3.0) -> Tensor:
    """Bound phase displacement while retaining at least half a frame per step."""
    initial = torch.zeros_like(logits[:1]) if anchored else limit * logits[:1].tanh()
    delta = 0.5 * logits[1:].tanh()
    shift = torch.cat((initial, initial + delta.cumsum(0)), dim=0)
    return shift.clamp(-limit, limit)


def project_cylinder_velocity(state: Tensor, derivative: Tensor, initial, graph) -> tuple[Tensor, Tensor]:
    """Apply the same mesh constraint to velocity and its rate, preserving pressure."""
    from .mesh_divergence import project_weak_divergence

    roles = initial.properties[:, :9].argmax(-1)
    velocity, pressure = state.split((2, 1), dim=-1)
    velocity_rate, pressure_rate = derivative.split((2, 1), dim=-1)
    fixed = ((roles == 4) | (roles == 6))[:, None]
    velocity = torch.where(fixed, initial.u[..., :2], velocity)
    velocity_rate = velocity_rate.masked_fill(fixed, 0)
    fields = torch.cat((velocity, velocity_rate), dim=0)

    # Mesh faces are local indices in each PyG sample. Unbatching avoids treating
    # the face indices in a later trajectory as offsets into the first mesh.
    corrected = []
    offset = 0
    for sample in graph.to_data_list():
        nodes = slice(offset, offset + sample.num_nodes)
        corrected.append(project_weak_divergence(fields[:, nodes], sample.pos, sample.cells, roles[nodes]))
        offset += sample.num_nodes
    velocity, velocity_rate = torch.cat(corrected, dim=1).chunk(2, dim=0)
    return torch.cat((velocity, pressure), dim=-1), torch.cat((velocity_rate, pressure_rate), dim=-1)


def project_cylinder_coarse_mass(state: Tensor, derivative: Tensor, initial, graph, fraction: float):
    from .coarse_mass import coarse_mass_rows, project_coarse_mass

    roles = initial.properties[:, :9].argmax(-1)
    fields = torch.cat((state[..., :2], derivative[..., :2]), dim=0)
    chunks, offset = [], 0
    for mesh in graph.to_data_list():
        nodes = slice(offset, offset + mesh.num_nodes)
        local_roles = roles[nodes]
        free = (local_roles == 0) | (local_roles == 5)
        rows = coarse_mass_rows(mesh.pos, mesh.cells.long())
        chunks.append(project_coarse_mass(fields[:, nodes], rows, free, fraction))
        offset += mesh.num_nodes
    velocity, velocity_rate = torch.cat(chunks, dim=1).chunk(2, dim=0)
    return torch.cat((velocity, state[..., 2:]), dim=-1), torch.cat((velocity_rate, derivative[..., 2:]), dim=-1)
