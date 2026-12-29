"""Mass balances integrated over coarse patches and over a whole triangular domain."""

import torch
from torch import Tensor

from .weak_residual_step import solve_reduced_weak_step


def coarse_mass_rows(pos: Tensor, cells: Tensor, resolution: int = 4) -> Tensor:
    """Return linear velocity rows with shape [patches + 1, nodes, 2].

    The last row is the oriented, net boundary flux divided by mesh area,
    assembled via the exact discrete divergence theorem for piecewise linear
    fields. It includes every boundary component.
    """
    if resolution < 2 or pos.ndim != 2 or pos.size(-1) < 2 or cells.ndim != 2 or cells.size(-1) != 3:
        raise ValueError("Expected planar mesh coordinates, triangular cells and resolution >= 2")
    vertices = pos.detach()[:, :2].double()[cells]
    a, b, c = vertices.unbind(dim=1)
    ab, ac = b - a, c - a
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    if not (det.isfinite() & (det != 0)).all():
        raise ValueError("Mass balance requires finite, nondegenerate triangles")
    area = det.abs() / 2
    opposite = vertices.roll(-1, dims=1) - vertices.roll(1, dims=1)
    grad = torch.stack((opposite[..., 1], -opposite[..., 0]), dim=-1) / det[:, None, None]
    centroid = vertices.mean(dim=1)
    extent = (centroid.amax(dim=0) - centroid.amin(dim=0)).clamp_min(1e-12)
    normalized = (centroid - centroid.amin(dim=0)) / extent
    grid = torch.linspace(0, 1, resolution, dtype=area.dtype, device=area.device)
    centers = torch.stack(torch.meshgrid(grid, grid, indexing="xy"), dim=-1).reshape(-1, 2)
    weight = (-2 * resolution**2 * (normalized[:, None] - centers).square().sum(-1)).exp() * area[:, None]
    weight = weight / weight.sum(dim=0)
    weight = torch.cat((weight, (area / area.sum())[:, None]), dim=1)
    entries = (weight[:, None, :, None] * grad[:, :, None]).flatten(0, 1)
    rows = area.new_zeros((pos.size(0), resolution**2 + 1, 2))
    return rows.index_add(0, cells.flatten(), entries).transpose(0, 1).contiguous()


def coarse_mass_mse(velocity: Tensor, rows: Tensor) -> tuple[Tensor, Tensor]:
    """Return separate spatially averaged and net-flux errors in the same units."""
    defects = velocity.to(rows.dtype).flatten(1) @ rows.flatten(1).T
    return defects[:, :-1].square().mean().to(velocity.dtype), defects[:, -1].square().mean().to(velocity.dtype)


def project_coarse_mass(velocity: Tensor, rows: Tensor, free: Tensor, fraction: float) -> Tensor:
    """Apply a damped weak mass correction while preserving prescribed values."""
    flat = velocity.flatten(1).to(rows.dtype)
    modes = rows.flatten(1)
    free_columns = free.repeat_interleave(2)
    support = modes[:, free_columns]
    scale = support.norm(dim=1).clamp_min(1e-12)
    scaled = support / scale[:, None]
    defects = (flat @ modes.T) / scale
    gram = scaled @ scaled.T
    reaction = solve_reduced_weak_step(gram, defects.T).T
    corrected = velocity.clone()
    lift = (reaction @ scaled).reshape_as(velocity[:, free]).to(velocity.dtype)
    corrected[:, free] -= fraction * lift
    return corrected
