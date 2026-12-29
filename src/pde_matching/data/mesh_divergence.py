"""Weak P1 velocity projection on a fixed two-dimensional triangular mesh."""

from __future__ import annotations

import torch
from torch import Tensor


def _weak_divergence(pos: Tensor, cells: Tensor, normal: Tensor) -> Tensor:
    points = pos.detach()[:, :2].double()[cells]
    a, b, c = points.unbind(dim=1)
    ab, ac = b - a, c - a
    doubled_area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    if not (doubled_area.isfinite() & (doubled_area != 0)).all():
        raise ValueError("Weak divergence requires finite, nondegenerate triangles")
    # d phi_i / dx = (y_j - y_k) / det, d phi_i / dy = (x_k - x_j) / det.
    opposite = points.roll(-1, dims=1) - points.roll(1, dims=1)
    gradients = torch.stack((opposite[..., 1], -opposite[..., 0]), dim=-1)
    gradients = gradients / doubled_area[:, None, None]
    weights = (doubled_area.abs() / 6.0).unsqueeze(-1).expand_as(cells)
    measure = points.new_zeros(pos.size(0)).index_add(0, cells.flatten(), weights.flatten())
    if not (measure[normal] > 0).all():
        raise ValueError("Each NORMAL constraint node must belong to at least one triangle")

    adjacent_cells = normal[cells].nonzero(as_tuple=False)
    triangle, vertex = adjacent_cells.unbind(dim=1)
    row_node = cells[triangle, vertex]
    row_number = normal.long().cumsum(0) - 1
    rows = row_number[row_node].repeat_interleave(6)
    columns = (2 * cells[triangle, :, None] + cells.new_tensor([0, 1])).flatten()
    factors = weights[triangle, vertex] / measure[row_node]
    values = (factors[:, None, None] * gradients[triangle]).flatten()
    return torch.sparse_coo_tensor(
        torch.stack((rows, columns)), values, (int(normal.sum()), 2 * pos.size(0)),
    ).coalesce()


def weak_divergence_mse(
    fields: Tensor, pos: Tensor, cells: Tensor, roles: Tensor
) -> Tensor:
    """Mean squared weak-P1 divergence residual of planar fields ``[T, N, 2]``.

    Own soft aux for Cylinder: penalize residual-head reintroduction of
    divergence after the hard projection. Geometry/roles are held fixed.
    """
    nodes = pos.size(0)
    if fields.ndim != 3 or fields.shape[1:] != (nodes, 2):
        raise ValueError("Divergence MSE expects fields with shape [T, N, 2]")
    if cells.ndim != 2 or cells.size(-1) != 3 or roles.shape != (nodes,):
        raise ValueError("Divergence MSE expects triangle cells and one role per node")
    normal = roles == 0
    if not normal.any():
        return fields.new_zeros(())
    weak = _weak_divergence(pos, cells.long(), normal)
    residual = torch.sparse.mm(weak, fields.flatten(1).double().transpose(0, 1))
    return residual.square().mean().to(dtype=fields.dtype)


def project_weak_divergence(
    fields: Tensor, pos: Tensor, cells: Tensor, roles: Tensor
) -> Tensor:
    """Project batched planar velocities onto weak-divergence constraints.

    Uses area-averaged P1 element divergence at NORMAL (0) nodes. The minimum
    Euclidean correction only changes NORMAL and OUTFLOW (5) velocities. All
    other entries, including prescribed inflow and wall values, are untouched.
    The regularized solve is differentiable with respect to incoming fields;
    mesh geometry and role assignments are held fixed.
    """
    nodes = pos.size(0)
    if fields.ndim != 3 or fields.shape[1:] != (nodes, 2):
        raise ValueError("Velocity projection expects fields with shape [T, N, 2]")
    if pos.ndim != 2 or pos.size(-1) not in (2, 3):
        raise ValueError("Velocity projection expects two or three coordinates per node")
    if cells.ndim != 2 or cells.size(-1) != 3 or roles.shape != (nodes,):
        raise ValueError("Velocity projection expects triangle cells and one raw role per node")
    normal = roles == 0
    if not normal.any():
        return fields
    free = normal | (roles == 5)
    free_columns = free.repeat_interleave(2)
    weak = _weak_divergence(pos, cells.long(), normal)
    rows, columns = weak.indices()
    keep = free_columns[columns]
    free_number = free_columns.long().cumsum(0) - 1
    constraint = torch.sparse_coo_tensor(
        torch.stack((rows[keep], free_number[columns[keep]])),
        weak.values()[keep],
        (weak.size(0), int(free_columns.sum())),
    ).coalesce()
    adjoint = constraint.transpose(0, 1).coalesce()

    gram = torch.sparse.mm(constraint, adjoint).to_dense()
    diagonal = gram.diagonal()
    jitter = (1e-9 * diagonal.quantile(0.5)).clamp_min(
        torch.finfo(gram.dtype).eps * diagonal.max().clamp_min(1.0)
    )
    gram.diagonal().add_(jitter)
    factor = torch.linalg.cholesky(gram)
    flat = fields.flatten(1).double()
    residual = torch.sparse.mm(weak, flat.transpose(0, 1))
    correction = torch.sparse.mm(adjoint, torch.cholesky_solve(residual, factor))
    projected = fields.clone()
    projected[:, free] = (flat[:, free_columns] - correction.transpose(0, 1)).reshape(
        fields.size(0), -1, 2
    ).to(fields)
    return projected
