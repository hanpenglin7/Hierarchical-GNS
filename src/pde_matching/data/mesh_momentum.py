"""Fixed-mesh weak momentum residual for planar incompressible flow."""

from __future__ import annotations

import torch
from torch import Tensor


def _interior_operators(
    pos: Tensor, cells: Tensor, interior: Tensor, dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    """Assemble mass-lumped P1 gradients and the negative stiffness operator."""
    vertices = pos.detach()[:, :2].double()[cells]
    a, b, c = vertices.unbind(dim=1)
    ab, ac = b - a, c - a
    determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    if not (determinant.isfinite() & (determinant != 0)).all():
        raise ValueError("Momentum residual requires finite, nondegenerate triangles")
    area = determinant.abs() * 0.5

    opposite = vertices.roll(-1, dims=1) - vertices.roll(1, dims=1)
    gradients = torch.stack((opposite[..., 1], -opposite[..., 0]), dim=-1)
    gradients = gradients / determinant[:, None, None]
    lump = (area / 3.0).repeat_interleave(3)
    mass = area.new_zeros(pos.size(0)).index_add(0, cells.flatten(), lump)
    if not (mass[interior] > 0).all():
        raise ValueError("Each momentum constraint node must belong to a triangle")

    triangle, local_row = interior[cells].nonzero(as_tuple=True)
    row_node = cells[triangle, local_row]
    row_index = interior.long().cumsum(0) - 1
    rows = row_index[row_node].repeat_interleave(3)
    columns = cells[triangle].flatten()
    indices = torch.stack((rows, columns))
    shape = (int(interior.sum()), pos.size(0))
    row_weight = area[triangle] / mass[row_node]
    element_grad = gradients[triangle]
    gradient = (row_weight / 3.0)[:, None, None] * element_grad
    row_gradient = gradients[triangle, local_row]
    stiffness_row = (element_grad * row_gradient[:, None]).sum(-1)
    laplace = -row_weight[:, None] * stiffness_row

    def matrix(values: Tensor) -> Tensor:
        return torch.sparse_coo_tensor(indices, values.flatten().to(dtype=dtype), shape).coalesce()

    return matrix(gradient[..., 0]), matrix(gradient[..., 1]), matrix(laplace)


def _apply(operator: Tensor, field: Tensor) -> Tensor:
    time, _, channels = field.shape
    by_node = field.transpose(0, 1).flatten(1)
    return torch.sparse.mm(operator, by_node).reshape(-1, time, channels).transpose(0, 1)


def cylinder_momentum_mse(
    state: Tensor,
    derivative: Tensor,
    pos: Tensor,
    cells: Tensor,
    edge_index: Tensor,
    roles: Tensor,
    derivative_ratio: float,
    viscosity: float,
) -> Tensor:
    """Mean squared mass-lumped momentum defect on Cylinder interior nodes.

    The state channels are (vx, vy, pressure). The derivative conversion
    multiplies the two velocity rates before evaluating dv/dt + v·∇v + ∇p
    - viscosity × Δv. Mesh geometry and role labels are fixed. The pressure
    rate is outside this residual.
    """
    nodes = pos.size(0)
    if state.ndim != 3 or state.shape[1:] != (nodes, 3) or derivative.shape != state.shape:
        raise ValueError("Cylinder state and derivative must both have shape [T, N, 3]")
    if pos.ndim != 2 or pos.size(-1) not in (2, 3) or roles.shape != (nodes,):
        raise ValueError("Cylinder requires two or three coordinates and one role per node")
    if cells.ndim != 2 or cells.size(-1) != 3 or edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("Cylinder requires triangle cells and a [2, E] edge index")

    normal = roles == 0
    interior = normal.clone()
    src, dst = edge_index
    interior[src[~normal[dst]]] = False
    interior[dst[~normal[src]]] = False
    if state.size(0) == 0 or not interior.any():
        return state.flatten()[:0].sum() + derivative.flatten()[:0].sum()
    dtype = torch.float64 if state.dtype == torch.float64 else torch.float32
    gx, gy, laplace = _interior_operators(pos, cells.long(), interior, dtype)
    field = state.to(dtype=dtype)
    dx, dy = _apply(gx, field), _apply(gy, field)
    velocity = field[:, interior, :2]
    advection = velocity[..., :1] * dx[..., :2] + velocity[..., 1:] * dy[..., :2]
    pressure_gradient = torch.stack((dx[..., 2], dy[..., 2]), dim=-1)
    diffusion = _apply(laplace, field[..., :2])
    acceleration = derivative[:, interior, :2].to(dtype=dtype) * derivative_ratio
    residual = acceleration + advection + pressure_gradient - viscosity * diffusion
    return residual.square().mean()
