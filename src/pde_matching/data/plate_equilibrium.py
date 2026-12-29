"""Locked Plate weak-form equilibrium readout (Torch).

Matches the NumPy prototype in
`ccfa-workfiles/plate_transverse_equilibrium_audit.py` with the training-only
coefficients. Material units remain effective scales, not Abaqus calibrations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.polynomial.legendre import Legendre, leggauss, legvander2d
from torch import Tensor, nn

from .weak_residual_step import solve_reduced_weak_step

LOCKED_PARAMETERS = dict(
    proxy="footprint_total",
    power=1.0,
    pre_tension=True,
    rank=32,
    alpha=0.24362354640591136,
    order=10,
    coefficients=(0.0, 187.4053583605417, 0.9894689488237719),
    train_holdout_z=0.05884539920020415,
)


def clamped_modes_np(xy: np.ndarray, order: int) -> np.ndarray:
    envelope = np.prod((1.0 - xy**2) ** 2, axis=-1)
    return legvander2d(xy[:, 0], xy[:, 1], [order - 1, order - 1]) * envelope[:, None]


def axis_basis_np(x, width, order, clamp_power):
    envelope = Legendre([1]) - Legendre([0, 1]) ** 2
    functions = [envelope**clamp_power * Legendre.basis(k) for k in range(order)]
    return [np.column_stack([fn.deriv(d)(x) for fn in functions]) / width**d for d in range(3)]


def tensor_product_np(a, b):
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)


def membrane_operators_np(xy, half_width, order):
    """Assemble the fixed-grid membrane basis, weights, and stiffness."""
    n = tuple(len(np.unique(xy[:, axis])) for axis in range(2))
    if n[0] * n[1] != len(xy):
        raise ValueError("Membrane probe requires a complete tensor grid")
    grid_x, grid_y = (np.unique(xy[:, axis]) * half_width[axis] for axis in range(2))
    envelope = np.prod(1 - xy**2, axis=-1)
    tangent = legvander2d(xy[:, 0], xy[:, 1], [order - 1, order - 1]) * envelope[:, None]
    tangent, _ = np.linalg.qr(tangent)
    basis_x, basis_y = np.gradient(tangent.reshape(n + (-1,)), grid_x, grid_y, axis=(0, 1), edge_order=2)
    dx, dy = (g.reshape(len(xy), -1) for g in (basis_x, basis_y))
    zero = np.zeros_like(dx)
    strain_map = np.stack((np.c_[dx, zero], np.c_[zero, dy], np.c_[dy, dx]), axis=1)
    elasticity = np.array([[1, 0.3, 0], [0.3, 1, 0], [0, 0, 0.35]])
    volume = np.ones(n)
    volume[[0, -1], :] *= 0.5
    volume[:, [0, -1]] *= 0.5
    weighted = volume.reshape(-1, 1, 1) * (elasticity @ strain_map)
    weighted = weighted.reshape(3 * len(xy), -1)
    stiffness = strain_map.reshape(3 * len(xy), -1).T @ weighted
    return tangent, weighted, stiffness, n, grid_x, grid_y


def membrane_closure_np(q, xy, half_width, transverse, order):
    """Plane-stress membrane closure at fixed transverse field (NumPy reference)."""
    tangent, weighted, stiffness, n, grid_x, grid_y = membrane_operators_np(xy, half_width, order)
    smooth_w = (transverse @ q @ q.T).reshape((-1,) + n)
    wx, wy = np.gradient(smooth_w, grid_x, grid_y, axis=(1, 2), edge_order=2)
    strain = np.stack((0.5 * wx**2, 0.5 * wy**2, wx * wy), axis=-1)
    rhs = -strain.reshape(len(transverse), -1) @ weighted
    coefficients = np.linalg.solve(stiffness, rhs.T).T.reshape(len(transverse), 2, -1)
    return tangent @ coefficients.transpose(0, 2, 1)


@dataclass(frozen=True)
class ForceSample:
    load_xy: np.ndarray
    load_strength: np.ndarray
    edge_xy: np.ndarray
    edge_src: np.ndarray
    degree: np.ndarray


class PlateEquilibriumReadout(nn.Module):
    """Frozen weak-form corrector for clamped Plate mesh windows."""

    def __init__(self, mesh_xy: np.ndarray, half_width: np.ndarray, params: dict | None = None):
        super().__init__()
        choice = dict(LOCKED_PARAMETERS if params is None else params)
        order = int(choice["order"])
        rank = int(choice["rank"])
        if rank > order * order:
            raise ValueError("Rank exceeds the clamped transverse basis")
        mesh = np.asarray(mesh_xy, dtype=np.float64)
        half = np.asarray(half_width, dtype=np.float64)
        q, r = np.linalg.qr(clamped_modes_np(mesh, order))
        whiten = np.linalg.inv(r)
        sites, weights = leggauss(order * 2 + 2)
        x, y = (z.flatten() for z in np.meshgrid(sites, sites, indexing="ij"))
        integration = (np.outer(weights, weights) * np.prod(half)).flatten()
        wx, wy = half

        u, ux, _ = axis_basis_np(x, wx, order, clamp_power=1)
        v, vy, _ = axis_basis_np(y, wy, order, clamp_power=1)
        tx, ty = tensor_product_np(ux, v), tensor_product_np(u, vy)
        zero = np.zeros_like(tx)
        membrane_strain = np.stack((np.c_[tx, zero], np.c_[zero, ty], np.c_[ty, tx]), axis=-1)
        elasticity = np.array([[1, 0.3, 0], [0.3, 1, 0], [0, 0, 0.35]], dtype=np.float64)
        elastic_root = np.sqrt(integration)[:, None, None] * np.linalg.cholesky(elasticity)
        weighted_design = (membrane_strain @ elastic_root).transpose(0, 2, 1)
        in_plane, _ = np.linalg.qr(weighted_design.reshape(len(x) * 3, -1))

        u, ux, uxx = axis_basis_np(x, wx, order, clamp_power=2)
        v, vy, vyy = axis_basis_np(y, wy, order, clamp_power=2)
        dx = tensor_product_np(ux, v) @ whiten
        dy = tensor_product_np(u, vy) @ whiten
        lap = (tensor_product_np(uxx, v) + tensor_product_np(u, vyy)) @ whiten
        bending = lap.T @ (integration[:, None] * lap)
        tension = dx.T @ (integration[:, None] * dx) + dy.T @ (integration[:, None] * dy)
        spectrum, modes = np.linalg.eigh(bending)

        tangent, weighted, stiffness, grid, grid_x, grid_y = membrane_operators_np(mesh, half, order)
        grid_dx, grid_dy = np.gradient(q.reshape(grid + (-1,)), grid_x, grid_y, axis=(0, 1), edge_order=2)
        membrane_buffers = {
            "tangent": tangent,
            "membrane_weights": weighted,
            "membrane_factor": np.linalg.cholesky(stiffness),
            "grid_dx": grid_dx.reshape(q.shape),
            "grid_dy": grid_dy.reshape(q.shape),
        }
        for name, values in membrane_buffers.items():
            self.register_buffer(name, torch.as_tensor(values, dtype=torch.float64), persistent=False)

        self.order = order
        self.rank = rank
        self.proxy = str(choice["proxy"])
        self.alpha = float(choice["alpha"])
        self.register_buffer("mesh", torch.as_tensor(mesh, dtype=torch.float64), persistent=False)
        self.register_buffer("half_width", torch.as_tensor(half, dtype=torch.float64), persistent=False)
        self.register_buffer("q", torch.as_tensor(q, dtype=torch.float64), persistent=False)
        self.register_buffer("whiten", torch.as_tensor(whiten, dtype=torch.float64), persistent=False)
        self.register_buffer("dx", torch.as_tensor(dx, dtype=torch.float64), persistent=False)
        self.register_buffer("dy", torch.as_tensor(dy, dtype=torch.float64), persistent=False)
        self.register_buffer("bending", torch.as_tensor(bending, dtype=torch.float64), persistent=False)
        self.register_buffer("tension", torch.as_tensor(tension, dtype=torch.float64), persistent=False)
        self.register_buffer("modes", torch.as_tensor(modes[:, :rank], dtype=torch.float64), persistent=False)
        self.register_buffer("elastic_root", torch.as_tensor(elastic_root, dtype=torch.float64), persistent=False)
        self.register_buffer("in_plane", torch.as_tensor(in_plane, dtype=torch.float64), persistent=False)
        self.register_buffer(
            "coefficients",
            torch.as_tensor(choice["coefficients"], dtype=torch.float64),
            persistent=False,
        )
        self._mesh_np = mesh
        self._half_np = half
        self._whiten_np = whiten

    def _eliminate_tangential(self, strain: Tensor) -> Tensor:
        weighted = (strain @ self.elastic_root).permute(0, 2, 1).reshape(3 * strain.size(0), -1)
        return weighted - self.in_plane @ (self.in_plane.T @ weighted)

    def _stretch(self, coefficients: Tensor) -> tuple[Tensor, Tensor]:
        gx = self.dx @ coefficients
        gy = self.dy @ coefficients
        strain = torch.stack((0.5 * gx**2, 0.5 * gy**2, gx * gy), dim=-1)[:, None]
        jac = torch.stack(
            (
                gx[:, None] * self.dx,
                gy[:, None] * self.dy,
                gx[:, None] * self.dy + gy[:, None] * self.dx,
            ),
            dim=-1,
        )
        compatible = self._eliminate_tangential(jac)
        stress = self._eliminate_tangential(strain)
        grad = (compatible.T @ stress)[:, 0]
        return grad, compatible.T @ compatible

    def state_terms(self, w: Tensor) -> tuple[Tensor, Tensor]:
        coefficients = self.q.T @ w
        stretch, curvature = self._stretch(coefficients)
        terms = torch.stack(
            (
                self.bending @ coefficients,
                stretch,
                self.tension @ coefficients,
            ),
            dim=-1,
        )
        return terms, curvature

    def force_vector(self, sample: ForceSample) -> Tensor:
        weight = sample.load_strength * 400.0
        if self.proxy != "continuous_point":
            points = sample.edge_xy
            weight = weight[sample.edge_src]
            if self.proxy == "footprint_total":
                weight = weight / sample.degree[sample.edge_src]
        else:
            points = sample.load_xy
        modes = clamped_modes_np(points, self.order) @ self._whiten_np
        return torch.as_tensor(weight @ modes, dtype=torch.float64, device=self.q.device)

    def correct_transverse(self, w: Tensor, sample: ForceSample) -> Tensor:
        """Apply the locked damped residual step to a transverse field."""
        if w.ndim != 1:
            raise ValueError("correct_transverse expects a single mesh field")
        terms, curvature = self.state_terms(w.to(dtype=torch.float64))
        force = self.force_vector(sample)
        params = self.coefficients
        stiffness = params[0] * self.bending + params[2] * self.tension
        operator = self.modes.T @ (stiffness + params[1] * curvature) @ self.modes
        rhs = self.modes.T @ (force - terms @ params)
        increment = solve_reduced_weak_step(operator, rhs)
        delta = self.modes @ increment
        return w.to(dtype=torch.float64) + self.alpha * (self.q @ delta)

    def correct_displacement(self, baseline_xyz: Tensor, sample: ForceSample, iterations: int = 1) -> Tensor:
        """Return corrected xyz displacement for one window (mesh nodes only)."""
        transverse = baseline_xyz[:, 2].to(torch.float64)
        for _ in range(iterations):
            transverse = self.correct_transverse(transverse, sample)
        return self.recover_displacement(transverse)

    def recover_displacement(self, transverse: Tensor) -> Tensor:
        """Read planar membrane displacements from a supplied transverse state."""
        modal = self.q.T @ transverse
        wx, wy = self.grid_dx @ modal, self.grid_dy @ modal
        strain = torch.stack((0.5 * wx.square(), 0.5 * wy.square(), wx * wy), dim=-1)
        rhs = -(self.membrane_weights.T @ strain.flatten())
        coefficients = torch.cholesky_solve(rhs[:, None], self.membrane_factor).reshape(2, -1)
        xy = self.tangent @ coefficients.T
        boundary = self.mesh.abs().amax(dim=-1) == 1
        out = torch.cat((xy, transverse[:, None]), dim=-1)
        return out.masked_fill(boundary.unsqueeze(-1), 0)


def force_sample_from_cache_row(row) -> ForceSample:
    _, load_xy, load_strength, edge_xy, edge_src, degree, *_ = row
    return ForceSample(
        load_xy=np.asarray(load_xy, dtype=np.float64),
        load_strength=np.asarray(load_strength, dtype=np.float64),
        edge_xy=np.asarray(edge_xy, dtype=np.float64),
        edge_src=np.asarray(edge_src, dtype=np.int64),
        degree=np.asarray(degree, dtype=np.float64),
    )


def plate_geometry_from_graph(pos: Tensor, properties: Tensor, edges: Tensor):
    """Build mesh coordinates and visible load support from one Plate graph."""
    role = properties[:, :3].argmax(dim=-1).detach().cpu().numpy()
    xyz = pos.detach().cpu().numpy().astype(np.float64)
    mesh = np.flatnonzero(role != 1)
    mesh = mesh[np.lexsort((xyz[mesh, 1], xyz[mesh, 0]))]
    mesh_pos = xyz[mesh]
    mid = (mesh_pos[:, :2].min(0) + mesh_pos[:, :2].max(0)) / 2
    half_width = np.ptp(mesh_pos[:, :2], axis=0) / 2
    mesh_xy = (mesh_pos[:, :2] - mid) / half_width
    is_load = role == 1
    force = properties[is_load, 3:].detach().cpu().numpy().astype(np.float64)
    if force.size and not np.allclose(force[:, :2], 0):
        raise ValueError("Plate equilibrium readout expects vertical loads")
    load_xy = (xyz[is_load, :2] - mid) / half_width
    load_strength = force[:, 2] / 400.0
    src, dst = edges.detach().cpu().numpy()
    keep = is_load[src] & ~is_load[dst]
    if keep.any():
        src, dst = np.unique(np.stack((src[keep], dst[keep]), axis=-1), axis=0).T
    else:
        src = dst = np.zeros(0, dtype=np.int64)
    degree = np.bincount(src, minlength=len(role))[is_load] if len(src) else np.zeros(is_load.sum(), dtype=np.int64)
    edge_xy = (xyz[dst, :2] - mid) / half_width if len(dst) else np.zeros((0, 2), dtype=np.float64)
    load_idx = (np.cumsum(is_load)[src] - 1) if len(src) else np.zeros(0, dtype=np.int64)
    sample = ForceSample(
        load_xy=load_xy,
        load_strength=load_strength,
        edge_xy=edge_xy,
        edge_src=load_idx.astype(np.int64),
        degree=degree.astype(np.float64),
    )
    return mesh, mesh_xy, half_width, sample


def apply_plate_equilibrium_readout(
    predictions: Tensor,
    reference_pos: Tensor,
    properties: Tensor,
    edges: Tensor,
    readout: PlateEquilibriumReadout | None = None,
    parameters: dict | None = None,
    iterations: int = 1,
) -> tuple[Tensor, PlateEquilibriumReadout]:
    """Correct Plate state/displacement channels with the locked weak residual.

    `predictions` has shape (T, N, 6) = concatenated configuration and displacement.
    Load nodes are left unchanged. Boundary nodes stay clamped at zero displacement.
    """
    if predictions.ndim != 3 or predictions.size(-1) != 6:
        raise ValueError("Plate equilibrium expects (T, N, 6) configuration/displacement predictions")
    mesh, mesh_xy, half_width, sample = plate_geometry_from_graph(reference_pos, properties, edges)
    if readout is None:
        readout = PlateEquilibriumReadout(mesh_xy, half_width, parameters).to(predictions.device)
    elif not np.allclose(readout._mesh_np, mesh_xy) or not np.allclose(readout._half_np, half_width):
        raise ValueError("Cached PlateEquilibriumReadout does not match this graph mesh")
    elif readout.q.device != predictions.device:
        readout = readout.to(predictions.device)

    reference = reference_pos.to(dtype=predictions.dtype, device=predictions.device)
    configuration, displacement = predictions.split(3, dim=-1)
    # Match the offline prototype: reconstruct a clamped displacement field first.
    field = 0.5 * (configuration - reference + displacement)
    role = properties[:, :3].argmax(dim=-1)
    fixed = role == 2
    field = field.masked_fill(fixed.unsqueeze(-1), 0)

    corrected = field.clone()
    for step in range(field.size(0)):
        update = readout.correct_displacement(field[step, mesh], sample, iterations).to(dtype=field.dtype)
        corrected[step, mesh] = update
    corrected = corrected.masked_fill(fixed.unsqueeze(-1), 0)
    load = role == 1
    corrected = torch.where(load.unsqueeze(-1), field, corrected)
    return torch.cat((reference + corrected, corrected), dim=-1), readout
