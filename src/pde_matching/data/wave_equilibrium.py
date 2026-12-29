"""Reduced weak wave correction using graph geometry and model predictions."""

import torch
from torch import Tensor

from .weak_residual_step import solve_reduced_weak_step


def wave_equilibrium_delta(
    prediction: Tensor,
    positions: Tensor,
    edges: Tensor,
    support: Tensor,
    propagation: float,
    damping: float,
    free_quantile: float = 1.0,
) -> Tensor:
    """Correct height and forward-difference rate on a single unit-step wave graph."""
    if prediction.ndim != 3 or prediction.size(-1) != 2:
        raise ValueError("Wave readout expects height and rate in a (T, N, 2) tensor")
    if len(prediction) < 3:
        return torch.zeros_like(prediction)
    nodes = prediction.size(1)
    if support.shape != (nodes,) or support.dtype != torch.bool or int(support.sum()) < 12:
        raise ValueError("Wave readout requires at least 12 supported fluid nodes")

    xy = positions[support, :2].double()
    span = xy.amax(dim=0) - xy.amin(dim=0)
    if bool((span <= 0).any()):
        raise ValueError("Wave fluid support must span both grid axes")
    xy = (xy - xy.amin(dim=0)) / span
    raw_modes = torch.stack([torch.cos(torch.pi * i * xy[:, 0]) * torch.cos(torch.pi * j * xy[:, 1])
                             for i in range(3) for j in range(4)], dim=-1)
    modes = xy.new_zeros((nodes, 12))
    modes[support] = torch.linalg.qr(raw_modes, mode="reduced").Q

    src, dst = edges
    degree = torch.bincount(dst, minlength=nodes).double()

    def laplacian(field):
        summed = torch.zeros_like(field).index_add(0, dst, field[src])
        return (summed - degree[:, None] * field) / degree.clamp_min(1)[:, None]

    height = prediction[..., 0].double()
    rate = height[1:-1] - height[:-2]
    defect = height[2:] - height[1:-1] - rate - propagation * laplacian(height[1:-1].T).T + damping * rate
    clock = torch.linspace(0.0, 1.0, height.size(0), dtype=height.dtype, device=height.device)
    hats = (1 - 4 * (clock[:, None] - clock.new_tensor([0.25, 0.5, 0.75, 1.0])).abs()).clamp_min(0)
    first = hats.diff(dim=0)
    temporal = first.diff(dim=0) + damping * first[:-1]
    jacobian = (modes[None, :, :, None] * temporal[:, None, None, :]
                - propagation * laplacian(modes)[None, :, :, None] * hats[1:-1, None, None, :])
    if free_quantile < 1.0:
        magnitudes = defect.detach().abs()
        threshold = torch.quantile(magnitudes[:, support], free_quantile, dim=1, keepdim=True)
        eligible = (magnitudes <= threshold) & support
    else:
        eligible = support.expand_as(defect)
    jacobian = jacobian[eligible].flatten(1)
    coefficients = solve_reduced_weak_step(jacobian.T @ jacobian, -(jacobian.T @ defect[eligible]))
    correction = hats @ coefficients.reshape(12, 4).T @ modes.T
    correction_rate = torch.cat((correction.diff(dim=0), torch.zeros_like(correction[:1])))
    return torch.stack((correction, correction_rate), dim=-1).to(prediction.dtype)
