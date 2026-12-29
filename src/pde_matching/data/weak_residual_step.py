"""Damped reduced solve for a linearized discrete weak residual."""

import torch
from torch import Tensor


def solve_reduced_weak_step(operator: Tensor, rhs: Tensor, trust_ratio: float = 0.05) -> Tensor:
    """Solve in the supplied basis using the mean diagonal as the trust scale.

    The caller assembles the tangent and signed forcing defect in the same basis.
    """
    trust = trust_ratio * torch.clamp(operator.diagonal().mean(), min=1e-8)
    identity = torch.eye(operator.size(-1), dtype=operator.dtype, device=operator.device)
    return torch.linalg.solve(operator + trust * identity, rhs)
