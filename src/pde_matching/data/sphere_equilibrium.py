"""Weak kinematic and free-flight balance for the Sphere matching window."""

import torch
from torch import Tensor

from .weak_residual_step import solve_reduced_weak_step


def sphere_equilibrium_delta(
    prediction: Tensor,
    roles: Tensor,
    dt: float,
    acceleration: tuple[float, float, float],
    free_flight_distance: float,
) -> Tensor:
    """Adjust position and rate jointly. The first prediction and cloth anchors stay fixed."""
    if prediction.ndim != 3 or prediction.size(-1) != 6 or dt <= 0:
        raise ValueError("Sphere equilibrium expects positive-step positions and velocity")
    if len(prediction) < 3:
        return torch.zeros_like(prediction)
    cloth, sphere = roles == 0, roles == 2
    if not bool(cloth.any() and sphere.any()):
        raise ValueError("Sphere equilibrium needs both cloth and sphere nodes")
    signal = prediction.double()
    position, velocity = signal.split(3, dim=-1)
    clock = torch.linspace(0, 1, len(signal), dtype=signal.dtype, device=signal.device)
    knots = clock.new_tensor([1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1.0])
    hats = (1 - 6 * (clock[:, None] - knots).abs()).clamp_min(0)
    difference = hats.diff(dim=0)
    kinematic = torch.cat((difference, -dt * hats[:-1]), dim=1)
    flight_jacobian = torch.cat((torch.zeros_like(difference), dt * difference), dim=1)
    position_defect = position.diff(dim=0) - dt * velocity[:-1]
    flight_defect = dt * (velocity.diff(dim=0) - dt * velocity.new_tensor(acceleration))
    stiffness = kinematic.T @ kinematic
    rhs = -torch.einsum("tr,tnc->rnc", kinematic, position_defect)
    cloth_step = solve_reduced_weak_step(stiffness, rhs[:, cloth].flatten(1)).reshape(len(knots) * 2, -1, 3)
    step = signal.new_zeros((len(knots) * 2, signal.size(1), 3))
    step[:, cloth] = cloth_step

    detached = position[:-1].detach()
    distances = torch.cdist(detached[:, sphere], detached[:, ~sphere]).amin(dim=-1)
    for index, distance in zip(torch.where(sphere)[0], distances.T):
        free = distance > free_flight_distance
        jacobian = flight_jacobian[free]
        step[:, index] = solve_reduced_weak_step(
            stiffness + jacobian.T @ jacobian,
            rhs[:, index] - jacobian.T @ flight_defect[free, index],
        )
    position_update, velocity_update = step.chunk(2, dim=0)
    return torch.cat((torch.einsum("tr,rnc->tnc", hats, position_update),
                      torch.einsum("tr,rnc->tnc", hats, velocity_update)), dim=-1).to(prediction.dtype)
