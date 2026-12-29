"""A geometry-aligned coarse flow predictor for the Cylinder readout."""

import matplotlib.tri as tri
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F


STEPS, NY, NX = 30, 24, 96
SPEED, RATE, DT = 0.6, 0.14, 0.1


def grid_mapping(positions, faces, roles):
    nodes = np.asarray(positions, dtype=float)[:, :2]
    low, high = nodes.min(0), nodes.max(0)
    x, y = np.meshgrid(np.linspace(low[0], high[0], NX), np.linspace(low[1], high[1], NY))
    points = np.column_stack((x.ravel(), y.ravel()))
    mesh = tri.Triangulation(nodes[:, 0], nodes[:, 1], faces)
    ids = mesh.get_trifinder()(points[:, 0], points[:, 1])
    inside = ids >= 0
    indices = faces[np.maximum(ids, 0)].copy()
    a, b, c = np.moveaxis(nodes[indices], 1, 0)
    u, v, r = b - a, c - a, points - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    w1 = (r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]) / det
    w2 = (u[:, 0] * r[:, 1] - u[:, 1] * r[:, 0]) / det
    weights = np.column_stack((1 - w1 - w2, w1, w2))
    if (~inside).any():
        indices[~inside] = cKDTree(nodes).query(points[~inside])[1][:, None]
        weights[~inside] = [1, 0, 0]
    wall = nodes[(roles == 6) & ((nodes > low + 1e-6) & (nodes < high - 1e-6)).all(1)]
    if len(wall) < 3:
        raise ValueError("A Cylinder prior needs a resolved obstacle boundary")
    center = wall.mean(0)
    d = wall - center
    fit = np.linalg.lstsq(np.column_stack((2 * d, np.ones(len(d)))), (d * d).sum(1), rcond=None)[0]
    center += fit[:2]
    radius = np.linalg.norm(wall - center, axis=1).mean()
    sdf = (np.linalg.norm(points - center, axis=-1) - radius) / (high[1] - low[1])
    normalized = 2 * (points - low) / (high - low) - 1
    geometry = np.stack((normalized[:, 0], normalized[:, 1], inside, np.clip(sdf, -1, 2)))
    return (indices, weights.astype(np.float32), geometry.reshape(4, NY, NX).astype(np.float32),
            torch.from_numpy(2 * (nodes - low) / (high - low) - 1).float())


def rasterize(values, indices, weight):
    return np.einsum("tgvk,gv->tkg", values[:, indices], weight, optimize=True).reshape(len(values), 2, NY, NX)


def image(velocity, rate, geometry, inlet_speed, start):
    time = np.full((NY, NX), start / 180, dtype=np.float32)
    inlet = np.full((NY, NX), inlet_speed, dtype=np.float32)
    return np.concatenate((velocity / SPEED, rate / RATE, geometry, np.stack((time, inlet)))).astype(np.float32)


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride=stride, padding=1), nn.GroupNorm(4, b), nn.SiLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU())


class CausalField(nn.Module):
    def __init__(self, context=False, inlet_scale=False):
        super().__init__()
        self.inlet_scale = inlet_scale
        self.enter = block(10, 32)
        self.down = block(32, 64, stride=2)
        self.deep = block(64, 64)
        self.context = None
        if context:
            self.context = nn.Sequential(nn.Conv2d(64, 64, 3, padding=(1, 4), dilation=(1, 4)),
                                         nn.GroupNorm(4, 64), nn.SiLU(), nn.Conv2d(64, 64, 1))
            nn.init.zeros_(self.context[-1].weight)
            nn.init.zeros_(self.context[-1].bias)
        self.up = block(96, 32)
        self.rate = nn.Conv2d(32, STEPS * 2, 1)
        nn.init.normal_(self.rate.weight, std=1e-3)
        nn.init.zeros_(self.rate.bias)

    def forward(self, x):
        scale = None
        if self.inlet_scale:
            scale = x[:, 9:10, :1, :1].clamp_min(0.1) / 1.25
            x = torch.cat((x[:, :4] / scale, x[:, 4:]), dim=1)
        local = self.enter(x)
        coarse = self.deep(self.down(local))
        if self.context is not None:
            coarse = coarse + self.context(coarse)
        features = self.up(torch.cat((local, F.interpolate(coarse, local.shape[-2:], mode="bilinear", align_corners=False)), dim=1))
        rate = self.rate(features).reshape(len(x), STEPS, 2, NY, NX)
        decay = torch.linspace(1, 0.1, STEPS, device=x.device).view(1, STEPS, 1, 1, 1)
        rate = rate + decay * x[:, None, 2:4]
        return rate * scale[:, None] if scale is not None else rate


def displacement(rate):
    return torch.cat((torch.zeros_like(rate[:, :1]), rate[:, :-1].cumsum(1)), dim=1) * DT * RATE / SPEED


def reflected_input(x):
    reflected = x.flip(-2)
    reflected[:, [1, 3, 5]] *= -1
    return reflected


def reflected_rate(rate):
    reflected = rate.flip(-2)
    reflected[:, :, 1] *= -1
    return reflected


def predict_field(model, x, reflect=False):
    ordinary = model(x)
    if reflect:
        return (ordinary + reflected_rate(model(reflected_input(x)))) * 0.5
    return ordinary


def sample_causal_fields(rates, coordinates, anchor):
    displacement_fields = displacement(rates[None])[0] * SPEED
    fields = torch.cat((displacement_fields, rates * RATE), dim=1)
    shape = fields.reshape(1, STEPS * 4, NY, NX)
    coordinates = coordinates.to(device=anchor.device, dtype=shape.dtype)[None, None]
    mapped = F.grid_sample(shape, coordinates, align_corners=True).reshape(STEPS, 4, -1).transpose(1, 2)
    v = mapped[..., :2] + anchor
    return v, mapped[..., 2:]


class CylinderFieldPrior(nn.Module):
    """Predict increments on a work grid and read them back on native nodes."""

    def __init__(self, checkpoint):
        super().__init__()
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.field = CausalField(context=weights.get("context", False), inlet_scale=weights.get("inlet_scale", False))
        self.field.load_state_dict(weights["model"], strict=True)
        self.field.requires_grad_(False)
        self.reflect = weights.get("reflect", False)

    def forward(self, positions, cells, roles, start, velocity, rate):
        cpu_roles = roles.detach().cpu().numpy()
        indices, weights, geometry, coords = grid_mapping(
            positions.detach().cpu().numpy(), cells.detach().cpu().numpy(), cpu_roles,
        )
        v = velocity.detach().cpu().float().numpy()
        d = rate.detach().cpu().float().numpy()
        fields = rasterize(np.stack((v, d)), indices, weights)
        inputs = image(fields[0], fields[1], geometry, v[cpu_roles == 4, 0].max(), start)
        x = torch.from_numpy(inputs).to(device=velocity.device)[None]
        rv = predict_field(self.field, x, self.reflect)[0]
        predicted, derivative = sample_causal_fields(rv, coords, velocity + DT * rate)
        fixed = (roles == 4) | (roles == 6)
        predicted = torch.where(fixed[None, :, None], velocity[None], predicted)
        derivative = derivative.masked_fill(fixed[None, :, None], 0)
        return predicted, derivative
