"""Train the same direct graph trajectory model on each benchmark's legal observations."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from pde_matching.data.trajectory_projection import (
    kinematic_phase_increment, monotone_phase_offsets, project_configuration_displacement, project_forward_difference,
)
from pde_matching.models.networks.direct_graph_field import (
    DirectGraphField, FeedbackGraphField, FrameConditionedGraphField, Level, PortResponseGraphField,
    SpaceTimeGraphField, SpectralGraphField,
    prepare_direct_graph, symmetric_mesh_operator,
)
from pde_matching.models.networks.physical_ports import PortRole, physical_port_data, prescribed_state_channels


SOURCE_FEATURE_WIDTH = 8
GRAPH_GEOMETRY_WIDTH = 7


class CachedInputs:
    """按划分读取第一阶段输出，复用每个窗口的网格邻接与多尺度映射。"""
    def __init__(self, directory, split, multiscale, device, reference_mode="direct"):
        self.directory = directory
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["split"] != split or bool(self.manifest.get("targets_only")) != (reference_mode == "direct"):
            raise ValueError(f"{directory} does not match the requested {split} protocol")
        self.rows = self.manifest["records"]
        self.multiscale = multiscale
        self.device = device
        self.reference_mode = reference_mode
        self.field_scale = None
        self.amplitude = None
        self.amplitude_ramp = 1.0
        self.source_frame = False
        self.joint_kinematic = False
        self.geometry = {}
        self.spectral_geometry = {}
        self.port_clock = None

    def load(self, index):
        path = self.directory / self.rows[index]["file"]
        return torch.load(str(path), weights_only=True, mmap=True)

    def graph(self, index, record):
        trajectory = self.rows[index]["key"][0]
        if trajectory not in self.geometry:
            coordinates, fine, levels = prepare_direct_graph(record["pos"], record["edges"], self.multiscale)
            self.geometry[trajectory] = (record["pos"].clone(), record["edges"].clone(), coordinates, fine, levels)
        cached_pos, cached_edges, coordinates, fine, levels = self.geometry[trajectory]
        if not torch.equal(record["pos"], cached_pos) or not torch.equal(record["edges"], cached_edges):
            coordinates, fine, levels = prepare_direct_graph(record["pos"], record["edges"], self.multiscale)
        device = self.device
        return (coordinates.to(device), fine.to(device),
                tuple(Level(*(field.to(device) for field in level)) for level in levels))

    def symmetric_graph(self, index, record):
        name = self.rows[index]["key"][0]
        pos, edges = record["pos"], record["edges"]
        cached = self.spectral_geometry.get(name)
        if cached is not None and torch.equal(cached[0], pos) and torch.equal(cached[1], edges):
            return cached[2].to(self.device)
        operator = symmetric_mesh_operator(pos, edges)
        self.spectral_geometry[name] = (pos.clone(), edges.clone(), operator)
        return operator.to(self.device)


def constraints(task, record, n_components):
    roles = record["properties"]
    if task in {"wave", "cylinder"}:
        return prescribed_state_channels(roles, task)[..., :n_components]
    width = 3
    fixed_role = 2 if task == "plate" else 1
    return (roles[:, :width].argmax(-1) == fixed_role)[:, None]


def aligned_reference(split, record, fixed):
    prediction = record["prediction"].to(split.device)
    if split.manifest["task"] == "plate":
        return project_configuration_displacement(
            prediction, record["pos"].to(split.device), fixed.squeeze(-1),
        )
    dt = split.manifest["dt"]
    state, rate = prediction.chunk(2, dim=-1)
    initial = record["visible_state"].to(split.device)
    observed_rate = record["visible_rate"]
    first = None if observed_rate is None else initial + dt * observed_rate.to(split.device)
    state, rate = project_forward_difference(state, rate, dt, first_state=first)
    return torch.cat((torch.where(fixed, initial, state), rate.masked_fill(fixed, 0.0)), dim=-1)


def reference_features(record, reference, field_scale, dt):
    state, rate = reference.chunk(2, dim=-1)
    if record["visible_state"] is None:
        state = rate
    else:
        state = (state - record["visible_state"].to(state)) / (max(1, len(state) ** 0.5) * dt)
    history = torch.cat((state, rate), dim=-1).transpose(0, 1).flatten(1)
    return (history / field_scale).clamp(-12, 12)


def reference_frames(record, reference, field_scale, dt):
    state, rate = reference.chunk(2, dim=-1)
    if record["visible_state"] is None:
        state = rate
    else:
        state = (state - record["visible_state"].to(state)) / (dt * max(1, len(state) ** 0.5))
        state, rate = (torch.cat((field[:1], field)) for field in (state, rate))
    pads = (0, 3 - rate.size(-1))
    return (torch.cat((torch.nn.functional.pad(state, pads), torch.nn.functional.pad(rate, pads)), dim=-1)
            / field_scale).clamp(-12, 12)


def contact_observations(record, role):
    contact = role == PortRole.CONTACT
    pos, rate = record["visible_state"], record["visible_rate"]
    if pos is None or rate is None or pos.size(-1) != 3 or int(contact.sum()) != 1:
        return None
    surface = ~contact
    if int(surface.sum()) < 4:
        return None
    pos, rate = pos.to(role.device), rate.to(role.device)
    horizontal_distance = (pos[:, :2] - pos[contact, :2]).square().sum(-1)
    distances, nearest = horizontal_distance[surface].topk(4, largest=False)
    weights = (distances + 1e-4).reciprocal()
    weights = weights / weights.sum()
    gap = pos[contact, 2].squeeze() - weights @ pos[surface, 2][nearest]
    relative_speed = rate[contact, 2].squeeze() - weights @ rate[surface, 2][nearest]
    return contact, horizontal_distance, gap, relative_speed


@torch.no_grad()
def calibrate_port_clock(split, indices):
    initial = split.load(indices[0])
    task = split.manifest["task"]
    roles, _ = physical_port_data(SimpleNamespace(properties=initial["properties"]), task)
    if len(initial["truth"]) == 1 or not bool((roles == PortRole.CONTACT).any()):
        return None
    accelerations, samples, keys = [], [], []
    dt = split.manifest["dt"]
    for index in indices:
        record = split.load(index)
        roles, _ = physical_port_data(SimpleNamespace(properties=record["properties"]), task)
        observed = contact_observations(record, roles)
        if observed is None:
            continue
        contact, _, gap, speed = observed
        slope = record["truth"][:, contact, -1].flatten().diff()
        peak = int(slope.argmax())
        free_fall = -slope[:min(peak, 4)] / dt
        accelerations.extend(free_fall[free_fall > 0.1].tolist())
        samples.append((float(gap), float(speed), (peak + 1.5) * dt))
        keys.append(split.rows[index]["key"])
    if not accelerations:
        return None
    gravity = float(torch.tensor(accelerations).median())
    height = float(torch.tensor([gap + v * t - 0.5 * gravity * t**2 for gap, v, t in samples]).median())
    return dict(gravity=gravity, height=height, keys=keys)


@torch.no_grad()
def port_driver_features(task, record, frames, dt, calibration):
    properties = record["properties"].to(frames.device)
    roles, load = physical_port_data(SimpleNamespace(properties=properties), task)
    flags = torch.nn.functional.one_hot(roles, 4)[..., 1:].to(frames)
    static = torch.cat((flags, load.norm(dim=-1, keepdim=True)), dim=-1)
    rates = frames[..., 3:]
    changes = torch.nn.functional.pad(rates.diff(dim=0).norm(dim=-1), (0, 0, 1, 0)).log1p()
    amplitude = rates.norm(dim=-1).log1p()
    pulse = torch.zeros_like(changes)
    tail = torch.zeros_like(changes)
    contact = contact_observations(record, roles) if calibration is not None else None
    if contact is not None and len(frames) > 1:
        _, distance, gap, speed = contact
        g = calibration["gravity"]
        time = (speed + (speed.square() + 2 * g * (gap - calibration["height"])).clamp_min(0).sqrt()) / (g * dt)
        time = time + calibration.get("phase_shift", 0.0)
        phase = torch.arange(len(frames), device=frames.device, dtype=frames.dtype) - time.clamp(0, len(frames) - 1)
        mesh = record["pos"].to(frames)
        width = 0.12 * (mesh[:, :2].amax(0) - mesh[:, :2].amin(0)).norm().clamp_min(1e-4)
        support = (-0.5 * distance / width.square()).exp()
        pulse = (-0.5 * (phase / 2).square()).exp()[:, None] * support
        tail = (-phase.clamp_min(0) / 9).exp()[:, None] * phase.sigmoid()[:, None] * support
    dynamic = torch.stack((amplitude, changes, pulse, tail), dim=-1)
    return torch.cat((static[None].expand(len(frames), -1, -1), dynamic), dim=-1).transpose(0, 1)


@torch.no_grad()
def source_features(task, record, device):
    """Build one coordinate description from the observable driving support."""
    pos = record["pos"].to(device)
    properties = record["properties"].to(device)
    role, load = physical_port_data(SimpleNamespace(properties=properties), task)
    weight = load.norm(dim=-1) + (role == PortRole.CONTACT).to(pos)
    if task == "cylinder":
        fixed = prescribed_state_channels(properties, task)[..., 0]
        velocity = record["visible_state"].to(device).norm(dim=-1)
        weight = velocity * fixed
    elif task == "wave":
        signal = record["visible_state"].to(device)
        amplitude = (signal - signal.mean(0)).norm(dim=-1)
        weight = torch.where(role == PortRole.INTERIOR, amplitude, 0.0)
    support = weight > (0.25 * weight.max()).clamp_min(1e-8)
    if not bool(support.any()):
        return pos.new_zeros((len(pos), SOURCE_FEATURE_WIDTH))

    length = (pos.amax(0) - pos.amin(0)).amax().clamp_min(1e-6)
    pos = (pos - pos.mean(0)) / length
    ports = pos[support]
    strength = weight[support]
    centroid = (ports * strength[:, None]).sum(0) / strength.sum()
    centered = pos - centroid
    nearest = pos - ports[torch.cdist(pos, ports).argmin(dim=-1)]
    padding = (0, 3 - pos.size(-1))
    return torch.cat((torch.nn.functional.pad(centered, padding), torch.nn.functional.pad(nearest, padding),
                      centered.norm(dim=-1, keepdim=True), nearest.norm(dim=-1, keepdim=True)), dim=-1)


def expand_source_encoder(state):
    """Insert zero source weights without moving the existing geometry inputs."""
    state = dict(state)
    key = "encoder.0.weight"
    weights = state[key]
    observation, geometry = weights.split((weights.size(1) - GRAPH_GEOMETRY_WIDTH, GRAPH_GEOMETRY_WIDTH), dim=1)
    state[key] = torch.cat((observation, weights.new_zeros((len(weights), SOURCE_FEATURE_WIDTH)), geometry), dim=1)
    return state


def expand_joint_decoder(state, steps, channels):
    """Keep the existing rate head and initialize the new tangent fields to zero."""
    state = dict(state)
    for field in ("weight", "bias"):
        key = f"decoder.1.{field}"
        old = state[key].reshape(steps, channels, *state[key].shape[1:])
        state[key] = torch.cat((old, torch.zeros_like(old), torch.zeros_like(old)), dim=1).flatten(0, 1)
    return state


def observed_amplitude(task, record):
    """Use the characteristic prescribed/observed scale available to inference."""
    if task == "cylinder":
        inlet = record["properties"][:, :9].argmax(-1) == 4
        return float(record["visible_state"][inlet].norm(dim=-1).max())
    if record["visible_rate"] is not None:
        return float(record["visible_rate"].square().mean().sqrt())
    if record["visible_state"] is not None:
        signal = record["visible_state"]
        return float((signal - signal.mean(dim=0)).square().mean().sqrt())
    load = record["properties"][:, 3:]
    return float(load.square().mean().sqrt()) if load.numel() else 0.0


@torch.no_grad()
def fit_amplitude(split, *, by_clock=False):
    groups = {}
    task = split.manifest["task"]
    for index in range(len(split.rows)):
        x = split.load(index)
        rate = x["truth"][:, x["score_mask"]].chunk(2, dim=-1)[1]
        source = max(1e-8, observed_amplitude(task, x))
        target = max(1e-8, float(rate.square().mean().sqrt()))
        groups.setdefault(x["clock"], []).append((source, target))
    amplitude = torch.tensor([row[0] for group in groups.values() for row in group]).log()
    numerator = denominator = 0.0
    clock_exponents = {}
    for clock, group in sorted(groups.items()):
        centered = torch.tensor(group).log()
        centered -= centered.mean(0)
        cov = float((centered[:, 0] * centered[:, 1]).sum())
        variance = float(centered[:, 0].square().sum())
        numerator += cov
        denominator += variance
        if variance > 1e-3 * len(group):
            clock_exponents[str(clock)] = max(0.0, min(3.0, cov / variance))
    exponent = max(0.0, min(3.0, numerator / denominator)) if denominator > 1e-3 * len(amplitude) else 0.0
    result = {"reference": float(amplitude.median().exp()), "exponent": exponent}
    if by_clock:
        result["clock_exponents"] = clock_exponents
    return result


def predict(model, split, record, index, scale):
    dt = split.manifest["dt"]
    task = split.manifest["task"]
    if split.amplitude is not None:
        relative = max(1e-8, observed_amplitude(task, record)) / split.amplitude["reference"]
        exponent = split.amplitude.get("clock_exponents", {}).get(str(record["clock"]), split.amplitude["exponent"])
        gain = relative ** (exponent * split.amplitude_ramp)
        scale *= max(0.4, min(2.5, gain))
    features = record["features"].to(split.device)
    graph = split.graph(index, record)
    clock = record["clock"] / max(1, (model.steps - 1) * 6)
    channels = record["truth"].size(-1) // 2
    fixed = constraints(task, record, channels).to(split.device)
    if split.reference_mode != "direct":
        reference = aligned_reference(split, record, fixed)
        if split.reference_mode in {"conditioned", "phase", "monotone"}:
            context = reference_features(record, reference, split.field_scale, dt)
            features = torch.cat((features, context), dim=-1)
        if split.source_frame:
            features = torch.cat((features, source_features(task, record, split.device)), dim=-1)
        if isinstance(model, PortResponseGraphField):
            frames = reference_frames(record, reference, split.field_scale, dt)
            drivers = port_driver_features(task, record, frames, dt, split.port_clock)
            head = model(features, graph, clock, split.symmetric_graph(index, record), frames, drivers)
        elif isinstance(model, SpaceTimeGraphField):
            frames = reference_frames(record, reference, split.field_scale, dt)
            head = model(features, graph, clock, split.symmetric_graph(index, record), frames)
        elif isinstance(model, SpectralGraphField):
            head = model(features, graph, clock, split.symmetric_graph(index, record))
        elif isinstance(model, FrameConditionedGraphField):
            frames = reference_frames(record, reference, split.field_scale, dt)
            if isinstance(model, FeedbackGraphField):
                shift_factor = 1.0 / dt if model.steps > 1 and record["visible_rate"] is None else 0.0
                head = model(features, graph, clock, frames, fixed, shift_factor)
            else:
                head = model(features, graph, clock, frames)
        else:
            head = model(features, graph, clock)
        update = (head[..., :channels] * scale).masked_fill(fixed, 0.0)
        if split.joint_kinematic:
            extra_state, extra_rate = head[..., channels:].chunk(2, dim=-1)
            extra_state, extra_rate = extra_state.masked_fill(fixed, 0.0), extra_rate.masked_fill(fixed, 0.0)
        if task == "plate":
            if split.joint_kinematic:
                update = update + 0.5 * scale * (extra_state + extra_rate)
            return reference + torch.cat((update, update), dim=-1)
        shift = update[0] if record["visible_rate"] is None else torch.zeros_like(update[0])
        delta_state = torch.cat((shift[None], shift + dt * update[1:-1].cumsum(0)), dim=0)
        delta_rate = update[1:]
        if split.joint_kinematic:
            anchor = None if record["visible_rate"] is None else torch.zeros_like(extra_state[0])
            dq, dr = project_forward_difference(
                extra_state[1:] * (scale * dt * (head.size(0) - 1) ** 0.5),
                extra_rate[1:] * scale, dt, first_state=anchor,
            )
            delta_state, delta_rate = delta_state + dq, delta_rate + dr
        if split.reference_mode in {"phase", "monotone"}:
            logits = head[1:, :, -1:]
            anchored = record["visible_rate"] is not None
            if split.reference_mode == "monotone":
                offsets = monotone_phase_offsets(logits, anchored=anchored)
            else:
                offsets = 3 * logits.tanh()
            offsets = offsets.masked_fill(fixed.all(dim=-1, keepdim=True), 0.0)
            if anchored and split.reference_mode == "phase":
                offsets = torch.cat((torch.zeros_like(offsets[:1]), offsets[1:]), dim=0)
            baseline_state, baseline_rate = reference.chunk(2, dim=-1)
            phase_state, phase_rate = kinematic_phase_increment(baseline_state, baseline_rate, offsets, dt, 3)
            delta_state = delta_state + phase_state.masked_fill(fixed, 0.0)
            delta_rate = delta_rate + phase_rate.masked_fill(fixed, 0.0)
        return reference + torch.cat((delta_state, delta_rate), dim=-1)
    if split.source_frame:
        features = torch.cat((features, source_features(task, record, split.device)), dim=-1)
    forecast = model(features, graph, clock) * scale
    if task == "plate":
        disp = forecast.masked_fill(fixed, 0.0)
        return torch.cat((record["pos"].to(split.device)[None] + disp, disp), dim=-1)
    initial = record["visible_state"].to(split.device)
    start_rate = record["visible_rate"]
    if start_rate is not None:
        forecast = torch.cat((start_rate.to(split.device)[None], forecast[1:]), dim=0)
    rates = forecast.masked_fill(fixed, 0.0)
    states = initial + dt * torch.cumsum(rates[:-1], 0)
    return torch.cat((states, rates[1:]), dim=-1)


def scored_mse(estimate, record, device):
    # 仅对评分节点统计。物理通道求和，时间和节点取平均。
    mask = record["score_mask"].to(device)
    truth = record["truth"].to(device)
    return (estimate[:, mask] - truth[:, mask]).square().sum(-1).mean()


def spectral_error_terms(estimate, record, operator):
    scored = record["score_mask"].to(estimate.device)
    labels = record["truth"].to(estimate)
    error = torch.where(scored[None, :, None], estimate - labels, 0.0)
    signal = error.transpose(0, 1).flatten(1)
    highpass = (signal - torch.sparse.mm(operator, signal)).reshape_as(error.transpose(0, 1))
    spatial = highpass[scored].square().sum(-1).mean() / estimate.size(0)
    temporal = error[:, scored].diff(dim=0).square().sum(-1).mean() if len(error) > 1 else error.new_zeros(())
    measured = error[:, scored].square().sum(-1).mean()
    return measured, spatial, temporal


@torch.no_grad()
def calibrate_spectral_loss(split, indices):
    sample = torch.linspace(0, len(indices) - 1, min(36, len(indices))).long().tolist()
    moments = []
    for j in sample:
        index = indices[j]
        record = split.load(index)
        fixed = constraints(split.manifest["task"], record, record["truth"].size(-1) // 2).to(split.device)
        estimate = aligned_reference(split, record, fixed)
        moments.append(torch.stack(spectral_error_terms(estimate, record, split.symmetric_graph(index, record))))
    mse, spatial, temporal = torch.stack(moments).mean(0).tolist()
    factors = [min(32.0, mse / value) if value > 1e-15 else 0.0 for value in (spatial, temporal)]
    return factors, [split.rows[indices[j]]["key"] for j in sample]


def sample_epoch(indices, groups, budget, rng):
    if groups is None:
        return [indices[i] for i in torch.randperm(len(indices), generator=rng)[:budget].tolist()]
    order = []
    shuffled = [[group[i] for i in torch.randperm(len(group), generator=rng).tolist()] for group in groups]
    for window in range(max(map(len, shuffled))):
        active = [group[window] for group in shuffled if len(group) > window]
        order.extend(active[i] for i in torch.randperm(len(active), generator=rng).tolist())
        if len(order) >= budget:
            break
    return order[:budget]


def scale_from_train(split):
    candidates = torch.linspace(0, len(split.rows) - 1, min(64, len(split.rows))).long()
    squares = []
    for i in candidates.tolist():
        record = split.load(i)
        squares.append(record["truth"][:, record["score_mask"]].chunk(2, dim=-1)[1].square().mean())
    return max(1e-6, float(torch.stack(squares).mean().sqrt()))


@torch.no_grad()
def projection_floor(split):
    if split.manifest["task"] == "plate":
        return None
    scores = []
    for i in range(len(split.rows)):
        record = split.load(i)
        state, rate = record["truth"].chunk(2, dim=-1)
        projected = project_forward_difference(state, rate, split.manifest["dt"])
        scores.append(float(scored_mse(torch.cat(projected, dim=-1), record, torch.device("cpu"))))
    return sum(scores) / len(scores)


@torch.no_grad()
def validate(model, split, scale, *, reference_scores=False, report_bands=False):
    model.eval()
    values = []
    for index, row in enumerate(split.rows):
        record = split.load(index)
        estimate = predict(model, split, record, index, scale)
        mask = record["score_mask"].to(split.device)
        error = (estimate[:, mask] - record["truth"][:, record["score_mask"]].to(split.device)).square()
        left, right = error.chunk(2, dim=-1)
        result = {"key": row["key"], "mse": float(error.sum(-1).mean()),
                  "first_field_mse": float(left.sum(-1).mean()), "second_field_mse": float(right.sum(-1).mean())}
        if report_bands:
            _, spatial, temporal = spectral_error_terms(estimate, record, split.symmetric_graph(index, record))
            result.update(spatial_highpass_mse=float(spatial), temporal_difference_mse=float(temporal))
        if reference_scores and split.reference_mode != "direct":
            fixed = constraints(split.manifest["task"], record, record["truth"].size(-1) // 2).to(split.device)
            aligned = aligned_reference(split, record, fixed)
            result["aligned_ph_mse"] = float(scored_mse(aligned, record, split.device))
            result["raw_ph_mse"] = float(row["raw_mse"])
        values.append(result)
    return sum(item["mse"] for item in values) / len(values), values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--mode", choices=("fine", "multiscale"), default="multiscale")
    parser.add_argument("--reference-mode", choices=("direct", "residual", "conditioned", "phase", "monotone"),
                        default="direct")
    parser.add_argument("--amplitude-normalization", action="store_true")
    parser.add_argument("--amplitude-by-clock", action="store_true")
    parser.add_argument("--source-frame", action="store_true")
    parser.add_argument("--joint-kinematic", action="store_true")
    parser.add_argument("--frame-conditioned", action="store_true")
    parser.add_argument("--rate-feedback", choices=("proposal", "corrected"))
    parser.add_argument("--spectral-closure", action="store_true")
    parser.add_argument("--spacetime-closure", action="store_true")
    parser.add_argument("--port-response", action="store_true")
    parser.add_argument("--broadband-loss", action="store_true")
    parser.add_argument("--broadband-temporal-weight", type=float, default=0.25)
    parser.add_argument("--balance-trajectories", action="store_true")
    parser.add_argument("--report-bands", action="store_true")
    parser.add_argument("--train-trajectory-count", type=int)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples-per-epoch", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--evaluate-checkpoint", type=Path)
    parser.add_argument("--validation-cache", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.samples_per_epoch < 1 or not 0 < args.learning_rate <= 0.1:
        parser.error("Training budget must be positive")
    if args.warm_start and args.evaluate_checkpoint:
        parser.error("Choose either additional training or checkpoint evaluation")
    if args.amplitude_by_clock and not args.amplitude_normalization:
        parser.error("Clock-specific exponents require amplitude normalization")
    if args.train_trajectory_count is not None and args.train_trajectory_count < 1:
        parser.error("The training trajectory count must be positive")
    if args.joint_kinematic and args.reference_mode not in {"residual", "conditioned"}:
        parser.error("Joint increments require a residual or conditioned PH reference")
    if (args.frame_conditioned or args.rate_feedback) and (args.reference_mode != "conditioned" or args.joint_kinematic):
        parser.error("Frame conditioning uses the conditioned PH rate head")
    if args.frame_conditioned and args.rate_feedback:
        parser.error("Choose the frame-only model or one feedback model")
    if args.spectral_closure and (args.reference_mode != "conditioned" or args.frame_conditioned or args.rate_feedback):
        parser.error("Spectral closure requires the conditioned PH model with its usual readout")
    if args.spacetime_closure and not args.spectral_closure:
        parser.error("Space-time closure augments the spectral closure")
    if args.port_response and not args.spacetime_closure:
        parser.error("Port response requires the space-time closure")
    if args.broadband_loss and args.reference_mode != "conditioned":
        parser.error("Broadband loss calibrates from the conditioned PH trajectory")
    if not 0 <= args.broadband_temporal_weight <= 1:
        parser.error("The temporal weight must lie between zero and one")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    device = torch.device(args.device)
    train = CachedInputs(args.cache / "train", "train", args.mode == "multiscale", device, args.reference_mode)
    val = CachedInputs(args.validation_cache or args.cache / "val", "val", args.mode == "multiscale", device,
                       args.reference_mode)
    train.source_frame = val.source_frame = args.source_frame
    train.joint_kinematic = val.joint_kinematic = args.joint_kinematic
    for field in ("task", "dt", "stats_sha256", "input_keys", "output_keys", "scored_state_indices", "observes_pressure"):
        if train.manifest.get(field) != val.manifest.get(field):
            raise ValueError(f"Train and validation caches disagree on {field}")
    if set(r["key"][0] for r in train.rows) & set(r["key"][0] for r in val.rows):
        raise ValueError("Training and validation identifiers overlap")
    initial = train.load(0)
    steps, _, dim = initial["truth"].shape
    field_scale = scale_from_train(train)
    train.field_scale = val.field_scale = field_scale
    input_width = initial["features"].size(-1) + (steps * dim if args.reference_mode in {"conditioned", "phase", "monotone"} else 0)
    if args.source_frame:
        input_width += SOURCE_FEATURE_WIDTH
    channels = dim // 2 + (args.reference_mode in {"phase", "monotone"} and steps > 1)
    if args.joint_kinematic:
        channels *= 3
    model_args = (input_width, channels, steps + (steps > 1))
    if args.port_response:
        model = PortResponseGraphField(*model_args).to(device)
    elif args.spacetime_closure:
        model = SpaceTimeGraphField(*model_args).to(device)
    elif args.spectral_closure:
        model = SpectralGraphField(*model_args).to(device)
    elif args.rate_feedback:
        model = FeedbackGraphField(*model_args, feedback=args.rate_feedback).to(device)
    else:
        model_type = FrameConditionedGraphField if args.frame_conditioned else DirectGraphField
        model = model_type(*model_args).to(device)
    scale = field_scale
    if args.reference_mode != "direct":
        scale = max(1e-6, (train.manifest["raw_mse"] / dim) ** 0.5)
        torch.nn.init.zeros_(model.decoder[-1].weight)
        torch.nn.init.zeros_(model.decoder[-1].bias)
    floor = projection_floor(val)
    info = dict(task=train.manifest["task"], seed=args.seed, mode=args.mode, scale=scale, reference_mode=args.reference_mode,
                samples=len(train.rows), validation_windows=len(val.rows), compatibility_floor_mse=floor,
                training_manifest_sha256=hashlib.sha256((train.directory / "manifest.json").read_bytes()).hexdigest())
    checkpoint = args.warm_start or args.evaluate_checkpoint
    amplitude = fit_amplitude(train, by_clock=args.amplitude_by_clock) if args.amplitude_normalization else None
    train.amplitude = val.amplitude = amplitude
    info["amplitude_normalization"] = amplitude
    info["source_frame"] = args.source_frame
    info["joint_kinematic"] = args.joint_kinematic
    info["frame_conditioned"] = args.frame_conditioned
    info["rate_feedback"] = args.rate_feedback
    info["spectral_closure"] = args.spectral_closure
    info["spacetime_closure"] = args.spacetime_closure
    info["port_response"] = args.port_response
    info["broadband_loss"] = args.broadband_loss
    info["balance_trajectories"] = args.balance_trajectories
    info["training_budget"] = dict(epochs=args.epochs, samples_per_epoch=args.samples_per_epoch,
                                   learning_rate=args.learning_rate)
    training_indices = list(range(len(train.rows)))
    if args.train_trajectory_count is not None:
        trajectories = sorted({row["key"][0] for row in train.rows})
        if args.train_trajectory_count > len(trajectories):
            raise ValueError("Requested more trajectories than the training cache contains")
        selection_rng = torch.Generator().manual_seed(args.seed)
        select = torch.randperm(len(trajectories), generator=selection_rng)[:args.train_trajectory_count]
        chosen = {trajectories[index] for index in select.tolist()}
        training_indices = [i for i, row in enumerate(train.rows) if row["key"][0] in chosen]
        info["selected_training_trajectories"] = sorted(chosen)
        info["selected_training_windows"] = len(training_indices)
    if args.balance_trajectories:
        by_trajectory = {}
        for index in training_indices:
            by_trajectory.setdefault(train.rows[index]["key"][0], []).append(index)
        groups = list(by_trajectory.values())
    else:
        groups = None
    weights_spectral = None
    if args.broadband_loss and not args.evaluate_checkpoint:
        factors, sampled_keys = calibrate_spectral_loss(train, training_indices)
        term_weights = (0.35, args.broadband_temporal_weight)
        weights_spectral = [weight * factor for weight, factor in zip(term_weights, factors)]
        info["broadband_calibration"] = dict(factors=factors, keys=sampled_keys,
                                             relative_term_weights=term_weights)
    if args.port_response and not args.evaluate_checkpoint:
        info["port_clock"] = calibrate_port_clock(train, training_indices)
    if checkpoint:
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
        source_contract = bundle["contract"]
        keys = ("task", "mode", "scale", "samples", "training_manifest_sha256")
        if (source_contract.get("reference_mode", "direct") != args.reference_mode or
                any(source_contract.get(key, info[key]) != info[key] for key in keys)):
            raise ValueError("Checkpoint training protocol differs from the cached inputs")
        if args.evaluate_checkpoint and source_contract.get("amplitude_normalization") != amplitude:
            raise ValueError("Checkpoint and evaluation use different amplitude calibration")
        from_source = source_contract.get("source_frame", False)
        weights = bundle["model"]
        if from_source != args.source_frame:
            if args.warm_start and args.source_frame:
                weights = expand_source_encoder(weights)
            else:
                raise ValueError("Checkpoint and requested source features do not match")
        from_joint = source_contract.get("joint_kinematic", False)
        if from_joint != args.joint_kinematic:
            if args.warm_start and args.joint_kinematic:
                weights = expand_joint_decoder(weights, model.steps, dim // 2)
            else:
                raise ValueError("Checkpoint and requested joint increments do not match")
        source_decoder = (source_contract.get("frame_conditioned", False), source_contract.get("rate_feedback"))
        target_decoder = (args.frame_conditioned, args.rate_feedback)
        expand_frames = args.warm_start and source_decoder == (False, None)
        if source_decoder != target_decoder and not expand_frames:
            raise ValueError("Checkpoint and requested frame conditioning do not match")
        if source_decoder != target_decoder:
            frame_keys = set(model.state_dict()) - set(weights)
            if not frame_keys or any(not key.startswith(("frame_", "history_context.")) for key in frame_keys):
                raise ValueError("Frame warm start would leave base weights uninitialized")
            weights = {**{key: model.state_dict()[key] for key in frame_keys}, **weights}
        old_closures = (source_contract.get("spectral_closure", False),
                        source_contract.get("spacetime_closure", False),
                        source_contract.get("port_response", False))
        new_closures = (args.spectral_closure, args.spacetime_closure, args.port_response)
        if old_closures != new_closures:
            if not args.warm_start or any(old and not new for old, new in zip(old_closures, new_closures)):
                raise ValueError("Checkpoint and requested graph closures do not match")
            new_weights = {key: value for key, value in model.state_dict().items() if key not in weights}
            if not new_weights or any(not key.startswith(("spectral_", "spacetime_", "port_")) for key in new_weights):
                raise ValueError("Closure warm start would leave base weights uninitialized")
            weights = new_weights | weights
        model.load_state_dict(weights, strict=True)
        if args.evaluate_checkpoint:
            for key in ("broadband_loss", "broadband_calibration", "balance_trajectories", "training_budget", "port_clock"):
                if key in source_contract:
                    info[key] = source_contract[key]
        info["loaded_checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    train.port_clock = val.port_clock = info.get("port_clock")
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output / "contract.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info), flush=True)
    if args.reference_mode != "direct" and checkpoint is None:
        aligned, _ = validate(model, val, scale)
        print(json.dumps({"raw_ph_validation_mse": val.manifest["raw_mse"],
                          "aligned_ph_validation_mse": aligned}), flush=True)
    if args.evaluate_checkpoint:
        mse, windows = validate(model, val, scale, reference_scores=True, report_bands=args.report_bands)
        result = {"validation_mse": mse, "epoch": bundle["metrics"]["epoch"], "by_window": windows}
        if args.reference_mode != "direct":
            for field in ("raw_ph_mse", "aligned_ph_mse"):
                result[field] = sum(row[field] for row in windows) / len(windows)
        (args.output / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                      encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "by_window"}), flush=True)
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.learning_rate / 10)
    best = float("inf")
    with (args.output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = sample_epoch(training_indices, groups, args.samples_per_epoch, rng)
            for batch, index in enumerate(order):
                if amplitude is not None and args.warm_start:
                    train.amplitude_ramp = min(1.0, ((epoch - 1) + (batch + 1) / len(order)) / 2.0)
                record = train.load(index)
                forecast = predict(model, train, record, index, scale)
                if weights_spectral is None:
                    loss = scored_mse(forecast, record, device)
                else:
                    point, space, time = spectral_error_terms(forecast, record, train.symmetric_graph(index, record))
                    taper = min(1.0, 2 * (args.epochs - epoch) / max(1, args.epochs - 1))
                    extra = taper * (weights_spectral[0] * space + weights_spectral[1] * time)
                    active = 0.35 + (args.broadband_temporal_weight if len(forecast) > 1 else 0.0)
                    loss = (point + extra) / (1 + taper * active)
                loss = loss / scale ** 2
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
            mse, windows = validate(model, val, scale)
            row = {"epoch": epoch, "validation_mse": mse, "by_window": windows}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(json.dumps({k: v for k, v in row.items() if k != "by_window"}), flush=True)
            if mse < best:
                best = mse
                torch.save({"model": model.state_dict(), "contract": info, "metrics": row}, args.output / "best.pt")
            scheduler.step()


if __name__ == "__main__":
    main()
