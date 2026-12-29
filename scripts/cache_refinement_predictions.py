"""Cache frozen matching predictions and targets on a specified data split."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from omegaconf import OmegaConf
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _prepare_forcebridge_replay import audit as audit_forcebridge
from lightning_example.data_module import OfflineTrajectoryDataModule
from pde_matching.data.state import StateKey
from pde_matching.data.trajectory import DataTrajectory
from pde_matching.models import ModelBuilder

ENVIRONMENTS = {
    "plate": "AbaqusPlateDeformationEnv",
    "wave": "WaveEnv",
    "sphere": "SphereClothCouplingEnv",
    "cylinder": "CylinderFlowEnv",
}


def create_cache(args, *, score_extra=None, training_subset_seed=None, training_indices=None,
                 normalization_count=None, dataset_root=None, statistics_path=None):
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    hparams = checkpoint["hyper_parameters"]
    config = OmegaConf.create(hparams["model"])
    if not args.keep_readout:
        config.enforce_kinematic_readout = False  # Historical cache conventions.
        config.dynamic_config.damping_power_projection = True
    if args.plate_equilibrium_readout is not None:
        config.enforce_plate_equilibrium_readout = args.plate_equilibrium_readout
    if args.cylinder_coarse_mass_readout is not None:
        config.cylinder_coarse_mass_fraction = args.cylinder_coarse_mass_readout
    if getattr(args, "modal_cpu_basis", False):
        config.modal_residual_cpu_basis = True
    if args.historical_port_replay:
        if config.dynamic_name != "igns_ph_ports":
            raise ValueError("Historical graph replay requires an archived PH checkpoint")
        config.dynamic_config.replay_pre_fix_port_cache = True
        if args.task == "sphere":
            config.dynamic_config.use_force_load_feat = False
    weights = checkpoint["state_dict"]
    if config.dynamic_name == "igns_force_bridge":
        weights, _ = audit_forcebridge(checkpoint)
    weights = {name.removeprefix("model.").replace("._orig_mod.", "."): value for name, value in weights.items()}

    dataset = dict(hparams["dataset"])
    sample_training = training_subset_seed is not None
    explicit_training = training_indices is not None
    if explicit_training and (args.split != "train" or args.pool_count is None or args.evenly_spaced
                              or args.offset or sample_training):
        raise ValueError("Explicit training indices require a training pool and no other selection mode")
    if sample_training and (args.split != "train" or args.pool_count is None or args.evenly_spaced or args.offset):
        raise ValueError("Random training selection requires a training pool and no other selection mode")
    sequence_count = args.pool_count if args.evenly_spaced or sample_training or explicit_training else args.offset + args.count
    if args.split == "train" and args.pool_count is not None:
        training_budget = dataset.get("train_n_sequences")
        if training_budget is not None and args.pool_count > training_budget:
            raise ValueError("Sampling pool exceeds the checkpoint's recorded training budget")
    dataset.update(root=str(dataset_root if dataset_root is not None else ROOT / dataset["root"]),
                   batch_size=1, num_workers=0,
                   train_n_sequences=normalization_count if normalization_count is not None else sequence_count,
                   val_n_sequences=sequence_count, pin_memory=False)
    if args.validation_subset_seed is not None:
        dataset["val_subset_seed"] = args.validation_subset_seed
    env_opts = dict(hparams["env"], preload_trajectories=False, training_noise=False)
    env_opts.pop("name", None)
    if statistics_path is not None:
        env_opts["cylinder_statistics_path"] = str(statistics_path)
    if args.matching_windows is not None:
        env_opts["matching_evaluation_windows"] = args.matching_windows
    datamodule = OfflineTrajectoryDataModule(env=ENVIRONMENTS[args.task], env_kwargs=env_opts, **dataset)
    datamodule.setup({"train": "train", "val": "validate", "test": "test"}[args.split])
    standardizer = {key: value.to(device) for key, value in datamodule.standardizer.items()}
    active = getattr(datamodule, f"{args.split}_data")
    batches = getattr(datamodule, f"{args.split}_dataloader")()
    if explicit_training:
        selected = sorted(set(training_indices))
        if len(selected) != args.count or min(selected) < 0 or max(selected) >= active.n_sequences:
            raise ValueError("Explicit training indices do not match the available pool")
        windows = active.n_windows_per_sequence
        indices = [seq * windows + offset for seq in selected for offset in range(windows)]
        batches = DataLoader(Subset(active, indices),batch_size=1,shuffle=False,num_workers=0)
    elif sample_training:
        rng = torch.Generator().manual_seed(training_subset_seed)
        if args.count > active.n_sequences:
            raise ValueError("The requested training sample exceeds the available pool")
        selected = torch.randperm(active.n_sequences, generator=rng)[:args.count].sort().values.tolist()
        windows = active.n_windows_per_sequence
        indices = [seq * windows + offset for seq in selected for offset in range(windows)]
        batches = DataLoader(Subset(active, indices), batch_size=1, shuffle=False, num_workers=0)
    elif args.evenly_spaced:
        if args.matching_windows is None and not args.whole_trajectories:
            indices = torch.linspace(0, len(active) - 1, min(args.count, len(active))).round().long().tolist()
        else:
            per_trajectory = active.n_windows_per_sequence
            selected = torch.linspace(0, active.n_sequences - 1, min(args.count, active.n_sequences)).round().long().tolist()
            indices = [seq * per_trajectory + window for seq in selected for window in range(per_trajectory)]
        batches = DataLoader(Subset(active, indices), batch_size=1, shuffle=False, num_workers=0)
    elif args.offset:
        count_per_index = active.n_windows_per_sequence if args.matching_windows is not None else 1
        first = args.offset * count_per_index
        end = min((args.offset + args.count) * count_per_index, len(active))
        indices = range(first, end)
        if not indices:
            raise ValueError("Offset falls outside the selected split")
        batches = DataLoader(Subset(active, indices), batch_size=1, shuffle=False, num_workers=0)
    args.destination.mkdir(exist_ok=False, parents=True)
    model = None
    inactive_load_aliases = 0
    count = 0
    recorded_mse = 0.0
    rows = []
    velocity_only = args.task == "cylinder" and not config.get("cylinder_observe_pressure", True)
    for batch in batches:
        # This standalone evaluator has no Lightning device-transfer hook.
        batch = [frame.to(device) for frame in batch]
        graph = batch[0]
        final_step = batch[-1].step_idx[0]
        key = (graph.trajectory_idx[0], int(graph.step_idx[0]), int(final_step))
        pos, edges, properties = graph.pos, graph.edge_index, graph.properties
        cells = getattr(graph, "cells", None)
        frames = [batch[0], batch[-1]] if hparams.get("single_step", False) else batch
        trajectory = DataTrajectory.from_batch_list(
            frames, datamodule.input_keys, datamodule.output_keys, standardizer,
        )
        if model is None and not args.targets_only:
            model = ModelBuilder(config).build(trajectory).to(device)
            if args.historical_port_replay and args.task == "sphere":
                missing, unexpected = model.load_state_dict(weights, strict=False)
                if unexpected or any(".load_mlp." not in key for key in missing):
                    raise RuntimeError(f"Unexpected Sphere warmstart difference: {missing}, {unexpected}")
                inactive_load_aliases = len(missing)
            else:
                model.load_state_dict(weights, strict=True)
            model.eval().requires_grad_(False)

        target = trajectory[1:]
        mask = datamodule.loss_mask(target.u_properties)
        output_mask = datamodule.output_mask(trajectory.u_properties)
        if mask.ndim != 1 or not mask.any():
            raise ValueError("This refiner requires the benchmark's nonempty node-level score mask")
        with torch.no_grad():
            prediction = None if args.targets_only else model(
                trajectory.clone(), mask=output_mask, dt=active.dt
            )
            truth = target.state_vector
            if prediction is not None and (prediction.shape != truth.shape or not torch.isfinite(prediction).all()):
                raise RuntimeError(f"Invalid frozen trajectory for {key}")
            if velocity_only:
                if prediction is not None:
                    prediction = prediction[..., [0, 1, 3, 4]]
                truth = truth[..., [0, 1, 3, 4]]
            row = {"key": key}
            if prediction is not None:
                squared_error = (prediction[:, mask] - truth[:, mask]).square()
                score = float(squared_error.sum(-1).mean())
                row["raw_mse"] = score
                recorded_mse += score
            if score_extra is not None:
                row.update(score_extra(model, trajectory, output_mask, active.dt, key, prediction, truth, mask))
            if args.scores_only:
                row["channel_mse"] = squared_error.mean(dim=(0, 1)).tolist()
            else:
                features = trajectory[0].normalize().input_vector_perturbed[0]
                first = trajectory.state_list[0]
                visible = first.u if StateKey.STATE in active.input_keys else None
                visible_rate = first.u_dot if StateKey.STATE_DOT in active.input_keys else None
                if velocity_only:
                    if features.size(-1) < 6 or visible is None or visible.size(-1) != 3:
                        raise ValueError("Cylinder velocity-only cache expects the original six-channel input state")
                    features = torch.cat((features[..., :-6], features[..., [-6, -5, -3, -2]]), dim=-1)
                    visible = visible[..., :2]
                    visible_rate = visible_rate[..., :2]
                clock = 0
                if hasattr(graph, "timestep") and not config.get("use_relative_timestep", True):
                    clock = int(graph.timestep[0])
                row["file"] = f"{count:06d}.pt"
                torch.save({
                    "features": features.cpu().contiguous(), "pos": pos.cpu().contiguous(), "edges": edges.cpu().contiguous(),
                    "properties": properties.cpu().contiguous(),
                    "prediction": prediction.cpu().contiguous() if prediction is not None else None,
                    "truth": truth.cpu().contiguous(), "score_mask": mask.cpu().contiguous(),
                    "visible_state": visible.cpu().contiguous() if visible is not None else None,
                    "visible_rate": visible_rate.cpu().contiguous() if visible_rate is not None else None,
                    "clock": clock,
                    "cells": cells.cpu().contiguous() if cells is not None else None,
                }, args.destination / row["file"])
        rows.append(row)
        count += 1
        if count % 8 == 0:
            print(f"{args.task}/{args.split}: cached {count} windows", flush=True)
    selection = "prefix"
    if explicit_training:
        selection = "explicit_training_indices"
    elif sample_training:
        selection = "seeded_trajectories"
    elif args.split == "val" and datamodule.val_sequence_ids is not None and not args.evenly_spaced and not args.offset:
        selection = "seeded_trajectories"
    elif args.evenly_spaced:
        selection = "evenly_spaced"
    elif args.offset:
        selection = "contiguous"
    manifest = dict(
        task=args.task, split=args.split, checkpoint=str(args.checkpoint),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        stats_sha256=hashlib.sha256(active.stats_file.read_bytes()).hexdigest(),
        input_keys=[key.name for key in active.input_keys], output_keys=[key.name for key in active.output_keys],
        dt=active.dt, graph_power_projection=bool(config.dynamic_config.get("damping_power_projection", False)),
        keep_checkpoint_readout=args.keep_readout, historical_port_replay=args.historical_port_replay,
        plate_equilibrium_readout=bool(config.get("enforce_plate_equilibrium_readout", False)),
        cylinder_coarse_mass_readout=float(config.get("cylinder_coarse_mass_fraction", 0.0)),
        modal_residual_cpu_basis=bool(config.get("modal_residual_cpu_basis", False)),
        matching_evaluation_windows=env_opts.get("matching_evaluation_windows", 1) if args.task == "cylinder" else None,
        selection=selection, offset=args.offset, sampling_pool_count=args.pool_count,
        validation_subset_seed=dataset.get("val_subset_seed") if selection == "seeded_trajectories" else None,
        training_subset_seed=training_subset_seed,
        scored_state_indices=[0, 1, 3, 4] if velocity_only else None,
        observes_pressure=not velocity_only if args.task == "cylinder" else None,
        inactive_load_aliases=inactive_load_aliases,
        targets_only=args.targets_only,
        raw_mse=None if args.targets_only else recorded_mse / count, records=rows,
    )
    (args.destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    status = "targets only" if args.targets_only else f"frozen MSE={manifest['raw_mse']:.9g}"
    print(f"{args.task}/{args.split}: {count} windows, {status}", flush=True)


def parser_for_cache():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=ENVIRONMENTS)
    parser.add_argument("split", choices=("train", "val", "test"))
    parser.add_argument("checkpoint", type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--offset", type=int, default=0, help="Start a contiguous cache at this dataset index")
    parser.add_argument("--historical-port-replay", action="store_true")
    parser.add_argument("--evenly-spaced", action="store_true")
    parser.add_argument("--pool-count", type=int, help="Bound the pool traversed by evenly-spaced sampling")
    parser.add_argument("--validation-subset-seed", type=int,
                        help="Sample the same validation trajectories as a seeded training run")
    parser.add_argument("--keep-readout", action="store_true", help="Keep the checkpoint's prediction settings")
    parser.add_argument("--modal-cpu-basis", action="store_true", help="Keep CPU eigenvectors on an accelerator")
    parser.add_argument("--scores-only", action="store_true", help="Record per-window channel errors without saving tensors")
    parser.add_argument("--targets-only", action="store_true", help="Save benchmark inputs and targets without PH inference")
    parser.add_argument("--whole-trajectories", action="store_true", help="Retain every window of evenly spaced trajectories")
    parser.add_argument("--plate-equilibrium-readout", action=argparse.BooleanOptionalAction,
                        help="Override the Plate checkpoint's weak readout")
    parser.add_argument("--cylinder-coarse-mass-readout", type=float, help="Override the Cylinder coarse mass readout fraction")
    parser.add_argument("--matching-windows", type=int, choices=(1, 6), help="Cylinder evaluation windows per trajectory")
    return parser


def main():
    parser = parser_for_cache()
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if args.targets_only and args.scores_only:
        parser.error("Targets-only caching cannot compute a frozen prediction score")
    if args.whole_trajectories and not args.evenly_spaced:
        parser.error("--whole-trajectories requires --evenly-spaced")
    if args.pool_count is not None and (not args.evenly_spaced or args.pool_count < 1):
        parser.error("--pool-count requires --evenly-spaced and a positive trajectory count")
    if args.validation_subset_seed is not None and (args.split != "val" or args.evenly_spaced or args.offset):
        parser.error("--validation-subset-seed requires ordinary validation trajectory selection")
    if args.plate_equilibrium_readout is not None and args.task != "plate":
        parser.error("Plate equilibrium readout requires a Plate checkpoint")
    if args.cylinder_coarse_mass_readout is not None and (args.task != "cylinder" or not 0 <= args.cylinder_coarse_mass_readout <= 1):
        parser.error("Cylinder coarse mass readout requires a fraction in [0, 1]")
    if args.offset < 0 or (args.offset and args.evenly_spaced):
        parser.error("Offset must be nonnegative and requires contiguous selection")
    if args.matching_windows is not None and (args.task != "cylinder" or args.split == "train"):
        parser.error("Explicit matching windows are supported only for Cylinder evaluation")
    torch.set_num_threads(2)
    create_cache(args)


if __name__ == "__main__":
    main()
