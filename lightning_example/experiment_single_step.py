import hashlib
import math
from pathlib import Path

import pytorch_lightning as pl
import torch
from pde_matching.data.trajectory import DataTrajectory
from pde_matching.data.trajectory_projection import project_configuration_displacement
from pde_matching.envs import Env
from pde_matching.envs.abaqus_plate_deformation.abaqus_plate_deformation import AbaqusPlateDeformationEnv
from pde_matching.utils.metrics import TrajectoryMetrics
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import Tensor
from torch.optim import Optimizer
from torch_geometric.data.data import BaseData
from .experiment import Experiment  # Importing the base Experiment class


def single_step_training_key(trajectory_idx, start, end):
    """Name a terminal-prediction window using the dataset's training metadata."""
    if not isinstance(trajectory_idx, str) or not trajectory_idx.startswith("train_"):
        raise ValueError("Single-step teacher records require a training trajectory")
    return f"{trajectory_idx}:{int(start)}:{int(end)}"


def initial_graph_sha256(graph):
    """Sign the initial model inputs and node ordering carried by PyG."""
    digest = hashlib.sha256()
    for name in ("pos", "u", "properties", "edge_index", "edge_attr"):
        value = getattr(graph, name, None)
        if value is not None:
            value = value.detach().cpu().contiguous()
            digest.update(repr((name, str(value.dtype), tuple(value.shape))).encode("utf-8"))
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class ExperimentSingleStep(Experiment):
    def __init__(self, config: DictConfig, model: torch.nn.Module) -> None:
        super(ExperimentSingleStep, self).__init__(config, model)
        self.save_hyperparameters(config)
        self.teacher_weight = float(self.hparams.get("single_step_teacher_weight", 0.0))
        if not math.isfinite(self.teacher_weight) or self.teacher_weight < 0.0:
            raise ValueError("single_step_teacher_weight must be finite and nonnegative")
        self._teacher_records = None
        self._teacher_verified = set()

    def _cached_teacher_predictions(self, first, last, predictions):
        if self._teacher_records is None:
            path = self.hparams.get("single_step_teacher_cache")
            if not path:
                raise ValueError("Positive teacher weight requires single_step_teacher_cache")
            cache = torch.load(path, map_location="cpu", weights_only=True)
            manifest = cache["manifest"]
            dm = self.trainer.datamodule
            if (
                manifest["format"] != "single_step_teacher_v1"
                or manifest["split"] != "train"
                or dm.train_data.stage != "train"
                or dm.train_data.training_noise
                or Path(manifest["dataset_root"]).resolve() != Path(dm.root).resolve()
                or manifest["window_size"] != dm.window_size
                or manifest["window_shift"] != dm.window_shift
                or manifest["input_keys"] != [key.name for key in dm.input_keys]
                or manifest["output_keys"] != [key.name for key in dm.output_keys]
                or manifest["standardizer_sha256"] != hashlib.sha256(
                    Path(dm.train_data.stats_file).read_bytes()
                ).hexdigest()
            ):
                raise ValueError("Teacher cache does not match the unperturbed training protocol")
            self._teacher_records = cache["records"]

        if first.trajectory_idx != last.trajectory_idx:
            raise ValueError("Teacher lookup requires the same trajectory at both ends")
        keys = [
            single_step_training_key(trajectory, start, end)
            for trajectory, start, end in zip(
                first.trajectory_idx, first.step_idx, last.step_idx
            )
        ]
        graphs = first.to_data_list() if any(key not in self._teacher_verified for key in keys) else None
        sizes = first.ptr.diff().tolist()
        records = []
        for index, (key, node_count) in enumerate(zip(keys, sizes)):
            if key not in self._teacher_records:
                raise KeyError(f"No training teacher prediction for {key}")
            record = self._teacher_records[key]
            if key not in self._teacher_verified:
                if record["initial_graph_sha256"] != initial_graph_sha256(graphs[index]):
                    raise ValueError(f"Teacher input signature differs for {key}")
                self._teacher_verified.add(key)
            expected = (node_count, predictions.size(-1))
            prediction = record["prediction"]
            if prediction.shape != expected:
                raise ValueError(f"Teacher tensor for {key} has shape {prediction.shape}, expected {expected}")
            records.append(prediction)
        return torch.cat(records).unsqueeze(0).to(predictions)

    def _configuration_projection(self, predictions, targets):
        reference = targets.data_list[0].pos
        fixed = targets.u_properties[0, :, :3].argmax(dim=-1) == 2
        return project_configuration_displacement(predictions, reference, fixed)

    def _apply_readout(self, predictions, targets):
        if (
            getattr(self.model, "enforce_kinematic_readout", False)
            and issubclass(self.trainer.datamodule.dataset_cls, AbaqusPlateDeformationEnv)
        ):
            return self._configuration_projection(predictions, targets)
        return predictions

    def training_step(self, batch: BaseData, batch_idx: int):
        batch = [batch[0], batch[-1]]
        targets = self._batch_to_data_trajectory(batch)
        inputs = targets.clone()

        predictions = self.model(
            inputs, 
            mask=self._output_mask(inputs),
        )

        predictions = self._apply_readout(predictions, targets)
        T = len(targets)
        outputs = self.model.loss(
            predictions[: T - 1], targets[1:], mask=self._loss_mask(targets[1:])
        )
        loss = outputs["loss"]
        if self.teacher_weight > 0.0:
            teacher = self._cached_teacher_predictions(batch[0], batch[-1], predictions)
            mask = self._loss_mask(targets[1:])
            squared = (predictions - teacher).square()
            if mask.ndim != 1:
                raise ValueError("Cached teacher loss requires a node-level training mask")
            teacher_loss = squared[:, mask].sum(dim=-1).mean()
            loss = loss + self.teacher_weight * teacher_loss
            self.log("train/teacher_loss", teacher_loss, on_epoch=True, batch_size=self.hparams.batch_size)

        self.log(
            "train/loss",
            outputs["loss"],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=self.hparams.batch_size,
        )

        train_metrics = {
            "train/mse_pos": outputs["mse_pos"],
            "train/mse_vel": outputs["mse_vel"],
        }

        self.log_dict(
            train_metrics,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=self.hparams.batch_size,
        )
        return loss
    
    def _eval_step(self, batch, split: str = "val"):
        batch = [batch[0], batch[-1]]
        targets = self._batch_to_data_trajectory(batch)
        inputs = targets.clone()

        predictions = self.model(
            inputs, mask=self._output_mask(inputs)
        )

        predictions = self._apply_readout(predictions, targets)
        T = len(targets)
        outputs = self.model.loss(
            predictions[: T - 1], targets[1:], mask=self._loss_mask(targets[1:])
        )

        metrics = {
            f"{split}/loss": outputs["loss"],
            f"{split}/mse_pos": outputs["mse_pos"],
            f"{split}/mse_vel": outputs["mse_vel"],
        }
        if (
            split == "val"
            and self.hparams.get("projection_validation_probe", False)
            and issubclass(self.trainer.datamodule.dataset_cls, AbaqusPlateDeformationEnv)
        ):
            projected = self._configuration_projection(predictions[: T - 1], targets)
            target_state = targets[1:].state_vector
            target_projection = self._configuration_projection(target_state, targets)
            metrics["val/projection_loss"] = self.model.loss(
                projected, targets[1:], mask=self._loss_mask(targets[1:])
            )["loss"]
            self.log(
                "val/projection_target_residual_max",
                (target_projection - target_state).abs().max(),
                on_step=False, on_epoch=True, reduce_fx="max",
            )

        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=self.hparams.batch_size,
        )
        return outputs["loss"]

    def validation_step(self, batch, batch_idx):
        return self._eval_step(batch, split="val")

    def test_step(self, batch, batch_idx):
        return self._eval_step(batch, split="test")
