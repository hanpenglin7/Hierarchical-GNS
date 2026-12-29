import hydra
import os
import random
import re
import numpy as np
import torch
import json
from datetime import datetime
from pathlib import Path
from pde_matching.models import ModelBuilder
from hydra.utils import instantiate
from lightning_example.data_module import OfflineTrajectoryDataModule
from lightning_example.experiment import Experiment
from lightning_example.experiment_single_step import ExperimentSingleStep
from lightning_example.plots_callback import PlotsCallback
from lightning_example.plots_single_step_callback import PlotsSingleStepCallback
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning import seed_everything
from tqdm import tqdm
import shutil


def _strip_compile_prefix(state_dict: dict) -> dict:
    """Map torch.compile checkpoints (*._orig_mod.*) onto eager modules."""
    out = {}
    for k, v in state_dict.items():
        out[k.replace("._orig_mod.", ".")] = v
    return out


def _load_state_dict_flexible(module: torch.nn.Module, ckpt_path: str):
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    sd = _strip_compile_prefix(sd)
    # Skip shape-mismatched tensors so capacity bumps can warmstart the backbone
    # while re-initing enlarged residual heads (strict=False alone still errors).
    model_sd = module.state_dict()
    filtered = {}
    skipped = []
    for k, v in sd.items():
        if k in model_sd and tuple(model_sd[k].shape) != tuple(v.shape):
            skipped.append(k)
            continue
        filtered[k] = v
    if skipped:
        print(f"warmstart skip size-mismatch keys ({len(skipped)}): {skipped[:8]}...")
    missing, unexpected = module.load_state_dict(filtered, strict=False)
    return missing, unexpected


@hydra.main(config_path="configs/", config_name="config.yaml", version_base=None)
def main(config: DictConfig) -> None:
    # Set seed for reproducibility
    if config.get("seed") is not None:
        seed_everything(config.seed, workers=True)
        # Additional manual seeding for extra safety
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

    train_single_step = config.get("single_step", False)

    # Check for $TMPDIR
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir and tmpdir != "/tmp" and config.get("checkpoint_to_test_path", None) is None:
        src_root = config.dataset.root
        dst_root = os.path.join(tmpdir, os.path.basename(src_root))
        if not os.path.exists(dst_root):
            shutil.copytree(src_root, dst_root)
        config.dataset.root = dst_root
        torch.set_float32_matmul_precision("high")
        print(f"Using dataset from {dst_root}.")
    
    # In OfflineTrajectoryDataModule, the env is tied to the dataset
    kwargs = OmegaConf.to_container(config.dataset)
    kwargs["batch_size"] = config.batch_size
    kwargs["num_workers"] = config.num_workers
    env_name = config.env.name
    del config.env.name
    data_module = OfflineTrajectoryDataModule(
        env=env_name, env_kwargs=config.env, **kwargs
    )
    example_data = data_module.get_example_data()

    # Create the model
    model = ModelBuilder(config=config.model).build(example_data)
    # model = torch.compile(model)

    logger = instantiate(config.logger)

    # Setup callbacks from config
    callbacks = []
    checkpoint_callback = None
    for callback_name, callback_config in config.callbacks.items():
        callback = instantiate(callback_config)
        callbacks.append(callback)
        if callback_name == "model_checkpoint":
            checkpoint_callback = callback

    if config.logger and not config.get("skip_plots", False):
        if config.get("checkpoint_to_test_path") is not None:
            config.plot.animation.save_local_path = config.checkpoint_to_test_path
        
        if train_single_step:
            callbacks.append(PlotsSingleStepCallback(config.plot))
        else:
            callbacks.append(PlotsCallback(config.plot))

        if "Wandb" in config.logger["_target_"] and checkpoint_callback:
            from lightning_example.wandb_ckpt_callback import UploadCkpt
            callbacks.append(UploadCkpt(checkpoint_callback))

    trainer = instantiate(
        config.trainer,
        logger=logger,
        callbacks=callbacks,
    )

    full_config = OmegaConf.to_container(config, resolve=True)

    if config.get("checkpoint_to_test_path") is not None:
        exp_cls = ExperimentSingleStep if train_single_step else Experiment
        exp = exp_cls(full_config, model)
        missing, unexpected = _load_state_dict_flexible(exp, config.checkpoint_to_test_path)
        print(
            f"Loaded test ckpt {config.checkpoint_to_test_path}: "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        )
        inactive_load_only = (
            config.get("checkpoint_test_allow_inactive_load", False)
            and not config.model.dynamic_config.get("use_force_load_feat", False)
            and all(".conv.load_mlp." in key for key in missing)
        )
        if config.get("checkpoint_test_strict", False) and (
            unexpected or (missing and not inactive_load_only)
        ):
            raise ValueError(
                f"Test checkpoint mismatch: missing={len(missing)} {missing[:8]}, "
                f"unexpected={len(unexpected)} {unexpected[:8]}"
            )
        if missing and inactive_load_only:
            print(f"Checkpoint replay allows {len(missing)} disabled ForceLoad keys")
        evaluation_split = config.get("checkpoint_eval_split", "test")
        if evaluation_split == "val":
            test_results = trainer.validate(exp, datamodule=data_module)
        elif evaluation_split == "test":
            test_results = trainer.test(exp, datamodule=data_module)
        else:
            raise ValueError(f"Invalid checkpoint_eval_split: {evaluation_split}")
        
        # Save test results to JSON file
        if test_results:
            results_dict = {
                "checkpoint_path": config.checkpoint_to_test_path,
                "experiment_name": config.get("experiment_name", "unknown"),
                "config_name": config.get("_config_name", "unknown"),
                "dataset_root": config.dataset.root,
                "model_name": config.model.name,
                "seed": config.get("seed", "unknown"),
                "timestamp": datetime.now().isoformat(),
                "checkpoint_load": {
                    "missing": len(missing),
                    "unexpected": len(unexpected),
                    "disabled_force_load_only": bool(missing and inactive_load_only),
                },
                f"{evaluation_split}_metrics": test_results[0],
            }
            
            # Create results directory
            results_dir = Path(config.checkpoint_to_test_path).absolute().parent

            # Generate unique filename
            checkpoint_name = Path(config.checkpoint_to_test_path).name.replace('.ckpt', '')
            results_tag = config.get("checkpoint_results_tag", "")
            if results_tag and re.fullmatch(r"[A-Za-z0-9_-]+", results_tag) is None:
                raise ValueError("checkpoint_results_tag must contain letters, digits, underscores or hyphens")
            suffix = f"_{results_tag}" if results_tag else ""
            results_file = results_dir / f"{checkpoint_name}_{evaluation_split}{suffix}_results.json"
            
            with open(results_file, 'w') as f:
                json.dump(results_dict, f, indent=2)
            
            print(f"{evaluation_split} results saved to: {results_file}")
        
        return 
    
    if train_single_step:
        exp = ExperimentSingleStep(full_config, model)
    else:
        exp = Experiment(full_config, model)

    # Analyze dataset statistics
    if config.get("analyze_dataset_stats", False):
        data_module.setup("validate")
        val_data = data_module.val_data
        num_samples = len(val_data)
        
        total_nodes = 0
        total_edges = 0
        node_type_counts = {}
        edge_type_counts = {}
        node_type_min = {}
        node_type_max = {}
        edge_type_min = {}
        edge_type_max = {}
        
        for data_list in tqdm(val_data, desc="Analyzing dataset"):
            data = data_list[0]
            data_node_type = data.properties[:, :val_data.node_type_dim]
            data_edge_type = data.edge_type
            
            # Basic counts
            total_nodes += data_node_type.size(0)
            total_edges += data_edge_type.size(0)
            
            # Node type distribution
            unique_nodes, counts = torch.unique(data_node_type, return_counts=True)
            for node_type, count in zip(unique_nodes.tolist(), counts.tolist()):
                node_type_counts[node_type] = node_type_counts.get(node_type, 0) + count / num_samples
                node_type_min[node_type] = min(node_type_min.get(node_type, float('inf')), count)
                node_type_max[node_type] = max(node_type_max.get(node_type, 0), count)

            # Edge type distribution
            unique_edges, counts = torch.unique(data_edge_type, return_counts=True)
            for edge_type, count in zip(unique_edges.tolist(), counts.tolist()):
                edge_type_counts[edge_type] = edge_type_counts.get(edge_type, 0) + count / num_samples
                edge_type_min[edge_type] = min(edge_type_min.get(edge_type, float('inf')), count)
                edge_type_max[edge_type] = max(edge_type_max.get(edge_type, 0), count)
        
        print(f"Dataset Statistics (validation set):")
        print(f"Total samples: {num_samples}")
        print(f"Avg nodes per sample: {total_nodes / num_samples:.1f}")
        print(f"Avg edges per sample: {total_edges / num_samples:.1f}")
        print(f"Avg node type counts per sample: {dict(sorted(node_type_counts.items()))}")
        print(f"Min node type counts per sample: {dict(sorted(node_type_min.items()))}")
        print(f"Max node type counts per sample: {dict(sorted(node_type_max.items()))}")
        print(f"Avg edge type counts per sample: {dict(sorted(edge_type_counts.items()))}")
        print(f"Min edge type counts per sample: {dict(sorted(edge_type_min.items()))}")
        print(f"Max edge type counts per sample: {dict(sorted(edge_type_max.items()))}")
        
        return
    else:
        resume_ckpt = config.get("resume_ckpt_path", None)
        warmstart = config.get("warmstart_ckpt_path", None)
        if warmstart is not None and resume_ckpt is None:
            missing, unexpected = _load_state_dict_flexible(exp, warmstart)
            print(
                f"Warmstart from {warmstart}: "
                f"missing={len(missing)} unexpected={len(unexpected)}"
            )
        if config.model.get("train_graph_transport_only", False) and resume_ckpt is None:
            if warmstart is None:
                raise ValueError("Transport-only training requires the frozen model's checkpoint")
            if unexpected or any(".graph_transport." not in name for name in missing):
                raise RuntimeError("The frozen model must load completely before fitting graph transport")
        if config.get("train_edge_potential_only", False):
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Edge-potential-only training requires a weight warmstart")
            if unexpected or any(".edge_potential." not in name for name in missing):
                raise RuntimeError("The frozen dynamics must load completely before fitting the edge potential")
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = ".edge_potential." in name
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No edge-potential parameters are enabled")
            print(f"Edge-potential parameters trained: {trainable}")
        if config.get("train_residual_refiner_only", False):
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Residual-refiner-only training requires a weight warmstart")
            # Sphere historical PH ports allow inactive ForceLoad MLPs plus the new residual head.
            allowed_missing = all(
                (".residual_refiner." in name)
                or (".extra_residual_refiner." in name)
                or (".modal_residual_refiner." in name)
                or (".late_residual_refiner." in name)
                or (".residual_latent_bridge." in name)
                or (".conv.load_mlp." in name)
                for name in missing
            )
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting the residual refiner "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = (
                    (".residual_refiner." in name)
                    or (".extra_residual_refiner." in name)
                    or (".modal_residual_refiner." in name)
                    or (".late_residual_refiner." in name)
                    or (".residual_latent_bridge." in name)
                )
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No residual-refiner parameters are enabled")
            print(
                f"Residual-refiner parameters trained: {trainable} "
                f"(warmstart missing={len(missing)} load_mlp/refiner-only)"
            )
        if config.get("train_soft_ports_only", False):
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Soft-ports-only training requires a weight warmstart")
            # Allow inactive ForceLoad aliases; soft module must already be in the ckpt.
            allowed_missing = all(".conv.load_mlp." in name for name in missing)
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting soft ports "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = ".dynamics.soft." in name
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No soft-port parameters are enabled")
            print(
                f"Soft-port parameters trained: {trainable} "
                f"(warmstart missing={len(missing)} load_mlp-only)"
            )
        if config.get("train_soft_contact_ports_only", False):
            # Lit: contact-localized long-range (EqCollide/HCMT diagnose) — not blind far↑.
            # Own: unfreeze soft + contact_clique only; keep soft_knn_far fixed.
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Soft+contact-ports-only training requires a weight warmstart")
            allowed_missing = all(".conv.load_mlp." in name for name in missing)
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting soft/contact ports "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = (".dynamics.soft." in name) or (".dynamics.contact_clique." in name)
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No soft/contact-port parameters are enabled")
            print(
                f"Soft+contact-port parameters trained: {trainable} "
                f"(warmstart missing={len(missing)} load_mlp-only)"
            )
        if config.get("train_soft_force_ports_only", False):
            # Lit: force/activity hubs carry long-range load (inspire only).
            # Own: unfreeze soft + force_hub only (contact_clique stayed frozen after soft_contact KILL).
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Soft+force-ports-only training requires a weight warmstart")
            allowed_missing = all(".conv.load_mlp." in name for name in missing)
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting soft/force ports "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = (".dynamics.soft." in name) or (".dynamics.force_hub." in name)
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No soft/force-port parameters are enabled")
            print(
                f"Soft+force-port parameters trained: {trainable} "
                f"(warmstart missing={len(missing)} load_mlp-only)"
            )
        if config.get("train_soft_mom_ports_only", False):
            # Lit: MomentumGNN — unconstrained nodal vel drifts; Sphere residual is vel-dom.
            # Own: enable existing m_from_q (MomentumFromPosBridge) + soft DiffLR; no impulse/QP copy.
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Soft+mom-ports-only training requires a weight warmstart")
            allowed_missing = all(
                (".conv.load_mlp." in name) or (".dynamics.m_from_q." in name)
                for name in missing
            )
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting soft/mom ports "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = (".dynamics.soft." in name) or (".dynamics.m_from_q." in name)
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No soft/mom-port parameters are enabled")
            print(
                f"Soft+mom-port parameters trained: {trainable} "
                f"(warmstart missing={len(missing)}; m_from_q may be new)"
            )
        if config.get("train_soft_pos_ports_only", False):
            # Lit: long-range soft geometry should track latent q (not frozen mesh cache).
            # Own: enable soft_pos_delta + soft DiffLR; soft02 far↑ and soft04 mom already KILL.
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Soft+pos-ports-only training requires a weight warmstart")
            allowed_missing = all(
                (".conv.load_mlp." in name) or (".dynamics.soft_pos_delta." in name)
                for name in missing
            )
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting soft/pos ports "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = (".dynamics.soft." in name) or (".dynamics.soft_pos_delta." in name)
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No soft/pos-port parameters are enabled")
            print(
                f"Soft+pos-port parameters trained: {trainable} "
                f"(warmstart missing={len(missing)}; soft_pos_delta may be new)"
            )
        if config.get("train_soft_activity_hub_ports_only", False):
            # Lit: PIORF/phys-informed coarsen — activity-aware long-range capacity (not denser far).
            # Own: enable existing activity_hub VirtualHubPort + soft DiffLR; soft03 actbias KILL.
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Soft+activity-hub-ports-only training requires a weight warmstart")
            allowed_missing = all(
                (".conv.load_mlp." in name) or (".dynamics.activity_hub." in name)
                for name in missing
            )
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting soft/activity-hub ports "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = (".dynamics.soft." in name) or (".dynamics.activity_hub." in name)
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No soft/activity-hub parameters are enabled")
            print(
                f"Soft+activity-hub parameters trained: {trainable} "
                f"(warmstart missing={len(missing)}; activity_hub may be new)"
            )
        if config.get("train_soft_mesh_ports_only", False):
            # Lit: long-range solids/fluids need geometry hubs (ROBIN diagnose), not denser far_k.
            # Own: unfreeze soft + mesh_hub (+ activity_hub if present); Cylinder soft04 KEEP tiny.
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Soft+mesh-ports-only training requires a weight warmstart")
            allowed_missing = all(
                (".conv.load_mlp." in name)
                or (".dynamics.mesh_hub." in name)
                or (".dynamics.activity_hub." in name)
                for name in missing
            )
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting soft/mesh ports "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = (
                    (".dynamics.soft." in name)
                    or (".dynamics.mesh_hub." in name)
                    or (".dynamics.activity_hub." in name)
                )
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No soft/mesh-port parameters are enabled")
            print(
                f"Soft+mesh(+acthub) parameters trained: {trainable} "
                f"(warmstart missing={len(missing)})"
            )
        if config.get("train_soft_mesh_force_ports_only", False):
            # Lit: force/geometry hubs carry long-range load (Cylinder soft05 mesh KEEP).
            # Own: soft + mesh_hub + activity_hub + force_hub DiffLR; one causal vs soft05.
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Soft+mesh+force-ports-only training requires a weight warmstart")
            allowed_missing = all(
                (".conv.load_mlp." in name)
                or (".dynamics.mesh_hub." in name)
                or (".dynamics.activity_hub." in name)
                or (".dynamics.force_hub." in name)
                for name in missing
            )
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting soft/mesh/force ports "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = (
                    (".dynamics.soft." in name)
                    or (".dynamics.mesh_hub." in name)
                    or (".dynamics.activity_hub." in name)
                    or (".dynamics.force_hub." in name)
                )
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No soft/mesh/force-port parameters are enabled")
            print(
                f"Soft+mesh+acthub+force parameters trained: {trainable} "
                f"(warmstart missing={len(missing)})"
            )
        if config.get("train_soft_hubs_mom_ports_only", False):
            # Lit: vel-dom Cylinder residual; MomentumGNN diagnose → m_from_q with hubs (soft06 KEEP).
            # Own: soft + mesh + acthub + force + m_from_q DiffLR; one causal vs soft06.
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Soft+hubs+mom-ports-only training requires a weight warmstart")
            allowed_missing = all(
                (".conv.load_mlp." in name)
                or (".dynamics.mesh_hub." in name)
                or (".dynamics.activity_hub." in name)
                or (".dynamics.force_hub." in name)
                or (".dynamics.m_from_q." in name)
                for name in missing
            )
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting soft/hubs/mom ports "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = (
                    (".dynamics.soft." in name)
                    or (".dynamics.mesh_hub." in name)
                    or (".dynamics.activity_hub." in name)
                    or (".dynamics.force_hub." in name)
                    or (".dynamics.m_from_q." in name)
                )
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No soft/hubs/mom-port parameters are enabled")
            print(
                f"Soft+hubs+mom parameters trained: {trainable} "
                f"(warmstart missing={len(missing)})"
            )
        if config.get("train_force_load_only", False):
            # Lit: ForceBridge force-path capacity (inspire). Own: fit new load_mlp only;
            # freeze PH backbone (full FT + ForceLoad exploded Plate v19 to val~21).
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Force-load-only training requires a weight warmstart")
            allowed_missing = all(".conv.load_mlp." in name for name in missing)
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting force-load "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = ".conv.load_mlp." in name
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No force-load (load_mlp) parameters are enabled")
            print(
                f"Force-load parameters trained: {trainable} "
                f"(warmstart missing={len(missing)} load_mlp-only)"
            )
        if config.get("train_upstream_only", False):
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Upstream-only training requires a weight warmstart")
            allowed_missing = all(".dynamics.upstream_ctx." in name for name in missing)
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting upstream_ctx "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = ".dynamics.upstream_ctx." in name
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No upstream_ctx parameters are enabled")
            print(
                f"Upstream-context parameters trained: {trainable} "
                f"(warmstart missing={len(missing)} upstream-only)"
            )
        if config.get("train_readout_only", False):
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Readout-only training requires a weight warmstart")
            if unexpected or missing:
                raise RuntimeError(
                    "The frozen model must load completely before fitting readout "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = ".dynamics.output_proj" in name
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No output_proj parameters are enabled")
            print(
                f"Readout parameters trained: {trainable} "
                f"(warmstart missing={len(missing)} readout-only)"
            )
        if config.get("train_scored_rate_only", False):
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Scored-rate-only training requires a weight warmstart")
            if unexpected or missing:
                raise RuntimeError(
                    "The frozen model must load completely before fitting scored rate rows "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = ".dynamics.output_proj_p." in name
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            last = exp.model.dynamics.output_proj_p[-1]
            if last.weight.size(0) < 3 or last.bias is None:
                raise RuntimeError("output_proj_p last layer must emit 3 STATE_DOT channels")

            def _zero_press_rate_weight(grad):
                masked = grad.clone()
                masked[2].zero_()
                return masked

            def _zero_press_rate_bias(grad):
                masked = grad.clone()
                masked[2].zero_()
                return masked

            last.weight.register_hook(_zero_press_rate_weight)
            last.bias.register_hook(_zero_press_rate_bias)
            if not trainable:
                raise RuntimeError("No output_proj_p parameters are enabled")
            print(
                f"Scored-rate parameters trained: {trainable} "
                f"(warmstart missing={len(missing)} scored-rate-only; pressure-rate row frozen)"
            )
        if config.get("train_rate_hidden_only", False):
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Rate-hidden-only training requires a weight warmstart")
            allowed_missing = all(".rate_hidden_residual." in name for name in missing)
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen model must load completely before fitting rate_hidden_residual "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = ".rate_hidden_residual." in name
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No rate_hidden_residual parameters are enabled")
            print(
                f"Rate-hidden parameters trained: {trainable} "
                f"(warmstart missing={len(missing)} rate-hidden-only)"
            )
        if config.get("train_action_reaction_only", False):
            # Lit: MomentumGNN / equal-opposite contact impulse (inspire). Own: fit new
            # ActionReactionImpulsePort only on Sphere soft01; freeze soft backbone.
            if warmstart is None or resume_ckpt is not None:
                raise ValueError("Action-reaction-only training requires a weight warmstart")
            allowed_missing = all(".dynamics.action_reaction." in name for name in missing)
            if unexpected or (missing and not allowed_missing):
                raise RuntimeError(
                    "The frozen dynamics must load completely before fitting action_reaction "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
            trainable = 0
            for name, parameter in exp.named_parameters():
                enable = ".dynamics.action_reaction." in name
                parameter.requires_grad_(enable)
                trainable += parameter.numel() if enable else 0
            if not trainable:
                raise RuntimeError("No action_reaction parameters are enabled")
            print(
                f"Action-reaction parameters trained: {trainable} "
                f"(warmstart missing={len(missing)} AR-only)"
            )
        trainer.fit(exp, datamodule=data_module, ckpt_path=resume_ckpt)


if __name__ == "__main__":
    main()
