"""Check tensor compatibility for earlier ForceBridge checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from pde_matching.models.networks.igns_force_bridge import (
    ForceAwareGraphConv,
    IGNSForceBridgeModel,
)


PREFIX = "model.dynamics."
SOFT_KEYS = {
    "soft_lr_gate",
    "soft_lr_val.0.weight",
    "soft_lr_val.0.bias",
    "soft_lr_val.2.weight",
    "soft_lr_val.2.bias",
}


def new_dynamics(hparams: dict, weights: dict, alpha: float | None = None) -> IGNSForceBridgeModel:
    model = hparams["model"]
    cfg = dict(model["dynamic_config"])
    cfg["num_layers"] += model["warmup_steps"]
    if alpha is not None:
        cfg["damping_projection_mix"] = alpha
    return IGNSForceBridgeModel(
        input_dim=weights["input_proj.0.weight"].shape[1],
        edge_dim=weights["edge_proj.0.weight"].shape[1],
        output_dim=weights["output_proj.3.weight"].shape[0],
        **cfg,
    )


def audit(checkpoint: dict) -> tuple[dict, dict]:
    hparams = checkpoint["hyper_parameters"]
    stripped = {
        name.replace("._orig_mod.", ".").removeprefix(PREFIX): param
        for name, param in checkpoint["state_dict"].items()
    }
    torch.manual_seed(hparams["seed"])
    dynamics = new_dynamics(hparams, stripped)
    missing, unexpected = dynamics.load_state_dict(stripped, strict=False)
    load_missing = set(missing) - SOFT_KEYS
    exact_load_keys = {
        name for name in dynamics.state_dict() if ".conv.load_mlp." in name
    }
    if unexpected or set(missing) != exact_load_keys | SOFT_KEYS:
        raise RuntimeError(f"Unexpected checkpoint differences: {missing}, {unexpected}")
    if set(load_missing) != exact_load_keys:
        raise RuntimeError("Incomplete archive coverage for the load branch")
    for module in dynamics.modules():
        if isinstance(module, ForceAwareGraphConv) and module._force_load is not None:
            raise RuntimeError("The reconstructed ForceBridge has an active ForceLoad input")

    # The current soft long-range route is called. Its missing output projection
    # was initialized to exactly zero, so restoring all five new parameters
    # restores a zero contribution. Keep the original archive on disk intact.
    output = dynamics.soft_lr_val[-1]
    if output.weight.count_nonzero() or output.bias.count_nonzero():
        raise RuntimeError("Soft long-range output is not identically zero")
    complete = dynamics.state_dict()
    for name, original in stripped.items():
        if not torch.equal(complete[name], original):
            raise RuntimeError(f"Loading changed an archived tensor: {name}")
    dynamics.load_state_dict(complete, strict=True)
    report = {
        "epoch": checkpoint["epoch"],
        "global_step": checkpoint["global_step"],
        "archived_tensors": len(stripped),
        "verified_unchanged": len(stripped),
        "current_architecture_loads_strict": True,
        "inactive_force_load_aliases": len(load_missing),
        "active_but_zero_soft_keys": sorted(set(missing) & SOFT_KEYS),
        "embedded_model": hparams["model"],
    }
    return {PREFIX + name: tensor for name, tensor in complete.items()}, report


