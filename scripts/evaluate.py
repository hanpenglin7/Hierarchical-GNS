"""Evaluate a trained two-stage simulator on fresh test caches."""
import argparse
import copy
import hashlib
import math
from pathlib import Path
import torch
from train_direct_graph_field import CachedInputs, predict, scale_from_train, scored_mse
from pde_matching.models.networks.direct_graph_field import (
    DirectGraphField, PortResponseGraphField, SpaceTimeGraphField, SpectralGraphField,
)


class Forecast:
    def __init__(self, path, split, field_scale):
        bundle = torch.load(path, weights_only=True, map_location="cpu")
        info, weights = bundle["contract"], bundle["model"]
        self.path = path
        self.mode = info.get("reference_mode", "direct")
        self.scale = info["scale"]
        self.joint = info.get("joint_kinematic", False)
        self.source = info.get("source_frame", False)
        self.amplitude = info.get("amplitude_normalization")
        self.port_clock = info.get("port_clock")
        first = split.load(0)
        periods, _, columns = first["truth"].shape
        output = columns // 2
        if self.joint:
            output *= 3
        if periods > 1 and self.mode in {"phase", "monotone"}:
            output += 1
        if info.get("port_response", False):
            model_type = PortResponseGraphField
        elif info.get("spacetime_closure", False):
            model_type = SpaceTimeGraphField
        elif info.get("spectral_closure", False):
            model_type = SpectralGraphField
        else:
            model_type = DirectGraphField
        self.net = model_type(weights["encoder.0.weight"].size(1) - 7, output, periods + (periods > 1))
        self.net.load_state_dict(weights, strict=True)
        self.net.to(split.device).eval()
        self.field_scale = field_scale

    def __call__(self, split, record, index):
        view = copy.copy(split)
        view.reference_mode = self.mode
        view.amplitude = self.amplitude
        view.field_scale = self.field_scale
        view.joint_kinematic = self.joint
        view.source_frame = self.source
        view.port_clock = self.port_clock
        return predict(self.net, view, record, index, self.scale)



@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Parent of train/ and test/")
    parser.add_argument("checkpoint", type=Path, help="Graph training output best.pt")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    args = parser.parse_args()
    cfg = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["contract"]
    if cfg["reference_mode"] != "conditioned" or not cfg.get("port_response"):
        parser.error("Expected a conditioned port-response checkpoint")
    # 用训练集估计尺度。测试标签不参与尺度、窗口选择或模型输入。
    digest = hashlib.sha256((args.cache/"train"/"manifest.json").read_bytes()).hexdigest()
    if digest != cfg["training_manifest_sha256"]:
        parser.error("Training manifest does not match the checkpoint")
    train, test = [CachedInputs(args.cache/s, s, cfg["mode"]=="multiscale",
                                torch.device(args.device), "conditioned") for s in ("train","test")]
    for key in ("task","checkpoint_sha256","stats_sha256","dt","input_keys","output_keys"):
        if train.manifest[key] != test.manifest[key]:
            parser.error(f"Inconsistent split metadata: {key}")
    if not test.rows or {r["key"][0] for r in train.rows} & {r["key"][0] for r in test.rows}:
        parser.error("Empty test split or overlapping trajectory IDs")
    net = Forecast(args.checkpoint, test, scale_from_train(train))
    scores = []
    for i in range(len(test.rows)):
        row = test.load(i)
        # 保留输出形状，只有计分时使用真值。
        field = net(test, dict(row, truth=torch.zeros_like(row["truth"])), i)
        scores.append(scored_mse(field, row, test.device).item())
    print(cfg["task"], "windows", len(scores), "MSE", math.fsum(scores)/len(scores))


if __name__ == "__main__":
    main()
