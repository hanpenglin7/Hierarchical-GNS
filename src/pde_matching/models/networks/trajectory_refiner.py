"""Shared graph/time residual predictor for a previously forecast trajectory."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _mean_operator(edges: Tensor, nodes: int, reference: Tensor) -> Tensor:
    """Sparse incoming mean including one self message per node."""
    src, dst = edges
    keep = src != dst
    identity = torch.arange(nodes, device=edges.device)
    src = torch.cat((src[keep], identity))
    dst = torch.cat((dst[keep], identity))
    degree = reference.new_zeros(nodes).index_add(0, dst, reference.new_ones(dst.numel()))
    return torch.sparse_coo_tensor(
        torch.stack((dst, src)), degree[dst].reciprocal(), (nodes, nodes)
    ).coalesce()


def _propagate(operator: Tensor, values: Tensor) -> Tensor:
    by_node = values.transpose(0, 1)
    messages = torch.sparse.mm(operator, by_node.flatten(1))
    return messages.reshape(by_node.shape).transpose(0, 1)


def _mesh_clusters(
    pos: Tensor, edges: Tensor, batch: Tensor, graphs: int, *, exact: bool = False, resolution: int = 4,
) -> tuple[Tensor, int]:
    """Pool spatial bins only through paths that exist in the original graph."""
    dims = pos.size(-1)
    index = batch[:, None].expand(-1, dims)
    low = pos.new_full((graphs, dims), torch.inf).scatter_reduce_(0, index, pos, reduce="amin")
    high = pos.new_full((graphs, dims), -torch.inf).scatter_reduce_(0, index, pos, reduce="amax")
    bins = ((pos - low[batch]) * (resolution / (high[batch] - low[batch]).clamp_min(1e-6)))
    bins = bins.long().clamp_(0, resolution - 1)
    src, dst = edges
    same_bin = (bins[src] == bins[dst]).all(dim=-1)
    src, dst = src[same_bin], dst[same_bin]
    if exact:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        rows, cols = src.cpu().numpy(), dst.cpu().numpy()
        connectivity = coo_matrix((torch.ones(len(rows), device="cpu", dtype=torch.bool).numpy(), (rows, cols)),
                                  shape=(len(pos), len(pos))).tocsr()
        count, labels = connected_components(connectivity, directed=False)
        return torch.as_tensor(labels, dtype=torch.long, device=pos.device), count
    anchor = torch.arange(pos.size(0), device=pos.device)
    for _ in range(4):
        # Bounded label propagation can leave several clusters in one bin.
        # Matching labels always have an actual path to their common anchor.
        next_anchor = anchor.clone()
        next_anchor.scatter_reduce_(0, dst, anchor[src], reduce="amin")
        next_anchor.scatter_reduce_(0, src, anchor[dst], reduce="amin")
        anchor = next_anchor
    representatives, cluster = torch.unique(anchor, return_inverse=True)
    return cluster, representatives.numel()


class TrajectoryRefiner(nn.Module):
    """Predict a zero-initialized correction without reading observed future states."""

    def __init__(
        self, input_channels: int, state_channels: int, mode: str = "graph",
        width: int = 64, joint_increment: bool = False,
    ) -> None:
        super().__init__()
        if mode not in {"graph", "pointwise"}:
            raise ValueError(f"Unknown trajectory refinement mode: {mode}")
        if width < 1:
            raise ValueError("Refinement width must be positive")
        self.mode = mode
        self.joint_increment = joint_increment
        message_width = max(1, width // 4)
        self.initial = nn.Linear(input_channels + 3, width)
        self.state = nn.Linear(state_channels, width)
        self.temporal_local = nn.Conv1d(
            width, width, 3, padding=1, groups=width, padding_mode="replicate",
        )
        self.temporal_dilated = nn.Conv1d(
            width, width, 3, dilation=4, padding=4, groups=width, padding_mode="replicate",
        )
        self.message = nn.Linear(width, message_width)
        self.readout = nn.Sequential(
            nn.Linear(width + 2 * message_width, width),
            nn.SiLU(),
            nn.Linear(width, state_channels * (2 if joint_increment else 1), bias=False),
        )
        nn.init.zeros_(self.readout[-1].weight)

    def _graph_context(
        self, values: Tensor, pos: Tensor, edges: Tensor, batch: Tensor
    ) -> tuple[Tensor, Tensor]:
        src, dst = edges
        edges = edges[:, batch[src] == batch[dst]]
        if edges.numel() == 0:
            return values, values

        # Low-width, sparse aggregation avoids an [edge, time, width] tensor.
        work = values.float() if values.dtype in (torch.float16, torch.bfloat16) else values
        fine = _propagate(_mean_operator(edges, work.size(1), work), work)
        graphs = int(batch.max().item()) + 1
        with torch.no_grad():
            cluster, regions = _mesh_clusters(pos.float(), edges, batch, graphs)
            coarse_edges = torch.unique(cluster[edges], dim=1)
        counts = work.new_zeros(regions).index_add(0, cluster, work.new_ones(cluster.numel()))
        pooled = work.new_zeros((work.size(0), regions, work.size(2))).index_add(1, cluster, work)
        pooled = pooled / counts[None, :, None]
        operator = _mean_operator(coarse_edges, regions, work)
        coarse = _propagate(operator, _propagate(operator, pooled))[:, cluster]
        return fine.to(values), coarse.to(values)

    def forward(
        self,
        initial_features: Tensor,
        pos: Tensor,
        edges: Tensor,
        baseline_state: Tensor,
        batch: Tensor | None = None,
    ) -> Tensor:
        """Return an unconstrained [time, node, state] correction."""
        xyz = F.pad(pos.to(initial_features).asinh(), (0, 3 - pos.size(-1)))
        initial = self.initial(torch.cat((initial_features, xyz), dim=-1))
        hidden = F.silu(self.state(baseline_state) + initial.unsqueeze(0))
        time = hidden.permute(1, 2, 0)
        temporal = self.temporal_local(time) + self.temporal_dilated(time)
        hidden = hidden + F.silu(temporal).permute(2, 0, 1)
        values = self.message(hidden)
        if self.mode == "pointwise" or values.size(1) == 0:
            fine, coarse = values, values
        else:
            if batch is None:
                batch = edges.new_zeros(values.size(1))
            fine, coarse = self._graph_context(values, pos, edges, batch)
        return self.readout(torch.cat((hidden, fine, coarse), dim=-1))
