"""IGNS-ForceBridge v47: SoftLongRange residual + v43 GM hard-salience.

Graph-structure idea (Plate Def.):
- Keep ContactClique + v43 GM (champ test=0.832).
- v44/v46 hard long-range edges DESTROYED warmstart (test/loss >> 1).
- NEW: soft spatial kNN message residual that does NOT rewrite edge_index.
  Zero-init value/gate => identity at init; DiffLR trains the new path.
- Addresses elliptic under-reaching without breaking force/mesh MP.
"""


from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter
from torch_geometric.data import Batch
from torch_geometric.typing import OptTensor
from torch_geometric.utils import softmax as pyg_softmax

from .igns import (
    EnergyMLP,
    ExternalForcing,
    GraphConv,
    HamiltonianConv,
    HamiltonianGradient,
    IGNSModel,
    Second_GraphConv,
)
from .utils import get_gcn_norm

_EDGE_TYPE_SIZE = 5
_FORCE_EDGE_TYPES = (2, 3)  # NORMAL_OBSTACLE, OBSTACLE_NORMAL
_NODE_TYPE_SIZE = 3
_NODE_OBSTACLE = 1


def _match_edge_weight(edge_weight: OptTensor, x_j: Tensor) -> OptTensor:
    if edge_weight is None:
        return None
    if edge_weight.dim() == 1:
        edge_weight = edge_weight.view(-1, 1)
    if edge_weight.size(-1) != x_j.size(-1):
        return None
    return edge_weight


def _zero_last_linear(seq: nn.Sequential) -> None:
    for m in seq.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=0.1)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    last = seq[-1]
    assert isinstance(last, nn.Linear)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)


class ForceAwareGraphConv(GraphConv):
    def __init__(
        self,
        in_channels: int,
        mesh_gate_bias_init: float = -3.0,
        force_gate_bias_init: float = -3.0,
        **kwargs,
    ):
        super().__init__(in_channels, **kwargs)
        self.mesh_gate = Parameter(torch.tensor(float(mesh_gate_bias_init)))
        self.force_gate = Parameter(torch.tensor(float(force_gate_bias_init)))
        self.edge_gate = self.mesh_gate
        hid = in_channels
        self.force_mlp = nn.Sequential(
            nn.Linear(2 * hid, hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
        )
        _zero_last_linear(self.force_mlp)
        self._force_w: OptTensor = None
        # Optional [E, 3] load vector on force edges (Plate force dir already in properties).
        self._force_load: OptTensor = None
        self.load_mlp = nn.Sequential(
            nn.Linear(3, hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
        )
        _zero_last_linear(self.load_mlp)

        # v40: pair interaction on force edges; zero-init => identity WS
        self.force_pair_mlp = nn.Sequential(
            nn.Linear(2 * hid, hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
        )
        _zero_last_linear(self.force_pair_mlp)

    def message(self, x_i: Tensor, x_j: Tensor, edge_weight: OptTensor) -> Tensor:
        ew = _match_edge_weight(edge_weight, x_j)
        if ew is None:
            return x_j
        force_w = self._force_w
        if force_w is None:
            alpha = torch.sigmoid(self.mesh_gate)
            return x_j + alpha * ew
        if force_w.dim() == 1:
            force_w = force_w.view(-1, 1)
        mesh_a = torch.sigmoid(self.mesh_gate)
        force_a = torch.sigmoid(self.force_gate)
        alpha = mesh_a * (1.0 - force_w) + force_a * force_w
        delta = self.force_mlp(torch.cat([x_j, ew], dim=-1)) * force_w
        # v40: also condition on receiver x_i for force-typed edges
        pair = self.force_pair_mlp(torch.cat([x_i, x_j], dim=-1)) * force_w
        load_term = 0.0
        fl = self._force_load
        if fl is not None and fl.numel() > 0:
            if fl.dim() == 1:
                fl = fl.view(-1, 1)
            if fl.size(-1) < 3:
                fl = torch.cat(
                    [fl, fl.new_zeros(fl.size(0), 3 - fl.size(-1))], dim=-1
                )
            elif fl.size(-1) > 3:
                fl = fl[..., :3]
            load_term = self.load_mlp(fl) * force_w
        return x_j + alpha * ew + delta + pair + load_term


class ForceAwareSecondGraphConv(Second_GraphConv):
    def __init__(self, conv: ForceAwareGraphConv, aggr: str = "add"):
        super().__init__(conv, aggr)
        self.mesh_gate = conv.mesh_gate
        self.force_gate = conv.force_gate
        self.edge_gate = conv.mesh_gate
        object.__setattr__(self, "_conv_ref", conv)

    def message(self, x_j: Tensor, edge_weight: OptTensor) -> Tensor:
        ew = _match_edge_weight(edge_weight, x_j)
        if ew is None:
            return x_j
        conv: ForceAwareGraphConv = object.__getattribute__(self, "_conv_ref")
        force_w = conv._force_w
        if force_w is None:
            return x_j + torch.sigmoid(self.mesh_gate) * ew
        if force_w.dim() == 1:
            force_w = force_w.view(-1, 1)
        mesh_a = torch.sigmoid(self.mesh_gate)
        force_a = torch.sigmoid(self.force_gate)
        alpha = mesh_a * (1.0 - force_w) + force_a * force_w
        delta = conv.force_mlp(torch.cat([x_j, ew], dim=-1)) * force_w
        return x_j + alpha * ew + delta


class ForceAwareHamiltonianGradient(HamiltonianGradient):
    def __init__(
        self,
        in_channels: int,
        mesh_gate_bias_init: float = -3.0,
        force_gate_bias_init: float = -3.0,
        **kwargs,
    ):
        dtype = kwargs.get("dtype", torch.float32)
        aggr = kwargs.get("aggr", "add")
        weight_matrix_scale = kwargs.get("weight_matrix_scale", 1.0)
        bias = kwargs.get("bias", True)
        activ_fun = kwargs.get("activ_fun", "tanh")
        nn.Module.__init__(self)
        self.conv = ForceAwareGraphConv(
            in_channels,
            mesh_gate_bias_init=mesh_gate_bias_init,
            force_gate_bias_init=force_gate_bias_init,
            dtype=dtype,
            aggr=aggr,
            weight_matrix_scale=weight_matrix_scale,
        )
        self.second_conv = ForceAwareSecondGraphConv(self.conv, aggr=aggr)
        self.mlp = EnergyMLP(
            in_channels,
            bias,
            activ_fun,
            dtype,
            weight_matrix_scale=weight_matrix_scale,
        )


class ForceAwareHamiltonianConv(HamiltonianConv):
    def __init__(
        self,
        in_channels: int,
        mesh_gate_bias_init: float = -3.0,
        force_gate_bias_init: float = -3.0,
        **kwargs,
    ):
        nn.Module.__init__(self)
        half = in_channels // 2
        dtype = kwargs.get("dtype", torch.float32)
        self.gradient_p = ForceAwareHamiltonianGradient(
            half,
            mesh_gate_bias_init=mesh_gate_bias_init,
            force_gate_bias_init=force_gate_bias_init,
            **kwargs,
        )
        self.gradient_q = ForceAwareHamiltonianGradient(
            half,
            mesh_gate_bias_init=mesh_gate_bias_init,
            force_gate_bias_init=force_gate_bias_init,
            **kwargs,
        )
        self.dampening = Parameter(torch.zeros(1, half, dtype=dtype))
        self.bias = kwargs.get("bias", True)
        self.dampening_factor = kwargs.get("damping_factor", 1.0)
        self._configure_damping_projection(kwargs.get("damping_projection_mix", 0.0))
        self._configure_damping_power_projection(kwargs.get("damping_power_projection", False))
        self._configure_edge_interconnection(kwargs.get("learned_edge_interconnection", False), half)
        self._configure_edge_potential(kwargs.get("learned_edge_potential", False), half)
        self.external_force_factor = kwargs.get("external_force_factor", 0.0)
        self.activ_fun = kwargs.get("activ_fun", "tanh")
        self.external = ExternalForcing(
            half, dtype, self.activ_fun, **kwargs.get("ext_force_kwargs", {})
        )
        self.using_symplectic_integrator = kwargs.get(
            "using_symplectic_integrator", False
        )
        self.nf = in_channels
        self.epsilon = torch.tensor(kwargs.get("epsilon", 0.1), dtype=dtype)
        torch.nn.init.kaiming_normal_(self.dampening)


class IGNSForceBridgeModel(IGNSModel):
    """IGNS + force-aware msgs + ForceHub + ContactHub ports."""

    def __init__(
        self,
        *args,
        bridge_stride: int = 32,
        bridge_k: int = 8,
        bridge_bidirectional: bool = False,
        bridge_flag_scale: float = 1.0,
        inject_scale: float = 1.0,
        gate_bias_init: float = -3.0,
        fuse_scale: float = 1.0,
        edge_gate_bias_init: float = -3.0,
        force_edge_boost_init: float = 0.5,
        mesh_gate_bias_init: float = -3.0,
        force_gate_bias_init: float = -3.0,
        use_force_hub: bool = True,
        hub_gate_bias_init: float = -5.0,
        use_contact_hub: bool = True,
        contact_gate_bias_init: float = -5.0,
        feedback_gate_bias_init: float = -5.0,
        hub_every_step: bool = False,
        step_hub_gate_bias_init: float = -5.0,
        **kwargs,
    ):
        self.bridge_stride = int(bridge_stride)
        self.bridge_k = int(bridge_k)
        self.bridge_bidirectional = bool(bridge_bidirectional)
        self.bridge_flag_scale = float(bridge_flag_scale)
        self.inject_scale = float(inject_scale)
        self.gate_bias_init = float(gate_bias_init)
        self.fuse_scale = float(fuse_scale)
        self.edge_gate_bias_init = float(edge_gate_bias_init)
        self.force_edge_boost_init = float(force_edge_boost_init)
        self.mesh_gate_bias_init = float(mesh_gate_bias_init)
        self.force_gate_bias_init = float(force_gate_bias_init)
        self.use_force_hub = bool(use_force_hub)
        self.hub_gate_bias_init = float(hub_gate_bias_init)
        self.use_contact_hub = bool(use_contact_hub)
        self.contact_gate_bias_init = float(contact_gate_bias_init)
        self.feedback_gate_bias_init = float(feedback_gate_bias_init)
        self.hub_every_step = bool(hub_every_step)
        self.step_hub_gate_bias_init = float(step_hub_gate_bias_init)
        super().__init__(*args, **kwargs)

        conv_kwargs = {
            "in_channels": self.hidden_dim,
            "mesh_gate_bias_init": self.mesh_gate_bias_init,
            "force_gate_bias_init": self.force_gate_bias_init,
            "epsilon": kwargs.get("epsilon", 0.1),
            "bias": kwargs.get("bias", False),
            "aggr": kwargs.get("aggr", "mean"),
            "activ_fun": kwargs.get("mp_activation", "tanh"),
            "weight_matrix_scale": kwargs.get("weight_matrix_scale", 1.0),
            "damping_factor": kwargs.get("damping_factor", 1.0),
            "damping_projection_mix": kwargs.get("damping_projection_mix", 0.0),
            "damping_power_projection": kwargs.get("damping_power_projection", False),
            "learned_edge_interconnection": kwargs.get("learned_edge_interconnection", False),
            "learned_edge_potential": kwargs.get("learned_edge_potential", False),
            "external_force_factor": kwargs.get("external_force_factor", 0.0),
            "using_symplectic_integrator": kwargs.get(
                "using_symplectic_integrator", False
            ),
            "ext_force_kwargs": kwargs.get("ext_force_kwargs", {}),
        }
        if self.shared_layers:
            layer = ForceAwareHamiltonianConv(**conv_kwargs)
            self.layers = nn.ModuleList([layer for _ in range(self.num_layers)])
        else:
            self.layers = nn.ModuleList(
                [ForceAwareHamiltonianConv(**conv_kwargs) for _ in range(self.num_layers)]
            )

        edge_out = self.hidden_dim // 2
        self.force_edge_boost = Parameter(torch.tensor(self.force_edge_boost_init))
        self.edge_refine = nn.Sequential(
            nn.Linear(edge_out, edge_out),
            nn.Tanh(),
            nn.Linear(edge_out, edge_out),
        )
        _zero_last_linear(self.edge_refine)
        self.step_edge_refine = nn.Sequential(
            nn.Linear(edge_out, edge_out),
            nn.Tanh(),
            nn.Linear(edge_out, edge_out),
        )
        _zero_last_linear(self.step_edge_refine)

        # v39: per-step refine on mesh edges (1-force_w); zero-init => identity WS
        self.step_mesh_edge_refine = nn.Sequential(
            nn.Linear(edge_out, edge_out),
            nn.Tanh(),
            nn.Linear(edge_out, edge_out),
        )
        _zero_last_linear(self.step_mesh_edge_refine)

        # v38: per-step node residual after MP (MGN-like); zero-init => identity WS from v37
        self.step_node_refine = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        _zero_last_linear(self.step_node_refine)

        # === GM-GNS v3 Plate levers (soft residual, zero-init injectable) ===
        self.ellip_rank = int(kwargs.get('ellip_rank', 32))
        er = self.ellip_rank
        hid = self.hidden_dim
        self.pot_proj = nn.Linear(hid, er)
        self.pot_back = nn.Linear(er, hid, bias=False)
        self.pot_salience = nn.Linear(er + 1, 2)  # + contact flag
        self.pot_global = nn.Linear(er * 2, hid, bias=False)
        with torch.no_grad():
            self.pot_back.weight.zero_()
            self.pot_global.weight.mul_(0.1)  # GM-scale Green inject
        # contact/boundary port residual on force edges (GM boundary_port idea)
        self.gm_bnd_edge = nn.Sequential(
            nn.Linear(2 * hid, hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
        )
        _zero_last_linear(self.gm_bnd_edge)

        # GM-inspired antisymmetric flux residual on force edges (zero-init last)
        self.gm_antisym_flux = nn.Sequential(
            nn.Linear(hid, hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
        )
        _zero_last_linear(self.gm_antisym_flux)

        # v47 SoftLongRange (zero-init)
        self.soft_lr_val = nn.Sequential(
            nn.Linear(hid, hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
        )
        _zero_last_linear(self.soft_lr_val)
        self.soft_lr_gate = Parameter(torch.tensor(-5.0))
        self._pos_cache: OptTensor = None

        hid = self.hidden_dim
        self.hub_broadcast = nn.Sequential(
            nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, hid)
        )
        _zero_last_linear(self.hub_broadcast)
        self.hub_gate = Parameter(torch.tensor(self.hub_gate_bias_init))

        self.contact_broadcast = nn.Sequential(
            nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, hid)
        )
        _zero_last_linear(self.contact_broadcast)
        self.contact_gate = Parameter(torch.tensor(self.contact_gate_bias_init))

        self.feedback_broadcast = nn.Sequential(
            nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, hid)
        )
        _zero_last_linear(self.feedback_broadcast)
        self.feedback_gate = Parameter(torch.tensor(self.feedback_gate_bias_init))

        self.step_hub_broadcast = nn.Sequential(
            nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, hid)
        )
        _zero_last_linear(self.step_hub_broadcast)
        self.step_hub_gate = Parameter(torch.tensor(self.step_hub_gate_bias_init))

        self._force_node_mask: OptTensor = None
        self._contact_node_mask: OptTensor = None
        self._batch_cache: OptTensor = None

    def _force_edge_weight(self, edge_attr: Tensor) -> Tensor:
        if edge_attr.size(-1) < _EDGE_TYPE_SIZE:
            return edge_attr.new_zeros(edge_attr.size(0), 1)
        oh = edge_attr[:, :_EDGE_TYPE_SIZE]
        w = oh[:, _FORCE_EDGE_TYPES[0]] + oh[:, _FORCE_EDGE_TYPES[1]]
        return w.unsqueeze(-1).clamp(0.0, 1.0)

    def _obstacle_node_mask(self, raw_x: Tensor) -> Tensor:
        if raw_x.size(-1) < _NODE_TYPE_SIZE:
            return raw_x.new_zeros(raw_x.size(0), dtype=torch.bool)
        return raw_x[:, :_NODE_TYPE_SIZE].argmax(dim=-1) == _NODE_OBSTACLE

    def _contact_mesh_mask(
        self, edge_index: Tensor, force_w: Tensor, force_node_mask: Tensor, n_nodes: int
    ) -> Tensor:
        """Mesh nodes that touch at least one force edge (ports into the continuum)."""
        mask = force_node_mask.new_zeros(n_nodes, dtype=torch.bool)
        if force_w is None or force_w.numel() == 0:
            return mask
        fw = force_w.view(-1) > 0.5
        if not bool(fw.any()):
            return mask
        src = edge_index[0, fw]
        dst = edge_index[1, fw]
        mask[src] = True
        mask[dst] = True
        # Contact ports are mesh-side endpoints (exclude pure obstacle/force nodes).
        mask = mask & (~force_node_mask)
        return mask

    def _pool_hub(self, x: Tensor, batch: Tensor, node_mask: Tensor) -> Tensor:
        n_graphs = int(batch.max().item()) + 1
        hub = x.new_zeros(n_graphs, x.size(-1))
        counts = torch.zeros(n_graphs, device=x.device, dtype=x.dtype)
        if not bool(node_mask.any()):
            return hub
        idx = batch[node_mask]
        hub.index_add_(0, idx, x[node_mask])
        counts.index_add_(0, idx, torch.ones_like(idx, dtype=x.dtype))
        return hub / counts.clamp_min(1.0).unsqueeze(-1)

    def _apply_force_hub(self, x: Tensor, batch: Tensor, force_node_mask: Tensor) -> Tensor:
        if not self.use_force_hub or batch is None or not bool(force_node_mask.any()):
            return x
        hub = self._pool_hub(x, batch, force_node_mask)
        delta = self.hub_broadcast(hub[batch])
        scale = torch.sigmoid(self.hub_gate)
        mesh = (~force_node_mask).unsqueeze(-1).to(dtype=x.dtype)
        return x + scale * delta * mesh

    def _apply_contact_ports(
        self,
        x: Tensor,
        batch: Tensor,
        force_node_mask: Tensor,
        contact_mask: Tensor,
    ) -> Tensor:
        if not self.use_contact_hub or batch is None:
            return x
        if not bool(contact_mask.any()):
            return x
        hub = self._pool_hub(x, batch, contact_mask)
        # Contact → all mesh (including non-contact): spreads port signal inland.
        c_scale = torch.sigmoid(self.contact_gate)
        mesh = (~force_node_mask).unsqueeze(-1).to(dtype=x.dtype)
        x = x + c_scale * self.contact_broadcast(hub[batch]) * mesh
        # Contact → force nodes: closes force–mesh communication loop.
        f_scale = torch.sigmoid(self.feedback_gate)
        force = force_node_mask.unsqueeze(-1).to(dtype=x.dtype)
        x = x + f_scale * self.feedback_broadcast(hub[batch]) * force
        return x

    def _apply_step_hub(self, x: Tensor) -> Tensor:
        if not self.hub_every_step:
            return x
        batch = self._batch_cache
        force_node_mask = self._force_node_mask
        if batch is None or force_node_mask is None or not bool(force_node_mask.any()):
            return x
        hub = self._pool_hub(x, batch, force_node_mask)
        scale = torch.sigmoid(self.step_hub_gate)
        mesh = (~force_node_mask).unsqueeze(-1).to(dtype=x.dtype)
        return x + scale * self.step_hub_broadcast(hub[batch]) * mesh


    def _augment_contact_clique(
        self,
        edge_index: Tensor,
        edge_attr: Tensor,
        force_w: Tensor,
        force_node_mask: Tensor,
        batch: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Add mesh↔mesh edges among contact ports that share an obstacle.

        Extra edges are typed as force edges (force_w=1) so they use the force
        message path. Cap degree to keep cost bounded.
        """
        if edge_attr is None or force_w is None or batch is None:
            return edge_index, edge_attr, force_w
        fw = force_w.view(-1) > 0.5
        if not bool(fw.any()):
            return edge_index, edge_attr, force_w

        src = edge_index[0, fw]
        dst = edge_index[1, fw]
        # Classify endpoints: obstacle vs mesh-contact
        src_is_obs = force_node_mask[src]
        dst_is_obs = force_node_mask[dst]
        # obstacle -> mesh
        obs_a = torch.where(src_is_obs, src, dst)
        mesh_a = torch.where(src_is_obs, dst, src)
        valid = (src_is_obs ^ dst_is_obs) & (~force_node_mask[mesh_a])
        if not bool(valid.any()):
            return edge_index, edge_attr, force_w
        obs_a = obs_a[valid]
        mesh_a = mesh_a[valid]

        max_deg = 8
        new_src: list[int] = []
        new_dst: list[int] = []
        # group mesh ports by (graph, obstacle)
        # small Python loop over unique obstacles (sparse)
        obs_list = obs_a.detach().cpu().tolist()
        mesh_list = mesh_a.detach().cpu().tolist()
        from collections import defaultdict

        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        batch_cpu = batch.detach().cpu()
        for o, m in zip(obs_list, mesh_list):
            g = int(batch_cpu[m].item())
            groups[(g, int(o))].append(int(m))

        for (_g, _o), nodes in groups.items():
            # unique preserve order
            uniq: list[int] = []
            seen = set()
            for n in nodes:
                if n not in seen:
                    seen.add(n)
                    uniq.append(n)
            n = len(uniq)
            if n < 2:
                continue
            if n <= max_deg + 1:
                for i in range(n):
                    for j in range(i + 1, n):
                        a, b = uniq[i], uniq[j]
                        new_src.extend([a, b])
                        new_dst.extend([b, a])
            else:
                # ring + stride links for bounded degree
                for i, a in enumerate(uniq):
                    for k in range(1, max_deg // 2 + 1):
                        b = uniq[(i + k) % n]
                        new_src.extend([a, b])
                        new_dst.extend([b, a])

        if not new_src:
            return edge_index, edge_attr, force_w

        device = edge_index.device
        add_ei = torch.tensor([new_src, new_dst], device=device, dtype=edge_index.dtype)
        # one-hot force edge type NORMAL_OBSTACLE
        add_attr = edge_attr.new_zeros(add_ei.size(1), edge_attr.size(1))
        add_attr[:, _FORCE_EDGE_TYPES[0]] = 1.0
        # copy remaining attr dims from a template force edge if present
        templ = edge_attr[fw]
        if templ.numel() > 0 and templ.size(1) > _EDGE_TYPE_SIZE:
            add_attr[:, _EDGE_TYPE_SIZE:] = templ[:, _EDGE_TYPE_SIZE:].mean(dim=0, keepdim=True)

        add_fw = force_w.new_ones(add_ei.size(1), 1)
        edge_index = torch.cat([edge_index, add_ei], dim=1)
        edge_attr = torch.cat([edge_attr, add_attr], dim=0)
        force_w = torch.cat([force_w, add_fw], dim=0)
        return edge_index, edge_attr, force_w


    def _soft_long_range(
        self,
        x: Tensor,
        force_node_mask: OptTensor,
        batch: OptTensor,
        k: int = 8,
    ) -> Tensor:
        """Soft spatial kNN residual over mesh nodes; no edge_index rewrite."""
        pos = self._pos_cache
        if pos is None or batch is None or force_node_mask is None:
            return x
        if pos.size(0) != x.size(0):
            return x
        mesh = ~force_node_mask
        if not bool(mesh.any()):
            return x
        out = torch.zeros_like(x)
        num_g = int(batch.max().item()) + 1
        for g in range(num_g):
            gmask = (batch == g) & mesh
            ids = gmask.nonzero(as_tuple=False).view(-1)
            if ids.numel() < k + 2:
                continue
            p = pos[ids].float()
            h = x[ids]
            d = torch.cdist(p, p, p=2)
            d.fill_diagonal_(float('inf'))
            kk = min(k, int(ids.numel()) - 1)
            idx = torch.topk(d, k=kk, largest=False).indices  # [M,k]
            # gather neighbor features
            neigh = h[idx]  # [M,k,H]
            # distance kenel weights
            dist = torch.gather(d, 1, idx).clamp_min(1e-4)
            w = torch.softmax(-dist, dim=-1).unsqueeze(-1)  # [M,k,1]
            msg = (w * self.soft_lr_val(neigh)).sum(dim=1)  # [M,H]
            out[ids] = out[ids] + msg
        scale = torch.sigmoid(self.soft_lr_gate)
        return x + scale * out

    def _broadcast_force_mask(self, force_w: Tensor) -> None:
        for m in self.modules():
            if isinstance(m, ForceAwareGraphConv):
                m._force_w = force_w

    def prior_step(self, data: Batch, t: int, t_span: torch.Tensor):
        raw_x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        batch = data.batch

        force_node_mask = self._obstacle_node_mask(raw_x)
        force_w = self._force_edge_weight(edge_attr)
        self._pos_cache = getattr(data, 'pos', None)
        # Topology innovation: densify port-port connectivity before hubs/norm.
        edge_index, edge_attr, force_w = self._augment_contact_clique(
            edge_index, edge_attr, force_w, force_node_mask, batch
        )
        contact_mask = self._contact_mesh_mask(
            edge_index, force_w, force_node_mask, raw_x.size(0)
        )
        self._force_node_mask = force_node_mask
        self._contact_node_mask = contact_mask
        self._batch_cache = batch
        self._broadcast_force_mask(force_w)

        x = self.input_proj(raw_x)
        self._prepare_physical_edges(data, x)
        x = self._apply_force_hub(x, batch, force_node_mask)
        x = self._apply_contact_ports(x, batch, force_node_mask, contact_mask)

        with torch.no_grad():
            edge_index, edge_attr = get_gcn_norm(
                edge_index=edge_index, edge_weight=edge_attr
            )

        edge_weight = self.edge_proj(edge_attr) if edge_attr is not None else None
        if edge_weight is not None:
            edge_weight = edge_weight + self.edge_refine(edge_weight)
            boost = 1.0 + F.softplus(self.force_edge_boost) * force_w
            edge_weight = edge_weight * boost

        pre_computed_matrix = self.layers[0].pre_compute_matrix(
            x, t_span.to(x.device).to(x.dtype), batch
        )
        return x, (edge_index, edge_weight, batch, pre_computed_matrix)


    def _gm_elliptic_salience(
        self,
        x: Tensor,
        edge_index: Tensor,
        force_w: OptTensor,
        force_node_mask: OptTensor,
        batch: OptTensor,
    ) -> Tensor:
        """GM-GNS: 2-hop elliptic diffusion + 2-head salience Green pool (Plate punch)."""
        if edge_index is None or not hasattr(self, 'pot_proj'):
            return x
        src, dst = edge_index[0], edge_index[1]
        n = x.size(0)
        phi = torch.tanh(self.pot_proj(x))
        # symmetric degree-normalized diffusion (2 hops)
        deg = torch.zeros(n, 1, device=x.device, dtype=x.dtype)
        deg.index_add_(0, dst, torch.ones(dst.numel(), 1, device=x.device, dtype=x.dtype))
        deg.index_add_(0, src, torch.ones(src.numel(), 1, device=x.device, dtype=x.dtype))
        inv_deg = 1.0 / deg.clamp_min(1.0)
        sym = (inv_deg[dst] * inv_deg[src]).sqrt()
        for _ in range(3):
            # edge_index already contains both directions for mesh graphs
            msg = phi[src] * sym
            agg = torch.zeros_like(phi)
            agg.index_add_(0, dst, msg)
            phi = 0.5 * phi + 0.5 * (agg * inv_deg)
        # local divergence-like residual
        dphi = (phi[src] - phi[dst]) * sym
        div = torch.zeros_like(phi)
        div.index_add_(0, dst, dphi)
        div = div * inv_deg
        # contact flag for salience (force nodes or force-edge endpoints)
        if force_node_mask is not None:
            contact = force_node_mask.to(dtype=x.dtype).view(-1, 1)
        else:
            contact = torch.zeros(n, 1, device=x.device, dtype=x.dtype)
        if force_w is not None:
            fw = force_w.view(-1)
            force_e = fw > 0.5
            if bool(force_e.any()):
                contact = contact.clone()
                contact[src[force_e]] = 1.0
                contact[dst[force_e]] = 1.0
        logits = self.pot_salience(torch.cat([phi, contact], dim=-1))  # [N,2]
        # v43: hard prior — boost contact/force ports so punch is not 1/N drowned
        logits = logits + 6.0 * contact.expand_as(logits)
        if batch is None:
            sal = torch.softmax(logits, dim=0)
        else:
            sal0 = pyg_softmax(logits[:, 0], batch)
            sal1 = pyg_softmax(logits[:, 1], batch)
            sal = torch.stack([sal0, sal1], dim=-1)
        phi_s0 = (sal[:, 0:1] * phi).sum(dim=0, keepdim=True)
        phi_s1 = (sal[:, 1:2] * phi).sum(dim=0, keepdim=True)
        if batch is None:
            phi_rel = torch.cat([phi - phi_s0, phi - phi_s1], dim=-1)
        else:
            b = batch
            num_g = int(b.max().item()) + 1
            sum0 = torch.zeros(num_g, phi.size(-1), device=x.device, dtype=x.dtype)
            sum1 = torch.zeros_like(sum0)
            sum0.index_add_(0, b, sal[:, 0:1] * phi)
            sum1.index_add_(0, b, sal[:, 1:2] * phi)
            phi_rel = torch.cat([phi - sum0[b], phi - sum1[b]], dim=-1)
        return x + self.pot_back(div) + self.pot_global(phi_rel)

    def _gm_contact_port(
        self,
        x: Tensor,
        edge_index: Tensor,
        force_w: OptTensor,
    ) -> Tensor:
        """GM boundary/contact port: residual messages on force edges only."""
        if force_w is None or edge_index is None or not hasattr(self, 'gm_bnd_edge'):
            return x
        fw = force_w.view(-1)
        force_e = fw > 0.5
        if not bool(force_e.any()):
            return x
        src, dst = edge_index[0], edge_index[1]
        s = src[force_e]
        d = dst[force_e]
        msg = self.gm_bnd_edge(torch.cat([x[s] - x[d], x[s] + x[d]], dim=-1))
        # antisymmetric flux: F_sd = f(x_s-x_d), add to dst, subtract at src
        raw = self.gm_antisym_flux(x[s] - x[d])
        out = torch.zeros_like(x)
        out.index_add_(0, d, msg + 0.5 * raw)
        out.index_add_(0, s, -0.5 * raw)
        deg = torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype)
        deg.index_add_(0, d, torch.ones(d.numel(), 1, device=x.device, dtype=x.dtype))
        deg.index_add_(0, s, torch.ones(s.numel(), 1, device=x.device, dtype=x.dtype))
        out = out / deg.clamp_min(1.0)
        return x + out

    def one_step(
        self, x, edge_index, edge_weight, batch, pre_computed_matrix, t: int
    ) -> Tensor:
        # v37: refresh force(+clique) edge features each MP step (MGN-style).
        # Zero-init last layer => identity warmstart from v24.
        if edge_weight is not None:
            fw = None
            for mod in self.modules():
                if isinstance(mod, ForceAwareGraphConv) and getattr(mod, "_force_w", None) is not None:
                    fw = mod._force_w
                    break
            # v39 dual typed step-edge: force MLP on fw, mesh MLP on (1-fw)
            if fw is not None:
                if fw.dim() == 1:
                    fw = fw.view(-1, 1)
                d_force = self.step_edge_refine(edge_weight)
                d_mesh = self.step_mesh_edge_refine(edge_weight)
                edge_weight = edge_weight + d_force * fw + d_mesh * (1.0 - fw)
            else:
                edge_weight = edge_weight + self.step_edge_refine(edge_weight)
        x_new = super().one_step(
            x, edge_index, edge_weight, batch, pre_computed_matrix, t
        )
        # v38 node residual before hub broadcast
        if hasattr(self, 'step_node_refine'):
            x_new = x_new + self.step_node_refine(x_new)
        # v42 GM-GNS elliptic salience + contact port (soft residuals)
        fw = None
        for mod in self.modules():
            if isinstance(mod, ForceAwareGraphConv) and getattr(mod, '_force_w', None) is not None:
                fw = mod._force_w
                break
        x_new = self._gm_contact_port(x_new, edge_index, fw)
        x_new = self._gm_elliptic_salience(
            x_new, edge_index, fw, getattr(self, '_force_node_mask', None), batch
        )
        x_new = self._soft_long_range(
            x_new, getattr(self, '_force_node_mask', None), batch, k=8
        )
        return self._apply_step_hub(x_new)
