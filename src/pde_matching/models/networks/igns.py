import math
import torch
import torch_geometric.nn.inits as inits
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Module, Parameter, init, Linear, Sequential
from torch_geometric.data import Batch
from torch_geometric.nn import MessagePassing
from torch_geometric.typing import OptTensor, Tensor, Optional
from .utils import (
    get_gcn_norm,
    time_embedding,
    batch_dot_product,
    pre_compute_padding_x_batch,
    Time2DynamicsMatrixLowRank,
)


def damping_power_correction(effort: Tensor, force: Tensor, batch: OptTensor) -> Tensor:
    """Smallest correction that makes total instantaneous damping power nonnegative per graph."""
    dtype = torch.float64 if effort.dtype == torch.float64 else torch.float32
    conjugate = effort.to(dtype)
    work = (conjugate * force.to(dtype)).sum(-1)
    norm = conjugate.square().sum(-1)
    if batch is None:
        work, norm = work.sum(), norm.sum()
    else:
        # Batch labels are contiguous and their count is at most the node count.
        work = work.new_zeros(work.size(0)).index_add(0, batch, work)[batch]
        norm = norm.new_zeros(norm.size(0)).index_add(0, batch, norm)[batch]
    safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    correction = (-work).clamp_min(0) / safe_norm
    return (correction.unsqueeze(-1) * conjugate).to(effort.dtype)


class ExternalForcing(MessagePassing):
    def __init__(
        self,
        in_channels: int,
        dtype: torch.dtype = torch.float32,
        activ_fun=None,
        aggr="add",
        **kwargs,
    ):
        if aggr == "AttentionalAggregation":
            gate_nn = Sequential(Linear(in_channels, in_channels), torch.nn.ReLU())
            aggr_kwargs = {"gate_nn": gate_nn}
        else:
            gate_nn = None
            aggr_kwargs = {}

        super().__init__(node_dim=0, aggr=aggr, aggr_kwargs=aggr_kwargs)
        self.gate_nn = gate_nn

        self.nf = in_channels
        self.dtype = dtype
        self.activation = getattr(torch, activ_fun)
        self.hidden_dim = in_channels
        self.external_force = nn.Linear(
            self.hidden_dim, in_channels, bias=False, dtype=self.dtype
        )
        self.lin_msg = nn.Linear(in_channels, in_channels, bias=False, dtype=self.dtype)

        self.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        t: torch.Tensor = None,
    ) -> torch.Tensor:
        if t is not None:
            t_embedding = time_embedding(
                torch.tensor(t, device=x.device, dtype=x.dtype), d_model=self.hidden_dim
            )
            state = x + t_embedding
        else:
            state = x
        external = self.external_force(state)
        external = self.activation(
            self.propagate(edge_index, x=external, edge_weight=edge_weight)
        )
        return external

    def message(self, x_i: Tensor, x_j: Tensor, edge_weight: OptTensor) -> Tensor:
        mess = self.lin_msg(x_j - x_i)
        if edge_weight is None:
            return mess
        else:
            if edge_weight.shape[-1] == x_i.shape[-1]:
                return mess + edge_weight
            else:
                return mess + edge_weight.view(-1, 1)

    def reset_parameters(self):
        inits.glorot(self.external_force)


class EnergyMLP(Module):
    def __init__(
        self,
        in_channels: int,
        bias: bool = True,
        activ_fun: str = "tanh",
        dtype: torch.dtype = torch.float32,
        weight_matrix_scale: float = 1.0,
        **kwargs,
    ):
        super().__init__()
        self.bias = Parameter(torch.empty(in_channels, dtype=dtype)) if bias else None
        self.activation = getattr(torch, activ_fun)
        self.dtype = dtype
        self.W_func = Time2DynamicsMatrixLowRank(
            hidden_dim=in_channels, weight_matrix_scale=weight_matrix_scale
        )

        self.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        x_conv: torch.Tensor,
        batch: Optional[torch.Tensor],
        W_batch: Optional[torch.Tensor],
        X_pad: Optional[torch.Tensor],
        pad_pos: Optional[torch.Tensor],
        t: torch.Tensor,
    ) -> torch.Tensor:
        if W_batch is None:
            W_batch = self.W_func(t)  # [B, c, c]
        else:
            W_batch = W_batch[t]
        x_non_linear = batch_dot_product(W_batch, x, batch, X_pad, pad_pos) + x_conv

        if self.bias is not None:
            x_non_linear = x_non_linear + self.bias
        x_non_linear = self.activation(x_non_linear)

        W_batch = W_batch.transpose(-1, -2)
        x = batch_dot_product(W_batch, x_non_linear, batch, X_pad, pad_pos)
        return x, x_non_linear

    def reset_parameters(self):
        if self.bias is not None:
            init.zeros_(self.bias)


class GraphConv(MessagePassing):
    def __init__(
        self,
        in_channels: int,
        dtype: torch.dtype = torch.float32,
        aggr="add",
        weight_matrix_scale: float = 1.0,
        **kwargs,
    ):
        super().__init__(aggr=aggr)
        self.transpose_weight = False
        self.dtype = dtype
        self.V_msg = Parameter(torch.empty((in_channels, in_channels), dtype=dtype))
        self.V_func = Time2DynamicsMatrixLowRank(
            hidden_dim=in_channels, weight_matrix_scale=weight_matrix_scale
        )

        self.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        V_batch: Optional[torch.Tensor] = None,
        X_pad: Optional[torch.Tensor] = None,
        pad_pos: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if V_batch is None:
            V_batch = self.V_func(t)
        else:
            V_batch = V_batch[t]
        x_transformed = batch_dot_product(V_batch, x, batch, X_pad, pad_pos)

        out = self.propagate(
            edge_index=edge_index, x=x_transformed, edge_weight=edge_weight
        )
        return out, V_batch, x_transformed

    def message(self, x_i: Tensor, x_j: Tensor, edge_weight: OptTensor) -> Tensor:
        return x_j

    def reset_parameters(self):
        init.kaiming_uniform_(self.V_msg, a=math.sqrt(5))


class Second_GraphConv(MessagePassing):
    def __init__(self, conv, aggr="add"):
        super().__init__(aggr)

    def forward(
        self,
        x: torch.Tensor,
        x_transformed: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        V: Optional[torch.Tensor] = None,
        X_pad: Optional[torch.Tensor] = None,
        pad_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        V = V.transpose(-1, -2)
        x = batch_dot_product(V, x, batch, X_pad, pad_pos)

        out = self.propagate(edge_index=edge_index, x=x, edge_weight=edge_weight)
        return out

    def message(self, x_j: Tensor, edge_weight: OptTensor) -> Tensor:
        return x_j


class HamiltonianGradient(Module):
    def __init__(
        self,
        in_channels: int,
        bias: bool = True,
        activ_fun: str = "tanh",
        dtype: torch.dtype = torch.float32,
        aggr: str = "add",
        weight_matrix_scale: float = 1.0,
        **kwargs,
    ):
        super().__init__()
        self.conv = GraphConv(
            in_channels, dtype, aggr, weight_matrix_scale=weight_matrix_scale, **kwargs
        )
        self.second_conv = Second_GraphConv(self.conv, aggr, **kwargs)
        self.mlp = EnergyMLP(
            in_channels,
            bias,
            activ_fun,
            dtype,
            weight_matrix_scale=weight_matrix_scale,
            **kwargs,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        W_batch: Optional[torch.Tensor] = None,
        V_batch: Optional[torch.Tensor] = None,
        X_pad: Optional[torch.Tensor] = None,
        pad_pos: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_conv, V, x_transformed = self.conv(
            x, edge_index, edge_weight, batch, V_batch, X_pad, pad_pos, t=t
        )
        x_first, x_non_linear = self.mlp(x, x_conv, batch, W_batch, X_pad, pad_pos, t=t)
        x_second = self.second_conv(
            x_non_linear,
            x_transformed,
            edge_index,
            edge_weight,
            batch,
            V=V,
            X_pad=X_pad,
            pad_pos=pad_pos,
        )
        return x_first + x_second


class HamiltonianConv(Module):
    def __init__(
        self,
        in_channels: int,
        epsilon: float = 0.1,
        activ_fun: str = "tanh",
        bias: bool = True,
        dtype: torch.dtype = torch.float32,
        aggr: str = "add",
        weight_matrix_scale: float = 1.0,
        damping_factor: float = 1.0,
        external_force_factor: float = 0.0,
        using_symplectic_integrator: bool = False,
        damping_projection_mix: float = 0.0,
        damping_power_projection: bool = False,
        learned_edge_interconnection: bool = False,
        learned_edge_potential: bool = False,
        ext_force_kwargs={},
        **kwargs,
    ) -> None:

        super().__init__()

        self.gradient_p = HamiltonianGradient(
            in_channels // 2,
            bias,
            activ_fun,
            dtype,
            aggr=aggr,
            weight_matrix_scale=weight_matrix_scale,
        )
        self.gradient_q = HamiltonianGradient(
            in_channels // 2,
            bias,
            activ_fun,
            dtype,
            aggr=aggr,
            weight_matrix_scale=weight_matrix_scale,
        )
        self.dampening = Parameter(torch.zeros(1, in_channels // 2, dtype=dtype))
        self.bias = bias
        self.dampening_factor = damping_factor
        self._configure_damping_projection(damping_projection_mix)
        self._configure_damping_power_projection(damping_power_projection)
        self._configure_edge_interconnection(learned_edge_interconnection, in_channels // 2)
        self._configure_edge_potential(learned_edge_potential, in_channels // 2)
        self.external_force_factor = external_force_factor
        self.activ_fun = activ_fun
        self.external = ExternalForcing(
            in_channels // 2, dtype, activ_fun, **ext_force_kwargs
        )
        self.using_symplectic_integrator = using_symplectic_integrator

        self.nf = in_channels
        self.epsilon = torch.tensor(epsilon, dtype=dtype)

        torch.nn.init.kaiming_normal_(self.dampening)

    def _configure_damping_projection(self, mix: float) -> None:
        if not 0.0 <= mix <= 1.0 or (mix and self.dampening_factor < 0):
            raise ValueError("Nonnegative damping continuation requires a mix in [0, 1] and a nonnegative factor")
        self.damping_projection_mix = float(mix)

    def _damping_diagonal(self) -> Tensor:
        if not self.damping_projection_mix:
            return self.dampening
        # The smooth positive part keeps gradients on old negative channels.
        positive = F.softplus(self.dampening, beta=16)
        if self.damping_projection_mix == 1.0:
            return positive
        return torch.lerp(self.dampening, positive, self.damping_projection_mix)

    def _configure_damping_power_projection(self, enabled: bool) -> None:
        if enabled and self.dampening_factor < 0:
            raise ValueError("Damping power projection requires a nonnegative damping factor")
        self.damping_power_projection = enabled

    def _configure_edge_interconnection(self, enabled: bool, channels: int) -> None:
        self.edge_interconnection = None
        if enabled:
            from .edge_dissipation import PairwiseSkewExchange

            self.edge_interconnection = PairwiseSkewExchange(channels)

    def _configure_edge_potential(self, enabled: bool, channels: int) -> None:
        self.edge_potential = None
        if enabled:
            from .edge_dissipation import PairwisePotentialGradient

            self.edge_potential = PairwisePotentialGradient(channels)

    def pre_compute_matrix(
        self, x, t_span: torch.Tensor, batch: Optional[torch.Tensor] = None
    ):
        p_W_batch = self.gradient_p.mlp.W_func(t_span)  # [B, c, c]
        q_W_batch = self.gradient_q.mlp.W_func(t_span)

        p_V_batch = self.gradient_p.conv.V_func(t_span)  # [B, c, c]
        q_V_batch = self.gradient_q.conv.V_func(t_span)

        # p_V_batch = self.gradient_p.conv.V_func(t_span, symmetric_only=True)  # [B, c, c]
        # q_V_batch = self.gradient_q.conv.V_func(t_span, symmetric_only=True)  # [B, c, c]

        x_shape = (x.shape[0], self.nf // 2)
        X_pad, pad_pos = pre_compute_padding_x_batch(x_shape, batch)

        return p_W_batch, q_W_batch, p_V_batch, q_V_batch, X_pad, pad_pos

    def forward(
        self, t, x, edge_index, edge_weight=None, batch=None, pre_computed_matrix=None,
        physical_edges=None,
    ) -> Tensor:
        p_n = x[..., : self.nf // 2]
        q_n = x[..., self.nf // 2 :]

        p_W_batch, q_W_batch, p_V_batch, q_V_batch, X_pad, pad_pos = pre_computed_matrix

        grad_p = self.gradient_p(p_n, edge_index, edge_weight, batch, p_W_batch, p_V_batch, X_pad, pad_pos, t=t)
        if self.using_symplectic_integrator:
            q_n = q_n + self.epsilon * grad_p
        grad_q = self.gradient_q(q_n, edge_index, edge_weight, batch, q_W_batch, q_V_batch, X_pad, pad_pos, t=t)
        if self.edge_potential is not None:
            grad_q = grad_q + self.edge_potential(q_n, physical_edges)
        if not self.using_symplectic_integrator:
            q_n = q_n + self.epsilon * grad_p
        p_n = p_n - self.epsilon * grad_q

        diagonal = self._damping_diagonal()
        p_n = p_n - self.epsilon * self.dampening_factor * diagonal * grad_p
        if self.damping_power_projection:
            correction = damping_power_correction(grad_p, diagonal * grad_p, batch)
            p_n = p_n - self.epsilon * self.dampening_factor * correction
        if self.edge_interconnection is not None:
            p_n = p_n + self.epsilon * self.edge_interconnection(grad_p, physical_edges)
        p_n = p_n + self.epsilon * self.external_force_factor * self.external(
            q_n, edge_index, edge_weight, t=t
        )

        return torch.cat([p_n, q_n], dim=-1)


class IGNSModel(Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 3,
        edge_dim: int = 3,
        num_layers: int = 3,
        num_enc_layers: int = 1,
        num_dec_layers: int = 1,
        dropout: float = 0.1,
        aggr: str = "mean",
        activation: str = "relu",
        mp_activation: str = "tanh",
        layer_norm: bool = False,
        shared_layers: bool = True,
        epsilon: float = 0.1,
        bias: bool = False,
        doubled_dim: bool = True,
        final_state: str = "pq",
        weight_matrix_scale: float = 1.0,
        damping_factor: float = 1.0,
        external_force_factor: float = 0.0,
        using_symplectic_integrator: bool = False,
        damping_projection_mix: float = 0.0,
        damping_power_projection: bool = False,
        learned_edge_interconnection: bool = False,
        learned_edge_potential: bool = False,
        # Activity star hub on plain IGNS (soft-OFF). Zero-init ⇒ identity at warmstart.
        use_activity_rewire: bool = False,
        activity_rewire_topk_frac: float = 0.1,
        # Flow-aligned edge residual (FLARE diagnose lite; soft-OFF).
        use_flow_align_edge: bool = False,
        # Graph-level pool→broadcast (under-reach / over-squash width-topology diagnose).
        use_global_context: bool = False,
        # True 2-hop MP edges (FLARE/PIORF diagnose: topology, not residual port).
        use_twohop_edges: bool = False,
        twohop_flow_align: bool = False,
        twohop_edge_type_idx: int = 0,
        # Zero-init residual on 2-hop edges only (keeps 1-hop MP; identity warmstart).
        use_twohop_residual: bool = False,
        # Inflow pool → upstream sinks. Zero-init; identity at warmstart.
        use_upstream_context: bool = False,
        ext_force_kwargs: dict = {},
        **kwargs,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.num_enc_layers = num_enc_layers
        self.num_dec_layers = num_dec_layers
        self.dropout = dropout
        self.doubled_dim = doubled_dim
        self.final_state = final_state
        self.shared_layers = shared_layers
        self._physical_edges = None
        self._activity_batch = None
        self._pos_cache = None
        self._twohop_index = None
        self.use_activity_rewire = bool(use_activity_rewire)
        self.use_flow_align_edge = bool(use_flow_align_edge)
        self.use_global_context = bool(use_global_context)
        self.use_twohop_edges = bool(use_twohop_edges)
        self.twohop_flow_align_flag = bool(twohop_flow_align)
        self.twohop_edge_type_idx = int(twohop_edge_type_idx)
        self.use_twohop_residual = bool(use_twohop_residual)
        self.use_upstream_context = bool(use_upstream_context)
        self._role_cache = None

        if self.doubled_dim:
            hidden_dim = hidden_dim * 2
        self.hidden_dim = hidden_dim

        # Activation function
        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "elu":
            self.activation = nn.ELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # Input projection
        self.input_proj = nn.Sequential(
            *(
                [nn.Linear(input_dim, hidden_dim), self.activation]
                + [nn.Linear(hidden_dim, hidden_dim), self.activation]
                * (num_enc_layers - 1)
            )
        )

        # Input projection for edge features
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim // 2), self.activation, nn.Dropout(dropout)
        )

        # Graph convolution layers
        conv_kwargs = {
            "in_channels": hidden_dim,
            "epsilon": epsilon,
            "bias": bias,
            "aggr": aggr,
            "activ_fun": mp_activation,
            "weight_matrix_scale": weight_matrix_scale,
            "damping_factor": damping_factor,
            "damping_projection_mix": damping_projection_mix,
            "damping_power_projection": damping_power_projection,
            "learned_edge_interconnection": learned_edge_interconnection,
            "learned_edge_potential": learned_edge_potential,
            "external_force_factor": external_force_factor,
            "using_symplectic_integrator": using_symplectic_integrator,
            "ext_force_kwargs": ext_force_kwargs,
        }
        if shared_layers:
            # Use the same layer for all layers
            layer = HamiltonianConv(**conv_kwargs)
            self.layers = nn.ModuleList([layer for _ in range(num_layers)])
        else:
            self.layers = nn.ModuleList(
                [HamiltonianConv(**conv_kwargs) for _ in range(num_layers)]
            )

        # Layer normalization
        if layer_norm:
            self.layer_norms = nn.ModuleList()
            for _ in range(num_layers):
                self.layer_norms.append(
                    nn.Sequential(
                        nn.LayerNorm(hidden_dim),
                        self.activation,
                    )
                )
        else:
            self.layer_norms = nn.ModuleList([nn.Identity() for _ in range(num_layers)])

        # Output projection
        output_hidden_dim = hidden_dim if self.final_state == "pq" else hidden_dim // 2

        self.output_proj = nn.Sequential(
            nn.Linear(output_hidden_dim, output_hidden_dim),
            self.activation,
            nn.Dropout(dropout),
            nn.Linear(output_hidden_dim, output_dim),
        )
        self.output_proj_p = nn.Sequential(
            nn.Linear(output_hidden_dim // 2, output_hidden_dim),
            self.activation,
            nn.Dropout(dropout),
            nn.Linear(output_hidden_dim, output_dim // 2),
        )
        self.output_proj_q = nn.Sequential(
            nn.Linear(output_hidden_dim // 2, output_hidden_dim),
            self.activation,
            nn.Dropout(dropout),
            nn.Linear(output_hidden_dim, output_dim // 2),
        )

        self.activity_rewire = None
        if self.use_activity_rewire:
            from .gm_gns.layers_v4 import ActivityRewirePort

            self.activity_rewire = ActivityRewirePort(
                hidden_dim,
                topk_frac=float(activity_rewire_topk_frac),
                gate_bias_init=-3.0,
            )
        self.flow_align_edge = None
        if self.use_flow_align_edge:
            from .gm_gns.layers_v4 import FlowAlignEdgePort

            self.flow_align_edge = FlowAlignEdgePort(hidden_dim, gate_bias_init=-3.0)
        self.global_ctx = None
        if self.use_global_context:
            from .gm_gns.layers_v4 import GlobalContextPort

            self.global_ctx = GlobalContextPort(hidden_dim, gate_bias_init=-3.0)
        self.flow_align_twohop = None
        if self.use_twohop_residual:
            from .gm_gns.layers_v4 import FlowAlignEdgePort

            # Zero-init port on 2-hop edges; name contains DiffLR marker `flow_align`.
            self.flow_align_twohop = FlowAlignEdgePort(hidden_dim, gate_bias_init=-3.0)
        self.upstream_ctx = None
        if self.use_upstream_context:
            from .gm_gns.layers_v4 import UpstreamContextPort

            self.upstream_ctx = UpstreamContextPort(hidden_dim, gate_bias_init=-3.5)

    def _twohop_edge_index_only(self, edge_index: Tensor, num_nodes: int) -> Optional[Tensor]:
        """Return new 2-hop edges not already in the 1-hop graph (no attr rewrite)."""
        if edge_index.numel() == 0:
            return None
        n = int(num_nodes)
        src0, dst0 = edge_index[0], edge_index[1]
        ones = torch.ones(src0.numel(), device=edge_index.device, dtype=torch.float32)
        A = torch.sparse_coo_tensor(edge_index, ones, (n, n), device=edge_index.device).coalesce()
        A2 = torch.sparse.mm(A, A).coalesce()
        s2, d2 = A2.indices()
        keep = s2 != d2
        s2, d2 = s2[keep], d2[keep]
        if s2.numel() == 0:
            return None
        key_exist = src0.to(torch.int64) * n + dst0.to(torch.int64)
        key_cand = s2.to(torch.int64) * n + d2.to(torch.int64)
        key_exist, _ = torch.sort(key_exist.unique())
        loc = torch.searchsorted(key_exist, key_cand).clamp(max=key_exist.numel() - 1)
        is_old = key_exist[loc] == key_cand
        s2, d2 = s2[~is_old], d2[~is_old]
        if s2.numel() == 0:
            return None
        return torch.stack([s2, d2], dim=0).to(edge_index.dtype)

    def _prepare_physical_edges(self, data: Batch, hidden: Tensor) -> None:
        self._physical_edges = None
        layer = self.layers[0]
        if layer.edge_interconnection is not None or layer.edge_potential is not None:
            from .edge_dissipation import prepare_dissipation_edges

            self._physical_edges = prepare_dissipation_edges(
                data.edge_index, hidden, data.batch, getattr(data, "pos", None),
            )

    def _augment_twohop_edges(
        self,
        edge_index: Tensor,
        edge_attr: Optional[Tensor],
        pos: Optional[Tensor],
        flow: Optional[Tensor] = None,
    ) -> tuple:
        """Union mesh edges with 2-hop neighbors (optionally flow-aligned).

        Own topology knife from FLARE/PIORF *diagnose* only — not their rewiring code.
        New edge_attr: type one-hot + Cartesian disp + Distance (matches Cylinder transforms).
        """
        if edge_attr is None or pos is None or edge_index.numel() == 0:
            return edge_index, edge_attr
        n = int(pos.size(0))
        src0, dst0 = edge_index[0], edge_index[1]
        ones = torch.ones(src0.numel(), device=edge_index.device, dtype=torch.float32)
        A = torch.sparse_coo_tensor(
            edge_index, ones, (n, n), device=edge_index.device
        ).coalesce()
        A2 = torch.sparse.mm(A, A).coalesce()
        s2, d2 = A2.indices()
        # drop self-loops
        keep = s2 != d2
        s2, d2 = s2[keep], d2[keep]
        if s2.numel() == 0:
            return edge_index, edge_attr
        # drop edges already in the 1-hop graph
        key_exist = src0.to(torch.int64) * n + dst0.to(torch.int64)
        key_cand = s2.to(torch.int64) * n + d2.to(torch.int64)
        key_exist, _ = torch.sort(key_exist.unique())
        loc = torch.searchsorted(key_exist, key_cand).clamp(max=key_exist.numel() - 1)
        is_old = key_exist[loc] == key_cand
        s2, d2 = s2[~is_old], d2[~is_old]
        if s2.numel() == 0:
            return edge_index, edge_attr
        if self.twohop_flow_align_flag and flow is not None:
            d_dim = min(pos.size(-1), flow.size(-1))
            disp = pos[d2, :d_dim] - pos[s2, :d_dim]
            fl = flow[s2, :d_dim]
            d_n = disp.norm(dim=-1).clamp_min(1e-6)
            f_n = fl.norm(dim=-1).clamp_min(1e-6)
            align = ((disp / d_n.unsqueeze(-1)) * (fl / f_n.unsqueeze(-1))).sum(-1)
            keep_fa = align > 0
            s2, d2 = s2[keep_fa], d2[keep_fa]
            if s2.numel() == 0:
                return edge_index, edge_attr
        # synthesize attr: [type_onehot | disp | dist] — infer splits from edge_attr width
        e_dim = int(edge_attr.size(-1))
        p_dim = int(pos.size(-1))
        # last 1 = dist; before that p_dim = Cartesian; rest = type one-hot
        type_dim = max(e_dim - p_dim - 1, 1)
        add_attr = edge_attr.new_zeros(s2.numel(), e_dim)
        t_idx = min(max(self.twohop_edge_type_idx, 0), type_dim - 1)
        add_attr[:, t_idx] = 1.0
        disp_full = pos[d2] - pos[s2]
        add_attr[:, type_dim : type_dim + p_dim] = disp_full
        add_attr[:, -1] = disp_full.norm(dim=-1)
        add_ei = torch.stack([s2, d2], dim=0).to(edge_index.dtype)
        edge_index = torch.cat([edge_index, add_ei], dim=1)
        edge_attr = torch.cat([edge_attr, add_attr], dim=0)
        return edge_index, edge_attr

    def prior_step(self, data: Batch, t: int, t_span: torch.Tensor) -> torch.Tensor:
        x, edge_index, edge_weight, batch = (
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch,
        )
        self._pos_cache = getattr(data, "pos", None)
        if self._pos_cache is None and hasattr(data, "mesh_pos"):
            self._pos_cache = data.mesh_pos
        self._twohop_index = None
        if self.use_twohop_residual and edge_index is not None:
            n = int(data.x.size(0))
            self._twohop_index = self._twohop_edge_index_only(edge_index, n)
        if self.use_twohop_edges:
            flow = getattr(data, "velocity", None)
            if flow is None and hasattr(data, "u") and data.u is not None:
                flow = data.u[..., : min(2, data.u.size(-1))]
            edge_index, edge_weight = self._augment_twohop_edges(
                edge_index, edge_weight, self._pos_cache, flow=flow
            )

        # Project to hidden dimension
        x = self.input_proj(x)
        self._prepare_physical_edges(data, x)
        with torch.no_grad():
            edge_index, edge_weight = get_gcn_norm(
                edge_index=edge_index, edge_weight=edge_weight
            )

        edge_weight = self.edge_proj(edge_weight) if edge_weight is not None else None

        pre_computed_matrix = self.layers[0].pre_compute_matrix(
            x, t_span.to(x.device).to(x.dtype), batch
        )
        self._activity_batch = batch
        self._pos_cache = getattr(data, "pos", None)
        if self._pos_cache is None and hasattr(data, "mesh_pos"):
            self._pos_cache = data.mesh_pos
        props = getattr(data, "properties", None)
        if props is not None:
            self._role_cache = props[..., :9].argmax(dim=-1)
        else:
            self._role_cache = None

        return x, (edge_index, edge_weight, batch, pre_computed_matrix)

    def one_step(
        self, x, edge_index, edge_weight, batch, pre_computed_matrix, t: int
    ) -> torch.Tensor:
        layer = self.layers[0] if self.shared_layers else self.layers[t]
        x_new = layer(
            t=t,
            x=x,
            edge_index=edge_index,
            edge_weight=edge_weight,
            batch=batch,
            pre_computed_matrix=pre_computed_matrix,
            physical_edges=self._physical_edges,
        )
        x_new = F.dropout(x_new, p=self.dropout, training=self.training)
        if self.activity_rewire is not None:
            b = batch if batch is not None else self._activity_batch
            mesh = torch.ones(x_new.size(0), device=x_new.device, dtype=torch.bool)
            x_new = self.activity_rewire(x_new, b, mesh)
        if self.flow_align_edge is not None:
            x_new = self.flow_align_edge(x_new, edge_index, self._pos_cache)
        if self.flow_align_twohop is not None and self._twohop_index is not None:
            x_new = self.flow_align_twohop(x_new, self._twohop_index, self._pos_cache)
        if self.global_ctx is not None:
            b = batch if batch is not None else self._activity_batch
            mesh = torch.ones(x_new.size(0), device=x_new.device, dtype=torch.bool)
            x_new = self.global_ctx(x_new, b, mesh)
        if self.upstream_ctx is not None and self._role_cache is not None and self._pos_cache is not None:
            b = batch if batch is not None else self._activity_batch
            roles = self._role_cache.view(-1)
            src = roles == 4
            wall = roles == 6
            pos = self._pos_cache
            if wall.any():
                wall_x = pos[wall, 0].mean()
            else:
                wall_x = pos[:, 0].median()
            sink = pos[:, 0] <= wall_x
            x_new = self.upstream_ctx(x_new, b, src, sink)

        return x_new

    def output_step(self, x: torch.Tensor) -> torch.Tensor:
        if self.final_state == "p":
            p = x[..., : self.hidden_dim // 2]
            return self.output_proj(p)
        elif self.final_state == "q":
            q = x[..., self.hidden_dim // 2 :]
            return self.output_proj(q)
        else:
            p = x[..., : self.hidden_dim // 2]
            q = x[..., self.hidden_dim // 2 :]
            output_p = self.output_proj_p(p)
            output_q = self.output_proj_q(q)
            return torch.cat([output_q, output_p], dim=-1)

    def forward(self, data: Batch, intermediate_output=False) -> torch.Tensor:
        x, edge_index, edge_weight, batch = self.prior_step(data, t=0)

        if intermediate_output:
            outputs = []

        # Initial layers with residual connections
        for i in range(self.num_layers):
            x = self.one_step(x, edge_index, edge_weight, batch, t=i)

            if intermediate_output:
                outputs.append(x)

        if intermediate_output:
            for j, output in enumerate(outputs):
                outputs[j] = self.output_step(output)
            return outputs
        else:
            return self.output_step(x)
