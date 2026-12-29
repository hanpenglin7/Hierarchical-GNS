"""IGNS-PH-Ports — physically readable ports (Hamiltonian spirit, not formula lock).

Locked line (see PHYS_PORTS_EXPLAIN.md / METHOD_PH.md):
  Keep geometry recovery, dissipation, external force, and contact as SEPARATE
  interpretable terms — do not dump everything into one black-box residual.

Free to redesign boldly:
  GNN messages, topology, form of R (viscous / state-coupled / geo), force paths.

Default narrative:
  - Geometry → V(q)-like GeoPotentialForce (not external force bucket)
  - Dissipation → SPD viscous + optional state_R + geo-coupled R
  - True loads → u_ext; contact → u_contact; force edges → dedicated ports
  - Warmup: conservative-leaning substep before opening R/u/soft
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import Parameter
from torch_geometric.data import Batch
from torch_geometric.typing import OptTensor

from .edge_dissipation import PairwiseEdgeDissipation, prepare_dissipation_edges
from .igns import ExternalForcing, HamiltonianConv, IGNSModel, damping_power_correction
from .igns_force_bridge import ForceAwareHamiltonianGradient
from .physical_ports import (
    ExternalEdgePort, InitialStateContext, MovingSourcePort, PortRole,
    physical_port_data,
)
from .gm_gns.layers_v4 import (
    ActionReactionImpulsePort,
    ActivityRewirePort,
    ContactCliquePort,
    ForceEdgeContactPort,
    MomentumFromPosBridge,
    SoftSpatialHierarchy,
    VirtualHubPort,
)


def _zero_last_linear(seq: nn.Sequential) -> None:
    last = None
    for m in seq.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=0.1)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
            last = m
    assert isinstance(last, nn.Linear)
    nn.init.zeros_(last.weight)
    if last.bias is not None:
        nn.init.zeros_(last.bias)


class SPDViscousDamping(nn.Module):
    """Diagonal viscous R_v = diag(softplus(d)) ≽ 0 acting on ∇_p H."""

    def __init__(self, channels: int):
        super().__init__()
        self.raw = Parameter(torch.zeros(1, channels))

    def forward(self, grad_p: Tensor) -> Tensor:
        return torch.nn.functional.softplus(self.raw) * grad_p


class StateCoupledSPDDamping(nn.Module):
    """State-dependent SPD dissipation R(p,q)∇_p H.

    R = diag(softplus(d)) + softplus(g)·UUᵀ with U=MLP([p,q]) (rank-k PSD)
      + softplus(qdrag)·||∇_p H||·∇_p H   (quadratic / high-speed drag).

    Physical read:
      - diag: 1st-order viscous
      - UUᵀ: structured state-coupled dissipation
      - quadratic term: 2nd-order-ish speed-dependent drag (always dissipative)
    Zero-init last maps ⇒ near classical viscous at start.
    """

    def __init__(self, channels: int, rank: int = 8):
        super().__init__()
        self.channels = int(channels)
        self.rank = int(max(1, min(rank, channels)))
        self.raw_diag = Parameter(torch.zeros(1, channels))
        self.raw_lr = Parameter(torch.tensor(-3.0))
        self.raw_quad = Parameter(torch.tensor(-4.0))  # quiet quadratic at init
        self.U_mlp = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.Tanh(),
            nn.Linear(channels, self.rank * channels),
        )
        _zero_last_linear(self.U_mlp)

    def forward(self, grad_p: Tensor, p: Tensor, q: Tensor) -> Tensor:
        base = torch.nn.functional.softplus(self.raw_diag) * grad_p
        u_flat = self.U_mlp(torch.cat([p, q], dim=-1))
        U = u_flat.view(-1, self.channels, self.rank)  # [N, C, k]
        Ut_g = torch.einsum("nck,nc->nk", U, grad_p)  # [N, k]
        lr = torch.einsum("nck,nk->nc", U, Ut_g)  # [N, C]
        speed = grad_p.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        quad = speed * grad_p  # ||v|| v direction — dissipative vs v·(c||v||v)=c||v||³≥0
        return (
            base
            + torch.nn.functional.softplus(self.raw_lr) * lr
            + torch.nn.functional.softplus(self.raw_quad) * quad
        )


class GeoCoupledDamping(nn.Module):
    """Geometry-aware dissipative residual; scale ≥ 0 (softplus gate). Zero-init msg."""

    def __init__(self, channels: int, edge_dim: int):
        super().__init__()
        hid = channels
        self.edge_enc = nn.Sequential(
            nn.Linear(max(edge_dim, 1), hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
        )
        self.msg = nn.Sequential(
            nn.Linear(3 * hid, hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
        )
        _zero_last_linear(self.msg)
        # softplus(raw_gate) ≥ 0 — starts near 0
        self.raw_gate = Parameter(torch.tensor(-3.0))

    def forward(
        self,
        grad_p: Tensor,
        edge_index: Tensor,
        edge_weight: OptTensor,
    ) -> Tensor:
        if edge_index.numel() == 0:
            return grad_p.new_zeros(grad_p.shape)
        src, dst = edge_index[0], edge_index[1]
        if edge_weight is None:
            e = grad_p.new_zeros(src.numel(), grad_p.size(-1))
        else:
            ew = edge_weight.unsqueeze(-1) if edge_weight.dim() == 1 else edge_weight
            e = self.edge_enc(ew) if ew.size(-1) != grad_p.size(-1) else ew
        m = self.msg(torch.cat([grad_p[dst], grad_p[src], e], dim=-1))
        out = grad_p.new_zeros(grad_p.shape)
        out.index_add_(0, dst, m)
        return torch.nn.functional.softplus(self.raw_gate) * out


class GeoPotentialForce(nn.Module):
    """Conservative-leaning geometry force on p: antisym edge messages from q.

    Intended as −∇_q V(q; mesh) surrogate. Zero-init ⇒ IGNS-like at step 0.

    Optional strain gate: scale pairwise force by softplus(MLP(||q_i−q_j||)) —
    physical read = stretch-dependent restoring (still geometry, not external load).
    """

    def __init__(self, channels: int, edge_dim: int, use_strain_gate: bool = False):
        super().__init__()
        hid = channels
        self.use_strain_gate = bool(use_strain_gate)
        self.edge_enc = nn.Sequential(
            nn.Linear(max(edge_dim, 1), hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
        )
        self.phi = nn.Sequential(
            nn.Linear(3 * hid, hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
        )
        _zero_last_linear(self.phi)
        self.raw_gate = Parameter(torch.tensor(-2.0))
        if self.use_strain_gate:
            self.strain_mlp = nn.Sequential(
                nn.Linear(1, hid // 2),
                nn.Tanh(),
                nn.Linear(hid // 2, 1),
            )
            _zero_last_linear(self.strain_mlp)
            self.raw_strain = Parameter(torch.tensor(-3.0))  # quiet at init

    def forward(
        self,
        q: Tensor,
        edge_index: Tensor,
        edge_weight: OptTensor,
    ) -> Tensor:
        if edge_index.numel() == 0:
            return q.new_zeros(q.shape)
        src, dst = edge_index[0], edge_index[1]
        if edge_weight is None:
            e = q.new_zeros(src.numel(), q.size(-1))
        else:
            ew = edge_weight.unsqueeze(-1) if edge_weight.dim() == 1 else edge_weight
            e = self.edge_enc(ew) if ew.size(-1) != q.size(-1) else ew
        # Antisymmetric pairwise force ⇒ action-reaction (conservative structure cue).
        raw = self.phi(torch.cat([q[dst], q[src], e], dim=-1))
        if self.use_strain_gate:
            stretch = (q[dst] - q[src]).norm(dim=-1, keepdim=True)
            s = torch.nn.functional.softplus(
                self.raw_strain + self.strain_mlp(stretch)
            )
            raw = raw * s
        force = q.new_zeros(q.shape)
        force.index_add_(0, dst, raw)
        force.index_add_(0, src, -raw)
        return torch.nn.functional.softplus(self.raw_gate) * force


class ExtForcePort(nn.Module):
    """True external / residual load port on p (not geometry). Quiet at init."""

    def __init__(
        self,
        channels: int,
        activ_fun: str = "tanh",
        ext_force_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        self.net = ExternalForcing(
            channels, activ_fun=activ_fun, **(ext_force_kwargs or {})
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.raw_gate = Parameter(torch.tensor(-1.0))

    def forward(
        self,
        q: Tensor,
        edge_index: Tensor,
        edge_weight: OptTensor = None,
        t: Optional[Tensor] = None,
    ) -> Tensor:
        return torch.nn.functional.softplus(self.raw_gate) * self.net(
            q, edge_index, edge_weight, t=t
        )


class ContactInputPort(nn.Module):
    """Sphere-style contact load on p: pool contact nodes → broadcast to mesh.

    Separate from u_ext and V(q). Zero-init broadcast ⇒ quiet at step 0.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.pool = nn.Sequential(
            nn.Linear(channels, channels),
            nn.Tanh(),
            nn.Linear(channels, channels),
        )
        _zero_last_linear(self.pool)
        self.broadcast = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.broadcast.weight)
        self.raw_gate = Parameter(torch.tensor(-1.5))  # softplus≈0.20 at init

    def forward(
        self,
        p: Tensor,
        batch: Optional[Tensor],
        contact_mask: Optional[Tensor],
        mesh_mask: Optional[Tensor],
    ) -> Tensor:
        if batch is None or contact_mask is None or mesh_mask is None:
            return p.new_zeros(p.shape)
        src = contact_mask.view(-1).bool()
        sink = mesh_mask.view(-1).bool()
        if not bool(src.any()) or not bool(sink.any()):
            return p.new_zeros(p.shape)
        num_g = int(batch.max().item()) + 1
        hub = p.new_zeros(num_g, p.size(-1))
        counts = p.new_zeros(num_g, 1)
        hub.index_add_(0, batch[src], self.pool(p[src]))
        counts.index_add_(
            0, batch[src], p.new_ones(int(src.sum()), 1)
        )
        hub = hub / counts.clamp_min(1.0)
        delta = self.broadcast(hub[batch])
        return torch.nn.functional.softplus(self.raw_gate) * delta * sink.unsqueeze(-1).to(
            p.dtype
        )


class HamiltonianConvPHPorts(HamiltonianConv):
    """Split integrator + SPD R + V(q) geo force + u_ext (+ optional u_contact).

    Optional ForceAware gradients (FB message principle): mesh/force gated msgs
    inside ∇H — still PH split step; only the GNN message path changes.
    """

    def __init__(
        self,
        in_channels: int,
        edge_dim_hint: int = 64,
        geo_damp_factor: float = 1.0,
        geo_potential_factor: float = 1.0,
        ext_port_factor: float = 1.0,
        geo_force_factor: float = 0.0,
        contact_port_factor: float = 1.0,
        use_geo_potential: bool = True,
        use_strain_gate: bool = False,
        use_contact_port: bool = False,
        external_port_routing: Optional[str] = None,
        use_force_aware_msg: bool = False,
        mesh_gate_bias_init: float = -3.0,
        force_gate_bias_init: float = -3.0,
        use_state_R: bool = False,
        state_R_rank: int = 8,
        edge_dissipation: bool = False,
        contact_geometry_mode: Optional[str] = None,
        post_kick_drift_fraction: float = 1.0,
        inherited_forcing_factor: float = 0.0,
        **kwargs,
    ):
        super().__init__(in_channels=in_channels, **kwargs)
        ch = in_channels // 2
        self.geo_damp_factor = float(geo_damp_factor)
        self.geo_potential_factor = float(geo_potential_factor)
        self.ext_port_factor = float(ext_port_factor)
        self.geo_force_factor = float(geo_force_factor)
        self.contact_port_factor = float(contact_port_factor)
        self.use_geo_potential = bool(use_geo_potential)
        self.use_strain_gate = bool(use_strain_gate)
        self.use_contact_port = bool(use_contact_port)
        self.use_force_aware_msg = bool(use_force_aware_msg)
        self.use_state_R = bool(use_state_R)
        self.post_kick_drift_fraction = float(post_kick_drift_fraction)
        self.inherited_forcing_factor = float(inherited_forcing_factor)
        if not 0.0 <= self.post_kick_drift_fraction <= 1.0:
            raise ValueError("Post-kick drift fraction must be in [0, 1]")

        if self.use_force_aware_msg:
            # Replace plain GraphConv gradients with FB-style force-aware msgs.
            grad_kw = {
                "bias": kwargs.get("bias", True),
                "activ_fun": kwargs.get("activ_fun", "tanh"),
                "dtype": kwargs.get("dtype", torch.float32),
                "aggr": kwargs.get("aggr", "add"),
                "weight_matrix_scale": kwargs.get("weight_matrix_scale", 1.0),
            }
            self.gradient_p = ForceAwareHamiltonianGradient(
                ch,
                mesh_gate_bias_init=mesh_gate_bias_init,
                force_gate_bias_init=force_gate_bias_init,
                **grad_kw,
            )
            self.gradient_q = ForceAwareHamiltonianGradient(
                ch,
                mesh_gate_bias_init=mesh_gate_bias_init,
                force_gate_bias_init=force_gate_bias_init,
                **grad_kw,
            )

        self.viscous = SPDViscousDamping(ch)
        self.state_R = (
            StateCoupledSPDDamping(ch, rank=int(state_R_rank))
            if self.use_state_R
            else None
        )
        if edge_dissipation and self.geo_damp_factor < 0.0:
            raise ValueError("edge dissipation requires a nonnegative geo_damp_factor")
        self.edge_damping = PairwiseEdgeDissipation(ch) if edge_dissipation else None
        self.geo_damp = None if edge_dissipation else GeoCoupledDamping(ch, edge_dim=edge_dim_hint)
        self.geo_potential = (
            GeoPotentialForce(
                ch, edge_dim=edge_dim_hint, use_strain_gate=self.use_strain_gate
            )
            if self.use_geo_potential
            else None
        )
        self.u_ext = ExtForcePort(
            ch,
            activ_fun=kwargs.get("activ_fun", "tanh"),
            ext_force_kwargs=kwargs.get("ext_force_kwargs", {}),
        )
        self.u_contact = ContactInputPort(ch) if self.use_contact_port else None
        self.geometry_contact = None
        if contact_geometry_mode is not None:
            from .physical_ports import PredictiveContactExchange

            self.geometry_contact = PredictiveContactExchange(ch, contact_geometry_mode)
        self.edge_input = (
            ExternalEdgePort(ch, external_port_routing)
            if external_port_routing is not None
            else None
        )
        # Optional ablation backdoor (default factor 0).
        self.r_geo_ablation = ExternalForcing(
            ch,
            activ_fun=kwargs.get("activ_fun", "tanh"),
            **(kwargs.get("ext_force_kwargs") or {}),
        )

    def forward(
        self,
        t,
        x,
        edge_index,
        edge_weight=None,
        batch=None,
        pre_computed_matrix=None,
        apply_ports: bool = True,
        contact_mask: Optional[Tensor] = None,
        mesh_mask: Optional[Tensor] = None,
        port_data: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None,
        dissipation_edges: Optional[tuple[Tensor, Tensor, Tensor]] = None,
        physical_edges=None,
        contact_positions: Optional[Tensor] = None,
        geometry_cache=None,
        force_correction=None,
        momentum_port=None,
    ) -> Tensor:
        p_n = x[..., : self.nf // 2]
        p_before_kick = p_n
        q_n = x[..., self.nf // 2 :]
        p_W_batch, q_W_batch, p_V_batch, q_V_batch, X_pad, pad_pos = pre_computed_matrix
        dt = self.epsilon

        # --- Conservative substep (paper Eq.8 order: update p then q) ---
        grad_q = self.gradient_q(
            q_n, edge_index, edge_weight, batch, q_W_batch, q_V_batch, X_pad, pad_pos, t=t
        )
        if self.edge_potential is not None:
            grad_q = grad_q + self.edge_potential(q_n, physical_edges)
        if force_correction is not None:
            grad_q = grad_q + force_correction.potential_gradient(q_n)
        # Geometry in V(q): add −∇V surrogate into p-equation before q update.
        geo_v = p_n.new_zeros(p_n.shape)
        if apply_ports and self.geo_potential is not None and self.geo_potential_factor != 0.0:
            geo_v = self.geo_potential_factor * self.geo_potential(
                q_n, edge_index, edge_weight
            )

        if apply_ports:
            # Dissipation + inputs evaluated with pre-update grads (semi-implicit).
            grad_p_pre = self.gradient_p(
                p_n,
                edge_index,
                edge_weight,
                batch,
                p_W_batch,
                p_V_batch,
                X_pad,
                pad_pos,
                t=t,
            )
            if self.state_R is not None:
                viscous = self.dampening_factor * self.state_R(
                    grad_p_pre, p_n, q_n
                )
            else:
                viscous = self.dampening_factor * self.viscous(grad_p_pre)
            if force_correction is not None:
                viscous = viscous * force_correction.viscous_scale(grad_p_pre)
            if self.edge_damping is None:
                geo_r = self.geo_damp(grad_p_pre, edge_index, edge_weight)
            else:
                if dissipation_edges is None:
                    dissipation_edges = prepare_dissipation_edges(edge_index, grad_p_pre, batch)
                geo_r = self.edge_damping(grad_p_pre, dissipation_edges)
            geo_r = self.geo_damp_factor * geo_r
            if self.damping_power_projection:
                geo_r = geo_r + damping_power_correction(grad_p_pre, viscous + geo_r, batch)
            if self.edge_input is not None:
                if port_data is None:
                    raise RuntimeError("External edge input requires physical port data")
                u = self.ext_port_factor * self.edge_input(p_n, q_n, *port_data, batch)
            else:
                u = self.ext_port_factor * self.u_ext(q_n, edge_index, edge_weight, t=t)
            if self.geo_force_factor != 0.0:
                u = u + self.geo_force_factor * self.r_geo_ablation(
                    q_n, edge_index, edge_weight, t=t
                )
            if self.inherited_forcing_factor != 0.0:
                inherited_configuration = q_n + dt * grad_p_pre
                u = u + self.inherited_forcing_factor * self.external(
                    inherited_configuration, edge_index, edge_weight, t=t
                )
            if (
                self.edge_input is None
                and self.u_contact is not None
                and self.contact_port_factor != 0.0
                and contact_mask is not None
            ):
                u = u + self.contact_port_factor * self.u_contact(
                    p_n, batch, contact_mask, mesh_mask
                )
            if geometry_cache is not None and contact_positions is not None:
                u = u + self.geometry_contact(p_n, q_n, contact_positions, geometry_cache)
            if self.edge_interconnection is not None:
                u = u + self.edge_interconnection(grad_p_pre, physical_edges)
            if momentum_port is not None:
                port, frame = momentum_port
                u = u + port(q_n, grad_p_pre, u, frame)
            p_n = p_n + dt * (-grad_q - geo_v - viscous - geo_r + u)
        else:
            # Warmup: pure J∇H on p (plus geo potential if enabled — still conservative cue)
            p_n = p_n + dt * (-grad_q - geo_v)

        # The default uses symplectic Euler. The interpolated momentum allows
        # continuation from a pretrained simultaneous Euler update.
        drift_momentum = p_n
        if self.post_kick_drift_fraction != 1.0:
            drift_momentum = torch.lerp(p_before_kick, p_n, self.post_kick_drift_fraction)
        grad_p = self.gradient_p(
            drift_momentum, edge_index, edge_weight, batch, p_W_batch, p_V_batch, X_pad, pad_pos, t=t
        )
        q_n = q_n + dt * grad_p
        return torch.cat([p_n, q_n], dim=-1)


class IGNSPHPortsModel(IGNSModel):
    """PH-v1.1: SPD R, V(q) geometry, u_ext, conservative warmup, soft long-range."""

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
        using_symplectic_integrator: bool = True,
        ext_force_kwargs: dict = None,
        geo_damp_factor: float = 1.0,
        geo_potential_factor: float = 1.0,
        ext_port_factor: float = 1.0,
        geo_force_factor: float = 0.0,
        contact_port_factor: float = 1.0,
        use_geo_potential: bool = True,
        # Stretch-dependent scale on GeoPotential (default off; v13 blew basin).
        use_strain_gate: bool = False,
        use_contact_port: bool = False,
        port_schema: Optional[str] = None,
        replay_pre_fix_port_cache: bool = False,
        external_port_routing: Optional[str] = None,
        initial_context_mode: Optional[str] = None,
        train_initial_context_only: bool = False,
        use_force_hub: bool = False,
        # Zero-init residual MP on force/contact edges (FB force-edge principle; own port).
        use_force_edge_port: bool = False,
        # FB-style force-aware messages inside ∇H (PH split step kept).
        use_force_aware_msg: bool = False,
        # Condition ForceAware force edges on load vector from properties[..., -3:].
        use_force_load_feat: bool = False,
        mesh_gate_bias_init: float = -3.0,
        force_gate_bias_init: float = -3.0,
        # State-coupled SPD R(p,q) replaces constant diagonal viscous.
        use_state_R: bool = False,
        state_R_rank: int = 8,
        # Activity rewire: densify residual edges on high-||p|| mesh nodes.
        use_activity_rewire: bool = False,
        activity_rewire_topk_frac: float = 0.1,
        # Contact clique/hub: contact patch as mechanical interface port.
        use_contact_clique: bool = False,
        contact_clique_to_mesh: bool = True,
        # Mesh-edge equal-opposite impulse residual (momentum action–reaction).
        use_action_reaction: bool = False,
        # If True, AR only on edges incident to contact patch (Sphere vel knife).
        action_reaction_contact_local: bool = False,
        use_soft_longrange: bool = True,
        soft_knn: int = 8,
        soft_knn_far: int = 8,
        use_mlp_far: bool = True,
        # Soft softmax prefers high-||p|| sources (default off).
        use_soft_activity_bias: bool = False,
        soft_activity_bias_scale: float = 1.0,
        # Zero-init Δpos from latent q so soft kNN can track moving meshes.
        use_soft_pos_delta: bool = True,
        soft_knn_refresh: int = 4,
        # Pool all mesh nodes → broadcast (global long-range residual).
        use_mesh_hub: bool = False,
        # Activity hub: top-k ||p|| mesh nodes → broadcast (default off).
        use_activity_hub: bool = False,
        activity_hub_topk_frac: float = 0.1,
        # Soft-q residual → p (targets mse_vel; was missing vs gm_gns_v4).
        use_mom_bridge: bool = True,
        mom_bridge_gate_bias: float = -2.0,
        conservative_warmup_steps: int = 0,
        edge_dissipation: bool = False,
        moving_source_mode: Optional[str] = None,
        moving_source_horizon: int = 50,
        moving_source_path_prior: Optional[list] = None,
        moving_source_conditional_prior: Optional[str] = None,
        damping_power_projection: bool = False,
        learned_edge_interconnection: bool = False,
        learned_edge_potential: bool = False,
        contact_geometry_mode: Optional[str] = None,
        post_kick_drift_fraction: float = 1.0,
        inherited_forcing_factor: float = 0.0,
        **kwargs,
    ):
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            edge_dim=edge_dim,
            num_layers=num_layers,
            num_enc_layers=num_enc_layers,
            num_dec_layers=num_dec_layers,
            dropout=dropout,
            aggr=aggr,
            activation=activation,
            mp_activation=mp_activation,
            layer_norm=layer_norm,
            shared_layers=shared_layers,
            epsilon=epsilon,
            bias=bias,
            doubled_dim=doubled_dim,
            final_state=final_state,
            weight_matrix_scale=weight_matrix_scale,
            damping_factor=damping_factor,
            external_force_factor=external_force_factor,
            using_symplectic_integrator=using_symplectic_integrator,
            ext_force_kwargs=ext_force_kwargs or {},
            **kwargs,
        )
        self.conservative_warmup_steps = int(conservative_warmup_steps)
        self.use_contact_port = bool(use_contact_port)
        if external_port_routing is not None and port_schema is None:
            raise ValueError("external_port_routing requires a dataset port_schema")
        if replay_pre_fix_port_cache and port_schema is not None:
            raise ValueError("Historical port caches cannot be combined with typed ports")
        if moving_source_mode is not None and (port_schema is None or moving_source_horizon < 2):
            raise ValueError("Moving sources require typed ports and a horizon of two or more steps")
        if moving_source_conditional_prior is not None and (port_schema != "wave" or moving_source_mode is None):
            raise ValueError("Conditional source coordinates require the Wave moving-source port")
        self.moving_source_horizon = moving_source_horizon
        self.port_schema = port_schema
        self.contact_geometry_mode = contact_geometry_mode
        self.replay_pre_fix_port_cache = replay_pre_fix_port_cache
        self.use_force_hub = bool(use_force_hub)
        self.use_force_edge_port = bool(use_force_edge_port)
        self.use_force_aware_msg = bool(use_force_aware_msg)
        self.use_force_load_feat = bool(use_force_load_feat)
        self.use_state_R = bool(use_state_R)
        self.use_activity_rewire = bool(use_activity_rewire)
        self.use_contact_clique = bool(use_contact_clique)
        self.use_action_reaction = bool(use_action_reaction)
        self.action_reaction_contact_local = bool(action_reaction_contact_local)
        self.soft_knn = int(soft_knn)
        self.soft_knn_far = int(soft_knn_far)
        conv_kwargs = {
            "in_channels": self.hidden_dim,
            "epsilon": epsilon,
            "bias": bias,
            "aggr": aggr,
            "activ_fun": mp_activation,
            "weight_matrix_scale": weight_matrix_scale,
            "damping_factor": damping_factor,
            "external_force_factor": external_force_factor,
            "using_symplectic_integrator": using_symplectic_integrator,
            "ext_force_kwargs": ext_force_kwargs or {},
            "edge_dim_hint": max(self.hidden_dim // 2, 8),
            "geo_damp_factor": geo_damp_factor,
            "edge_dissipation": edge_dissipation,
            "damping_power_projection": damping_power_projection,
            "learned_edge_interconnection": learned_edge_interconnection,
            "learned_edge_potential": learned_edge_potential,
            "contact_geometry_mode": contact_geometry_mode,
            "post_kick_drift_fraction": post_kick_drift_fraction,
            "inherited_forcing_factor": inherited_forcing_factor,
            "geo_potential_factor": geo_potential_factor,
            "ext_port_factor": ext_port_factor,
            "geo_force_factor": geo_force_factor,
            "contact_port_factor": contact_port_factor,
            "use_geo_potential": use_geo_potential,
            "use_strain_gate": bool(use_strain_gate),
            "use_contact_port": use_contact_port,
            "external_port_routing": external_port_routing,
            "use_force_aware_msg": self.use_force_aware_msg,
            "mesh_gate_bias_init": float(mesh_gate_bias_init),
            "force_gate_bias_init": float(force_gate_bias_init),
            "use_state_R": self.use_state_R,
            "state_R_rank": int(state_R_rank),
        }
        if shared_layers:
            layer = HamiltonianConvPHPorts(**conv_kwargs)
            self.layers = nn.ModuleList([layer for _ in range(num_layers)])
        else:
            self.layers = nn.ModuleList(
                [HamiltonianConvPHPorts(**conv_kwargs) for _ in range(num_layers)]
            )
        self.use_soft_longrange = bool(use_soft_longrange)
        self.soft = (
            SoftSpatialHierarchy(
                self.hidden_dim,
                k=int(soft_knn),
                k_far=int(soft_knn_far),
                use_mlp_far=use_mlp_far,
                use_activity_bias=bool(use_soft_activity_bias),
                activity_bias_scale=float(soft_activity_bias_scale),
            )
            if self.use_soft_longrange
            else None
        )
        # Plate/Sphere load hub: pool force/obstacle → broadcast to mesh (graph ML port).
        self.force_hub = VirtualHubPort(self.hidden_dim) if self.use_force_hub else None
        self.force_edge_port = (
            ForceEdgeContactPort(self.hidden_dim) if self.use_force_edge_port else None
        )
        self.activity_rewire = (
            ActivityRewirePort(
                self.hidden_dim,
                topk_frac=float(activity_rewire_topk_frac),
                gate_bias_init=-3.0,
            )
            if self.use_activity_rewire
            else None
        )
        self.contact_clique = (
            ContactCliquePort(
                self.hidden_dim,
                gate_bias_init=-3.0,
                broadcast_to_mesh=bool(contact_clique_to_mesh),
            )
            if self.use_contact_clique
            else None
        )
        self.action_reaction = (
            ActionReactionImpulsePort(self.hidden_dim, gate_bias_init=-3.0)
            if self.use_action_reaction
            else None
        )
        self.use_mesh_hub = bool(use_mesh_hub)
        self.mesh_hub = VirtualHubPort(self.hidden_dim) if self.use_mesh_hub else None
        self.use_activity_hub = bool(use_activity_hub)
        self.activity_hub_topk_frac = float(activity_hub_topk_frac)
        self.activity_hub = (
            VirtualHubPort(self.hidden_dim) if self.use_activity_hub else None
        )
        self.use_soft_pos_delta = bool(use_soft_pos_delta)
        self.soft_knn_refresh = max(int(soft_knn_refresh), 1)
        # Maps latent q → ℝ³ displacement; zeros ⇒ soft starts at cached mesh pos.
        self.soft_pos_delta = (
            nn.Linear(self.hidden_dim // 2, 3, bias=False)
            if (self.use_soft_longrange and self.use_soft_pos_delta)
            else None
        )
        if self.soft_pos_delta is not None:
            nn.init.zeros_(self.soft_pos_delta.weight)
        self.use_mom_bridge = bool(use_mom_bridge)
        # Latent state is [p|q]; bridge acts on each half (size hidden_dim//2).
        self.m_from_q = (
            MomentumFromPosBridge(
                self.hidden_dim // 2, gate_bias_init=float(mom_bridge_gate_bias)
            )
            if (self.use_mom_bridge and self.use_soft_longrange)
            else None
        )
        self._pos_cache: Optional[Tensor] = None
        self._dissipation_edges: Optional[tuple[Tensor, Tensor, Tensor]] = None
        self._mesh_cache: Optional[Tensor] = None
        self._contact_cache: Optional[Tensor] = None
        self._force_src_cache: Optional[Tensor] = None
        self._force_edge_cache: Optional[Tensor] = None
        self._force_w_cache: Optional[Tensor] = None
        self._force_load_cache: Optional[Tensor] = None
        self._port_data: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None
        self._geometry_cache = None
        self._knn_cache: Optional[Tensor] = None
        self._knn_far_cache: Optional[Tensor] = None
        self._roll_i = 0  # physical step counter (reset each prior_step)
        self.moving_sources = (
            MovingSourcePort(self.hidden_dim, moving_source_mode, path_prior=moving_source_path_prior,
                             conditional_prior=moving_source_conditional_prior)
            if moving_source_mode else None
        )
        self._source_path = None
        self.initial_context = (
            InitialStateContext(self.hidden_dim, initial_context_mode)
            if initial_context_mode is not None
            else None
        )
        if train_initial_context_only:
            if self.initial_context is None:
                raise ValueError("train_initial_context_only requires initial_context_mode")
            self.requires_grad_(False)
            self.initial_context.requires_grad_(True)

    @staticmethod
    def _infer_force_and_contact(
        data: Batch, replay_pre_fix: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Force/obstacle sources + mesh nodes touching them.

        Align with ForceBridge: obstacle = NodeType.OBSTACLE (==1), NOT
        ``node_type < 0.5`` (that wrongly tagged NORMAL mesh as force).
        """
        edge_index = data.edge_index
        props = getattr(data, "properties", None)
        nt = getattr(data, "node_type", None)
        x = getattr(data, "x", None)
        if props is not None and props.numel() > 0:
            n = props.size(0)
            device = props.device
        elif nt is not None:
            n = nt.view(-1).numel()
            device = nt.device
        else:
            n = x.size(0)
            device = x.device
        if replay_pre_fix and nt is not None:
            force_src = nt.view(-1) < 0.5
        elif not replay_pre_fix and props is not None and props.size(-1) >= 3:
            force_src = props[:, :3].argmax(dim=-1) == 1  # OBSTACLE
        elif nt is not None:
            nt1 = nt.view(-1)
            # int enum 0/1/2 → OBSTACLE==1; never use <0.5 (bug: marks NORMAL)
            force_src = nt1.long() == 1
        else:
            force_energy = x[:, -min(3, x.size(-1)) :].abs().sum(dim=-1)
            thr = force_energy.mean() + force_energy.std().clamp_min(1e-6)
            force_src = force_energy > thr
        mesh = ~force_src
        src_e, dst_e = edge_index[0], edge_index[1]
        touch = force_src[src_e] | force_src[dst_e]
        contact = torch.zeros(n, dtype=torch.bool, device=device)
        if bool(touch.any()):
            contact[src_e[touch]] = True
            contact[dst_e[touch]] = True
            contact = contact & mesh
        return force_src, contact

    def prior_step(self, data: Batch, t: int, t_span: torch.Tensor):
        x, pack = super().prior_step(data, t, t_span)
        if self.initial_context is not None:
            x = self.initial_context(x, data.edge_index, data.batch)
        self._dissipation_edges = None
        if self.layers[0].edge_damping is not None:
            self._dissipation_edges = prepare_dissipation_edges(
                data.edge_index, x, data.batch, getattr(data, "pos", None)
            )
        self._roll_i = 0
        if hasattr(data, "pos") and data.pos is not None:
            self._pos_cache = data.pos
        elif data.x is not None and data.x.size(-1) >= 3:
            self._pos_cache = data.x[:, :3]
        else:
            self._pos_cache = None
        # Mesh = non-obstacle (NORMAL+BOUNDARY). Must NOT use node_type>=0.5
        # (that excluded NORMAL and kept only obstacle/boundary).
        src_e, dst_e = data.edge_index
        self._port_data = None
        self._source_path = None
        self._geometry_cache = None
        if self.contact_geometry_mode is not None:
            geometry_roles, _ = physical_port_data(data, "sphere")
            self._geometry_cache = self.layers[0].geometry_contact.prepare(
                data.edge_index, geometry_roles, data.batch,
            )
        if self.port_schema is None:
            force_src, contact = self._infer_force_and_contact(data, self.replay_pre_fix_port_cache)
            load_n = None
        else:
            role, load_n = physical_port_data(data, self.port_schema)
            self._port_data = (data.edge_index, data.pos, role, load_n)
            if self.moving_sources is not None:
                self._source_path = self.moving_sources.prepare(
                    x, data.pos, data.batch, role == PortRole.INTERIOR, data.num_graphs,
                    getattr(data, "observed_initial_wave", None),
                )
            force_src = (role == PortRole.LOAD) | (role == PortRole.CONTACT)
            edge_contact = (role == PortRole.CONTACT)
            contact = torch.zeros_like(force_src)
            contact[dst_e[edge_contact[src_e]]] = True
            contact[src_e[edge_contact[dst_e]]] = True
            contact = contact & (role == PortRole.INTERIOR)
        if self.replay_pre_fix_port_cache:
            node_type = getattr(data, "node_type", None)
            self._mesh_cache = (
                node_type.view(-1) >= 0.5 if node_type is not None else torch.ones_like(force_src)
            )
        else:
            self._mesh_cache = ~force_src
        need_masks = (
            self.use_contact_port
            or self.use_force_hub
            or self.use_force_edge_port
            or self.use_force_aware_msg
            or self.use_force_load_feat
            or self.use_contact_clique
            or (self.use_action_reaction and self.action_reaction_contact_local)
        )
        if need_masks:
            self._force_src_cache = force_src if self.use_force_hub else None
            self._contact_cache = (
                contact
                if (self.use_contact_port or self.use_contact_clique or self.action_reaction_contact_local)
                else None
            )
            # Prefer ForceBridge edge typing (NORMAL_OBSTACLE=2, OBSTACLE_NORMAL=3).
            ea = getattr(data, "edge_attr", None)
            if (
                self.port_schema is None
                and not self.replay_pre_fix_port_cache
                and ea is not None
                and ea.size(-1) >= 5
            ):
                force_edge = (ea[:, 2] + ea[:, 3]) > 0.5
            else:
                force_edge = force_src[src_e] | force_src[dst_e]
            self._force_edge_cache = force_edge if self.use_force_edge_port else None
            if self.use_force_aware_msg:
                self._force_w_cache = force_edge.to(dtype=data.x.dtype).view(-1, 1)
            else:
                self._force_w_cache = None
            # Per-edge load: take force-node properties[..., -3:] (Plate force dir).
            if self.use_force_load_feat and self.use_force_aware_msg:
                prop = getattr(data, "properties", None)
                if load_n is not None:
                    load_n = load_n.to(data.x)
                elif prop is not None and prop.numel() > 0 and prop.size(-1) >= 3:
                    load_n = prop[..., -3:].to(dtype=data.x.dtype)
                else:
                    load_n = data.x.new_zeros(data.x.size(0), 3)
                # Prefer the force endpoint of each edge.
                load_e = torch.where(
                    force_src[src_e].unsqueeze(-1),
                    load_n[src_e],
                    load_n[dst_e],
                )
                load_e = load_e * force_edge.to(dtype=load_e.dtype).unsqueeze(-1)
                self._force_load_cache = load_e
            else:
                self._force_load_cache = None
        else:
            self._force_src_cache = None
            self._contact_cache = None
            self._force_edge_cache = None
            self._force_w_cache = None
            self._force_load_cache = None
        # Cache soft kNN once per prior window (pos fixed) — cuts CPU/RAM churn.
        self._knn_cache = None
        self._knn_far_cache = None
        if self.soft is not None and self._pos_cache is not None:
            from torch_cluster import knn_graph

            batch = getattr(data, "batch", None)
            if batch is None:
                batch = torch.zeros(
                    self._pos_cache.size(0),
                    dtype=torch.long,
                    device=self._pos_cache.device,
                )
            self._knn_cache = knn_graph(
                self._pos_cache.float(), k=self.soft_knn, batch=batch, loop=False
            )
            if self.soft_knn_far > self.soft_knn:
                self._knn_far_cache = knn_graph(
                    self._pos_cache.float(),
                    k=self.soft_knn_far,
                    batch=batch,
                    loop=False,
                )
        return x, pack

    def _broadcast_force_w(self) -> None:
        """Push per-edge force_w (+ optional load) into ForceAware GraphConv modules."""
        fw = self._force_w_cache
        fl = self._force_load_cache
        for layer in self.layers:
            for grad in (getattr(layer, "gradient_p", None), getattr(layer, "gradient_q", None)):
                if grad is None:
                    continue
                conv = getattr(grad, "conv", None)
                if conv is not None and hasattr(conv, "_force_w"):
                    conv._force_w = fw
                    if hasattr(conv, "_force_load"):
                        conv._force_load = fl if self.use_force_load_feat else None

    def one_step(
        self, x, edge_index, edge_weight, batch, pre_computed_matrix, t: int,
        contact_positions: Optional[Tensor] = None,
        force_correction=None,
        momentum_port=None,
    ) -> torch.Tensor:
        layer = self.layers[0] if self.shared_layers else self.layers[min(t, len(self.layers) - 1)]
        # Count calls from prior_step, not the (possibly absolute) timestep index.
        apply_ports = self._roll_i >= self.conservative_warmup_steps
        self._roll_i += 1
        if self.use_force_aware_msg:
            self._broadcast_force_w()
        x_new = layer(
            t=t,
            x=x,
            edge_index=edge_index,
            edge_weight=edge_weight,
            batch=batch,
            pre_computed_matrix=pre_computed_matrix,
            apply_ports=apply_ports,
            contact_mask=self._contact_cache,
            mesh_mask=self._mesh_cache,
            port_data=self._port_data,
            dissipation_edges=self._dissipation_edges,
            physical_edges=self._physical_edges,
            contact_positions=contact_positions,
            geometry_cache=self._geometry_cache,
            force_correction=force_correction,
            momentum_port=momentum_port,
        )
        if apply_ports and self._source_path is not None:
            elapsed = self._roll_i - self.conservative_warmup_steps - 1
            phase = min(elapsed / (self.moving_source_horizon - 1), 1.0)
            impulse = self.moving_sources(self._source_path, phase)
            momentum, configuration = x_new.chunk(2, dim=-1)
            x_new = torch.cat((momentum + impulse, configuration), dim=-1)
        # Soft long-range only after warmup (graph-ML residual, not zero-time physics).
        if (
            apply_ports
            and self.soft is not None
            and self._pos_cache is not None
            and batch is not None
        ):
            pos = self._pos_cache
            knn_e, knn_far_e = self._knn_cache, self._knn_far_cache
            if self.soft_pos_delta is not None:
                q_lat = x_new[..., self.hidden_dim // 2 :]
                pos = pos + self.soft_pos_delta(q_lat)
                # Refresh kNN on evolving soft-pos every soft_knn_refresh steps.
                if (self._roll_i % self.soft_knn_refresh) == 0 or knn_e is None:
                    from torch_cluster import knn_graph

                    knn_e = knn_graph(
                        pos.float(), k=self.soft_knn, batch=batch, loop=False
                    )
                    knn_far_e = None
                    if self.soft_knn_far > self.soft_knn:
                        knn_far_e = knn_graph(
                            pos.float(),
                            k=self.soft_knn_far,
                            batch=batch,
                            loop=False,
                        )
                    self._knn_cache, self._knn_far_cache = knn_e, knn_far_e
            x_pre = x_new
            x_new = self.soft(
                x_new,
                pos,
                batch,
                self._mesh_cache,
                knn_edge_index=knn_e,
                knn_far_edge_index=knn_far_e,
            )
            # Soft residual on q → inject into p (mse_vel path; zero-init safe).
            if self.m_from_q is not None:
                half = self.hidden_dim // 2
                p = x_new[..., :half]
                q = x_new[..., half:]
                q_delta = q - x_pre[..., half:]
                p = self.m_from_q(p, q_delta)
                x_new = torch.cat([p, q], dim=-1)
        if (
            apply_ports
            and self.force_hub is not None
            and batch is not None
            and self._force_src_cache is not None
            and self._mesh_cache is not None
        ):
            x_new = self.force_hub(
                x_new, batch, self._force_src_cache, self._mesh_cache
            )
        if (
            apply_ports
            and self.force_edge_port is not None
            and self._force_edge_cache is not None
        ):
            x_new = self.force_edge_port(
                x_new, edge_index, self._force_edge_cache
            )
        if (
            apply_ports
            and self.activity_rewire is not None
            and batch is not None
            and self._mesh_cache is not None
        ):
            x_new = self.activity_rewire(x_new, batch, self._mesh_cache)
        if (
            apply_ports
            and self.contact_clique is not None
            and batch is not None
            and self._contact_cache is not None
        ):
            x_new = self.contact_clique(
                x_new, batch, self._contact_cache, self._mesh_cache
            )
        if apply_ports and self.action_reaction is not None:
            x_new = self.action_reaction(
                x_new,
                edge_index,
                self._mesh_cache,
                contact_mask=self._contact_cache,
                contact_local=self.action_reaction_contact_local,
            )
        if (
            apply_ports
            and self.mesh_hub is not None
            and batch is not None
            and self._mesh_cache is not None
        ):
            x_new = self.mesh_hub(
                x_new, batch, self._mesh_cache, self._mesh_cache
            )
        if (
            apply_ports
            and self.activity_hub is not None
            and batch is not None
            and self._mesh_cache is not None
        ):
            act = VirtualHubPort.activity_topk_mask(
                x_new,
                batch,
                self._mesh_cache,
                topk_frac=self.activity_hub_topk_frac,
            )
            x_new = self.activity_hub(x_new, batch, act, self._mesh_cache)
        return x_new
