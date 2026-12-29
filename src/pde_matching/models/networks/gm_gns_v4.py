"""GM-GNS-v4 dynamics adapter: v3 metriplectic core + graph long-range hubs."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Batch

from .gm_gns.layers_v4 import (
    ForceEdgeContactPort,
    GeoMetriplecticLayerV4,
    GlobalContextPort,
    MomentumFromPosBridge,
    SoftSpatialHierarchy,
    VirtualHubPort,
)
from .gm_gns.layers_v3 import GeometryMetricEncoderV3


class GMGNSV4Model(nn.Module):
    """GM-GNS-v3 base with soft hierarchy + virtual force/contact hubs."""

    def __init__(
        self,
        input_dim: int,
        edge_dim: int,
        output_dim: int,
        hidden_dim: int = 80,
        prop_dim: int = 6,
        disp_dim: int = 3,
        dt: float = 0.1,
        elliptic_rank: int = 16,
        n_salience_heads: int = 4,
        soft_knn: int = 8,
        soft_knn_far: int = 32,
        num_layers: int = 3,
        use_split_decode: bool = False,
        use_force_edge_port: bool = False,
        contact_prior_boost: float = 0.0,
        use_mlp_far: Optional[bool] = None,
        use_global_context: bool = False,
        # Sphere++: keep split-decode but restore soft_m / per-step hubs (were skipped for speed).
        soft_m_with_split: bool = False,
        hubs_every_step: bool = False,
        # Optional override for MomentumFromPosBridge gate bias (default: -2.0 split / -3.2 coupled).
        m_from_h_gate_bias: Optional[float] = None,
        **kwargs,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.edge_dim = edge_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.prop_dim = prop_dim
        self.disp_dim = disp_dim
        self.use_split_decode = bool(use_split_decode)
        self.use_force_edge_port = bool(use_force_edge_port)
        self.contact_prior_boost = float(contact_prior_boost)
        self.use_mlp_far = use_mlp_far
        self.use_global_context = bool(use_global_context)
        self.soft_m_with_split = bool(soft_m_with_split)
        self.hubs_every_step = bool(hubs_every_step)
        self.m_from_h_gate_bias = m_from_h_gate_bias

        self.enc_h = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.enc_m = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.enc_prop = nn.Sequential(
            nn.Linear(prop_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.geo_encoder = GeometryMetricEncoderV3(
            edge_dim=edge_dim, hidden_dim=hidden_dim, disp_dim=disp_dim
        )
        self.core = GeoMetriplecticLayerV4(
            hidden_dim=hidden_dim,
            dt=dt,
            elliptic_rank=elliptic_rank,
            n_salience_heads=n_salience_heads,
            use_antisym_flux=True,
            dissipation_mode="metriplectic",
            use_film_geometry=True,
            use_boundary_port=True,
            use_elliptic_context=True,
        )
        self.soft_h = SoftSpatialHierarchy(
            hidden_dim, k=soft_knn, k_far=soft_knn_far, use_mlp_far=use_mlp_far
        )
        self.soft_m = SoftSpatialHierarchy(
            hidden_dim, k=soft_knn, k_far=soft_knn_far, use_mlp_far=use_mlp_far
        )
        # Sphere+/Wave (split-decode): open m←h a bit; Plate keeps near-identity.
        if self.m_from_h_gate_bias is not None:
            m_gate = float(self.m_from_h_gate_bias)
        else:
            m_gate = -2.0 if self.use_split_decode else -3.2
        self.m_from_h = MomentumFromPosBridge(hidden_dim, gate_bias_init=m_gate)
        self.force_edge_port = ForceEdgeContactPort(hidden_dim)
        self.force_hub = VirtualHubPort(hidden_dim)
        self.contact_hub = VirtualHubPort(hidden_dim)
        self.global_ctx = (
            GlobalContextPort(hidden_dim) if self.use_global_context else None
        )
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        # Only build when enabled — keeps Plate ckpt loadable (no extra keys).
        self.dec_pos = None
        self.dec_vel = None
        self.dec_extra = None
        if self.use_split_decode:
            d = max(int(disp_dim), 1)
            self.dec_pos = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, d),
            )
            self.dec_vel = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, d),
            )
            extra = max(int(output_dim) - 2 * d, 0)
            self.dec_extra = nn.Linear(hidden_dim * 2, extra) if extra > 0 else None

    def _properties(self, data: Batch) -> torch.Tensor:
        if hasattr(data, "properties") and data.properties is not None:
            prop = data.properties
            if prop.dim() == 1:
                prop = prop.unsqueeze(-1)
            if prop.size(-1) == self.prop_dim:
                return prop.float()
            if prop.size(-1) > self.prop_dim:
                return prop[:, : self.prop_dim].float()
            pad = torch.zeros(
                prop.size(0), self.prop_dim - prop.size(-1), device=prop.device, dtype=prop.dtype
            )
            return torch.cat([prop.float(), pad], dim=-1)
        if hasattr(data, "node_type") and data.node_type is not None:
            nt = data.node_type.view(-1, 1).float()
            prop = torch.zeros(nt.size(0), self.prop_dim, device=nt.device)
            prop[:, 0] = (nt[:, 0] < 0.5).float()
            return prop
        n = data.x.size(0)
        prop = torch.zeros(n, self.prop_dim, device=data.x.device)
        prop[:, 0] = 1.0
        return prop

    def _force_src_mask(self, x: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        """Heuristic force/obstacle sources: boundary flag or large force channels in x."""
        bnd = prop[:, 0] < 0.5
        # Plate often stores force magnitude in trailing channels of x; use energy cue.
        force_energy = x[:, -min(3, x.size(-1)) :].abs().sum(dim=-1)
        thr = force_energy.mean() + force_energy.std().clamp_min(1e-6)
        hot = force_energy > thr
        return bnd | hot

    def prior_step(
        self, data: Batch, t: int, t_span: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple]:
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        prop = self._properties(data)
        h0 = self.enc_h(x)
        m0 = self.enc_m(x)
        prop_emb = self.enc_prop(prop)
        bnd_node_mask = (prop[:, 0:1] < 0.5).float()
        mesh_mask = ~bnd_node_mask.view(-1).bool()
        force_src = self._force_src_mask(x, prop)
        # Contact sinks ≈ mesh nodes adjacent to force sources via existing edges
        src_e, dst_e = edge_index[0], edge_index[1]
        force_edge = force_src[src_e] | force_src[dst_e]
        contact = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
        if bool(force_src.any()):
            touch = force_src[src_e] | force_src[dst_e]
            contact[src_e[touch]] = True
            contact[dst_e[touch]] = True
            contact = contact & mesh_mask

        rev_idx = getattr(data, "rev_idx", None)
        has_rev = getattr(data, "has_rev", None)
        geo = self.geo_encoder(
            edge_index, edge_attr, x.size(0), rev_idx=rev_idx, has_rev=has_rev
        )
        cache = self.core.precompute_static(geo, prop_emb)
        pos = getattr(data, "pos", None)
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        cache["batch_idx"] = batch
        cache["contact_prior_boost"] = self.contact_prior_boost

        # Soft dual-scale kNN fixed for this sample (cached; no per-step rebuild).
        knn_ei = None
        knn_far = None
        if pos is not None:
            from torch_cluster import knn_graph

            knn_ei = knn_graph(pos.float(), k=self.soft_h.k, batch=batch, loop=False)
            if self.soft_h.k_far > self.soft_h.k:
                knn_far = knn_graph(
                    pos.float(), k=self.soft_h.k_far, batch=batch, loop=False
                )

        # Initial hub injection (zero-near-init; safe warm start)
        h0 = self.force_hub(h0, batch, force_src, mesh_mask)
        h0 = self.contact_hub(h0, batch, contact, mesh_mask)

        state = torch.cat([h0, m0], dim=-1)
        args = (
            prop_emb,
            bnd_node_mask,
            edge_index,
            geo,
            cache,
            pos,
            batch,
            mesh_mask,
            force_src,
            contact,
            force_edge,
            knn_ei,
            knn_far,
        )
        return state, args

    def one_step(
        self,
        state: torch.Tensor,
        prop_emb: torch.Tensor,
        bnd_node_mask: torch.Tensor,
        edge_index: torch.Tensor,
        geo: dict,
        cache,
        pos,
        batch,
        mesh_mask,
        force_src,
        contact,
        force_edge,
        knn_ei,
        knn_far,
        t: int,
    ) -> torch.Tensor:
        h, m = state[..., : self.hidden_dim], state[..., self.hidden_dim :]
        cflag = contact.float().unsqueeze(-1) if contact is not None else None
        h2, m2 = self.core(
            h,
            m,
            prop_emb,
            bnd_node_mask,
            edge_index,
            geo,
            cache,
            return_diag=False,
            contact_flag=cflag,
        )
        # Force-edge contact port (optional; disable if it destabilizes Plate)
        if self.use_force_edge_port:
            h2 = self.force_edge_port(h2, edge_index, force_edge)
        # Dual-scale soft hierarchy (near + far residual).
        # Sphere+/Wave (split-decode): soft only on h — skip soft_m (~2× knn cost);
        # momentum gets vel via dec_vel + m←h bridge.
        h_pre = h2
        h2 = self.soft_h(
            h2, pos, batch, mesh_mask, knn_edge_index=knn_ei, knn_far_edge_index=knn_far
        )
        apply_soft_m = (not self.use_split_decode) or self.soft_m_with_split
        if apply_soft_m:
            m2 = self.soft_m(
                m2, pos, batch, mesh_mask, knn_edge_index=knn_ei, knn_far_edge_index=knn_far
            )
        # Position soft residual → momentum (targets Sphere/Wave mse_vel)
        m2 = self.m_from_h(m2, h2 - h_pre)
        # Hubs every step on Plate; Sphere+ skipped for speed — Sphere++ can force on.
        apply_hubs = (not self.use_split_decode) or self.hubs_every_step
        if apply_hubs:
            h2 = self.force_hub(h2, batch, force_src, mesh_mask)
            h2 = self.contact_hub(h2, batch, contact, mesh_mask)
        if self.global_ctx is not None:
            h2 = self.global_ctx(h2, batch, mesh_mask)
        return torch.cat([h2, m2], dim=-1)

    def output_step(self, state: torch.Tensor) -> torch.Tensor:
        if not self.use_split_decode:
            return self.output_proj(state)
        h, m = state[..., : self.hidden_dim], state[..., self.hidden_dim :]
        pos = self.dec_pos(h)
        vel = self.dec_vel(m)
        parts = [pos, vel]
        if self.dec_extra is not None:
            parts.append(self.dec_extra(state))
        out = torch.cat(parts, dim=-1)
        if out.size(-1) < self.output_dim:
            pad = out.new_zeros(out.size(0), self.output_dim - out.size(-1))
            out = torch.cat([out, pad], dim=-1)
        elif out.size(-1) > self.output_dim:
            out = out[..., : self.output_dim]
        return out
