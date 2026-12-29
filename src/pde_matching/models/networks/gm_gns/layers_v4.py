"""
GM-GNS-v4 layers: GeoMetriplecticGNS-v3 + graph-ML long-range modules.

Innovations (kept metriplectic-compatible, zero-near-init where possible):
  1. Adaptive K-head salient Green's pool (property+momentum routing).
  2. Soft spatial hierarchy residual (kNN over mesh; no edge_index rewrite).
  3. Contact/force virtual-hub ports (pool → broadcast) fused after the core step.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers_v3 import GeometryMetricEncoderV3, GeoMetriplecticLayerV3
from .layers import scatter_add_nodes


class SoftSpatialHierarchy(nn.Module):
    """Dual-scale soft kNN residual (near + far). Does not rewrite mesh topology.

    Near kNN ≈ local multigrid fine layer; far kNN shortens graph diameter
    (same role as coarse MP in MS-MGN / BSMS, but as a soft residual).
    Uses torch_cluster.knn_graph (O(Nk)), not dense cdist.
    """

    def __init__(
        self,
        hidden_dim: int,
        k: int = 8,
        k_far: int = 32,
        use_mlp_far: Optional[bool] = None,
        use_activity_bias: bool = False,
        activity_bias_scale: float = 1.0,
    ):
        super().__init__()
        self.k = max(int(k), 2)
        self.k_far = max(int(k_far), self.k)
        # Prefer high-||p|| sources in soft softmax (own; not ORC/FPS).
        self.use_activity_bias = bool(use_activity_bias)
        self.activity_bias_scale = float(activity_bias_scale)
        self.val_near = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.val_far = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.eye_(self.val_near.weight)
        nn.init.eye_(self.val_far.weight)
        self.val_near.weight.data.mul_(0.05)
        # Wider far neighborhood → stronger far residual (Wave/Sphere need more than Plate).
        if self.k_far >= 48:
            far_scale = 0.10
        elif self.k_far >= 16:
            far_scale = 0.08
        else:
            far_scale = 0.05
        self.val_far.weight.data.mul_(far_scale)
        self.gate_near = nn.Parameter(torch.tensor(-2.0))  # sigmoid ~ 0.12
        # Wider far: open gate more (far64≈0.31; far32≈0.27; far16≈0.20; else≈0.12).
        if self.k_far >= 64:
            gate_far0 = -0.8
        elif self.k_far >= 32:
            gate_far0 = -1.0
        elif self.k_far >= 16:
            gate_far0 = -1.4
        else:
            gate_far0 = -2.0
        self.gate_far = nn.Parameter(torch.tensor(gate_far0))
        # Learnable inverse-temperature for distance softmax (PH soft residual).
        # softplus(raw)+0.5 keeps >0.5; init ~1.0.
        self.raw_dist_temp = nn.Parameter(torch.tensor(0.0))
        # FB SoftLongRange-style zero-init MLP on far kNN.
        # Default on when k_far≥48; Plate-stronger can force via use_mlp_far=True.
        self.use_mlp_far = (self.k_far >= 48) if use_mlp_far is None else bool(use_mlp_far)
        if self.use_mlp_far:
            self.mlp_far = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            last = self.mlp_far[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            # Near-only (Sphere2 far==k): keep FB-style closed gate (−4).
            # Dual-scale far≥16: slightly opener so DiffLR can move MLP sooner.
            mlp_gate0 = -4.0 if self.k_far <= self.k else -2.5
            self.gate_mlp_far = nn.Parameter(torch.tensor(mlp_gate0))
        else:
            self.mlp_far = None
            self.gate_mlp_far = None

    def _soft_agg(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        mesh: torch.Tensor,
        knn_edge_index: torch.Tensor,
        val: nn.Module,
    ) -> torch.Tensor:
        src, dst = knn_edge_index[0], knn_edge_index[1]
        keep = mesh[src] & mesh[dst]
        if not bool(keep.any()):
            return torch.zeros_like(h)
        src, dst = src[keep], dst[keep]
        dist = (pos[src].float() - pos[dst].float()).norm(dim=-1).clamp_min(1e-4)
        from torch_geometric.utils import softmax as pyg_softmax

        inv_t = torch.nn.functional.softplus(self.raw_dist_temp) + 0.5
        logits = -dist * inv_t
        if self.use_activity_bias:
            half = h.size(-1) // 2
            act = h[src, :half].float().norm(dim=-1)
            logits = logits + self.activity_bias_scale * act
        w = pyg_softmax(logits, dst).unsqueeze(-1)
        msg = w * val(h[src])
        out = scatter_add_nodes(msg, dst, h.size(0))
        return out * mesh.unsqueeze(-1).to(h.dtype)

    def forward(
        self,
        h: torch.Tensor,
        pos: Optional[torch.Tensor],
        batch: Optional[torch.Tensor],
        mesh_mask: Optional[torch.Tensor],
        knn_edge_index: Optional[torch.Tensor] = None,
        knn_far_edge_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pos is None or batch is None or mesh_mask is None:
            return h
        if pos.size(0) != h.size(0):
            return h
        mesh = mesh_mask.view(-1).bool()
        if not bool(mesh.any()):
            return h

        from torch_cluster import knn_graph

        if knn_edge_index is None:
            knn_edge_index = knn_graph(pos.float(), k=self.k, batch=batch, loop=False)

        # Near-only mode (k_far<=k): one scatter = linear near + optional MLP.
        # Dual-scale mode (k_far>k): near scatter + far scatter.
        if self.k_far <= self.k:
            src, dst = knn_edge_index[0], knn_edge_index[1]
            keep = mesh[src] & mesh[dst]
            if not bool(keep.any()):
                return h
            src, dst = src[keep], dst[keep]
            dist = (pos[src].float() - pos[dst].float()).norm(dim=-1).clamp_min(1e-4)
            from torch_geometric.utils import softmax as pyg_softmax

            inv_t = torch.nn.functional.softplus(self.raw_dist_temp) + 0.5
            logits = -dist * inv_t
            if self.use_activity_bias:
                half = h.size(-1) // 2
                act = h[src, :half].float().norm(dim=-1)
                logits = logits + self.activity_bias_scale * act
            w = pyg_softmax(logits, dst).unsqueeze(-1)
            feat = self.val_near(h[src])
            if self.use_mlp_far and self.mlp_far is not None and self.gate_mlp_far is not None:
                feat = feat + (
                    torch.sigmoid(self.gate_mlp_far) / torch.sigmoid(self.gate_near).clamp_min(1e-3)
                ) * self.mlp_far(h[src])
            near = scatter_add_nodes(w * feat, dst, h.size(0)) * mesh.unsqueeze(-1).to(
                h.dtype
            )
            return h + torch.sigmoid(self.gate_near) * near

        near = self._soft_agg(h, pos, mesh, knn_edge_index, self.val_near)
        out = h + torch.sigmoid(self.gate_near) * near

        if knn_far_edge_index is None:
            knn_far_edge_index = knn_graph(
                pos.float(), k=self.k_far, batch=batch, loop=False
            )
        # One far scatter: linear far + optional MLP (avoid second knn aggregate).
        src, dst = knn_far_edge_index[0], knn_far_edge_index[1]
        keep = mesh[src] & mesh[dst]
        far = torch.zeros_like(h)
        if bool(keep.any()):
            src, dst = src[keep], dst[keep]
            dist = (pos[src].float() - pos[dst].float()).norm(dim=-1).clamp_min(1e-4)
            from torch_geometric.utils import softmax as pyg_softmax

            inv_t = torch.nn.functional.softplus(self.raw_dist_temp) + 0.5
            logits = -dist * inv_t
            if self.use_activity_bias:
                half = h.size(-1) // 2
                act = h[src, :half].float().norm(dim=-1)
                logits = logits + self.activity_bias_scale * act
            w = pyg_softmax(logits, dst).unsqueeze(-1)
            feat = self.val_far(h[src])
            if self.use_mlp_far and self.mlp_far is not None and self.gate_mlp_far is not None:
                feat = feat + torch.sigmoid(self.gate_mlp_far) * self.mlp_far(h[src])
            far = scatter_add_nodes(w * feat, dst, h.size(0)) * mesh.unsqueeze(-1).to(
                h.dtype
            )
        return out + torch.sigmoid(self.gate_far) * far


class MomentumFromPosBridge(nn.Module):
    """Zero-init bridge: inject soft position residual into momentum (helps mse_vel)."""

    def __init__(self, hidden_dim: int, gate_bias_init: float = -3.2):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.proj.weight)
        # Default ~0.039; Sphere+ (split-decode) opens to ~0.12 so mse_vel can move.
        self.gate = nn.Parameter(torch.tensor(float(gate_bias_init)))

    def forward(self, m: torch.Tensor, h_delta: torch.Tensor) -> torch.Tensor:
        return m + torch.sigmoid(self.gate) * self.proj(h_delta)


class ForceEdgeContactPort(nn.Module):
    """Residual MP only on force/contact edges (FB force-edge principle); zero-init last.

    Closed sigmoid gate. Default bias +5 ≈ open so warmstarts from ungated ForceEdge
    keep their residual; from-scratch can pass gate_bias_init=-3 to start quiet.
    Optional pair MLP mirrors FB force_pair path without rewriting mesh GraphConv.
    """

    def __init__(self, hidden_dim: int, gate_bias_init: float = 5.0):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.flux_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        for seq in (self.edge_mlp, self.flux_mlp, self.pair_mlp):
            last = seq[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_bias_init)))

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        force_edge_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if force_edge_mask is None or not bool(force_edge_mask.any()):
            return h
        src, dst = edge_index[0], edge_index[1]
        s = src[force_edge_mask]
        d = dst[force_edge_mask]
        msg = self.edge_mlp(torch.cat([h[s] - h[d], h[s] + h[d]], dim=-1))
        raw = self.flux_mlp(h[s] - h[d])
        pair = self.pair_mlp(torch.cat([h[s], h[d]], dim=-1))
        out = torch.zeros_like(h)
        out.index_add_(0, d, msg + 0.5 * raw + pair)
        out.index_add_(0, s, -0.5 * raw)
        deg = torch.zeros(h.size(0), 1, device=h.device, dtype=h.dtype)
        ones = torch.ones(s.numel(), 1, device=h.device, dtype=h.dtype)
        deg.index_add_(0, d, ones)
        deg.index_add_(0, s, ones)
        scale = torch.sigmoid(self.gate)
        return h + scale * out / deg.clamp_min(1.0)


class GlobalContextPort(nn.Module):
    """Graph-level mesh pool → broadcast (elliptic under-reach residual; zero-init)."""

    def __init__(self, hidden_dim: int, gate_bias_init: float = -3.5):
        super().__init__()
        self.pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        last = self.pool[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_bias_init)))  # sigmoid ~ 0.03

    def forward(
        self,
        h: torch.Tensor,
        batch: Optional[torch.Tensor],
        mesh_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if batch is None or mesh_mask is None:
            return h
        mesh = mesh_mask.view(-1).bool()
        if not bool(mesh.any()):
            return h
        num_g = int(batch.max().item()) + 1
        hub = torch.zeros(num_g, h.size(-1), device=h.device, dtype=h.dtype)
        counts = torch.zeros(num_g, 1, device=h.device, dtype=h.dtype)
        hub.index_add_(0, batch[mesh], self.pool(h[mesh]))
        counts.index_add_(
            0, batch[mesh], torch.ones(int(mesh.sum()), 1, device=h.device, dtype=h.dtype)
        )
        hub = hub / counts.clamp_min(1.0)
        return h + torch.sigmoid(self.gate) * hub[batch] * mesh.unsqueeze(-1).to(h.dtype)


class UpstreamContextPort(nn.Module):
    """Pool inflow nodes and write a zero-init summary onto upstream sinks."""

    def __init__(self, hidden_dim: int, gate_bias_init: float = -3.5):
        super().__init__()
        self.pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        last = self.pool[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_bias_init)))

    def forward(
        self,
        h: torch.Tensor,
        batch: Optional[torch.Tensor],
        src_mask: Optional[torch.Tensor],
        sink_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if batch is None or src_mask is None or sink_mask is None:
            return h
        src = src_mask.view(-1).bool()
        sink = sink_mask.view(-1).bool()
        if not bool(src.any()) or not bool(sink.any()):
            return h
        num_g = int(batch.max().item()) + 1
        hub = torch.zeros(num_g, h.size(-1), device=h.device, dtype=h.dtype)
        counts = torch.zeros(num_g, 1, device=h.device, dtype=h.dtype)
        hub.index_add_(0, batch[src], self.pool(h[src]))
        counts.index_add_(
            0, batch[src], torch.ones(int(src.sum()), 1, device=h.device, dtype=h.dtype)
        )
        hub = hub / counts.clamp_min(1.0)
        return h + torch.sigmoid(self.gate) * hub[batch] * sink.unsqueeze(-1).to(h.dtype)


class VirtualHubPort(nn.Module):
    """Pool selected source nodes and broadcast to mesh sinks (per graph)."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.broadcast = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.eye_(self.broadcast.weight)
        self.broadcast.weight.data.mul_(0.08)
        self.gate = nn.Parameter(torch.tensor(-1.5))  # sigmoid ~ 0.18

    @staticmethod
    def activity_topk_mask(
        h: torch.Tensor,
        batch: torch.Tensor,
        mesh_mask: torch.Tensor,
        topk_frac: float = 0.1,
        min_k: int = 8,
    ) -> torch.Tensor:
        """Own activity gate: per-graph top-k mesh nodes by ||p|| (latent half).

        Inspired by 'allocate coarse capacity where dynamics are active' — not
        FPS/ORC/AMG; no external architecture copied.
        """
        mesh = mesh_mask.view(-1).bool()
        half = h.size(-1) // 2
        score = h[:, :half].float().norm(dim=-1)
        score = score.masked_fill(~mesh, -1.0)
        out = torch.zeros_like(mesh)
        num_g = int(batch.max().item()) + 1
        frac = float(topk_frac)
        frac = min(max(frac, 0.02), 0.5)
        for g in range(num_g):
            idx = (batch == g) & mesh
            n = int(idx.sum().item())
            if n <= 0:
                continue
            k = max(int(min_k), int(round(frac * n)))
            k = min(k, n)
            local = score[idx]
            # topk on local scores; map back to global indices
            vals, _ = torch.topk(local, k)
            thr = vals[-1]
            chosen = idx & (score >= thr - 1e-12)
            # if ties exceed k, keep arbitrary subset via cumulative
            if int(chosen.sum().item()) > k:
                gidx = torch.nonzero(chosen, as_tuple=False).view(-1)
                gidx = gidx[score[gidx].argsort(descending=True)[:k]]
                chosen = torch.zeros_like(mesh)
                chosen[gidx] = True
            out = out | chosen
        return out

    def forward(
        self,
        h: torch.Tensor,
        batch: Optional[torch.Tensor],
        src_mask: Optional[torch.Tensor],
        sink_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if batch is None or src_mask is None or sink_mask is None:
            return h
        src = src_mask.view(-1).bool()
        sink = sink_mask.view(-1).bool()
        if not bool(src.any()) or not bool(sink.any()):
            return h
        num_g = int(batch.max().item()) + 1
        hub = torch.zeros(num_g, h.size(-1), device=h.device, dtype=h.dtype)
        counts = torch.zeros(num_g, 1, device=h.device, dtype=h.dtype)
        hub.index_add_(0, batch[src], self.pool(h[src]))
        counts.index_add_(0, batch[src], torch.ones(src.sum(), 1, device=h.device, dtype=h.dtype))
        hub = hub / counts.clamp_min(1.0)
        scale = torch.sigmoid(self.gate)
        delta = self.broadcast(hub[batch])
        return h + scale * delta * sink.unsqueeze(-1).to(h.dtype)


class GeoMetriplecticLayerV4(GeoMetriplecticLayerV3):
    """v3 metriplectic step + adaptive K-head Green pool."""

    def __init__(
        self,
        hidden_dim: int = 80,
        dt: float = 0.1,
        elliptic_rank: int = 16,
        n_salience_heads: int = 4,
        use_antisym_flux: bool = True,
        dissipation_mode: str = "metriplectic",
        use_film_geometry: bool = True,
        use_boundary_port: bool = True,
        use_elliptic_context: bool = True,
    ):
        super().__init__(
            hidden_dim=hidden_dim,
            dt=dt,
            elliptic_rank=elliptic_rank,
            use_antisym_flux=use_antisym_flux,
            dissipation_mode=dissipation_mode,
            use_film_geometry=use_film_geometry,
            use_boundary_port=use_boundary_port,
            use_elliptic_context=use_elliptic_context,
        )
        self.n_salience_heads = max(int(n_salience_heads), 2)
        if use_elliptic_context:
            # K-head adaptive routing; +1 channel = contact/force flag (ForceBridge GM lever).
            self.pot_salience = nn.Linear(
                elliptic_rank + hidden_dim * 2 + 1, self.n_salience_heads
            )
            self.pot_global = nn.Linear(elliptic_rank * self.n_salience_heads, hidden_dim, bias=False)
            with torch.no_grad():
                self.pot_global.weight.mul_(0.1)

    def forward(
        self,
        h: torch.Tensor,
        m: torch.Tensor,
        node_prop_emb: torch.Tensor,
        bnd_node_mask: torch.Tensor,
        edge_index: torch.Tensor,
        geo: Dict[str, torch.Tensor],
        cache: Dict[str, torch.Tensor],
        return_diag: bool = False,
        contact_flag: Optional[torch.Tensor] = None,
    ):
        src, dst = edge_index[0], edge_index[1]
        num_nodes = h.shape[0]
        rev_idx = geo["rev_idx"]

        h_proj = self.lin_h(h)
        m_proj = self.lin_m(m)
        dh = h_proj[src] - h_proj[dst]
        hm = 0.5 * (h_proj[src] + h_proj[dst])
        dm = m_proj[src] - m_proj[dst]

        if self.use_film_geometry:
            edge_input = geo["gamma"] * dh + geo["beta"] * hm + geo["e_dir"] + 0.5 * dm
        else:
            edge_input = dh + geo["e_dir"] + 0.5 * dm

        raw_flux = self.lin_flux(torch.tanh(edge_input))
        if self.use_antisym_flux:
            cons_flux = 0.5 * (raw_flux - raw_flux[rev_idx]) * geo["interior_mask"]
        else:
            cons_flux = raw_flux * geo["interior_mask"]

        flux_gain = 2.5 * torch.sigmoid(self.logit_flux_gain)

        if self.use_boundary_port and geo["bnd_src"].numel() > 0:
            b_src, b_dst = geo["bnd_src"], geo["bnd_dst"]
            bnd_msg = self.bnd_edge_out(
                torch.tanh(
                    self.bnd_edge_lin(torch.cat([h[b_src] - h[b_dst], m[b_src] - m[b_dst]], dim=-1))
                    + geo["e_dir_bnd"]
                )
            )
            edge_total = cons_flux.index_add(0, geo["bnd_edge_idx"], bnd_msg)
            div_total = scatter_add_nodes(edge_total, dst, num_nodes) * (geo["inv_deg"] * flux_gain)
        else:
            div_total = scatter_add_nodes(cons_flux, dst, num_nodes) * (geo["inv_deg"] * flux_gain)

        if self.use_boundary_port:
            f_bnd_node = bnd_node_mask * self.bnd_node_mlp(torch.cat([h, m, node_prop_emb], dim=-1))
        else:
            f_bnd_node = 0.0

        inv_mass = 2.0 * torch.sigmoid(self.logit_inv_mass)
        vel_lat = inv_mass * m
        gyro = 0.5 * (self.gyro_A - self.gyro_A.T)
        coriolis = vel_lat @ gyro
        stiff = F.softplus(self.log_stiff) * h + (h @ self.stiff_L) @ self.stiff_L.T

        if self.use_elliptic_context:
            phi = torch.tanh(self.pot_proj(torch.cat([h, m], dim=-1)))
            # Keep 2-hop (v3 default). 3-hop + hard contact prior destabilized Plate.
            for _ in range(2):
                agg = scatter_add_nodes(phi[src] * geo["sym_norm"], dst, num_nodes)
                phi = 0.5 * phi + 0.5 * agg
            div_phi = scatter_add_nodes(cache["p_weight"] * (phi[src] - phi[dst]), dst, num_nodes) * geo[
                "inv_deg"
            ]
            # Adaptive K-head salience: route on (phi, prop, |m|, contact)
            if contact_flag is None:
                cflag = bnd_node_mask.view(-1, 1).to(phi.dtype)
            else:
                cflag = contact_flag.view(-1, 1).to(phi.dtype)
            sal_in = torch.cat([phi, node_prop_emb, m.abs(), cflag], dim=-1)
            logits = self.pot_salience(sal_in)
            # Contact prior scale: 6.0 blew GM Plate (ep0 loss~71). Default soft; 0 disables.
            boost = float(cache.get("contact_prior_boost", 1.5))
            if boost != 0.0:
                logits = logits + boost * cflag.expand_as(logits)
            batch_idx = cache.get("batch_idx")
            if batch_idx is None:
                sal_w = torch.softmax(logits, dim=0)  # [N, K]
            else:
                from torch_geometric.utils import softmax as pyg_softmax

                cols = [
                    pyg_softmax(logits[:, k], batch_idx) for k in range(logits.size(-1))
                ]
                sal_w = torch.stack(cols, dim=-1)
            # relative Green context vs each head centroid
            phi_heads = sal_w.transpose(0, 1) @ phi  # [K, R]
            phi_rel = phi.unsqueeze(1) - phi_heads.unsqueeze(0)  # [N, K, R]
            phi_rel = phi_rel.reshape(num_nodes, -1)  # [N, K*R]
            f_ellip = self.pot_back(div_phi) + self.pot_global(phi_rel)
        else:
            f_ellip = 0.0

        m_half = m + self.dt * (div_total + f_bnd_node + coriolis - stiff + f_ellip)

        if self.dissipation_mode == "metriplectic":
            dm_e = m_half[src] - m_half[dst]
            shear = torch.sqrt(dm_e.square().mean(dim=-1, keepdim=True) + 1e-6)
            raw_nu = F.softplus(self.visc_out(F.silu(self.visc_in(shear) + cache["visc_geo_feat"]))) * geo[
                "metric_weight"
            ]
            nu = 0.5 * (raw_nu + raw_nu[rev_idx]) * geo["interior_mask"]

            nu_deg = scatter_add_nodes(nu, dst, num_nodes) * geo["inv_deg"]
            nu_m_nbr = scatter_add_nodes(nu * m_half[src], dst, num_nodes) * geo["inv_deg"]

            eta_m = F.softplus(self.log_eta_m)
            alpha = cache["alpha"]
            m_next = (m_half + self.dt * (eta_m * nu_m_nbr)) / (1.0 + self.dt * (eta_m * nu_deg + alpha))

            beta_m = 0.35 * torch.sigmoid(self.logit_mass_beta)
            m_nbr_sym = scatter_add_nodes(geo["sym_norm"] * m_next[src], dst, num_nodes)
            v_next = inv_mass * ((1.0 - beta_m) * m_next + beta_m * m_nbr_sym)

            h_adv = h + self.dt * v_next
            eta_h = F.softplus(self.log_eta_h)
            h_relax = F.softplus(self.log_h_relax)
            nu_h_nbr = scatter_add_nodes(nu * h_adv[src], dst, num_nodes) * geo["inv_deg"]
            h_next = (h_adv + self.dt * (eta_h * nu_h_nbr)) / (1.0 + self.dt * (eta_h * nu_deg + h_relax))
        else:
            m_next = m_half
            beta_m = 0.35 * torch.sigmoid(self.logit_mass_beta)
            m_nbr_sym = scatter_add_nodes(geo["sym_norm"] * m_next[src], dst, num_nodes)
            v_next = inv_mass * ((1.0 - beta_m) * m_next + beta_m * m_nbr_sym)
            h_next = h + self.dt * v_next

        if return_diag:
            diag = {
                "flux_antisym_err": (cons_flux + cons_flux[rev_idx]).abs().max().item(),
                "interior_net_flux_err": scatter_add_nodes(cons_flux, dst, num_nodes).sum(0).abs().max().item(),
                "n_salience_heads": float(self.n_salience_heads),
            }
            if self.dissipation_mode == "metriplectic":
                diag["nu_min"] = nu.min().item()
                diag["nu_mean"] = nu.mean().item()
            return h_next, m_next, diag

        return h_next, m_next


class ActivityRewirePort(nn.Module):
    """Activity star: top-k ||p|| mesh nodes ↔ soft activity hub (per graph).

    Physical read: high-momentum region gets a temporary communication hub —
    denser information where dynamics are active (not a blind clique).
    Vectorized scatter; zero-init last ⇒ identity at start.
    """

    def __init__(self, hidden_dim: int, topk_frac: float = 0.1, gate_bias_init: float = -3.0):
        super().__init__()
        self.topk_frac = float(topk_frac)
        self.hub_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        last = self.hub_mlp[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_bias_init)))

    def forward(
        self,
        h: torch.Tensor,
        batch: Optional[torch.Tensor],
        mesh_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if batch is None or mesh_mask is None or not bool(mesh_mask.any()):
            return h
        half = h.size(-1) // 2
        p_norm = h[:, :half].norm(dim=-1)
        # Soft weights: mesh nodes with high ||p|| dominate the hub.
        score = p_norm.masked_fill(~mesh_mask, -1e9)
        # Per-graph softmax over mesh scores (activity routing).
        w = torch.zeros_like(score)
        n_graphs = int(batch.max().item()) + 1
        for b in range(n_graphs):
            m = batch == b
            if not bool(m.any()):
                continue
            s = score[m]
            # Keep only top-k mass; others get -inf before softmax.
            k = max(2, int(math.ceil(self.topk_frac * float(m.sum().item()))))
            k = min(k, int(m.sum().item()), 32)
            if s.numel() >= k:
                thr = torch.topk(s, k=k, largest=True).values[-1]
                s = s.masked_fill(s < thr, -1e9)
            w[m] = torch.softmax(s, dim=0)
        # Hub = Σ w_i h_i ; broadcast back to all mesh nodes in graph.
        hub = scatter_add_nodes(w.unsqueeze(-1) * h, batch, n_graphs)  # [B, H]
        hub = self.hub_mlp(hub)
        delta = hub[batch] * mesh_mask.unsqueeze(-1).to(h.dtype)
        return h + torch.sigmoid(self.gate) * delta


class FlowAlignEdgePort(nn.Module):
    """Flow-aligned edge residual (FLARE *diagnose* only — not FLARE rewiring).

    Physical read: strengthen residual messages on mesh edges whose direction
    aligns with local latent momentum (wake/streamwise transport). Zero-init
    last layer + closed gate ⇒ identity at warmstart.
    """

    def __init__(self, hidden_dim: int, gate_bias_init: float = -3.0):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        last = self.edge_mlp[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_bias_init)))

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        pos: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if pos is None or edge_index.numel() == 0:
            return h
        src, dst = edge_index
        half = h.size(-1) // 2
        # Latent momentum half as flow proxy; edge direction from mesh pos.
        flow = h[:, :half]
        d = pos[dst] - pos[src]
        d_dim = min(d.size(-1), flow.size(-1))
        d = d[:, :d_dim]
        flow_e = flow[src, :d_dim]
        d_n = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        f_n = flow_e.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        align = ((flow_e / f_n) * (d / d_n)).sum(dim=-1).clamp_min(0.0)
        msg = self.edge_mlp(torch.cat((h[src], h[dst]), dim=-1)) * align.unsqueeze(-1)
        agg = scatter_add_nodes(msg, dst, h.size(0))
        return h + torch.sigmoid(self.gate) * agg


class ContactCliquePort(nn.Module):
    """Contact-region hub: nodes touching force/obstacle share a residual hub.

    Physical read: contact patch communicates as one mechanical interface —
    not dumped into geometry V(q) or external u_ext.
    Softmax over contact nodes → hub → broadcast back to contact (+ optional mesh).
    Zero-init last ⇒ identity at start.
    """

    def __init__(
        self,
        hidden_dim: int,
        gate_bias_init: float = -3.0,
        broadcast_to_mesh: bool = True,
    ):
        super().__init__()
        self.broadcast_to_mesh = bool(broadcast_to_mesh)
        self.hub_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        last = self.hub_mlp[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_bias_init)))

    def forward(
        self,
        h: torch.Tensor,
        batch: Optional[torch.Tensor],
        contact_mask: Optional[torch.Tensor],
        mesh_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if batch is None or contact_mask is None or not bool(contact_mask.any()):
            return h
        score = torch.zeros(h.size(0), device=h.device, dtype=h.dtype)
        # Uniform over contact nodes (interface equality); -inf elsewhere.
        score = score.masked_fill(~contact_mask, -1e9)
        score = score.masked_fill(contact_mask, 0.0)
        w = torch.zeros_like(score)
        n_graphs = int(batch.max().item()) + 1
        for b in range(n_graphs):
            m = batch == b
            if not bool((m & contact_mask).any()):
                continue
            s = score[m].clone()
            # numerical: contact entries 0, non-contact -1e9
            w[m] = torch.softmax(s, dim=0)
        hub = scatter_add_nodes(w.unsqueeze(-1) * h, batch, n_graphs)
        hub = self.hub_mlp(hub)
        if self.broadcast_to_mesh and mesh_mask is not None:
            recv = mesh_mask
        else:
            recv = contact_mask
        delta = hub[batch] * recv.unsqueeze(-1).to(h.dtype)
        return h + torch.sigmoid(self.gate) * delta


class ActionReactionImpulsePort(nn.Module):
    """Mesh-edge equal-opposite residual impulse (action–reaction).

    Physical read: internal elastic exchange conserves linear momentum by
    applying ±msg on the two endpoints — separate from V(q), R, and u_ext.

    Lit diagnosis only (MomentumGNN spirit): unconstrained node accel drifts
    momentum; we map that to an antisym edge residual. Do NOT copy their
    stretch/bend impulse decoder or layer-by-layer integrator.
    Zero-init last ⇒ identity at start.
    """

    def __init__(self, hidden_dim: int, gate_bias_init: float = -3.0):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        last = self.edge_mlp[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_bias_init)))

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        mesh_mask: Optional[torch.Tensor] = None,
        contact_mask: Optional[torch.Tensor] = None,
        contact_local: bool = False,
    ) -> torch.Tensor:
        if edge_index is None or edge_index.numel() == 0:
            return h
        src, dst = edge_index[0], edge_index[1]
        keep = torch.ones(src.size(0), dtype=torch.bool, device=h.device)
        if mesh_mask is not None:
            keep = keep & mesh_mask[src] & mesh_mask[dst]
        # Local contact knife: only edges incident to the contact patch
        # (not whole-mesh broadcast / not full-mesh AR).
        if contact_local and contact_mask is not None:
            keep = keep & (contact_mask[src] | contact_mask[dst])
        if not bool(keep.any()):
            return h
        src, dst = src[keep], dst[keep]
        msg = self.edge_mlp(torch.cat([h[src], h[dst] - h[src]], dim=-1))
        # Equal-opposite: +msg at dst, −msg at src → net momentum ~0 in feature space.
        delta = scatter_add_nodes(msg, dst, h.size(0)) - scatter_add_nodes(
            msg, src, h.size(0)
        )
        if mesh_mask is not None:
            delta = delta * mesh_mask.unsqueeze(-1).to(h.dtype)
        if contact_local and contact_mask is not None:
            # Confine residual to contact patch + 1-ring receivers already in keep;
            # zero elsewhere so non-contact cloth isn't rewritten.
            recv = contact_mask.clone()
            recv[src] = True
            recv[dst] = True
            delta = delta * recv.unsqueeze(-1).to(h.dtype)
        return h + torch.sigmoid(self.gate) * delta


__all__ = [
    "GeometryMetricEncoderV3",
    "GeoMetriplecticLayerV4",
    "SoftSpatialHierarchy",
    "VirtualHubPort",
    "GlobalContextPort",
    "MomentumFromPosBridge",
    "ForceEdgeContactPort",
    "ActivityRewirePort",
    "FlowAlignEdgePort",
    "ContactCliquePort",
    "ActionReactionImpulsePort",
]
