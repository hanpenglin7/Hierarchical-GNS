"""
Physically Principled Building Blocks for GeoMetriplecticGNS (GM-GNS v2.1 — Multi-Benchmark Universal).

Generalized cleanly to support BOTH 2D & 3D meshes, BOTH undirected & partially-directed graphs
(e.g., Plate Deformation collider->mesh force edges), and arbitrary edge/node categorical schemas:
  1. Geometry-aware multiplicative metric (FiLM) encoding for disp_dim in {2, 3}.
  2. Exact interior antisymmetric conservative flux (F_ij = -F_ji) on bidirectional interior edges
     with finite-volume dual-area normalization and bounded tanh flux saturation.
  3. Zero-work gyroscopic Coriolis coupling + SPD coupled stiffness (no circulatory flutter).
  4. Thermodynamically consistent, strictly PSD, Galilean-invariant nonlinear graph-Laplacian
     viscous dissipation (nu_ij = nu_ji >= 0) with unconditionally stable semi-implicit update.
  5. Strictly boundary/source-restricted port operator acting on boundary/directed edges and
     non-interior (boundary/force/obstacle) nodes.
  6. Conservative 2-hop elliptic pressure/stress context operator.
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_reverse_edge_index(edge_index: torch.Tensor, num_nodes: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    For any graph (undirected or partially directed), return:
      - rev_idx [E]: index of reverse edge (col -> row) if present, else self index e
      - has_rev [E]: bool mask indicating whether reverse edge actually exists.
    Runs in O(E log E) once per mesh.
    """
    E = edge_index.shape[1]
    row, col = edge_index[0], edge_index[1]
    key_fwd = row.long() * num_nodes + col.long()
    key_rev = col.long() * num_nodes + row.long()
    order = torch.argsort(key_fwd)
    sorted_fwd = key_fwd[order]
    pos = torch.searchsorted(sorted_fwd, key_rev).clamp_max(max(len(sorted_fwd) - 1, 0))
    cand = order[pos]
    has_rev = (sorted_fwd[pos] == key_rev)
    self_idx = torch.arange(E, device=edge_index.device, dtype=torch.long)
    rev_idx = torch.where(has_rev, cand, self_idx)
    return rev_idx, has_rev


def scatter_add_nodes(src: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Fast GPU-friendly scatter sum along node dimension 0."""
    out = src.new_zeros((num_nodes, src.shape[-1]))
    out.index_add_(0, index, src)
    return out


class GeometryMetricEncoder(nn.Module):
    """
    Extracts scale-aware directional and symmetric geometric descriptors from mesh edges.
    Expects edge_attr = [edge_type_onehot (C_e), disp (disp_dim), dist (1)].
    """

    def __init__(self, edge_dim: int, hidden_dim: int, disp_dim: int = 3):
        super().__init__()
        self.edge_dim = edge_dim
        self.disp_dim = disp_dim
        self.cat_dim = max(edge_dim - (disp_dim + 1), 0)
        # dir: [edge_cat, unit_dir(disp_dim), disp(disp_dim), dist(1), log_dist(1), inv_dist(1)]
        dir_in = self.cat_dim + 2 * disp_dim + 3
        # sym: [sym_edge_cat, |unit_dir|(disp_dim), dist(1), log_dist(1), inv_dist(1)]
        sym_in = self.cat_dim + disp_dim + 3

        self.dir_enc = nn.Sequential(
            nn.Linear(dir_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.sym_enc = nn.Sequential(
            nn.Linear(sym_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.film_proj = nn.Linear(hidden_dim, hidden_dim * 2)
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

    def forward(
        self,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        num_nodes: int,
        rev_idx: Optional[torch.Tensor] = None,
        has_rev: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if rev_idx is None or has_rev is None:
            rev_idx, has_rev = compute_reverse_edge_index(edge_index, num_nodes)
        # PyG MessagePassing flow='source_to_target' aggregates from edge_index[0] -> edge_index[1]!
        # Note: in undirected graphs row<->col is symmetric; in directed graphs (e.g., Plate Deformation
        # collider->mesh edges), edge_index[0] is source (force) and edge_index[1] is target (mesh node)!
        src, dst = edge_index[0], edge_index[1]

        d = self.disp_dim
        disp = edge_attr[:, -(d + 1) : -1]
        dist = edge_attr[:, -1:].clamp_min(1e-6)
        unit_dir = disp / dist
        log_dist = torch.log(dist + 1e-4)
        inv_dist = 1.0 / (dist + 0.02)
        metric_weight = inv_dist / inv_dist.mean().clamp_min(1e-6)

        if self.cat_dim > 0:
            edge_cat = edge_attr[:, : self.cat_dim]
            # Interior bidirectional edges: edge_type == 0 AND has reverse edge
            is_interior = (edge_cat[:, 0] > 0.5) & has_rev
            sym_cat = torch.where(has_rev.unsqueeze(-1), 0.5 * (edge_cat + edge_cat[rev_idx]), edge_cat)
            dir_feat = torch.cat([edge_cat, unit_dir, disp, dist, log_dist, inv_dist], dim=-1)
            sym_feat = torch.cat([sym_cat, unit_dir.abs(), dist, log_dist, inv_dist], dim=-1)
        else:
            is_interior = has_rev
            dir_feat = torch.cat([unit_dir, disp, dist, log_dist, inv_dist], dim=-1)
            sym_feat = torch.cat([unit_dir.abs(), dist, log_dist, inv_dist], dim=-1)

        e_dir = self.dir_enc(dir_feat)
        e_sym = self.sym_enc(sym_feat)
        e_sym = torch.where(has_rev.unsqueeze(-1), 0.5 * (e_sym + e_sym[rev_idx]), e_sym)

        film = self.film_proj(e_dir)
        gamma_raw, beta = film.chunk(2, dim=-1)
        gamma = 1.0 + 0.5 * torch.tanh(gamma_raw)

        # In-degree of target node dst (for directed edges, messages land on dst!)
        deg = scatter_add_nodes(
            torch.ones((edge_index.shape[1], 1), device=edge_attr.device, dtype=edge_attr.dtype),
            dst,
            num_nodes,
        ).clamp_min(1.0)
        inv_deg = 1.0 / deg
        sym_norm = (inv_deg[dst] * inv_deg[src]).sqrt()

        bnd_edge_idx = (~is_interior).nonzero(as_tuple=False).squeeze(-1)

        return {
            "rev_idx": rev_idx,
            "has_rev": has_rev,
            "is_interior": is_interior,
            "interior_mask": is_interior.float().unsqueeze(-1),
            "bnd_edge_idx": bnd_edge_idx,
            "bnd_src": src[bnd_edge_idx],
            "bnd_dst": dst[bnd_edge_idx],
            "e_dir": e_dir,
            "e_dir_bnd": e_dir[bnd_edge_idx],
            "e_sym": e_sym,
            "gamma": gamma,
            "beta": beta,
            "metric_weight": metric_weight,
            "deg": deg,
            "inv_deg": inv_deg,
            "sym_norm": sym_norm,
        }


class GeoMetriplecticLayer(nn.Module):
    """
    Single autonomous step of Geometric Metriplectic Flux-Conservative Dynamics.
    Message direction follows PyG convention: src = edge_index[0] -> dst = edge_index[1]
    (exact match for both undirected meshes AND directed collider->mesh force graphs!).
    """

    def __init__(
        self,
        hidden_dim: int = 80,
        dt: float = 0.1,
        use_antisym_flux: bool = True,
        dissipation_mode: str = "metriplectic",
        use_film_geometry: bool = True,
        use_boundary_port: bool = True,
        use_elliptic_context: bool = True,
        integrator: str = "strang_metriplectic",
        elliptic_rank: int = 16,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dt = dt
        self.use_antisym_flux = use_antisym_flux
        self.dissipation_mode = dissipation_mode
        self.use_film_geometry = use_film_geometry
        self.use_boundary_port = use_boundary_port
        self.use_elliptic_context = use_elliptic_context
        self.integrator = integrator

        # 1. Reversible interior transport projections
        self.lin_h = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_m = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_flux = nn.Linear(hidden_dim, hidden_dim)
        self.gyro_A = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        nn.init.orthogonal_(self.gyro_A, gain=0.15)
        self.stiff_rank = max(hidden_dim // 4, 16)
        self.stiff_L = nn.Parameter(torch.randn(hidden_dim, self.stiff_rank) * (0.2 / (self.stiff_rank ** 0.5)))

        # 2. Conservative elliptic pressure/stress context operator
        if use_elliptic_context:
            self.pot_proj = nn.Linear(hidden_dim * 2, elliptic_rank)
            self.pot_back = nn.Linear(elliptic_rank, hidden_dim, bias=False)
            self.pot_sym_gate = nn.Linear(hidden_dim, hidden_dim)
            self.pot_global = nn.Linear(elliptic_rank, hidden_dim, bias=False)

        # 3. Strictly boundary/source-restricted port operator
        if use_boundary_port:
            self.bnd_edge_lin = nn.Linear(hidden_dim * 2, hidden_dim)
            self.bnd_edge_out = nn.Linear(hidden_dim, hidden_dim)
            self.bnd_node_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        # 4. Dissipation operator
        if dissipation_mode == "metriplectic":
            visc_mid = max(hidden_dim // 2, 32)
            self.visc_in = nn.Linear(hidden_dim, visc_mid)
            self.visc_geo = nn.Linear(hidden_dim, visc_mid, bias=False)
            self.visc_out = nn.Linear(visc_mid, hidden_dim)
            nn.init.constant_(self.visc_out.bias, -2.5)
            self.rayleigh_proj = nn.Linear(hidden_dim, hidden_dim)
            nn.init.constant_(self.rayleigh_proj.bias, -3.0)
        elif dissipation_mode == "scalar_linear":
            self.scalar_damp = nn.Parameter(torch.empty(1, hidden_dim))
            nn.init.kaiming_normal_(self.scalar_damp)

        # 5. Positive-definite inverse mass, SPD restoring stiffness, and field diffusion ratio
        self.log_inv_mass = nn.Parameter(torch.full((1, hidden_dim), 0.5413))
        self.log_stiff = nn.Parameter(torch.full((1, hidden_dim), -1.8))
        self.log_h_diff_ratio = nn.Parameter(torch.full((1, hidden_dim), -2.5))
        self.log_h_relax = nn.Parameter(torch.full((1, hidden_dim), -3.5))

    def precompute_static(self, geo: Dict[str, torch.Tensor], node_prop_emb: torch.Tensor) -> Dict[str, torch.Tensor]:
        cache = {}
        if self.use_elliptic_context:
            cache["p_weight"] = torch.sigmoid(self.pot_sym_gate(geo["e_sym"])) * geo["interior_mask"]
        if self.dissipation_mode == "metriplectic":
            cache["visc_geo_feat"] = self.visc_geo(geo["e_sym"])
            cache["alpha"] = F.softplus(self.rayleigh_proj(node_prop_emb))
        return cache

    def _compute_reversible_force(
        self,
        h: torch.Tensor,
        m: torch.Tensor,
        edge_index: torch.Tensor,
        geo: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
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
            cons_flux = torch.where(geo["has_rev"].unsqueeze(-1), 0.5 * (raw_flux - raw_flux[rev_idx]), raw_flux)
        else:
            cons_flux = raw_flux

        if self.use_boundary_port:
            cons_flux = cons_flux * geo["interior_mask"]

        div_flux = scatter_add_nodes(cons_flux, dst, num_nodes) * geo["inv_deg"]

        inv_mass = F.softplus(self.log_inv_mass)
        vel_lat = inv_mass * m
        gyro = 0.5 * (self.gyro_A - self.gyro_A.T)
        coriolis = vel_lat @ gyro

        stiff_coupled = (h @ self.stiff_L) @ self.stiff_L.T
        stiff = F.softplus(self.log_stiff) * h + stiff_coupled

        force = div_flux + coriolis - stiff
        diag = {"interior_flux": cons_flux, "div_flux_norm": div_flux.norm(dim=-1).mean().item()}
        return force, diag

    def _compute_elliptic_pressure(
        self,
        h: torch.Tensor,
        m: torch.Tensor,
        edge_index: torch.Tensor,
        geo: Dict[str, torch.Tensor],
        cache: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        num_nodes = h.shape[0]
        phi = torch.tanh(self.pot_proj(torch.cat([h, m], dim=-1)))
        for _ in range(2):
            agg = scatter_add_nodes(phi[src] * geo["sym_norm"], dst, num_nodes)
            phi = 0.5 * phi + 0.5 * agg

        dphi = self.pot_back(phi[src] - phi[dst])
        p_flux = cache["p_weight"] * dphi
        div_p = scatter_add_nodes(p_flux, dst, num_nodes) * geo["inv_deg"]

        phi_global = phi.mean(dim=0, keepdim=True)
        return div_p + 0.1 * self.pot_global(phi - phi_global)

    def _compute_boundary_port(
        self,
        h: torch.Tensor,
        m: torch.Tensor,
        node_prop_emb: torch.Tensor,
        bnd_node_mask: torch.Tensor,
        geo: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        num_nodes = h.shape[0]
        b_src, b_dst = geo["bnd_src"], geo["bnd_dst"]
        if b_src.numel() > 0:
            dh = h[b_src] - h[b_dst]
            dm = m[b_src] - m[b_dst]
            bnd_msg = self.bnd_edge_out(
                torch.tanh(self.bnd_edge_lin(torch.cat([dh, dm], dim=-1)) + geo["e_dir_bnd"])
            )
            bnd_edge_force = scatter_add_nodes(bnd_msg, b_dst, num_nodes) * geo["inv_deg"]
        else:
            bnd_edge_force = torch.zeros_like(h)

        bnd_node_force = bnd_node_mask * self.bnd_node_mlp(torch.cat([h, m, node_prop_emb], dim=-1))
        return bnd_edge_force + bnd_node_force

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
    ):
        src, dst = edge_index[0], edge_index[1]
        num_nodes = h.shape[0]
        rev_idx = geo["rev_idx"]

        f_rev, diag = self._compute_reversible_force(h, m, edge_index, geo)

        if self.use_elliptic_context:
            f_ellip = self._compute_elliptic_pressure(h, m, edge_index, geo, cache)
        else:
            f_ellip = torch.zeros_like(f_rev)

        if self.use_boundary_port:
            f_bnd = self._compute_boundary_port(h, m, node_prop_emb, bnd_node_mask, geo)
        else:
            f_bnd = torch.zeros_like(f_rev)

        total_force = f_rev + f_ellip + f_bnd
        inv_mass = F.softplus(self.log_inv_mass)

        if self.integrator == "explicit_euler":
            h_next = h + self.dt * (inv_mass * m)
            m_kick = m + self.dt * total_force
            if self.dissipation_mode == "metriplectic":
                raw_nu = F.softplus(
                    self.visc_out(F.silu(self.visc_in((m[src] - m[dst]).abs()) + cache["visc_geo_feat"]))
                ) * geo["metric_weight"]
                nu = torch.where(geo["has_rev"].unsqueeze(-1), 0.5 * (raw_nu + raw_nu[rev_idx]), raw_nu)
                nu = nu * geo["interior_mask"]
                visc_diff = scatter_add_nodes(nu * (m[dst] - m[src]), dst, num_nodes) * geo["inv_deg"]
                m_next = m_kick - self.dt * (visc_diff + cache["alpha"] * m)
            elif self.dissipation_mode == "scalar_linear":
                m_next = m_kick - self.dt * (self.scalar_damp * m)
            else:
                m_next = m_kick
        else:
            m_half = m + self.dt * total_force

            if self.dissipation_mode == "metriplectic":
                raw_nu = F.softplus(
                    self.visc_out(
                        F.silu(self.visc_in((m_half[src] - m_half[dst]).abs()) + cache["visc_geo_feat"])
                    )
                ) * geo["metric_weight"]
                nu = torch.where(geo["has_rev"].unsqueeze(-1), 0.5 * (raw_nu + raw_nu[rev_idx]), raw_nu)
                # Viscous graph-Laplacian operates strictly on bidirectional interior edges
                nu = nu * geo["interior_mask"]

                nu_m_nbr = scatter_add_nodes(nu * m_half[src], dst, num_nodes) * geo["inv_deg"]
                nu_deg = scatter_add_nodes(nu, dst, num_nodes) * geo["inv_deg"]
                alpha = cache["alpha"]

                m_next = (m_half + self.dt * nu_m_nbr) / (1.0 + self.dt * (nu_deg + alpha))

                if return_diag:
                    quad_visc = 0.5 * (nu * (m_half[dst] - m_half[src]).square()).sum().item()
                    diag["nu_min"] = nu.min().item()
                    diag["nu_mean"] = nu.mean().item()
                    diag["nu_sym_err"] = (nu - nu[rev_idx]).abs().max().item()
                    diag["visc_quadratic_form"] = quad_visc
                    diag["alpha_min"] = alpha.min().item()
                    diag["alpha_mean"] = alpha.mean().item()
            elif self.dissipation_mode == "scalar_linear":
                m_next = m_half - self.dt * (self.scalar_damp * m_half)
            else:
                m_next = m_half

            if self.dissipation_mode == "metriplectic":
                h_diff_ratio = F.softplus(self.log_h_diff_ratio)
                h_relax = F.softplus(self.log_h_relax)
                h_adv = h + self.dt * (inv_mass * m_next)
                nu_h_nbr = h_diff_ratio * (scatter_add_nodes(nu * h_adv[src], dst, num_nodes) * geo["inv_deg"])
                nu_h_deg = h_diff_ratio * nu_deg
                h_next = (h_adv + self.dt * nu_h_nbr) / (1.0 + self.dt * (nu_h_deg + h_relax))
            else:
                h_next = h + self.dt * (inv_mass * m_next)

        if return_diag:
            diag["f_rev_norm"] = f_rev.norm(dim=-1).mean().item()
            diag["f_ellip_norm"] = f_ellip.norm(dim=-1).mean().item()
            diag["f_bnd_norm"] = f_bnd.norm(dim=-1).mean().item()
            if self.use_antisym_flux:
                f_int = diag["interior_flux"]
                diag["flux_antisym_err"] = (f_int + f_int[rev_idx]).abs().max().item()
                diag["interior_net_flux_err"] = scatter_add_nodes(f_int, dst, num_nodes).sum(0).abs().max().item()
            del diag["interior_flux"]
            return h_next, m_next, diag

        return h_next, m_next
