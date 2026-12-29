"""
GeoMetriplecticGNS v3 (GM-GNS-v3) — Fast, CFL-Stable, Universal Continuum Solver.

Synthesizes all physical insights verified across the 5 IGNS benchmarks:
  1. Exact Interior Antisymmetric Conservative Flux (F_ij + F_ji == 0) with bounded tanh CFL
     and softly bounded learnable flux gain in (0, 2.5) (init 1.25 -> fast multi-hop waves
     without step-1/step-300 spectral blowup on 48-100 step rollouts).
  2. Zero-Work Gyroscopic Coriolis + SPD Coupled Stiffness (no circulatory flutter).
  3. Consistent SPD Inverse Mass M^{-1} m = inv_mass * ((1 - beta) m + beta A_sym m),
     with inv_mass in (0, 2.0) (init 1.0) and beta in (0, 0.35) (init 0.064):
     strictly SPD (eigenvalues > 0) and provides 2-hop/step symplectic wave propagation.
  4. Fast 2-Hop Conservative Elliptic + 2-Head Salient Green's Function Context:
     - 2-hop symmetric diffusion in R^16 (essential for static elliptic PDEs like Plate Deformation)
     - Node-level projection pot_back (mathematically exact, 5x faster edge scatter)
     - Zero-near-init 2-head salience-weighted global Green's pool softmax(s(phi, prop)) so
       localized high-energy sources (1 Sphere among 400 Cloth nodes, Plate punch, Cylinder)
       broadcast globally in 1 step without 1/N drowning or step-1 blowup.
  5. Scalar Isotropic Smagorinsky-Metriplectic Viscosity (nu_ij = nu_ji >= 0 from Euclidean L2
     shear ||m_j - m_i||_2) + per-channel positive Prandtl/Schmidt scaling (eta_m, eta_h),
     strictly PSD, Galilean-invariant, semi-implicit DMP-preserving, 80x lighter edge tensor.
  6. Strictly Boundary/Contact-Load Restricted Port fused into the flux scatter.
"""
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import compute_reverse_edge_index, scatter_add_nodes


class GeometryMetricEncoderV3(nn.Module):
    """Scale-aware directional and symmetric geometric encoder for 2D/3D meshes."""

    def __init__(self, edge_dim: int, hidden_dim: int, disp_dim: int = 3):
        super().__init__()
        self.edge_dim = edge_dim
        self.disp_dim = disp_dim
        self.cat_dim = max(edge_dim - (disp_dim + 1), 0)
        dir_in = self.cat_dim + 2 * disp_dim + 3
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
            "bidir_mask": has_rev.float().unsqueeze(-1),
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


class GeoMetriplecticLayerV3(nn.Module):
    """Fast, CFL-stable, universal autonomous Metriplectic-Flux continuum step."""

    def __init__(
        self,
        hidden_dim: int = 80,
        dt: float = 0.1,
        elliptic_rank: int = 16,
        use_antisym_flux: bool = True,
        dissipation_mode: str = "metriplectic",
        use_film_geometry: bool = True,
        use_boundary_port: bool = True,
        use_elliptic_context: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dt = dt
        self.elliptic_rank = elliptic_rank
        self.use_antisym_flux = use_antisym_flux
        self.dissipation_mode = dissipation_mode
        self.use_film_geometry = use_film_geometry
        self.use_boundary_port = use_boundary_port
        self.use_elliptic_context = use_elliptic_context

        # 1. Reversible interior antisymmetric flux + softly bounded flux gain in (0, 2.5), init 1.25
        self.lin_h = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_m = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_flux = nn.Linear(hidden_dim, hidden_dim)
        self.logit_flux_gain = nn.Parameter(torch.zeros(1, hidden_dim))  # 2.5 * 0.5 = 1.25

        self.gyro_A = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        nn.init.orthogonal_(self.gyro_A, gain=0.15)
        self.stiff_rank = max(hidden_dim // 4, 16)
        self.stiff_L = nn.Parameter(torch.randn(hidden_dim, self.stiff_rank) * (0.2 / (self.stiff_rank ** 0.5)))

        # 2. Fast 2-hop conservative elliptic + 2-head salient Green's function context
        if use_elliptic_context:
            self.pot_proj = nn.Linear(hidden_dim * 2, elliptic_rank)
            self.pot_sym_gate = nn.Linear(hidden_dim, elliptic_rank)  # [E, 16] symmetric conductance
            self.pot_back = nn.Linear(elliptic_rank, hidden_dim, bias=False)  # node-level projection!
            self.pot_salience = nn.Linear(elliptic_rank + hidden_dim, 2)
            self.pot_global = nn.Linear(elliptic_rank * 2, hidden_dim, bias=False)
            with torch.no_grad():
                self.pot_global.weight.mul_(0.1)

        # 3. Strictly boundary/contact-load restricted port operator (fused edge scatter)
        if use_boundary_port:
            self.bnd_edge_lin = nn.Linear(hidden_dim * 2, hidden_dim)
            self.bnd_edge_out = nn.Linear(hidden_dim, hidden_dim)
            self.bnd_node_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        # 4. Scalar Isotropic Smagorinsky-Metriplectic Viscosity (nu_ij in R_+) + per-channel scaling
        if dissipation_mode == "metriplectic":
            self.visc_geo = nn.Linear(hidden_dim, 16, bias=False)
            self.visc_in = nn.Linear(1, 16)
            self.visc_out = nn.Linear(16, 1)
            nn.init.constant_(self.visc_out.bias, -2.5)
            self.log_eta_m = nn.Parameter(torch.full((1, hidden_dim), 0.5413))  # softplus ~= 1.0
            self.log_eta_h = nn.Parameter(torch.full((1, hidden_dim), -2.5))    # matches v2.1
            self.rayleigh_proj = nn.Linear(hidden_dim, hidden_dim)
            nn.init.constant_(self.rayleigh_proj.bias, -3.0)

        # 5. Strictly SPD Consistent Inverse Mass (bounded in (0, 2.0), init = 1.0) & restoring stiffness
        self.logit_inv_mass = nn.Parameter(torch.zeros(1, hidden_dim))          # 2.0 * 0.5 = 1.0
        self.logit_mass_beta = nn.Parameter(torch.full((1, hidden_dim), -1.5))  # 0.35 * sig(-1.5) ~= 0.064
        self.log_stiff = nn.Parameter(torch.full((1, hidden_dim), -1.8))
        self.log_h_relax = nn.Parameter(torch.full((1, hidden_dim), -3.5))

    def precompute_static(self, geo: Dict[str, torch.Tensor], node_prop_emb: torch.Tensor) -> Dict[str, torch.Tensor]:
        cache = {}
        if self.use_elliptic_context:
            # Bidirectional symmetric elliptic conductance in R^16
            cache["p_weight"] = torch.sigmoid(self.pot_sym_gate(geo["e_sym"])) * geo["bidir_mask"]
        if self.dissipation_mode == "metriplectic":
            cache["visc_geo_feat"] = self.visc_geo(geo["e_sym"])
            cache["alpha"] = F.softplus(self.rayleigh_proj(node_prop_emb))
        return cache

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

        # === 1. Reversible Interior Antisymmetric Flux + Fused Boundary Edge Port ===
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
                torch.tanh(self.bnd_edge_lin(torch.cat([h[b_src] - h[b_dst], m[b_src] - m[b_dst]], dim=-1)) + geo["e_dir_bnd"])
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

        # === 2. Fast 2-Hop Conservative Elliptic + 2-Head Salient Green's Pool ===
        if self.use_elliptic_context:
            phi = torch.tanh(self.pot_proj(torch.cat([h, m], dim=-1)))  # [N, 16]
            for _ in range(2):
                agg = scatter_add_nodes(phi[src] * geo["sym_norm"], dst, num_nodes)
                phi = 0.5 * phi + 0.5 * agg
            div_phi = scatter_add_nodes(cache["p_weight"] * (phi[src] - phi[dst]), dst, num_nodes) * geo["inv_deg"]
            # Gauge-invariant 2-head salient Green's context (phi_sal - phi)
            sal_w = torch.softmax(self.pot_salience(torch.cat([phi, node_prop_emb], dim=-1)), dim=0)  # [N, 2]
            phi_s0 = sal_w[:, 0:1].T @ phi  # [1, 16]
            phi_s1 = sal_w[:, 1:2].T @ phi  # [1, 16]
            phi_rel = torch.cat([phi - phi_s0, phi - phi_s1], dim=-1)  # [N, 32]
            f_ellip = self.pot_back(div_phi) + self.pot_global(phi_rel)
        else:
            f_ellip = 0.0

        m_half = m + self.dt * (div_total + f_bnd_node + coriolis - stiff + f_ellip)

        # === 3. Scalar Smagorinsky-Metriplectic Semi-Implicit Dissipation ===
        if self.dissipation_mode == "metriplectic":
            dm_e = m_half[src] - m_half[dst]
            shear = torch.sqrt(dm_e.square().mean(dim=-1, keepdim=True) + 1e-6)  # [E, 1]
            raw_nu = F.softplus(self.visc_out(F.silu(self.visc_in(shear) + cache["visc_geo_feat"]))) * geo["metric_weight"]
            nu = 0.5 * (raw_nu + raw_nu[rev_idx]) * geo["interior_mask"]  # [E, 1], strictly symmetric >= 0

            nu_deg = scatter_add_nodes(nu, dst, num_nodes) * geo["inv_deg"]  # [N, 1]
            nu_m_nbr = scatter_add_nodes(nu * m_half[src], dst, num_nodes) * geo["inv_deg"]  # [N, d]

            eta_m = F.softplus(self.log_eta_m)
            alpha = cache["alpha"]
            m_next = (m_half + self.dt * (eta_m * nu_m_nbr)) / (1.0 + self.dt * (eta_m * nu_deg + alpha))

            # Consistent SPD Inverse Mass (strictly SPD, 2-hop/step symplectic wave speed)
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
            }
            if self.dissipation_mode == "metriplectic":
                quad_visc = 0.5 * (nu * dm_e.square()).sum().item()
                diag["nu_min"] = nu.min().item()
                diag["nu_mean"] = nu.mean().item()
                diag["nu_sym_err"] = (nu - nu[rev_idx]).abs().max().item()
                diag["visc_quadratic_form"] = quad_visc
                diag["alpha_min"] = alpha.min().item()
                diag["alpha_mean"] = alpha.mean().item()
            return h_next, m_next, diag

        return h_next, m_next
