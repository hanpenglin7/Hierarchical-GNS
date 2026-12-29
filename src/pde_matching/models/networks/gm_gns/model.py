"""
GeoMetriplecticGNS (GM-GNS v2.1): Universal Multi-Benchmark Wrapper.
Supports:
  - 2D & 3D edge geometry (disp_dim=2 or 3)
  - Undirected & partially-directed meshes
  - Warmup steps before rollout (matching Plate Deformation, Sphere Cloth, KS protocols)
  - output_mode:
      * "kinematic_rate": predict physical field s(t), derive s_dot(t) = (s(t)-s(t-1))/rate_dt
      * "state_only": predict physical field s(t) only (e.g., Plate Deformation final state)
      * "decoupled_rate": separate decoders for state and rate (ablation / legacy)
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .layers import GeoMetriplecticLayer, GeometryMetricEncoder


class GeoMetriplecticGNS(nn.Module):
    def __init__(
        self,
        input_dim: int = 15,
        prop_dim: int = 9,
        edge_dim: int = 11,
        output_dim: int = 6,
        hidden_dim: int = 80,
        disp_dim: int = 3,
        dt: float = 0.1,
        use_antisym_flux: bool = True,
        dissipation_mode: str = "metriplectic",
        use_film_geometry: bool = True,
        use_boundary_port: bool = True,
        use_elliptic_context: bool = True,
        integrator: str = "strang_metriplectic",
        elliptic_rank: int = 16,
        kinematic_rate: bool = True,
        state_only: bool = False,
        rate_dt: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.prop_dim = prop_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.state_only = state_only
        self.kinematic_rate = kinematic_rate and (not state_only)
        self.rate_dt = rate_dt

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

        self.geo_encoder = GeometryMetricEncoder(edge_dim=edge_dim, hidden_dim=hidden_dim, disp_dim=disp_dim)

        self.core = GeoMetriplecticLayer(
            hidden_dim=hidden_dim,
            dt=dt,
            use_antisym_flux=use_antisym_flux,
            dissipation_mode=dissipation_mode,
            use_film_geometry=use_film_geometry,
            use_boundary_port=use_boundary_port,
            use_elliptic_context=use_elliptic_context,
            integrator=integrator,
            elliptic_rank=elliptic_rank,
        )

        if state_only:
            self.field_dim = output_dim
            self.dec_state = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, output_dim),
            )
            self.dec_rate = None
        else:
            half_out = output_dim // 2
            self.field_dim = half_out
            self.dec_state = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, half_out),
            )
            if not self.kinematic_rate:
                self.dec_rate = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, output_dim - half_out),
                )
            else:
                self.dec_rate = None

    def prior_step(self, graph):
        h0 = self.enc_h(graph.x)
        m0 = self.enc_m(graph.x)
        prop_emb = self.enc_prop(graph.properties)
        # Across all 6 IGNS benchmarks, NodeType == 0 is interior (NORMAL/CLOTH/FLUID)
        bnd_node_mask = (graph.properties[:, 0:1] < 0.5).float()
        rev_idx = getattr(graph, "rev_idx", None)
        has_rev = getattr(graph, "has_rev", None)
        geo = self.geo_encoder(
            graph.edge_index, graph.edge_attr, graph.num_nodes, rev_idx=rev_idx, has_rev=has_rev
        )
        cache = self.core.precompute_static(geo, prop_emb)
        return (h0, m0), (prop_emb, bnd_node_mask, graph.edge_index, geo, cache)

    def one_step(self, state, prop_emb, bnd_node_mask, edge_index, geo, cache, return_diag: bool = False):
        h, m = state
        return self.core(h, m, prop_emb, bnd_node_mask, edge_index, geo, cache, return_diag=return_diag)

    def output_step(self, state):
        h, m = state
        out_state = self.dec_state(h)
        if self.state_only or self.kinematic_rate:
            return out_state
        out_rate = self.dec_rate(m)
        return torch.cat([out_state, out_rate], dim=-1)

    def rollout_general(
        self,
        graph,
        horizon: int,
        ref_state: torch.Tensor,
        out_std: torch.Tensor,
        warmup_steps: int = 0,
        final_only: bool = False,
        training: bool = False,
        use_checkpoint: bool = True,
    ) -> torch.Tensor:
        """
        Universal rollout supporting warmup_steps, state_only / kinematic_rate / decoupled_rate,
        and final_only (for static Plate Deformation).
        Expects graph.x already populated.
        """
        state, args = self.prior_step(graph)
        prop_emb, bnd_node_mask, edge_index, geo, cache = args

        ref_field = ref_state[:, : self.field_dim]
        std_field = out_std[: self.field_dim]
        prev_field = ref_field

        predictions = []
        total_steps = warmup_steps + horizon
        for step_idx in range(total_steps):
            if training and use_checkpoint:
                def step_fn(h_in, m_in):
                    return self.core(
                        h_in, m_in, prop_emb, bnd_node_mask, edge_index, geo, cache, return_diag=False
                    )
                state = checkpoint(step_fn, state[0], state[1], use_reentrant=False)
            else:
                state = self.core(
                    state[0], state[1], prop_emb, bnd_node_mask, edge_index, geo, cache, return_diag=False
                )

            if step_idx >= warmup_steps:
                if final_only:
                    if step_idx == total_steps - 1:
                        pred_field = ref_field + std_field * self.output_step(state)
                        return pred_field.unsqueeze(0)
                elif self.state_only:
                    pred_field = ref_field + std_field * self.output_step(state)
                    predictions.append(pred_field)
                elif self.kinematic_rate:
                    pred_field = ref_field + std_field * self.output_step(state)
                    pred_rate = (pred_field - prev_field) / self.rate_dt
                    prev_field = pred_field
                    predictions.append(torch.cat([pred_field, pred_rate], dim=-1))
                else:
                    predictions.append(ref_state + out_std * self.output_step(state))

        return torch.stack(predictions)

    def rollout(
        self,
        graph,
        start: int,
        horizon: int,
        mean: torch.Tensor,
        std: torch.Tensor,
        training: bool = False,
        use_checkpoint: bool = True,
        return_diagnostics: bool = False,
    ):
        """Backward-compatible Cylinder Flow API."""
        reference = graph.series[start - 1]
        inputs = (reference - mean) / std
        if training:
            inputs = inputs + 0.01 * torch.randn_like(inputs)
        graph.x = torch.cat((graph.properties, inputs), dim=1)

        state, args = self.prior_step(graph)
        prop_emb, bnd_node_mask, edge_index, geo, cache = args

        ref_field = reference[:, : self.field_dim]
        std_field = std[: self.field_dim]
        prev_field = ref_field

        predictions = []
        diags = []
        for _ in range(horizon):
            if training and use_checkpoint:
                def step_fn(h_in, m_in):
                    return self.core(
                        h_in, m_in, prop_emb, bnd_node_mask, edge_index, geo, cache, return_diag=False
                    )
                state = checkpoint(step_fn, state[0], state[1], use_reentrant=False)
            else:
                if return_diagnostics:
                    h_next, m_next, d = self.core(
                        state[0], state[1], prop_emb, bnd_node_mask, edge_index, geo, cache, return_diag=True
                    )
                    state = (h_next, m_next)
                    diags.append(d)
                else:
                    state = self.core(
                        state[0], state[1], prop_emb, bnd_node_mask, edge_index, geo, cache, return_diag=False
                    )

            if self.kinematic_rate:
                pred_field = ref_field + std_field * self.output_step(state)
                pred_rate = (pred_field - prev_field) / self.rate_dt
                prev_field = pred_field
                predictions.append(torch.cat([pred_field, pred_rate], dim=-1))
            else:
                predictions.append(reference + std * self.output_step(state))

        preds = torch.stack(predictions)
        if return_diagnostics:
            return preds, diags
        return preds
