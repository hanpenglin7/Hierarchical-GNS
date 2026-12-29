"""
GeoMetriplecticGNS v3 (GM-GNS-v3): Fast Universal Multi-Benchmark Model.

Supports three exact decoder modes:
  - "state_only": final or trajectory state prediction (e.g., static Plate Deformation)
  - "anchored_diff": warmup-anchored field decoding + exact finite-diff rate:
        s_hat(t) = s_ref + std_s * (Dec_s(h_t) - Dec_s(h_anchor)),
        s_dot_hat(t) = (s_hat(t) - s_hat(t-1)) / rate_dt
    Eliminates post-warmup jump discontinuity while remaining strictly bounded on long-horizon rollouts.
  - "integral": symplectic-kinematic integral decoding:
        s_dot_hat(t) = std_dot * Dec_dot(h_t, m_t),
        s_hat(t) = s_hat(t-1) + rate_dt * s_dot_hat(t)
    Eliminates 1/dt^2 finite-diff noise amplification completely while preserving exact kinematic consistency.
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .layers_v3 import GeoMetriplecticLayerV3, GeometryMetricEncoderV3


class GeoMetriplecticGNSV3(nn.Module):
    def __init__(
        self,
        input_dim: int = 15,
        prop_dim: int = 9,
        edge_dim: int = 11,
        output_dim: int = 6,
        hidden_dim: int = 80,
        disp_dim: int = 3,
        dt: float = 0.1,
        visc_groups: int = 8,
        elliptic_rank: int = 16,
        use_antisym_flux: bool = True,
        dissipation_mode: str = "metriplectic",
        use_film_geometry: bool = True,
        use_boundary_port: bool = True,
        use_elliptic_context: bool = True,
        state_only: bool = False,
        kinematic_mode: str = "anchored_diff",
        rate_dt: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.prop_dim = prop_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.state_only = state_only
        self.kinematic_mode = "state_only" if state_only else kinematic_mode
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

        self.geo_encoder = GeometryMetricEncoderV3(edge_dim=edge_dim, hidden_dim=hidden_dim, disp_dim=disp_dim)

        self.core = GeoMetriplecticLayerV3(
            hidden_dim=hidden_dim,
            dt=dt,
            elliptic_rank=elliptic_rank,
            use_antisym_flux=use_antisym_flux,
            dissipation_mode=dissipation_mode,
            use_film_geometry=use_film_geometry,
            use_boundary_port=use_boundary_port,
            use_elliptic_context=use_elliptic_context,
        )

        if self.kinematic_mode == "state_only":
            self.field_dim = output_dim
            self.dec_state = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, output_dim),
            )
            self.dec_rate = None
        elif self.kinematic_mode in ("anchored_diff", "direct_kinematic"):
            self.field_dim = output_dim // 2
            self.dec_state = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.field_dim),
            )
            with torch.no_grad():
                self.dec_state[-1].weight.mul_(0.5)
                self.dec_state[-1].bias.zero_()
            self.dec_rate = None
        elif self.kinematic_mode == "integral":
            self.field_dim = output_dim // 2
            self.dec_state = None
            self.dec_rate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.field_dim),
            )
        else:
            raise ValueError(f"Unknown kinematic_mode: {kinematic_mode}")

    def prior_step(self, graph):
        h0 = self.enc_h(graph.x)
        m0 = self.enc_m(graph.x)
        prop_emb = self.enc_prop(graph.properties)
        bnd_node_mask = (graph.properties[:, 0:1] < 0.5).float()
        rev_idx = getattr(graph, "rev_idx", None)
        has_rev = getattr(graph, "has_rev", None)
        geo = self.geo_encoder(
            graph.edge_index, graph.edge_attr, graph.num_nodes, rev_idx=rev_idx, has_rev=has_rev
        )
        cache = self.core.precompute_static(geo, prop_emb)
        return (h0, m0), (prop_emb, bnd_node_mask, graph.edge_index, geo, cache)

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
        state, args = self.prior_step(graph)
        prop_emb, bnd_node_mask, edge_index, geo, cache = args

        ref_field = ref_state[:, : self.field_dim]
        std_field = out_std[: self.field_dim]
        std_rate = out_std[self.field_dim :] if not self.state_only else None
        prev_field = ref_field

        anchor_out = None
        if self.kinematic_mode == "anchored_diff" and warmup_steps == 0:
            anchor_out = self.dec_state(state[0])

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

            if self.kinematic_mode == "anchored_diff" and warmup_steps > 0 and step_idx == warmup_steps - 1:
                anchor_out = self.dec_state(state[0])

            if step_idx >= warmup_steps:
                if final_only:
                    if step_idx == total_steps - 1:
                        pred_field = ref_field + std_field * self.dec_state(state[0])
                        return pred_field.unsqueeze(0)
                elif self.kinematic_mode == "state_only":
                    pred_field = ref_field + std_field * self.dec_state(state[0])
                    predictions.append(pred_field)
                elif self.kinematic_mode == "anchored_diff":
                    pred_field = ref_field + std_field * (self.dec_state(state[0]) - anchor_out)
                    pred_rate = (pred_field - prev_field) / self.rate_dt
                    prev_field = pred_field
                    predictions.append(torch.cat([pred_field, pred_rate], dim=-1))
                elif self.kinematic_mode == "direct_kinematic":
                    pred_field = ref_field + std_field * self.dec_state(state[0])
                    pred_rate = (pred_field - prev_field) / self.rate_dt
                    prev_field = pred_field
                    predictions.append(torch.cat([pred_field, pred_rate], dim=-1))
                elif self.kinematic_mode == "integral":
                    pred_rate = std_rate * self.dec_rate(torch.cat([state[0], state[1]], dim=-1))
                    pred_field = prev_field + self.rate_dt * pred_rate
                    prev_field = pred_field
                    predictions.append(torch.cat([pred_field, pred_rate], dim=-1))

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
        std_rate = std[self.field_dim :]
        prev_field = ref_field
        anchor_out = self.dec_state(state[0]) if self.kinematic_mode == "anchored_diff" else None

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

            if self.kinematic_mode == "anchored_diff":
                pred_field = ref_field + std_field * (self.dec_state(state[0]) - anchor_out)
                pred_rate = (pred_field - prev_field) / self.rate_dt
                prev_field = pred_field
                predictions.append(torch.cat([pred_field, pred_rate], dim=-1))
            elif self.kinematic_mode == "direct_kinematic":
                pred_field = ref_field + std_field * self.dec_state(state[0])
                pred_rate = (pred_field - prev_field) / self.rate_dt
                prev_field = pred_field
                predictions.append(torch.cat([pred_field, pred_rate], dim=-1))
            elif self.kinematic_mode == "integral":
                pred_rate = std_rate * self.dec_rate(torch.cat([state[0], state[1]], dim=-1))
                pred_field = prev_field + self.rate_dt * pred_rate
                prev_field = pred_field
                predictions.append(torch.cat([pred_field, pred_rate], dim=-1))

        preds = torch.stack(predictions)
        if return_diagnostics:
            return preds, diags
        return preds
