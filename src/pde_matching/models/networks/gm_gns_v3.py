"""GM-GNS-v3 dynamics adapter for the PDEMatching prior_step/one_step/output_step API."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Batch

from .gm_gns.layers_v3 import GeoMetriplecticLayerV3, GeometryMetricEncoderV3


class GMGNSV3Model(nn.Module):
    """Wrap GeoMetriplecticGNS-v3 core so it plugs into PDEMatching like IGNS."""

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
        num_layers: int = 3,  # unused; kept for config compatibility
        **kwargs,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.edge_dim = edge_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.prop_dim = prop_dim
        self.disp_dim = disp_dim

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
        self.core = GeoMetriplecticLayerV3(
            hidden_dim=hidden_dim,
            dt=dt,
            elliptic_rank=elliptic_rank,
            use_antisym_flux=True,
            dissipation_mode="metriplectic",
            use_film_geometry=True,
            use_boundary_port=True,
            use_elliptic_context=True,
        )
        # Decode residual state in matching's unnormalize space (like IGNS output_proj).
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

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
            prop[:, 0] = (nt[:, 0] < 0.5).float()  # interior-ish
            return prop
        n = data.x.size(0)
        prop = torch.zeros(n, self.prop_dim, device=data.x.device)
        prop[:, 0] = 1.0
        return prop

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
        rev_idx = getattr(data, "rev_idx", None)
        has_rev = getattr(data, "has_rev", None)
        geo = self.geo_encoder(
            edge_index, edge_attr, x.size(0), rev_idx=rev_idx, has_rev=has_rev
        )
        cache = self.core.precompute_static(geo, prop_emb)
        state = torch.cat([h0, m0], dim=-1)
        args = (prop_emb, bnd_node_mask, edge_index, geo, cache)
        return state, args

    def one_step(
        self,
        state: torch.Tensor,
        prop_emb: torch.Tensor,
        bnd_node_mask: torch.Tensor,
        edge_index: torch.Tensor,
        geo: dict,
        cache,
        t: int,
    ) -> torch.Tensor:
        h, m = state[..., : self.hidden_dim], state[..., self.hidden_dim :]
        h2, m2 = self.core(
            h, m, prop_emb, bnd_node_mask, edge_index, geo, cache, return_diag=False
        )
        return torch.cat([h2, m2], dim=-1)

    def output_step(self, state: torch.Tensor) -> torch.Tensor:
        return self.output_proj(state)
