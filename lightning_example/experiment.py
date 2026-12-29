import pytorch_lightning as pl
import torch
from pde_matching.data.state import StateKey
from pde_matching.data.trajectory import DataTrajectory
from pde_matching.data.trajectory_projection import project_forward_difference
from pde_matching.envs import Env
from pde_matching.envs.cylinder_flow.cylinder_flow import CylinderFlowEnv
from pde_matching.models.networks.physical_ports import prescribed_state_channels
from pde_matching.utils.metrics import TrajectoryMetrics
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import Tensor
from torch.optim import Optimizer
from torch_geometric.data.data import BaseData


class Experiment(pl.LightningModule):
    def __init__(self, config: DictConfig, model: torch.nn.Module) -> None:
        super(Experiment, self).__init__()
        self.save_hyperparameters(config)

        self.model = model
        
        # Curriculum training
        self.is_curriculum = self.hparams.get("curriculum_training", {}).get("enabled", False)
        if self.is_curriculum:
            max_epochs = self.hparams.epochs
            end_epoch = self.hparams.curriculum_training.get("end_epoch", max_epochs // 3)
            min_T = self.hparams.curriculum_training.get("start_timestep", 3)
            step_size = self.hparams.curriculum_training.get("step_size", 1)
            curriculum_Ts = torch.arange(
                min_T, self.hparams.dataset["window_size"] + 1, step=step_size
            ).long().tolist()
            curriculum_Ts += [self.hparams.dataset["window_size"]]

            repeated_curriculum = []
            for i in range(len(curriculum_Ts)):
                tmp_arr = [curriculum_Ts[i]] * (end_epoch // len(curriculum_Ts) + 1)
                repeated_curriculum.extend(tmp_arr)

            curriculum_Ts = repeated_curriculum
            self.curriculum_Ts = curriculum_Ts + [
                self.hparams.dataset["window_size"]
            ] * (max_epochs - len(curriculum_Ts))

    def configure_optimizers(self):
        mult = float(self.hparams.get("new_param_lr_mult", 1.0) or 1.0)
        rate_mult = float(self.hparams.get("rate_proj_lr_mult", 1.0) or 1.0)
        p_mult = float(self.hparams.get("p_path_lr_mult", 1.0) or 1.0)
        enc_mult = float(self.hparams.get("enc_lr_mult", 1.0) or 1.0)
        q_mult = float(self.hparams.get("q_path_lr_mult", 1.0) or 1.0)
        markers = (
            "force_mlp",
            "force_pair_mlp",
            "hub_broadcast",
            "contact_broadcast",
            "feedback_broadcast",
            "edge_refine",
            "step_edge_refine",
            "step_mesh_edge_refine",
            "step_node_refine",
            "pot_proj",
            "pot_back",
            "pot_salience",
            "pot_global",
            "gm_bnd_edge",
            "gm_antisym_flux",
            "bridge_mlp",
            "bridge_gate",
            "force_attn",
            "external",
            "force_cascade",
            "obs_star",
            "geo_embed",
            "geo_inject",
            "geo_gate",
            "bistride",
            "clique_mlp",
            "inland_mlp",
            "clique_gate",
            "inland_gate",
            "retype_mlp",
            "retype_gate",
            "retype_force_gate",
            # GM-GNS-v4 long-range / velocity path (DiffLR when new_param_lr_mult!=1)
            "soft_h",
            "soft_m",
            "force_hub",
            "contact_hub",
            "m_from_h",
            "m_from_q",
            "val_near",
            "val_far",
            "gate_near",
            "gate_far",
            "mlp_far",
            "gate_mlp_far",
            "raw_dist_temp",
            "soft_lr",
            "soft.",  # PH SoftSpatialHierarchy (module name `soft.*`)
            "soft_pos_delta",
            "force_hub.",
            "mesh_hub",
            "activity_hub",
            "force_edge_port",
            "edge_mlp",
            "flux_mlp",
            "pair_mlp",
            # PH ForceAware msgs (FB principle inside ∇H)
            "force_mlp",
            "force_pair_mlp",
            "mesh_gate",
            "force_gate",
            # Structural PH: state-coupled R + activity rewire
            "state_R",
            "U_mlp",
            "raw_diag",
            "raw_lr",
            "activity_rewire",
            "flow_align",
            "contact_clique",
            "strain_mlp",
            "raw_strain",
            "geo_potential",
            "dec_pos",
            "dec_vel",
            "dec_extra",
            "global_ctx",
            "upstream_ctx",
            # PH-v1.1 ports (igns_ph_ports)
            "viscous",
            "geo_damp",
            "geo_potential",
            "u_ext",
            "u_contact",
            "r_geo_ablation",
            "raw_gate",
            # residual readout heads
            "residual_refiner",
            "modal_residual_refiner",
            # IGNS edge dissipation ports (zero-init; DiffLR when new_param_lr_mult!=1)
            "edge_interconnection",
            "edge_potential",
        )
        base_lr = float(self.hparams.lr)
        if mult != 1.0 or rate_mult != 1.0 or p_mult != 1.0 or enc_mult != 1.0 or q_mult != 1.0:
            base, special, rate, ppath, enc, qpath = [], [], [], [], [], []
            seen = set()
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                pid = id(param)
                if pid in seen:
                    continue
                seen.add(pid)
                if enc_mult != 1.0 and "input_proj" in name:
                    enc.append(param)
                elif q_mult != 1.0 and "gradient_q" in name:
                    qpath.append(param)
                elif p_mult != 1.0 and "gradient_p" in name:
                    ppath.append(param)
                elif rate_mult != 1.0 and "output_proj_p" in name:
                    rate.append(param)
                elif mult != 1.0 and any(m in name for m in markers):
                    special.append(param)
                else:
                    base.append(param)
            groups = [{"params": base, "lr": base_lr}]
            if special:
                groups.append({"params": special, "lr": base_lr * mult})
            if rate:
                groups.append({"params": rate, "lr": base_lr * rate_mult})
            if ppath:
                groups.append({"params": ppath, "lr": base_lr * p_mult})
            if qpath:
                groups.append({"params": qpath, "lr": base_lr * q_mult})
            if enc:
                groups.append({"params": enc, "lr": base_lr * enc_mult})
            print(
                f"DiffLR: base={len(base)} @{base_lr:g}; "
                f"new={len(special)} @{base_lr * mult:g} (x{mult:g}); "
                f"rate={len(rate)} @{base_lr * rate_mult:g} (x{rate_mult:g}); "
                f"p={len(ppath)} @{base_lr * p_mult:g} (x{p_mult:g}); "
                f"q={len(qpath)} @{base_lr * q_mult:g} (x{q_mult:g}); "
                f"enc={len(enc)} @{base_lr * enc_mult:g} (x{enc_mult:g})"
            )
            optimizer = torch.optim.Adam(groups)
        else:
            params = self.model.parameters()
            optimizer: Optimizer = instantiate(self.hparams.optimizer, params=params)
        if self.hparams.scheduler is not None:
            scheduler = instantiate(self.hparams.scheduler, optimizer=optimizer)
            return [optimizer], [scheduler]
        else:
            return [optimizer]

    def forward(self, batch: DataTrajectory, env: Env, rollout: bool = False) -> Tensor:
        if rollout:
            return self.rollout(batch, env)
        else:
            return self.execute(batch, env)

    def execute(self, batch: DataTrajectory, env: Env) -> Tensor:
        return self.model(
            batch,
            mask=self._output_mask(batch),
            dt=env.dt,
        )

    def rollout(self, batch: DataTrajectory, env: Env) -> Tensor:
        predictions, _ = env.rollout(
            self.model,
            batch,
            mask=self._output_mask(batch),
            is_train=self.training,
        )
        return predictions

    def training_step(self, batch: BaseData, batch_idx: int):
        targets = self._batch_to_data_trajectory(batch)
        inputs = targets.clone()
        T = len(targets) if not self.is_curriculum else self.curriculum_Ts[self.current_epoch]

        predictions = self(
            inputs[:T], self.trainer.datamodule.train_data, self.hparams.rollout_train
        )

        outputs = self.model.loss(
            predictions[: T - 1], targets[1:T], mask=self._loss_mask(targets[1:T])
        )

        self.log(
            "train/loss",
            outputs["loss"],
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=self.hparams.batch_size,
        )

        train_metrics = {
            "train/mse_pos": outputs["mse_pos"],
            "train/mse_vel": outputs["mse_vel"],
        }
        loss = outputs["loss"]
        boundary_weight = self.hparams.get("prescribed_boundary_weight", 0.0)
        if boundary_weight:
            schema = self.hparams.prescribed_boundary_schema
            boundary_loss = self._prescribed_boundary_loss(predictions[: T - 1], inputs, schema)
            train_metrics["train/prescribed_boundary_loss"] = boundary_loss
            loss = loss + boundary_weight * boundary_loss
        momentum_weight = self.hparams.get("cylinder_momentum_weight", 0.0)
        if momentum_weight:
            momentum = self._cylinder_momentum_loss(predictions[: T - 1], inputs)
            train_metrics["train/cylinder_momentum_mse"] = momentum
            loss = loss + momentum_weight * momentum
        div_weight = self.hparams.get("cylinder_div_weight", 0.0)
        if div_weight:
            div_mse = self._cylinder_div_loss(predictions[: T - 1], inputs)
            train_metrics["train/cylinder_div_mse"] = div_mse
            loss = loss + div_weight * div_mse
        coarse_weight = self.hparams.get("cylinder_coarse_mass_weight", 0.0)
        if coarse_weight or self.hparams.get("cylinder_coarse_mass_probe", False):
            if not isinstance(self.trainer.datamodule.train_data, CylinderFlowEnv):
                raise ValueError("Coarse mass is defined on Cylinder meshes")
            velocity_source = predictions if coarse_weight else predictions.detach()
            coarse, flux = self._cylinder_coarse_mass(velocity_source[: T - 1], inputs)
            train_metrics["train/coarse_mass_mse"] = coarse
            train_metrics["train/net_flux_mse"] = flux
            if coarse_weight:
                loss = loss + coarse_weight * (coarse + flux)
        upstream_weight = float(self.hparams.get("cylinder_upstream_weight", 0.0) or 0.0)
        if upstream_weight:
            upstream = self._cylinder_upstream_loss(predictions[: T - 1], targets[1:T])
            train_metrics["train/cylinder_upstream_mse"] = upstream
            loss = loss + upstream_weight * upstream
        edgedelta_weight = float(self.hparams.get("cylinder_edgedelta_weight", 0.0) or 0.0)
        if edgedelta_weight:
            edgedelta = self._cylinder_edgedelta_loss(predictions[: T - 1], targets[1:T])
            train_metrics["train/cylinder_edgedelta_mse"] = edgedelta
            loss = loss + edgedelta_weight * edgedelta
        midvel_weight = float(self.hparams.get("cylinder_midvel_weight", 0.0) or 0.0)
        if midvel_weight:
            midvel = self._cylinder_midvel_loss(predictions[: T - 1], targets[1:T])
            train_metrics["train/cylinder_midvel_mse"] = midvel
            loss = loss + midvel_weight * midvel
        laterate_weight = float(self.hparams.get("cylinder_laterate_weight", 0.0) or 0.0)
        if laterate_weight:
            laterate = self._cylinder_laterate_loss(predictions[: T - 1], targets[1:T])
            train_metrics["train/cylinder_laterate_mse"] = laterate
            loss = loss + laterate_weight * laterate
        tailrate_weight = float(self.hparams.get("cylinder_tailrate_weight", 0.0) or 0.0)
        if tailrate_weight:
            tailrate = self._cylinder_tailrate_loss(predictions[: T - 1], targets[1:T])
            train_metrics["train/cylinder_tailrate_mse"] = tailrate
            loss = loss + tailrate_weight * tailrate
        inlet_weight = float(self.hparams.get("cylinder_inlet_weight", 0.0) or 0.0)
        if inlet_weight:
            inlet = self._cylinder_inlet_loss(predictions[: T - 1], targets[1:T])
            train_metrics["train/cylinder_inlet_mse"] = inlet
            loss = loss + inlet_weight * inlet
        nearobs_weight = float(self.hparams.get("cylinder_nearobs_weight", 0.0) or 0.0)
        if nearobs_weight:
            nearobs = self._cylinder_nearobs_loss(predictions[: T - 1], targets[1:T])
            train_metrics["train/cylinder_nearobs_mse"] = nearobs
            loss = loss + nearobs_weight * nearobs
        local_mode = self.hparams.get("local_rollout_mode", None)
        if local_mode is not None and batch_idx % 2 == 0:
            local = self._local_rollout_loss(inputs[:T], targets[:T], batch_idx, local_mode)
            if local is not None:
                train_metrics["train/local_rollout_mse"] = local
                loss = loss + self.hparams.get("local_rollout_weight", 0.4) * local

        # Compute the commulative and nth mse
        cum_mse = TrajectoryMetrics.cummulative_mse(outputs["mse_sample_wise"])

        step = self.hparams.val_per_steps
        cum_t = [t for t in range(step, T, step)] + [T - 1]
        for t in cum_t:
            train_metrics[f"train/cum_mse_{t:02d}"] = cum_mse[t - 1]

            nth_mse = TrajectoryMetrics.nth_mse(outputs["mse_sample_wise"], t - 1)
            train_metrics[f"train/nth_mse_{t:02d}"] = nth_mse

        self.log_dict(
            train_metrics,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=self.hparams.batch_size,
        )
        return loss

    def _prescribed_boundary_loss(self, predictions, initial, schema):
        if (StateKey.STATE not in initial.input_keys or StateKey.PROPERTIES not in initial.input_keys
                or list(initial.output_keys) != [StateKey.STATE, StateKey.STATE_DOT]):
            raise ValueError("Boundary loss requires initial state and properties and a state-pair output")
        mask = prescribed_state_channels(initial.u_properties[0], schema)
        state, derivative = initial.split(predictions)
        error = (state - initial.u[0]).square() + derivative.square()
        return error.masked_fill(~mask, 0).sum() / (mask.sum() * len(predictions)).clamp_min(1)

    def _cylinder_momentum_loss(self, predictions, initial):
        from pde_matching.data.mesh_momentum import cylinder_momentum_mse

        env = self.trainer.datamodule.train_data
        if not isinstance(env, CylinderFlowEnv) or predictions.size(-1) != 6:
            raise ValueError("Momentum loss requires Cylinder velocity, pressure and their rates")
        state, derivative = initial.split(predictions)
        role = initial.state_list[0].properties[:, :9].argmax(-1)
        viscosity = self.hparams.get("cylinder_momentum_viscosity", 0.001)
        offset = 0
        values = []
        for mesh in initial.data_list[0].to_data_list():
            nodes = slice(offset, offset + mesh.num_nodes)
            values.append(cylinder_momentum_mse(state[:, nodes], derivative[:, nodes], mesh.pos,
                                                mesh.cells, mesh.edge_index, role[nodes],
                                                env.dt / env.generator_dt, viscosity))
            offset += mesh.num_nodes
        return torch.stack(values).mean()

    def _cylinder_div_loss(self, predictions, initial):
        from pde_matching.data.mesh_divergence import weak_divergence_mse

        if not isinstance(self.trainer.datamodule.train_data, CylinderFlowEnv) or predictions.size(-1) != 6:
            raise ValueError("Div loss requires Cylinder velocity/pressure state pairs")
        state, derivative = initial.split(predictions)
        role = initial.state_list[0].properties[:, :9].argmax(-1)
        fields = torch.cat((state[..., :2], derivative[..., :2]), dim=0)
        offset = 0
        values = []
        for mesh in initial.data_list[0].to_data_list():
            nodes = slice(offset, offset + mesh.num_nodes)
            values.append(weak_divergence_mse(fields[:, nodes], mesh.pos, mesh.cells, role[nodes]))
            offset += mesh.num_nodes
        return torch.stack(values).mean()

    def _cylinder_coarse_mass(self, predictions, initial):
        from pde_matching.data.coarse_mass import coarse_mass_mse, coarse_mass_rows

        if predictions.size(-1) != 6:
            raise ValueError("Coarse mass requires Cylinder velocity and pressure state pairs")
        velocity = predictions[..., :2]
        offset = 0
        terms = []
        for mesh in initial.data_list[0].to_data_list():
            nodes = slice(offset, offset + mesh.num_nodes)
            rows = coarse_mass_rows(mesh.pos, mesh.cells.long())
            terms.append(torch.stack(coarse_mass_mse(velocity[:, nodes], rows)))
            offset += mesh.num_nodes
        return torch.stack(terms).mean(dim=0).unbind()

    def _cylinder_upstream_loss(self, predictions, truth):
        if not isinstance(self.trainer.datamodule.train_data, CylinderFlowEnv) or predictions.size(-1) != 6:
            raise ValueError("Upstream loss requires Cylinder state-pair outputs")
        role = truth.state_list[0].properties[:, :9].argmax(-1)
        scored = (role == 0) | (role == 5)
        wall = role == 6
        err = (predictions - truth.state_vector).square()[..., [0, 1, 3, 4]].sum(-1)
        values = []
        for t, mesh in enumerate(truth.data_list):
            pos = mesh.pos
            wall_x = pos[wall, 0].mean() if bool(wall.any()) else pos[:, 0].median()
            up = scored & (pos[:, 0] <= wall_x)
            if bool(up.any()):
                values.append(err[t, up].mean())
        if not values:
            return err.new_zeros(())
        return torch.stack(values).mean()

    def _cylinder_edgedelta_loss(self, predictions, truth):
        if not isinstance(self.trainer.datamodule.train_data, CylinderFlowEnv) or predictions.size(-1) != 6:
            raise ValueError("Edge-delta loss requires Cylinder state-pair outputs")
        role = truth.state_list[0].properties[:, :9].argmax(-1)
        scored = (role == 0) | (role == 5)
        gt = truth.state_vector
        values = []
        if predictions.ndim != 3 or gt.ndim != 3:
            raise ValueError(
                f"Edge-delta expects (T,N,C); got pred={tuple(predictions.shape)} gt={tuple(gt.shape)}"
            )
        for t, mesh in enumerate(truth.data_list):
            src, dst = mesh.edge_index
            both = scored[src] & scored[dst]
            if not bool(both.any()):
                continue
            pred_t = predictions[t]
            gt_t = gt[t]
            dlt = (
                pred_t[src[both]]
                - pred_t[dst[both]]
                - (gt_t[src[both]] - gt_t[dst[both]])
            ).square()[..., [0, 1, 3, 4]].sum(-1)
            values.append(dlt.mean())
        if not values:
            return predictions.new_zeros(())
        return torch.stack(values).mean()

    def _cylinder_midvel_loss(self, predictions, truth):
        from collections import deque

        if not isinstance(self.trainer.datamodule.train_data, CylinderFlowEnv) or predictions.size(-1) != 6:
            raise ValueError("Mid-vel loss requires Cylinder state-pair outputs")
        role = truth.state_list[0].properties[:, :9].argmax(-1)
        scored = (role == 0) | (role == 5)
        src = role == 4
        mesh0 = truth.data_list[0]
        n = int(mesh0.num_nodes)
        adj = [[] for _ in range(n)]
        edge_index = mesh0.edge_index.detach().cpu()
        for a, b in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            adj[a].append(b)
            adj[b].append(a)
        dist = torch.full((n,), 10**6, dtype=torch.int64)
        q = deque()
        for i in src.nonzero(as_tuple=False).view(-1).tolist():
            dist[i] = 0
            q.append(i)
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] > dist[u] + 1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        mid = scored & (dist.to(scored.device) > 2) & (dist.to(scored.device) <= 8)
        if not bool(mid.any()):
            return predictions.new_zeros(())
        gt = truth.state_vector
        if predictions.ndim != 3 or gt.ndim != 3:
            raise ValueError(
                f"Mid-vel expects (T,N,C); got pred={tuple(predictions.shape)} gt={tuple(gt.shape)}"
            )
        err = (predictions - gt).square()[..., [3, 4]].sum(-1)
        return err[:, mid].mean()

    def _cylinder_laterate_loss(self, predictions, truth):
        if not isinstance(self.trainer.datamodule.train_data, CylinderFlowEnv) or predictions.size(-1) != 6:
            raise ValueError("Later-rate loss requires Cylinder state-pair outputs")
        role = truth.state_list[0].properties[:, :9].argmax(-1)
        scored = (role == 0) | (role == 5)
        gt = truth.state_vector
        if predictions.ndim != 3 or gt.ndim != 3:
            raise ValueError(
                f"Later-rate expects (T,N,C); got pred={tuple(predictions.shape)} gt={tuple(gt.shape)}"
            )
        if predictions.size(0) < 2 or not bool(scored.any()):
            return predictions.new_zeros(())
        err = (predictions[1:] - gt[1:]).square()[..., [3, 4]].sum(-1)
        return err[:, scored].mean()

    def _cylinder_tailrate_loss(self, predictions, truth):
        from collections import deque

        if not isinstance(self.trainer.datamodule.train_data, CylinderFlowEnv) or predictions.size(-1) != 6:
            raise ValueError("Tail-rate loss requires Cylinder state-pair outputs")
        role = truth.state_list[0].properties[:, :9].argmax(-1)
        scored = (role == 0) | (role == 5)
        src = role == 4
        mesh0 = truth.data_list[0]
        n = int(mesh0.num_nodes)
        adj = [[] for _ in range(n)]
        edge_index = mesh0.edge_index.detach().cpu()
        for a, b in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            adj[a].append(b)
            adj[b].append(a)
        dist = torch.full((n,), 10**6, dtype=torch.int64)
        q = deque()
        for i in src.nonzero(as_tuple=False).view(-1).tolist():
            dist[i] = 0
            q.append(i)
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] > dist[u] + 1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        far = scored & (dist.to(scored.device) > 2)
        gt = truth.state_vector
        if predictions.ndim != 3 or gt.ndim != 3:
            raise ValueError(
                f"Tail-rate expects (T,N,C); got pred={tuple(predictions.shape)} gt={tuple(gt.shape)}"
            )
        if predictions.size(0) < 2 or not bool(far.any()):
            return predictions.new_zeros(())
        err = (predictions[1:] - gt[1:]).square()[..., [3, 4]].sum(-1)
        amp = gt[1:][..., [3, 4]].norm(dim=-1)
        values = []
        far_ids = far.nonzero(as_tuple=False).view(-1)
        k = max(int(0.1 * int(far_ids.numel())), 1)
        for t in range(err.size(0)):
            top = torch.topk(amp[t, far_ids], k).indices
            values.append(err[t, far_ids[top]].mean())
        return torch.stack(values).mean()

    def _cylinder_inlet_loss(self, predictions, truth):
        from collections import deque

        if not isinstance(self.trainer.datamodule.train_data, CylinderFlowEnv) or predictions.size(-1) != 6:
            raise ValueError("Inlet-rate loss requires Cylinder state-pair outputs")
        role = truth.state_list[0].properties[:, :9].argmax(-1)
        scored = (role == 0) | (role == 5)
        src = role == 4
        mesh0 = truth.data_list[0]
        n = int(mesh0.num_nodes)
        adj = [[] for _ in range(n)]
        edge_index = mesh0.edge_index.detach().cpu()
        for a, b in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            adj[a].append(b)
            adj[b].append(a)
        dist = torch.full((n,), 10**6, dtype=torch.int64)
        q = deque()
        for i in src.nonzero(as_tuple=False).view(-1).tolist():
            dist[i] = 0
            q.append(i)
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] > dist[u] + 1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        far = scored & (dist.to(scored.device) > 2)
        gt = truth.state_vector
        if predictions.ndim != 3 or gt.ndim != 3:
            raise ValueError(
                f"Inlet-rate expects (T,N,C); got pred={tuple(predictions.shape)} gt={tuple(gt.shape)}"
            )
        if predictions.size(0) < 2 or not bool(far.any()):
            return predictions.new_zeros(())
        pos = mesh0.pos.to(scored.device)
        obst = role == 1
        cx = pos[obst, 0].mean() if bool(obst.any()) else pos[:, 0].mean()
        far_ids = far.nonzero(as_tuple=False).view(-1)
        inlet_score = cx - pos[far_ids, 0]
        k = max(int(0.25 * int(far_ids.numel())), 1)
        top = torch.topk(inlet_score, k).indices
        mask = far_ids[top]
        err = (predictions[1:] - gt[1:]).square()[..., [3, 4]].sum(-1)
        return err[:, mask].mean()

    def _cylinder_nearobs_loss(self, predictions, truth):
        from collections import deque

        if not isinstance(self.trainer.datamodule.train_data, CylinderFlowEnv) or predictions.size(-1) != 6:
            raise ValueError("Near-cylinder rate loss requires Cylinder state-pair outputs")
        role = truth.state_list[0].properties[:, :9].argmax(-1)
        scored = (role == 0) | (role == 5)
        src = role == 4
        mesh0 = truth.data_list[0]
        n = int(mesh0.num_nodes)
        adj = [[] for _ in range(n)]
        edge_index = mesh0.edge_index.detach().cpu()
        for a, b in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            adj[a].append(b)
            adj[b].append(a)

        def hops(src_mask):
            dist = torch.full((n,), 10**6, dtype=torch.int64)
            q = deque()
            for i in src_mask.nonzero(as_tuple=False).view(-1).tolist():
                dist[i] = 0
                q.append(i)
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if dist[v] > dist[u] + 1:
                        dist[v] = dist[u] + 1
                        q.append(v)
            return dist

        dist = hops(src)
        far = scored & (dist.to(scored.device) > 2)
        gt = truth.state_vector
        if predictions.ndim != 3 or gt.ndim != 3:
            raise ValueError(
                f"Near-cylinder rate expects (T,N,C); got pred={tuple(predictions.shape)} gt={tuple(gt.shape)}"
            )
        if predictions.size(0) < 2 or not bool(far.any()):
            return predictions.new_zeros(())
        pos = mesh0.pos.to(scored.device)
        wall = role == 6
        xy = pos[:, :2]
        xmin, xmax = xy[:, 0].min(), xy[:, 0].max()
        ymin, ymax = xy[:, 1].min(), xy[:, 1].max()
        eps = 1e-4 * torch.clamp(torch.stack([xmax - xmin, ymax - ymin, xy.new_tensor(1e-6)]).max(), min=1e-6)
        outer = wall & (
            ((xy[:, 0] - xmin).abs() <= eps)
            | ((xy[:, 0] - xmax).abs() <= eps)
            | ((xy[:, 1] - ymin).abs() <= eps)
            | ((xy[:, 1] - ymax).abs() <= eps)
        )
        cyl = wall & ~outer
        if not bool(cyl.any()):
            cyl = wall
        cyl_hops = hops(cyl.cpu()).to(scored.device)
        far_ids = far.nonzero(as_tuple=False).view(-1)
        near_score = -cyl_hops[far_ids].float()
        k = max(int(0.25 * int(far_ids.numel())), 1)
        top = torch.topk(near_score, k).indices
        mask = far_ids[top]
        err = (predictions[1:] - gt[1:]).square()[..., [3, 4]].sum(-1)
        return err[:, mask].mean()

    def _local_rollout_loss(self, inputs, targets, batch_idx, mode):
        steps = self.hparams.get("local_rollout_steps", 12)
        if steps < 2 or mode not in ("origin", "later"):
            raise ValueError("Local rollout needs at least two steps and an origin or later anchor")
        if StateKey.STATE not in inputs.input_keys:
            raise ValueError("Local rollout requires the physical state among matching inputs")
        latest_start = len(inputs) - steps - 1
        if latest_start < 1:
            return None
        start = 0 if mode == "origin" else 1 + (self.current_epoch + batch_idx // 2) % latest_start
        end = start + steps + 1
        segment = inputs[start:end]
        truth = targets[start + 1:end]
        dt = self.trainer.datamodule.train_data.dt
        forecast = self.model(segment, mask=self._output_mask(segment), dt=dt, clock_start=start)
        return self.model.loss(forecast, truth, mask=self._loss_mask(truth))["loss"]

    def _validation_step(self, batch: BaseData, env: Env, split: str = "val"):
        targets = self._batch_to_data_trajectory(batch)

        predictions = self(
            targets, env, self.hparams.rollout_val
        )

        T = len(targets)
        mask = self._loss_mask(targets[1:])
        outputs = self.model.loss(predictions[: T - 1], targets[1:], mask=mask)

        # Gate metric for the campaign is overall `{split}/loss` (test vs IGNS bars).
        metrics = {
            f"{split}/loss": outputs["loss"],
            f"{split}/mse_pos": outputs["mse_pos"],
            f"{split}/mse_vel": outputs["mse_vel"],
        }
        if self.hparams.get("cylinder_channel_probe", False):
            if not isinstance(env, CylinderFlowEnv) or outputs["mse_sample_wise"].size(-1) != 6:
                raise ValueError("Cylinder channel scoring requires the six-channel CylinderFlow data")
            squared_error = outputs["mse_sample_wise"]
            metrics[f"{split}/velocity_and_rate_mse"] = squared_error[..., [0, 1, 3, 4]].sum(-1).mean()
            metrics[f"{split}/pressure_and_rate_mse"] = squared_error[..., [2, 5]].sum(-1).mean()
            if self.hparams.get("cylinder_window_probe", False):
                start = targets.data_list[0].timestep
                if split != "val" or start.numel() != 1:
                    raise ValueError("The Cylinder window probe requires one validation sequence per batch")
                group = f"{split}/start_{int(start.item()):03d}"
                metrics[f"{group}_velocity_mse"] = squared_error[..., :2].sum(-1).mean()
                metrics[f"{group}_rate_mse"] = squared_error[..., 3:5].sum(-1).mean()
        if self.hparams.get("cylinder_coarse_mass_probe", False):
            if not isinstance(env, CylinderFlowEnv):
                raise ValueError("Coarse mass is defined on Cylinder meshes")
            coarse, flux = self._cylinder_coarse_mass(predictions[: T - 1], targets)
            metrics[f"{split}/coarse_mass_mse"] = coarse
            metrics[f"{split}/net_flux_mse"] = flux
        if (
            split == "val"
            and self.hparams.get("projection_validation_probe", False)
            and list(targets.output_keys) == [StateKey.STATE, StateKey.STATE_DOT]
            and T >= 3
        ):
            state, derivative = targets.split(predictions[: T - 1])
            corrected = torch.cat(project_forward_difference(state, derivative, env.dt), dim=-1)
            corrected_metrics = self.model.loss(corrected, targets[1:], mask=mask)
            for key in ("loss", "mse_pos", "mse_vel"):
                metrics[f"val/projection_{key}"] = corrected_metrics[key]

        cum_mse = TrajectoryMetrics.cummulative_mse(outputs["mse_sample_wise"])

        step = self.hparams.val_per_steps
        cum_t = [t for t in range(step, T, step)] + [T - 1]
        for t in cum_t:
            metrics[f"{split}/cum_mse_{t:02d}"] = cum_mse[t - 1]

            nth_mse = TrajectoryMetrics.nth_mse(outputs["mse_sample_wise"], t - 1)
            metrics[f"{split}/nth_mse_{t:02d}"] = nth_mse

        if hasattr(env, "additional_metrics"):
            additional_metrics = env.additional_metrics(
                predictions[: T - 1], targets[1:], mask=mask
            )
            for key, value in additional_metrics.items():
                metrics[f"{split}/{key}"] = value

        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            batch_size=self.hparams.batch_size,
        )
        return outputs["loss"]
    
    def validation_step(self, batch: BaseData, batch_idx: int):
        self._validation_step(batch, self.trainer.datamodule.val_data, split="val")

    def test_step(self, batch: BaseData, batch_idx: int):
        self._validation_step(batch, self.trainer.datamodule.test_data, split="test")

    def _batch_to_data_trajectory(self, batch: BaseData) -> DataTrajectory:
        return DataTrajectory.from_batch_list(
            batch,
            self.trainer.datamodule.input_keys,
            self.trainer.datamodule.output_keys,
            self.trainer.datamodule.standardizer,
        )

    def _loss_mask(self, mesh_trajectory: DataTrajectory) -> Tensor:
        return self.trainer.datamodule.loss_mask(mesh_trajectory.u_properties)

    def _output_mask(self, mesh_trajectory: DataTrajectory) -> Tensor:
        return self.trainer.datamodule.output_mask(mesh_trajectory.u_properties)

    def on_train_epoch_start(self) -> None:
        if self.hparams.dataset["shuffle"]:
            self.trainer.datamodule.train_data.shuffle()
            # self.trainer.datamodule.val_data.shuffle()
