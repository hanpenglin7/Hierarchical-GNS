from copy import copy
from typing import Optional
import sys

import torch
from pde_matching.data.state import StateKey
from pde_matching.data.trajectory import DataTrajectory
from pde_matching.data.plate_equilibrium import apply_plate_equilibrium_readout
from pde_matching.data.wave_equilibrium import wave_equilibrium_delta
from pde_matching.data.sphere_equilibrium import sphere_equilibrium_delta
from pde_matching.data.trajectory_projection import (
    project_cylinder_coarse_mass,
    project_cylinder_velocity,
    project_forward_difference,
)
from .networks.physical_ports import InterfaceRelativeEncoder, physical_port_data
from .networks.residual_refiner import ResidualRefiner
from .networks.modal_residual_refiner import ModalResidualRefiner
from .networks.rate_hidden_residual import RateHiddenResidual
from .networks.coarse_graph_transport import CoarseGraphTransport
from .model_builder import ModelBuilder
from .networks import (
    GraphCONModel,
    IGNSModel,
    IGNSForceBridgeModel,
    IGNSPHPortsModel,
    GMGNSV3Model,
    GMGNSV4Model,
)


@ModelBuilder.register("PDEMatching")
class PDEMatching(torch.nn.Module):

    DYNAMICS_REGISTRY = {
        "graphcon": GraphCONModel,
        "igns": IGNSModel,
        "igns_force_bridge": IGNSForceBridgeModel,
        "igns_ph_ports": IGNSPHPortsModel,
        "gm_gns_v3": GMGNSV3Model,
        "gm_gns_v4": GMGNSV4Model,
    }

    def __init__(
        self,
        input_dim_node,
        input_dim_edge,
        output_dim,
        dynamic_name: str,
        dynamic_config: dict = None,
        warmup_steps: int = 0,
        stop_gradient_at_step: int = 0,
        use_relative_timestep: bool = True,
        num_substeps: int = 1,
        loss_linear_weighting: bool = False,
        loss_channel_indices: Optional[list] = None,
        enforce_kinematic_readout: bool = False,
        enforce_weak_incompressibility: bool = False,
        cylinder_coarse_mass_fraction: float = 0.0,
        cylinder_observe_pressure: bool = True,
        cylinder_field_prior_checkpoint: str | None = None,
        cylinder_field_prior_fraction: float = 0.0,
        project_after_residual: bool = False,
        enforce_plate_equilibrium_readout: bool = False,
        plate_equilibrium_parameters: dict | None = None,
        plate_equilibrium_iterations: int = 1,
        wave_equilibrium_fraction: float = 0.0,
        wave_equilibrium_propagation: float = 1.36111363244072,
        wave_equilibrium_damping: float = 0.0430741503592217,
        wave_equilibrium_free_quantile: float = 0.85,
        sphere_equilibrium_fraction: float = 0.0,
        sphere_equilibrium_gravity: tuple[float, float, float] | None = None,
        sphere_equilibrium_far_distance: float = 0.0,
        residual_refiner: bool = False,
        residual_refiner_hidden: int = 64,
        extra_residual_refiner: bool = False,
        late_residual_refiner: bool = False,
        late_residual_start_frac: float = 0.5,
        train_late_residual_only: bool = False,
        train_backbone_freeze_residual: bool = False,
        residual_latent_bridge: bool = False,
        train_residual_latent_bridge_only: bool = False,
        modal_residual_refiner: bool = False,
        modal_residual_rank: int = 48,
        modal_residual_hidden: int = 128,
        modal_residual_vel_only: bool = False,
        # How many times to apply the residual stack (res → modal → extra).
        # >1 is identity at init (zero-init outs) and adds iterative wake correction
        # without new parameters or discarding warmstarted heads.
        residual_stack_iters: int = 1,
        train_residual_refiner_only: bool = False,
        rate_hidden_residual: bool = False,
        rate_hidden_residual_hidden: int = 64,
        train_rate_hidden_only: bool = False,
        interface_context_mode: str | None = None,
        interface_context_schema: str | None = None,
        train_interface_context_only: bool = False,
        train_moving_source_only: bool = False,
        graph_transport_mode: str | None = None,
        graph_transport_kernel: str = "potential",
        graph_transport_resolution: int = 4,
        train_graph_transport_only: bool = False,
        modal_residual_cpu_basis: bool = False,
        **ignored,
    ):
        super().__init__()

        self.output_dim = output_dim
        self.warmup_steps = warmup_steps
        self.stop_gradient_at_step = stop_gradient_at_step
        self.use_relative_timestep = use_relative_timestep
        self.num_substeps = num_substeps
        self.loss_linear_weighting = loss_linear_weighting
        self.loss_channel_indices = (
            None if loss_channel_indices is None else list(loss_channel_indices)
        )
        self.enforce_kinematic_readout = enforce_kinematic_readout
        self.enforce_weak_incompressibility = enforce_weak_incompressibility
        self.cylinder_coarse_mass_fraction = float(cylinder_coarse_mass_fraction)
        self.cylinder_observe_pressure = bool(cylinder_observe_pressure)
        if not 0.0 <= self.cylinder_coarse_mass_fraction <= 1.0:
            raise ValueError("Coarse mass readout fraction must lie in [0, 1]")
        self.cylinder_field_prior_fraction = float(cylinder_field_prior_fraction)
        self.cylinder_field_prior = None
        if self.cylinder_field_prior_fraction:
            if (not 0.0 < self.cylinder_field_prior_fraction < 1.0
                    or self.cylinder_observe_pressure or cylinder_field_prior_checkpoint is None):
                raise ValueError("Cylinder field prior requires velocity-only input, a checkpoint and a fraction in (0, 1)")
            from pde_matching.data.cylinder_field_prior import CylinderFieldPrior
            self.cylinder_field_prior = CylinderFieldPrior(cylinder_field_prior_checkpoint)
        self.project_after_residual = bool(project_after_residual)
        self.enforce_plate_equilibrium_readout = enforce_plate_equilibrium_readout
        self.plate_equilibrium_parameters = plate_equilibrium_parameters
        self.plate_equilibrium_iterations = int(plate_equilibrium_iterations)
        if self.plate_equilibrium_iterations < 1:
            raise ValueError("Plate equilibrium iterations must be positive")
        self._plate_equilibrium = None
        self.wave_equilibrium_fraction = float(wave_equilibrium_fraction)
        self.wave_equilibrium_propagation = float(wave_equilibrium_propagation)
        self.wave_equilibrium_damping = float(wave_equilibrium_damping)
        self.wave_equilibrium_free_quantile = float(wave_equilibrium_free_quantile)
        if not 0 <= self.wave_equilibrium_fraction <= 1 or not 0 < self.wave_equilibrium_free_quantile <= 1:
            raise ValueError("Wave readout uses a fraction in [0, 1] and a quantile in (0, 1]")
        self.sphere_equilibrium_fraction = float(sphere_equilibrium_fraction)
        self.sphere_equilibrium_gravity = sphere_equilibrium_gravity
        self.sphere_equilibrium_far_distance = float(sphere_equilibrium_far_distance)
        if (not 0 <= self.sphere_equilibrium_fraction <= 1
                or (self.sphere_equilibrium_fraction and
                    (sphere_equilibrium_gravity is None or len(sphere_equilibrium_gravity) != 3
                     or self.sphere_equilibrium_far_distance <= 0))):
            raise ValueError("Sphere readout requires calibrated gravity and free-flight distance")

        if dynamic_config is None:
            dynamic_config = {}

        dynamic_config["num_layers"] = dynamic_config["num_layers"] + warmup_steps

        dynamics_cls = self.DYNAMICS_REGISTRY.get(dynamic_name)
        if dynamics_cls is None:
            raise ValueError(
                f"Unknown network: {dynamic_name}. Available: {list(self.DYNAMICS_REGISTRY.keys())}"
            )

        self.dynamics = dynamics_cls(
            input_dim=input_dim_node,
            edge_dim=input_dim_edge,
            output_dim=output_dim,
            **dynamic_config,
        )
        self.graph_transport = (
            None if graph_transport_mode is None
            else CoarseGraphTransport(self.dynamics.hidden_dim, graph_transport_mode, graph_transport_kernel,
                                      graph_transport_resolution)
        )
        self.interface_context = None
        self.interface_context_schema = interface_context_schema
        if interface_context_mode is not None:
            if interface_context_schema is None:
                raise ValueError("Interface context needs a node-role schema")
            self.interface_context = InterfaceRelativeEncoder(self.dynamics.hidden_dim, interface_context_mode)
        self.residual_refiner = None
        if residual_refiner:
            self.residual_refiner = ResidualRefiner(output_dim, residual_refiner_hidden)
        # Optional second edge residual stage (identity at init) for stacked
        # wake correction without resizing / discarding already-trained heads.
        self.extra_residual_refiner = None
        if extra_residual_refiner:
            self.extra_residual_refiner = ResidualRefiner(output_dim, residual_refiner_hidden)
        # Zero-init late-window residual: identity at load; capacity only after mid-horizon.
        self.late_residual_refiner = None
        self.late_residual_start_frac = float(late_residual_start_frac)
        if late_residual_refiner:
            self.late_residual_refiner = ResidualRefiner(output_dim, residual_refiner_hidden)
        self.modal_residual_refiner = None
        if modal_residual_refiner:
            self.modal_residual_refiner = ModalResidualRefiner(
                output_dim,
                modal_residual_rank,
                modal_residual_hidden,
                vel_only=modal_residual_vel_only,
                cpu_basis=modal_residual_cpu_basis,
            )
        self.residual_stack_iters = max(1, int(residual_stack_iters))
        # Zero-init map from residual decoded delta back into IGNS latent [p|q].
        # Identity at load; lets residual corrections enter the next AR step.
        self.residual_latent_bridge = None
        if residual_latent_bridge:
            self.residual_latent_bridge = torch.nn.Linear(
                output_dim, self.dynamics.hidden_dim, bias=True
            )
            torch.nn.init.zeros_(self.residual_latent_bridge.weight)
            torch.nn.init.zeros_(self.residual_latent_bridge.bias)
        self.rate_hidden_residual = None
        if rate_hidden_residual:
            self.rate_hidden_residual = RateHiddenResidual(
                self.dynamics.hidden_dim, rate_hidden_residual_hidden
            )
        if train_interface_context_only:
            if self.interface_context is None:
                raise ValueError("Freezing dynamics requires an interface context module")
            self.dynamics.requires_grad_(False)
        if train_residual_refiner_only:
            if (
                self.residual_refiner is None
                and self.extra_residual_refiner is None
                and self.modal_residual_refiner is None
                and self.late_residual_refiner is None
            ):
                raise ValueError(
                    "Freezing dynamics for residual refining requires residual_refiner or modal_residual_refiner"
                )
            self.dynamics.requires_grad_(False)
            if self.interface_context is not None:
                self.interface_context.requires_grad_(False)
        if train_late_residual_only:
            if self.late_residual_refiner is None:
                raise ValueError("train_late_residual_only requires late_residual_refiner")
            self.dynamics.requires_grad_(False)
            if self.interface_context is not None:
                self.interface_context.requires_grad_(False)
            for module in (
                self.residual_refiner,
                self.extra_residual_refiner,
                self.modal_residual_refiner,
            ):
                if module is not None:
                    module.requires_grad_(False)
        if train_backbone_freeze_residual:
            for module in (
                self.residual_refiner,
                self.extra_residual_refiner,
                self.modal_residual_refiner,
                self.late_residual_refiner,
            ):
                if module is not None:
                    module.requires_grad_(False)
        if train_residual_latent_bridge_only:
            if self.residual_latent_bridge is None:
                raise ValueError("train_residual_latent_bridge_only requires residual_latent_bridge")
            self.dynamics.requires_grad_(False)
            if self.interface_context is not None:
                self.interface_context.requires_grad_(False)
            for module in (
                self.residual_refiner,
                self.extra_residual_refiner,
                self.modal_residual_refiner,
                self.late_residual_refiner,
                self.rate_hidden_residual,
            ):
                if module is not None:
                    module.requires_grad_(False)
        if train_rate_hidden_only:
            if self.rate_hidden_residual is None:
                raise ValueError("train_rate_hidden_only requires rate_hidden_residual")
            self.dynamics.requires_grad_(False)
            if self.interface_context is not None:
                self.interface_context.requires_grad_(False)
            for module in (
                self.residual_refiner,
                self.extra_residual_refiner,
                self.modal_residual_refiner,
                self.late_residual_refiner,
                self.residual_latent_bridge,
            ):
                if module is not None:
                    module.requires_grad_(False)
        # torch.compile is not supported on Windows.
        if sys.platform != "win32":
            self.dynamics = torch.compile(self.dynamics)

        if train_moving_source_only:
            source = getattr(self.dynamics, "moving_sources", None)
            if source is None:
                raise ValueError("Source-only training requires a moving-source port")
            self.requires_grad_(False)
            source.requires_grad_(True)
        if train_graph_transport_only:
            if self.graph_transport is None:
                raise ValueError("Transport-only training requires graph transport")
            self.requires_grad_(False)
            self.graph_transport.requires_grad_(True)

    def reset(self, batch_size: int = 1, device: torch.device = "cuda"):
        pass

    def forward(
        self,
        trajectory: DataTrajectory,
        mask: torch.Tensor = None,
        dt: float = 0.1,
        clock_start: int = 0,
        latent_correction=None,
        propagate_latent_correction: bool = True,
        force_correction=None,
        momentum_port=None,
        **ignored,
    ) -> torch.Tensor:
        self.reset(trajectory.batch_size, trajectory.device)

        predictions = []
        hiddens = []

        norm_data = trajectory[0].normalize()
        initial_offset = norm_data.state_vector[0]
        graph = norm_data.data_list[0]
        use_contact_geometry = getattr(self.dynamics, "contact_geometry_mode", None) is not None
        if (
            getattr(self.dynamics, "port_schema", None) is not None
            or use_contact_geometry
            or bool(getattr(self.dynamics, "use_upstream_context", False))
        ):
            if StateKey.PROPERTIES not in trajectory.input_keys:
                raise ValueError("Physical port roles require properties among the matching inputs")
            graph = copy(graph)
            graph.properties = trajectory.state_list[0].properties
        graph.x = norm_data.input_vector_perturbed[0]
        source_port = getattr(self.dynamics, "moving_sources", None)
        if source_port is not None and source_port.conditional_prior is not None:
            if StateKey.STATE not in trajectory.input_keys or trajectory.state_list[0].u.size(-1) != 1:
                raise ValueError("Conditional Wave source coordinates require a scalar initial state")
            graph.observed_initial_wave = trajectory.state_list[0].u[..., 0]
        if not self.cylinder_observe_pressure:
            contract = [StateKey.PROPERTIES, StateKey.STATE, StateKey.STATE_DOT]
            if list(trajectory.input_keys) != contract or initial_offset.size(-1) != 6 or not hasattr(graph, "cells"):
                raise ValueError("Velocity-only Cylinder requires a triangle graph with properties, state and rate")
            # Keep checkpoint dimensions while withholding both measured pressure
            # channels, including the residual output's initial-state offset.
            graph.x = graph.x.clone()
            graph.x[..., [-4, -1]] = 0
            initial_offset = initial_offset.clone()
            initial_offset[..., [2, 5]] = 0
        step_kwargs = {}
        if force_correction is not None:
            step_kwargs["force_correction"] = force_correction
        if use_contact_geometry:
            initial_geometry = trajectory.state_list[0].u
            if (StateKey.STATE not in trajectory.input_keys
                    or list(trajectory.output_keys) != [StateKey.STATE, StateKey.STATE_DOT]
                    or initial_geometry.size(-1) != 3):
                raise ValueError("Predictive contact requires visible initial 3D coordinates and state-pair output")
            step_kwargs["contact_positions"] = initial_geometry

        use_abs_timestep = hasattr(graph, "timestep") and not self.use_relative_timestep

        if use_abs_timestep:
            t_span = torch.stack(
                [graph.timestep + i for i in range(len(trajectory) - 1)]
            )
        else:
            t_span = torch.arange(len(trajectory) - 1 + self.warmup_steps) + clock_start

        init_time = 0

        state, args = self.dynamics.prior_step(graph, t=0, t_span=t_span)
        exchange_graph = None
        if self.graph_transport is not None:
            exchange_graph = self.graph_transport.prepare(graph.pos, graph.edge_index, graph.batch)
        if self.interface_context is not None:
            if StateKey.PROPERTIES not in trajectory.input_keys:
                raise ValueError("Interface context requires observed node properties")
            interface_graph = copy(graph)
            interface_graph.properties = trajectory.state_list[0].properties
            role, load = physical_port_data(interface_graph, self.interface_context_schema)
            state = self.interface_context(state, graph.pos, role, load, graph.batch)
        for t in range(len(trajectory) - 1 + self.warmup_steps):

            if use_abs_timestep:
                timestep = (
                    t - self.warmup_steps if t >= self.warmup_steps else init_time
                )
            else:
                timestep = t

            num_steps = self.num_substeps if t >= self.warmup_steps else 1
            for substep in range(num_steps):
                if momentum_port is not None:
                    frame = t - self.warmup_steps + (substep + 1) / num_steps
                    step_kwargs["momentum_port"] = (momentum_port, frame)
                state = self.dynamics.one_step(state, *args, t=timestep, **step_kwargs)
                if exchange_graph is not None:
                    state = state + self.graph_transport(state, exchange_graph) / num_steps

            if t >= self.warmup_steps:
                readout_state = state
                if latent_correction is not None:
                    correction = latent_correction(state, t - self.warmup_steps, self.dynamics.output_step,
                                                   norm_data.unnormalize)
                    readout_state = state + correction
                    if propagate_latent_correction:
                        state = readout_state
                output_state = self.dynamics.output_step(readout_state)
                predicted_state = initial_offset + output_state
                decoded = norm_data.unnormalize(predicted_state)
                predictions.append(decoded)
                hiddens.append(state)
                if use_contact_geometry:
                    contact_state = decoded
                    if latent_correction is not None and not propagate_latent_correction:
                        contact_state = norm_data.unnormalize(initial_offset + self.dynamics.output_step(state))
                    step_kwargs["contact_positions"] = contact_state[..., :3]
                if self.residual_latent_bridge is not None:
                    bridge_state = decoded
                    if latent_correction is not None and not propagate_latent_correction:
                        bridge_state = norm_data.unnormalize(initial_offset + self.dynamics.output_step(state))
                    frame = bridge_state.unsqueeze(0)
                    corr = frame
                    edges = (
                        graph.edge_index
                        if hasattr(graph, "edge_index")
                        else trajectory.state_list[0].edge_index
                    )
                    props = (
                        trajectory.state_list[0].properties
                        if StateKey.PROPERTIES in trajectory.input_keys
                        else None
                    )
                    if self.residual_refiner is not None:
                        corr = self.residual_refiner(corr, edges)
                    if self.modal_residual_refiner is not None:
                        corr = self.modal_residual_refiner(corr, edges, props)
                    if self.extra_residual_refiner is not None:
                        corr = self.extra_residual_refiner(corr, edges)
                    delta = (corr - frame)[0]
                    state = state + self.residual_latent_bridge(delta)

                if (
                    self.training
                    and self.stop_gradient_at_step > 0
                    and t > 0
                    and t % self.stop_gradient_at_step == 0
                ):
                    state = state.detach()
                    if use_contact_geometry:
                        step_kwargs["contact_positions"] = step_kwargs["contact_positions"].detach()

        output = torch.stack(predictions)
        if (
            self.enforce_kinematic_readout
            and len(output) > 1
            and list(trajectory.output_keys) == [StateKey.STATE, StateKey.STATE_DOT]
        ):
            state, derivative = trajectory.split(output)
            output = torch.cat(project_forward_difference(state, derivative, dt), dim=-1)
        if self.enforce_weak_incompressibility:
            if (StateKey.STATE not in trajectory.input_keys or StateKey.PROPERTIES not in trajectory.input_keys
                    or list(trajectory.output_keys) != [StateKey.STATE, StateKey.STATE_DOT]
                    or output.size(-1) != 6 or not hasattr(graph, "cells")):
                raise ValueError("Cylinder incompressibility requires observed flow channels and a triangle mesh")
            state, derivative = trajectory.split(output)
            output = torch.cat(project_cylinder_velocity(state, derivative, trajectory.state_list[0], graph), dim=-1)
        # Residual refinement comes after hard projections so its correction enters the loss.
        # residual_stack_iters>1 reuses the same zero-init heads (IRNO-style iterate).
        if (
            self.residual_refiner is not None
            or self.modal_residual_refiner is not None
            or self.extra_residual_refiner is not None
            or self.late_residual_refiner is not None
        ):
            edges = graph.edge_index if hasattr(graph, "edge_index") else trajectory.state_list[0].edge_index
            props = None
            if self.modal_residual_refiner is not None and StateKey.PROPERTIES in trajectory.input_keys:
                props = trajectory.state_list[0].properties
            for _ in range(self.residual_stack_iters):
                if self.residual_refiner is not None:
                    output = self.residual_refiner(output, edges)
                if self.modal_residual_refiner is not None:
                    output = self.modal_residual_refiner(output, edges, props)
                if self.extra_residual_refiner is not None:
                    output = self.extra_residual_refiner(output, edges)
            if self.late_residual_refiner is not None:
                base = output
                refined = self.late_residual_refiner(output, edges)
                t_len = output.size(0)
                start = int(t_len * self.late_residual_start_frac)
                gate = output.new_zeros(t_len, 1, 1)
                if start < t_len:
                    gate[start:] = 1
                output = base + gate * (refined - base)
        if self.rate_hidden_residual is not None:
            if not hiddens:
                raise ValueError("Rate hidden residual requires stored matching hidden")
            output = self.rate_hidden_residual(torch.stack(hiddens), output)
        # Residual heads run after the first projection and can reintroduce divergence.
        if self.project_after_residual and self.enforce_weak_incompressibility:
            if (StateKey.STATE not in trajectory.input_keys or StateKey.PROPERTIES not in trajectory.input_keys
                    or list(trajectory.output_keys) != [StateKey.STATE, StateKey.STATE_DOT]
                    or output.size(-1) != 6 or not hasattr(graph, "cells")):
                raise ValueError("Cylinder incompressibility requires observed flow channels and a triangle mesh")
            state, derivative = trajectory.split(output)
            output = torch.cat(project_cylinder_velocity(state, derivative, trajectory.state_list[0], graph), dim=-1)
        if self.cylinder_field_prior is not None:
            output = self._blend_cylinder_field_prior(output, trajectory, graph, dt)
        if self.cylinder_coarse_mass_fraction:
            if (StateKey.STATE not in trajectory.input_keys or StateKey.PROPERTIES not in trajectory.input_keys
                    or list(trajectory.output_keys) != [StateKey.STATE, StateKey.STATE_DOT]
                    or output.size(-1) != 6 or not hasattr(graph, "cells")
                    or trajectory.state_list[0].properties.size(-1) < 9):
                raise ValueError("Cylinder coarse mass requires observed flow channels and a triangle mesh")
            state, derivative = trajectory.split(output)
            state, derivative = project_cylinder_coarse_mass(
                state, derivative, trajectory.state_list[0], graph, self.cylinder_coarse_mass_fraction,
            )
            output = torch.cat((state, derivative), dim=-1)
        if self.enforce_plate_equilibrium_readout:
            if (StateKey.PROPERTIES not in trajectory.input_keys
                    or list(trajectory.output_keys) != [StateKey.STATE]
                    or output.size(-1) != 6):
                raise ValueError("Plate equilibrium requires observed properties and a six-component static state")
            properties = trajectory.state_list[0].properties
            corrected, offset = [], 0
            for sample in graph.to_data_list():
                nodes = slice(offset, offset + sample.num_nodes)
                result, self._plate_equilibrium = apply_plate_equilibrium_readout(
                    output[:, nodes], sample.pos, properties[nodes], sample.edge_index,
                    self._plate_equilibrium, self.plate_equilibrium_parameters, self.plate_equilibrium_iterations,
                )
                corrected.append(result)
                offset += sample.num_nodes
            output = torch.cat(corrected, dim=1)
        if self.wave_equilibrium_fraction:
            if (mask is None or output.size(-1) != 2 or dt != 1.0
                    or list(trajectory.output_keys) != [StateKey.STATE, StateKey.STATE_DOT]):
                raise ValueError("Wave equilibrium requires masked unit-step height/rate matching")
            corrected, offset = [], 0
            for sample in graph.to_data_list():
                nodes = slice(offset, offset + sample.num_nodes)
                signal = output[:, nodes]
                delta = wave_equilibrium_delta(
                    signal, sample.pos, sample.edge_index, mask[nodes],
                    self.wave_equilibrium_propagation, self.wave_equilibrium_damping,
                    self.wave_equilibrium_free_quantile,
                )
                corrected.append(signal + self.wave_equilibrium_fraction * delta)
                offset += sample.num_nodes
            output = torch.cat(corrected, dim=1)
        if self.sphere_equilibrium_fraction:
            if (StateKey.PROPERTIES not in trajectory.input_keys
                    or list(trajectory.output_keys) != [StateKey.STATE, StateKey.STATE_DOT]):
                raise ValueError("Sphere equilibrium requires observed roles and state/rate outputs")
            roles = trajectory.state_list[0].properties[:, :3].argmax(-1)
            corrected, offset = [], 0
            for sample in graph.to_data_list():
                nodes = slice(offset, offset + sample.num_nodes)
                signal = output[:, nodes]
                delta = sphere_equilibrium_delta(signal, roles[nodes], dt,
                                                 self.sphere_equilibrium_gravity,
                                                 self.sphere_equilibrium_far_distance)
                corrected.append(signal + self.sphere_equilibrium_fraction * delta)
                offset += sample.num_nodes
            output = torch.cat(corrected, dim=1)
        return output

    def _blend_cylinder_field_prior(self, output, trajectory, graph, dt):
        if (output.size(0) != 30 or output.size(-1) != 6 or abs(float(dt) - 0.1) > 1e-6
                or list(trajectory.output_keys) != [StateKey.STATE, StateKey.STATE_DOT]):
            raise ValueError("Cylinder field prior requires the 30-step velocity/rate evaluation contract")
        initial = trajectory.state_list[0]
        state, rate = trajectory.split(output)
        fraction = self.cylinder_field_prior_fraction
        blended, offset = [], 0
        for sample in graph.to_data_list():
            nodes = slice(offset, offset + sample.num_nodes)
            roles = initial.properties[nodes, :9].argmax(-1)
            coarse_state, coarse_rate = self.cylinder_field_prior(
                sample.pos, sample.cells, roles, int(sample.timestep),
                initial.u[nodes, :2], initial.u_dot[nodes, :2],
            )
            blended.append(torch.cat((
                torch.lerp(state[:, nodes, :2], coarse_state, fraction), state[:, nodes, 2:],
                torch.lerp(rate[:, nodes, :2], coarse_rate, fraction), rate[:, nodes, 2:],
            ), dim=-1))
            offset += sample.num_nodes
        return torch.cat(blended, dim=1)

    def weight_coefficient(self, targets: DataTrajectory):
        if not self.loss_linear_weighting:
            return 1.0

        T, _, D = targets.state_vector.shape
        time_scale = torch.linspace(
            1.0 / T, 1.0, steps=T, device=targets.state_vector.device
        )
        time_scale = time_scale.view(T, 1, 1).expand(T, 1, D)
        return time_scale

    def loss(
        self,
        predictions: torch.Tensor,
        targets: DataTrajectory,
        mask: Optional[torch.Tensor] = None,
    ):
        mse_sample_wise = (predictions - targets.state_vector) ** 2

        if mask is not None:
            if mask.ndim == 1:
                mse_sample_wise = mse_sample_wise[:, mask]
            else:
                mse_sample_wise[..., : mask.shape[1]] = torch.where(
                    mask,
                    mse_sample_wise[..., : mask.shape[1]],
                    torch.zeros_like(mse_sample_wise[..., : mask.shape[1]]),
                )

        if self.loss_channel_indices is not None:
            idx = torch.as_tensor(
                self.loss_channel_indices,
                device=mse_sample_wise.device,
                dtype=torch.long,
            )
            loss = torch.mean(mse_sample_wise.index_select(-1, idx).sum(-1))
        else:
            loss = torch.mean(mse_sample_wise.sum(-1))

        outputs = {
            "loss": loss,
            "mse_sample_wise": mse_sample_wise,
        }

        if targets.is_output_a_state_pair():
            mse_pos, mse_vel = targets.split(mse_sample_wise)
            mse_pos = torch.mean(mse_pos.sum(-1))
            mse_vel = torch.mean(mse_vel.sum(-1))

            outputs["mse_pos"] = mse_pos
            outputs["mse_vel"] = mse_vel
        else:
            outputs["mse_pos"] = loss
            outputs["mse_vel"] = 0.0

        return outputs
