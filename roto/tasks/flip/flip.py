# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Central flip task: robot-specific configs and envs share one implementation."""

from __future__ import annotations

from pathlib import Path

import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, sample_uniform

from roto.assets.shadow_hand import SHADOW_HAND_CFG
from roto.assets.shadow_hand_lite import SHADOW_HAND_LITE_CFG
from roto.tasks.physics import (
    contact_props,
)
from roto.tasks.robots.shadow.shadow import ShadowEnv, ShadowEnvCfg
from roto.tasks.robots.shadowlite.shadowlite import ShadowLiteEnv, ShadowLiteEnvCfg

_FLIP_HDR = Path(__file__).resolve().parent.parent.parent / "assets/rooms/stierberg_sunrise_4k.hdr"
# _FLIP_HDR = Path(__file__).resolve().parent.parent.parent / "assets/rooms/qwantani_dusk_2_4k.hdr"

_FLIP_PHONE_SIZE_M = (0.07, 0.14, 0.008)
_FLIP_PHONE_MASS_KG = 0.18
_FLIP_PHONE_COLOUR = (0.025, 0.035, 0.05)
# 0.2, 0.35, 0.5, 0.75, 1.0, 1.5
_FLIP_PHONE_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.2,
    dynamic_friction=0.2,
)
_FLIP_PHONE_RIGID_PROPS = sim_utils.RigidBodyPropertiesCfg(
    kinematic_enabled=False,
    disable_gravity=False,
    enable_gyroscopic_forces=True,
    solver_position_iteration_count=12,
    solver_velocity_iteration_count=4,
)


def _make_phone_cfg(default_object_pos: tuple[float, float, float]) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=default_object_pos, rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=_FLIP_PHONE_SIZE_M,
            physics_material=_FLIP_PHONE_MATERIAL,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=_FLIP_PHONE_COLOUR, metallic=0.25),
            rigid_props=_FLIP_PHONE_RIGID_PROPS,
            mass_props=sim_utils.MassPropertiesCfg(mass=_FLIP_PHONE_MASS_KG),
            collision_props=contact_props,
        ),
    )



# --- Configs -----------------------------------------------------------------


@configclass
class FlipTaskCfg:
    """Shared flip task parameters (mixed into each robot env cfg)."""

    episode_length_s = 10.0
    reset_joint_pos_noise = 0.0
    fall_height = 0.4
    reset_position_noise = 0.01
    object_y_pos = -0.39
    object_z_pos = 0.584
    out_of_bounds = 0.2
    min_timesteps_between_contact = 5
    phone_colour = _FLIP_PHONE_COLOUR
    flip_distance_std = 0.15
    flip_angular_velocity_reward_scale = 0.0001
    flip_angular_velocity_penalty_scale = 0.0001
    flip_endpoint_success_tolerance = 0.02
    flip_success_reward_scale = 10.0
    flip_distance_print_interval = 60
    flip_target_pos = (0.0, -0.39, 0.51)
    flip_target_x_marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/flip_target_x",
        markers={
            "x_axis": sim_utils.CuboidCfg(
                size=(0.04, 0.004, 0.004),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.1, 0.8)),
            )
        },
    )
    flip_target_y_marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/flip_target_y",
        markers={
            "y_axis": sim_utils.CuboidCfg(
                size=(0.004, 0.04, 0.004),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.1, 0.8)),
            )
        },
    )
    flip_target_z_marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/flip_target_z",
        markers={
            "z_axis": sim_utils.CuboidCfg(
                size=(0.004, 0.004, 0.04),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.1, 0.8)),
            )
        },
    )
    flip_endpoint_target_positive_y_marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/flip_endpoint_target_positive_y",
        markers={
            "positive_y_endpoint": sim_utils.SphereCfg(
                radius=0.004,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.3)),
            )
        },
    )
    flip_endpoint_target_negative_y_marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/flip_endpoint_target_negative_y",
        markers={
            "negative_y_endpoint": sim_utils.SphereCfg(
                radius=0.004,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.6, 1.0)),
            )
        },
    )


@configclass
class FlipShadowLiteCfg(FlipTaskCfg, ShadowLiteEnvCfg):
    robot_cfg: ArticulationCfg = SHADOW_HAND_LITE_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    ).replace(
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5),
            rot=(0.0, 0.0, -0.7933, 0.6087),
            joint_pos={".*": 0.0},
        )
    )
    fall_height = 0.4
    object_y_pos = -0.28    
    object_z_pos = 0.584
    flip_target_pos = (0.0, -0.39, 0.51)
    default_object_pos = (0.0, -0.42, 0.584)
    object_cfg: RigidObjectCfg = _make_phone_cfg(default_object_pos)


@configclass
class FlipCfg(FlipTaskCfg, ShadowEnvCfg):
    """Flip task on the Shadow hand (default registered env ``Flip``)."""

    robot_cfg: ArticulationCfg = SHADOW_HAND_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    ).replace(
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={".*": 0.0},
        )
    )
    default_object_pos = (0.0, -0.42, 0.584)
    object_cfg: RigidObjectCfg = _make_phone_cfg(default_object_pos)


# --- Shared logic ------------------------------------------------------------

_FLIP_HDR = Path(__file__).resolve().parent.parent.parent / "assets/rooms/kloppenheim_02_puresky_4k.hdr"

class FlipMixin:
    """Object tracking, flip detection, and rewards shared by all robots."""

    cfg: FlipTaskCfg

    def _flip_spawn_object_and_hdr(self) -> None:
        """Attach the phone and dome HDR (same for every robot)."""
        self.object = RigidObject(self.cfg.object_cfg)
        self.scene.rigid_objects["object"] = self.object
        marker_pos = torch.tensor(self.cfg.flip_target_pos, dtype=torch.float, device=self.device)
        marker_pos = marker_pos.unsqueeze(0).expand(self.num_envs, -1) + self.scene.env_origins
        marker_rot = torch.zeros((self.num_envs, 4), dtype=torch.float, device=self.device)
        marker_rot[:, 0] = 1.0
        self.flip_target_markers = [
            VisualizationMarkers(marker_cfg)
            for marker_cfg in (
                self.cfg.flip_target_x_marker_cfg,
                self.cfg.flip_target_y_marker_cfg,
                self.cfg.flip_target_z_marker_cfg,
            )
        ]
        for marker in self.flip_target_markers:
            marker.visualize(marker_pos, marker_rot)

        self.flip_endpoint_target_markers = [
            VisualizationMarkers(marker_cfg)
            for marker_cfg in (
                self.cfg.flip_endpoint_target_positive_y_marker_cfg,
                self.cfg.flip_endpoint_target_negative_y_marker_cfg,
            )
        ]

        light = sim_utils.DomeLightCfg(
            color=(1.0, 1.0, 1.0),
            intensity=1000.0,
            texture_file=str(_FLIP_HDR),
            texture_format="latlong",
        )
        light.func("/World/bglight", light)
        # light = sim_utils.DomeLightCfg(
        #     color=(0.81,0.86,1.28),
        #     intensity=1000.0,
        #     texture_file=str(_FLIP_HDR),
        #     texture_format="latlong",
        # )
        # light.func("/World/bglight", light)

        # light = sim_utils.SphereLightCfg(
        #     intensity=1000.0,
        #     color=(1.0, 1.0, 1.0),
        # )
        # light.func("/World/spotlight_1", light, translation=(0.4, -0.4, 1.1))

    def _get_gt(self):
        """Ground-truth features for auxiliary heads / logging (shared across robots)."""
        return torch.cat(
            (
                self.object_pos,
                self.object_linvel,
                torch.norm(self.object_linvel, dim=1).unsqueeze(-1),
            ),
            dim=-1,
        )

    def _init_flip_tracking(self) -> None:
        self.object_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.object_rot = torch.zeros((self.num_envs, 4), device=self.device)
        self.object_linvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.object_angvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.phone_endpoint_pos = torch.zeros((self.num_envs, 2, 3), device=self.device)

        target_center = torch.tensor(self.cfg.flip_target_pos, dtype=self.dtype, device=self.device)
        target_offset = torch.zeros(3, dtype=self.dtype, device=self.device)
        target_offset[1] = _FLIP_PHONE_SIZE_M[1] / 2
        self.goal_pos1 = (target_center + target_offset).repeat(self.num_envs, 1)
        self.goal_pos2 = (target_center - target_offset).repeat(self.num_envs, 1)
        self.endpoint_goal_swapped = torch.ones((self.num_envs,), dtype=torch.bool, device=self.device)
        self.endpoint_reached = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        self.num_flips = torch.zeros((self.num_envs,), dtype=torch.int, device=self.device)
        self.previous_distance_potential = torch.zeros((self.num_envs,), dtype=self.dtype, device=self.device)
        self.has_previous_distance_potential = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self.positive_y_endpoint_goal_pos = torch.zeros((self.num_envs, 3), dtype=self.dtype, device=self.device)
        self.negative_y_endpoint_goal_pos = torch.zeros((self.num_envs, 3), dtype=self.dtype, device=self.device)
        self._flip_reward_step = 0
        self.update_goal_pos()

    def _compute_intermediate_values(self, env_ids=None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._compute_intermediate_values(env_ids)

        self.object_pos[env_ids] = self.object.data.root_pos_w[env_ids] - self.scene.env_origins[env_ids]
        self.object_rot[env_ids] = self.object.data.root_quat_w[env_ids]
        self.object_linvel[env_ids] = self.object.data.root_lin_vel_w[env_ids]
        self.object_angvel[env_ids] = self.object.data.root_ang_vel_w[env_ids]

        endpoint_offset_local = torch.zeros((len(env_ids), 3), dtype=self.dtype, device=self.device)
        endpoint_offset_local[:, 1] = _FLIP_PHONE_SIZE_M[1] / 2
        endpoint_offset_world = quat_apply(self.object_rot[env_ids], endpoint_offset_local)
        self.phone_endpoint_pos[env_ids, 0] = self.object_pos[env_ids] + endpoint_offset_world
        self.phone_endpoint_pos[env_ids, 1] = self.object_pos[env_ids] - endpoint_offset_world

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()

        fall = self.object_pos[:, 2] < self.cfg.fall_height
        out_of_bounds = torch.abs(self.object_pos[:, 1] - self.cfg.object_y_pos) > self.cfg.out_of_bounds
        termination = fall | out_of_bounds
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        return termination, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        super()._reset_idx(env_ids)

        self._reset_object(env_ids)

        self.endpoint_goal_swapped[env_ids] = True
        self.endpoint_reached[env_ids] = False
        self.num_flips[env_ids] = 0
        self.has_previous_distance_potential[env_ids] = False
        self.update_goal_pos(env_ids)

    def update_goal_pos(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Assign each phone end to its current endpoint target."""
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES

        swapped = self.endpoint_goal_swapped[env_ids].unsqueeze(-1)
        self.positive_y_endpoint_goal_pos[env_ids] = torch.where(
            swapped,
            self.goal_pos2[env_ids],
            self.goal_pos1[env_ids],
        )
        self.negative_y_endpoint_goal_pos[env_ids] = torch.where(
            swapped,
            self.goal_pos1[env_ids],
            self.goal_pos2[env_ids],
        )
        marker_rot = torch.zeros((self.num_envs, 4), dtype=self.dtype, device=self.device)
        marker_rot[:, 0] = 1.0
        env_origins = self.scene.env_origins
        self.flip_endpoint_target_markers[0].visualize(
            self.positive_y_endpoint_goal_pos + env_origins,
            marker_rot,
        )
        self.flip_endpoint_target_markers[1].visualize(
            self.negative_y_endpoint_goal_pos + env_origins,
            marker_rot,
        )

    def _reset_object(self, env_ids):
        object_default_state = self.object.data.default_root_state.clone()[env_ids]
        pos_noise = sample_uniform(-1.0, 1.0, (len(env_ids), 3), device=self.device)
        object_default_state[:, 0:3] = (
            object_default_state[:, 0:3] + self.cfg.reset_position_noise * pos_noise + self.scene.env_origins[env_ids]
        )

        object_default_state[:, 7:] = torch.zeros_like(self.object.data.default_root_state[env_ids, 7:])
        self.object.write_root_pose_to_sim(object_default_state[:, :7], env_ids)
        self.object.write_root_velocity_to_sim(object_default_state[:, 7:], env_ids)

    def _get_rewards(self) -> torch.Tensor:
        endpoint_goals = torch.stack(
            (self.positive_y_endpoint_goal_pos, self.negative_y_endpoint_goal_pos),
            dim=1,
        )
        endpoint_distances = torch.linalg.vector_norm(self.phone_endpoint_pos - endpoint_goals, dim=-1)

        self.endpoint_reached |= endpoint_distances <= self.cfg.flip_endpoint_success_tolerance
        completed_flip = torch.all(self.endpoint_reached, dim=-1)

        (
            total_reward,
            distance_progress_reward,
            distance_potential,
            angular_velocity_reward,
            angular_velocity_penalty,
            flip_success_reward,
        ) = compute_rewards(
            completed_flip,
            endpoint_distances,
            self.previous_distance_potential,
            self.has_previous_distance_potential,
            self.object_angvel[:, 0],
            self.object_angvel[:, 1:3].norm(dim=-1),
            self.cfg.flip_distance_std,
            self.cfg.flip_angular_velocity_reward_scale,
            self.cfg.flip_angular_velocity_penalty_scale,
            self.cfg.flip_success_reward_scale,
        )
        self.previous_distance_potential.copy_(distance_potential)
        self.has_previous_distance_potential.fill_(True)

        if torch.any(completed_flip):
            self.endpoint_goal_swapped[completed_flip] = ~self.endpoint_goal_swapped[completed_flip]
            self.endpoint_reached[completed_flip] = False
            self.num_flips[completed_flip] += 1
            self.update_goal_pos(completed_flip.nonzero(as_tuple=False).squeeze(-1))
            updated_endpoint_goals = torch.stack(
                (self.positive_y_endpoint_goal_pos, self.negative_y_endpoint_goal_pos),
                dim=1,
            )
            updated_endpoint_distances = torch.linalg.vector_norm(
                self.phone_endpoint_pos[completed_flip] - updated_endpoint_goals[completed_flip],
                dim=-1,
            )
            self.previous_distance_potential[completed_flip] = torch.exp(
                -torch.mean(updated_endpoint_distances, dim=-1) / self.cfg.flip_distance_std
            )

        self.extras["log"] = {
            "distance_progress_reward": distance_progress_reward.clone(),
            "average_endpoint_distance": endpoint_distances.mean(dim=-1).clone(),
            "positive_y_endpoint_distance": endpoint_distances[:, 0].clone(),
            "negative_y_endpoint_distance": endpoint_distances[:, 1].clone(),
            "positive_y_endpoint_reached": self.endpoint_reached[:, 0].float().clone(),
            "negative_y_endpoint_reached": self.endpoint_reached[:, 1].float().clone(),
            "flip_completed": completed_flip.float().clone(),
            "angular_velocity_reward": angular_velocity_reward.clone(),
            "angular_velocity_penalty": angular_velocity_penalty.clone(),
            "flip_success_reward": flip_success_reward.clone(),
            "sum_forces": torch.sum(self.tactile, dim=1).clone(),
        }
        self.extras["counters"] = {"num_flips": self.num_flips.float()}

        return total_reward


# --- Robot-specific envs -----------------------------------------------------


class FlipShadowEnv(FlipMixin, ShadowEnv):
    """Manipulate a phone using the Shadow hand and binary tactile signals."""

    cfg: FlipCfg

    def __init__(self, cfg: FlipCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._init_flip_tracking()

    def _setup_scene(self):
        super()._setup_scene()
        self._flip_spawn_object_and_hdr()


class FlipShadowLiteEnv(FlipMixin, ShadowLiteEnv):
    """Manipulate a phone using the Shadow Lite hand and binary tactile signals."""

    cfg: FlipShadowLiteCfg

    def __init__(self, cfg: FlipShadowLiteCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._init_flip_tracking()

    def _setup_scene(self):
        super()._setup_scene()
        self._flip_spawn_object_and_hdr()


@torch.jit.script
def compute_rewards(
    flip_completed: torch.Tensor,
    endpoint_distances: torch.Tensor,
    previous_distance_potential: torch.Tensor,
    has_previous_distance_potential: torch.Tensor,
    angular_velocity_x: torch.Tensor,
    off_axis_angular_velocity: torch.Tensor,
    distance_std: float,
    angular_velocity_reward_scale: float,
    angular_velocity_penalty_scale: float,
    flip_success_reward_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    distance_potential = torch.exp(-torch.mean(endpoint_distances, dim=-1) / distance_std)
    distance_progress_reward = torch.where(
        has_previous_distance_potential,
        distance_potential - previous_distance_potential,
        torch.zeros_like(distance_potential),
    )
    angular_velocity_reward = angular_velocity_reward_scale * torch.tanh(-angular_velocity_x * 2) # spin counter clockwise around x-axis is rewarded
    angular_velocity_penalty = angular_velocity_penalty_scale * torch.tanh(off_axis_angular_velocity)
    flip_success_reward = flip_completed.float() * flip_success_reward_scale
    total_reward = (
        distance_progress_reward
        + angular_velocity_reward
        - angular_velocity_penalty
        + flip_success_reward
    )
    return (
        total_reward,
        distance_progress_reward,
        distance_potential,
        angular_velocity_reward,
        angular_velocity_penalty,
        flip_success_reward,
    )
