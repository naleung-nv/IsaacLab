# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from . import grasp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class franka_grasp_lift_reward(ManagerTermBase):
    """Staged grasp-and-lift reward (manager-based port of ``FrankaCubeEnv._get_rewards``).

    A single term computes the full shaped reward so the grasp metrics are evaluated once and
    the gripper "close-enabled" latch is updated in lock-step. The stages are:

    * **reaching** — pull the fingertip midpoint to the cube (tanh kernel),
    * **enclosure** — reward keeping the open gripper aligned with / enclosing the cube,
    * **grasp** — reward a balanced, closed grasp,
    * **lift progress / lift** — reward raising the cube, gated on a valid grasp.

    Component means are logged under ``log`` for TensorBoard. The term is registered with
    ``weight=1.0`` because the component scales are applied internally.
    """

    # component scales (mirrors the franka_cube base cfg)
    _reaching_scale = 1.0
    _gripper_open_scale = 0.2
    _grasp_scale = 4.0
    _lift_progress_scale = 8.0
    _lifting_scale = 16.0
    _action_penalty_scale = 1e-4
    _joint_vel_penalty_scale = 1e-4

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        m = grasp.compute_grasp_metrics(env)

        # latch the gripper close-enable state once the approach stage is complete
        close_enabled = grasp.get_or_create_close_enabled(env)
        close_enabled |= m.close_ready

        reaching_reward = 1.0 - torch.tanh(m.reach_dist / grasp.REACHING_OBJECT_STD)
        enclosure_reward = m.enclosure_gate * m.grasp_pose_gate * m.open_fraction
        lift_progress_reward = m.grasp_reward * torch.tanh(m.lift_height / grasp.LIFT_PROGRESS_STD)
        lifting_reward = m.grasp_reward * (m.lift_height >= grasp.LIFTED_HEIGHT).float()

        actions = env.action_manager.action
        joint_vel = env.scene["robot"].data.joint_vel.torch
        action_penalty = torch.sum(actions.square(), dim=-1)
        joint_vel_penalty = torch.sum(joint_vel.square(), dim=-1)

        total = (
            self._reaching_scale * reaching_reward
            + self._gripper_open_scale * enclosure_reward
            + self._grasp_scale * m.grasp_reward
            + self._lift_progress_scale * lift_progress_reward
            + self._lifting_scale * lifting_reward
            - self._action_penalty_scale * action_penalty
            - self._joint_vel_penalty_scale * joint_vel_penalty
        )
        total = torch.nan_to_num(total, nan=0.0, posinf=0.0, neginf=0.0)

        log = env.extras.setdefault("log", {})
        log["Rewards/reaching"] = reaching_reward.mean()
        log["Rewards/enclosure"] = enclosure_reward.mean()
        log["Rewards/grasp"] = m.grasp_reward.mean()
        log["Rewards/lift_progress"] = lift_progress_reward.mean()
        log["Rewards/lifting"] = lifting_reward.mean()
        log["Metrics/grasp_pose_gate"] = m.grasp_pose_gate.mean()
        log["Metrics/enclosure_gate"] = m.enclosure_gate.mean()
        log["Metrics/close_enabled"] = close_enabled.float().mean()
        log["Metrics/lift_height"] = m.lift_height.mean()
        return total
