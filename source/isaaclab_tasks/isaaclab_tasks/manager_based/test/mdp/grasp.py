# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared grasp-quality metrics for the Franka cube grasp-and-lift task.

These helpers are a manager-based port of the metrics computed in the ``franka_cube`` direct
environment. They are imported by both the observation and reward terms, so they must stay
``pxr``-free at import time (pure ``torch``); all simulation state is read lazily at call time
via :paramref:`env`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Grasp-shaping constants (mirrors the franka_cube base cfg).
GRASP_MIDPOINT_STD = 0.04
GRASP_BALANCE_STD = 0.02
GRASP_FINGER_HEIGHT_STD = 0.03
ENCLOSURE_BETWEEN_STD = 0.015
ENCLOSURE_SPAN_THRESH = 0.05
ENCLOSURE_SPAN_SHARPNESS = 60.0
REACHING_OBJECT_STD = 0.1
LIFT_PROGRESS_STD = 0.03
LIFTED_HEIGHT = 0.08

# Gripper finger travel (prismatic, per finger) and cube resting height.
GRIPPER_OPEN_POS = 0.04
GRIPPER_CLOSE_POS = 0.0
GRIPPER_SPAN = GRIPPER_OPEN_POS - GRIPPER_CLOSE_POS
CUBE_REST_HEIGHT = 0.025  # half of the 0.05 m cube, resting on the ground at z=0

# Approach-stage thresholds that latch the gripper "close-enabled" state machine.
APPROACH_REACH_THRESH = 0.06
APPROACH_POSE_THRESH = 0.1
APPROACH_ENCLOSURE_THRESH = 0.3
APPROACH_OPEN_FRACTION_THRESH = 0.75


@dataclass
class GraspMetrics:
    """Per-environment grasp-quality tensors, all shape [num_envs] unless noted."""

    object_pos: torch.Tensor  # cube position [m], [num_envs, 3]
    grasp_pos: torch.Tensor  # TCP position [m], [num_envs, 3]
    left_finger_pos: torch.Tensor  # left fingertip [m], [num_envs, 3]
    right_finger_pos: torch.Tensor  # right fingertip [m], [num_envs, 3]
    finger_midpoint: torch.Tensor  # midpoint of fingertips [m], [num_envs, 3]
    reach_dist: torch.Tensor  # cube-to-midpoint distance [m]
    open_fraction: torch.Tensor  # 0 (closed) .. 1 (open)
    grasp_pose_gate: torch.Tensor  # 0..1 alignment of fingers around the cube
    enclosure_gate: torch.Tensor  # 0..1 cube lies between the open fingertips
    grasp_reward: torch.Tensor  # 0..1 combined grasp quality
    lift_height: torch.Tensor  # cube height above its reset pose [m], >= 0
    close_ready: torch.Tensor  # bool, approach stage complete -> allow closing


def _finger_joint_ids(env: ManagerBasedRLEnv, robot) -> torch.Tensor:
    """Resolve (and cache on the env) the articulation joint indices of the two fingers."""
    ids = getattr(env, "_franka_finger_joint_ids", None)
    if ids is None:
        joint_ids, _ = robot.find_joints("panda_finger_joint.*")
        ids = torch.tensor(joint_ids, device=env.device, dtype=torch.long)
        env._franka_finger_joint_ids = ids
    return ids


def compute_grasp_metrics(env: ManagerBasedRLEnv) -> GraspMetrics:
    """Compute all grasp-quality metrics from the current sim state.

    Mirrors ``FrankaCubeEnv._compute_grasp_metrics`` / ``_compute_enclosure_gate``: the reach
    target is the midpoint between the fingertips, and grasping/lifting are gated on the cube
    being balanced and enclosed between the open fingers.
    """
    robot = env.scene["robot"]
    object_pos = env.scene["object"].data.root_pos_w.torch
    grasp_pos = env.scene["ee_frame"].data.target_pos_w.torch[:, 0, :]
    left_finger_pos = env.scene["lf_frame"].data.target_pos_w.torch[:, 0, :]
    right_finger_pos = env.scene["rf_frame"].data.target_pos_w.torch[:, 0, :]

    finger_ids = _finger_joint_ids(env, robot)
    finger_joint_pos = robot.data.joint_pos.torch[:, finger_ids].mean(dim=-1)
    open_fraction = torch.clamp((finger_joint_pos - GRIPPER_CLOSE_POS) / GRIPPER_SPAN, 0.0, 1.0)

    finger_midpoint = 0.5 * (left_finger_pos + right_finger_pos)
    midpoint_dist = torch.linalg.norm(object_pos - finger_midpoint, dim=-1)
    left_dist = torch.linalg.norm(object_pos - left_finger_pos, dim=-1)
    right_dist = torch.linalg.norm(object_pos - right_finger_pos, dim=-1)
    finger_height_err = 0.5 * (
        torch.abs(left_finger_pos[:, 2] - object_pos[:, 2]) + torch.abs(right_finger_pos[:, 2] - object_pos[:, 2])
    )

    midpoint_reward = 1.0 - torch.tanh(midpoint_dist / GRASP_MIDPOINT_STD)
    balance_reward = torch.exp(-torch.abs(left_dist - right_dist) / GRASP_BALANCE_STD)
    finger_height_reward = 1.0 - torch.tanh(finger_height_err / GRASP_FINGER_HEIGHT_STD)
    grasp_pose_gate = torch.clamp(midpoint_reward * balance_reward * finger_height_reward, 0.0, 1.0)

    # enclosure: is the cube between the fingertips along the finger-span axis?
    finger_span = left_finger_pos - right_finger_pos
    finger_span_norm = torch.linalg.norm(finger_span, dim=-1, keepdim=True)
    finger_span_dir = finger_span / torch.clamp(finger_span_norm, min=1.0e-6)
    object_offset = object_pos - finger_midpoint
    span_offset = torch.abs(torch.sum(object_offset * finger_span_dir, dim=-1))
    between_fingers_reward = 1.0 - torch.tanh(span_offset / ENCLOSURE_BETWEEN_STD)
    span_ready_gate = torch.sigmoid(ENCLOSURE_SPAN_SHARPNESS * (finger_span_norm.squeeze(-1) - ENCLOSURE_SPAN_THRESH))
    enclosure_gate = between_fingers_reward * span_ready_gate

    gripper_close_reward = 1.0 - open_fraction
    grasp_reward = torch.clamp(grasp_pose_gate * enclosure_gate * gripper_close_reward, 0.0, 1.0)

    lift_height = torch.clamp(object_pos[:, 2] - CUBE_REST_HEIGHT, min=0.0)

    close_ready = (
        (midpoint_dist <= APPROACH_REACH_THRESH)
        & (grasp_pose_gate >= APPROACH_POSE_THRESH)
        & (enclosure_gate >= APPROACH_ENCLOSURE_THRESH)
        & (open_fraction >= APPROACH_OPEN_FRACTION_THRESH)
    )

    return GraspMetrics(
        object_pos=object_pos,
        grasp_pos=grasp_pos,
        left_finger_pos=left_finger_pos,
        right_finger_pos=right_finger_pos,
        finger_midpoint=finger_midpoint,
        reach_dist=midpoint_dist,
        open_fraction=open_fraction,
        grasp_pose_gate=grasp_pose_gate,
        enclosure_gate=enclosure_gate,
        grasp_reward=grasp_reward,
        lift_height=lift_height,
        close_ready=close_ready,
    )


def get_or_create_close_enabled(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return the shared ``gripper_close_enabled`` buffer, creating it on first use.

    The gripper action term reads this latch at the start of each step; the reward term sets it
    once the approach stage completes. Stored on the env so both managers share one buffer.
    """
    buf = getattr(env, "gripper_close_enabled", None)
    if buf is None:
        buf = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env.gripper_close_enabled = buf
    return buf
