# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from . import grasp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def grasp_observation(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Grasp-relative observation block (manager-based port of the ``franka_cube`` obs tail).

    Concatenates, per environment (15 values total):

    * cube position relative to the TCP / grasp frame [m], 3
    * cube position relative to the left fingertip [m], 3
    * cube position relative to the right fingertip [m], 3
    * cube position relative to the fingertip midpoint [m], 3
    * gripper open fraction (0 closed .. 1 open), 1
    * enclosure gate (cube between the fingertips), 1
    * grasp quality (0..1), 1

    Values are sanitized and clamped to ``[-100, 100]`` to match the base environment.
    """
    m = grasp.compute_grasp_metrics(env)
    obs = torch.cat(
        [
            m.object_pos - m.grasp_pos,
            m.object_pos - m.left_finger_pos,
            m.object_pos - m.right_finger_pos,
            m.object_pos - m.finger_midpoint,
            m.open_fraction.unsqueeze(-1),
            m.enclosure_gate.unsqueeze(-1),
            m.grasp_reward.unsqueeze(-1),
        ],
        dim=-1,
    )
    obs = torch.nan_to_num(obs, nan=0.0, posinf=100.0, neginf=-100.0)
    return torch.clamp(obs, -100.0, 100.0)
