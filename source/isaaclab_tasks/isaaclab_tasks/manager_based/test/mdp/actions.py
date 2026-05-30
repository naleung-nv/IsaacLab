# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runtime action terms for the Franka cube grasp-and-lift task.

This module imports runtime asset/action machinery (which pulls in ``isaaclab.assets`` and thus
USD/``pxr``), so it must only be imported *after* the simulation app has started. The action
manager imports it lazily through the string ``class_type`` defined in :mod:`.actions_cfg`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointAction
from isaaclab.managers.action_manager import ActionTerm

from .grasp import get_or_create_close_enabled

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .actions_cfg import ArmAbsolutePositionActionCfg, GripperApproachActionCfg


class ArmAbsolutePositionAction(JointAction):
    """Absolute joint-position action around the default pose, clamped to the joint limits.

    ``target = clamp(default_joint_pos + scale * clamp(action, -1, 1), lower, upper)``. The
    per-joint ``scale`` keeps each arm joint within a sensible range of the default pose, which
    makes the arm approach gently instead of slewing fast and batting the cube away.
    """

    cfg: ArmAbsolutePositionActionCfg
    """The configuration of the action term."""

    def __init__(self, cfg: ArmAbsolutePositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # absolute control around the default joint positions
        self._offset = self._asset.data.default_joint_pos.torch[:, self._joint_ids].clone()
        # cache the soft joint position limits for the controlled joints: [num_envs, num_joints, 2]
        joint_pos_limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        self._lower_joint_pos_limits = joint_pos_limits[..., 0]
        self._upper_joint_pos_limits = joint_pos_limits[..., 1]

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._processed_actions = torch.clamp(self._raw_actions, -1.0, 1.0) * self._scale + self._offset

    def apply_actions(self):
        target = torch.clamp(self.processed_actions, self._lower_joint_pos_limits, self._upper_joint_pos_limits)
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._joint_ids)


class GripperApproachAction(ActionTerm):
    """Single-DOF gripper action with an "open until enclosed" state machine.

    Maps one action value to both finger joints. The gripper is forced open during the approach
    and only allowed to close once the reward term latches ``env.gripper_close_enabled`` (cube
    balanced and enclosed between the fingertips). ``action=+1`` opens, ``action=-1`` closes.
    """

    cfg: GripperApproachActionCfg
    """The configuration of the action term."""

    def __init__(self, cfg: GripperApproachActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._joint_ids, self._joint_names = self._asset.find_joints(self.cfg.joint_names)
        self._num_joints = len(self._joint_ids)
        self._raw_actions = torch.zeros(self.num_envs, 1, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, self._num_joints, device=self.device)
        self._open_pos = float(self.cfg.open_pos)
        self._close_pos = float(self.cfg.close_pos)
        # make sure the shared close-enable latch exists before the first step
        get_or_create_close_enabled(self._env)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        close_enabled = get_or_create_close_enabled(self._env)
        # before the cube is enclosed, force the gripper fully open (action = +1)
        command = torch.clamp(self._raw_actions[:, 0], -1.0, 1.0)
        command = torch.where(close_enabled, command, torch.ones_like(command))
        finger_cmd = 0.5 * (command + 1.0)  # 0 (closed) .. 1 (open)
        finger_target = self._close_pos + finger_cmd * (self._open_pos - self._close_pos)
        self._processed_actions = finger_target.unsqueeze(-1).expand(-1, self._num_joints)

    def apply_actions(self):
        self._asset.set_joint_position_target_index(target=self._processed_actions, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._raw_actions[env_ids] = 0.0
        close_enabled = get_or_create_close_enabled(self._env)
        close_enabled[env_ids] = False
