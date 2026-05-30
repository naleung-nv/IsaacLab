# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the custom action terms of the Franka cube grasp-and-lift task.

Light-weight on purpose: importable at env-config load time without pulling in USD/``pxr``.
The runtime classes live in :mod:`.actions` and are resolved lazily via the string
``class_type`` (only after the simulation app has started). See ``manager-based custom term
lazy import`` for why eager runtime imports here break the Kit visualizer.
"""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.actions.actions_cfg import JointActionCfg
from isaaclab.managers.action_manager import ActionTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .actions import ArmAbsolutePositionAction, GripperApproachAction


@configclass
class ArmAbsolutePositionActionCfg(JointActionCfg):
    """Absolute joint-position action for the 7 arm joints.

    Each step: ``target = clamp(default_joint_pos + scale * clamp(action, -1, 1), joint_limits)``.
    Using an absolute offset around the default pose (with per-joint :attr:`scale`) keeps the arm
    anchored near a sensible configuration instead of drifting/racing as relative control does.
    """

    class_type: type[ArmAbsolutePositionAction] | str = "{DIR}.actions:ArmAbsolutePositionAction"


@configclass
class GripperApproachActionCfg(ActionTermCfg):
    """Single-DOF gripper action with an "open until enclosed" state machine.

    Maps one action value to both finger joints. The gripper is held open during the approach
    and only allowed to close once the reward term latches ``env.gripper_close_enabled`` (i.e.
    the cube is balanced and enclosed between the fingertips). ``action=+1`` opens, ``-1`` closes.
    """

    class_type: type[GripperApproachAction] | str = "{DIR}.actions:GripperApproachAction"

    joint_names: list[str] = MISSING
    """Finger joint names or regex expressions (e.g. ``["panda_finger_joint.*"]``)."""
    open_pos: float = 0.04
    """Finger joint position [m] for the fully-open gripper."""
    close_pos: float = 0.0
    """Finger joint position [m] for the fully-closed gripper."""
