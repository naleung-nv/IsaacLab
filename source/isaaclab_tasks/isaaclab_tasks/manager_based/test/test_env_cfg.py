# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka cube grasp-and-lift task (manager-based RL environment).

This is a "manager-based" environment: instead of writing one big step function, the task is
assembled from small, declarative pieces (scene, actions, observations, rewards, ...). Each
piece is a ``@configclass`` and the framework's "managers" wire them together at runtime.

This is a manager-based port of the ``franka_cube`` direct task: the goal is for a Franka arm
to reach a cube, enclose it between the fingers, grasp it, and lift it to a target height. The
control, reward shaping, gripper state machine, and physics/actuator/contact tuning mirror that
task (the proven-working configuration), rather than the simplified workshop notebook.
"""

import copy

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.sim import SimulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils import PresetCfg

# `mdp` collects all the building-block functions used below (rewards, observations, events,
# action cfgs). Local helpers live in this package's `mdp/` folder; anything not found there
# falls back to the shared library `isaaclab.envs.mdp`.
from . import mdp

##
# Pre-defined configs
##

from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG  # isort: skip


##
# Robot config (actuator-tuned Franka, mirrors the franka_cube base task)
##


def _make_tuned_franka_cfg() -> ArticulationCfg:
    """Franka Panda with stiffer, damped, armature-tuned actuators and gravity disabled.

    A deep copy is used so the shared :data:`FRANKA_PANDA_CFG` global isn't mutated. The arm is
    stiffened (less overshoot/oscillation) and the hand is made much stiffer with a small joint
    friction so the gripper holds the cube instead of letting it squirt out.
    """
    robot = copy.deepcopy(FRANKA_PANDA_CFG)
    robot.prim_path = "{ENV_REGEX_NS}/Robot"
    robot.spawn.rigid_props.disable_gravity = True
    robot.spawn.rigid_props.max_depenetration_velocity = 5.0
    robot.actuators["panda_shoulder"].velocity_limit_sim = 2.175
    robot.actuators["panda_shoulder"].stiffness = 400.0
    robot.actuators["panda_shoulder"].damping = 80.0
    robot.actuators["panda_shoulder"].armature = 0.3
    robot.actuators["panda_forearm"].velocity_limit_sim = 2.61
    robot.actuators["panda_forearm"].stiffness = 400.0
    robot.actuators["panda_forearm"].damping = 80.0
    robot.actuators["panda_forearm"].armature = 0.11
    robot.actuators["panda_hand"].effort_limit_sim = 100.0
    robot.actuators["panda_hand"].velocity_limit_sim = 0.04
    robot.actuators["panda_hand"].stiffness = 7500.0
    robot.actuators["panda_hand"].damping = 220.0
    robot.actuators["panda_hand"].friction = 0.2
    robot.actuators["panda_hand"].armature = 0.15
    return robot


FRANKA_PANDA_TUNED_CFG = _make_tuned_franka_cfg()

# Per-arm-joint absolute action scale (rad of offset from the default pose for action = +/-1).
# Larger for joints that must travel more (e.g. the elbow, joint4), smaller for the wrist.
ARM_ACTION_SCALE = {
    "panda_joint1": 0.45,
    "panda_joint2": 1.60,
    "panda_joint3": 0.70,
    "panda_joint4": 2.70,
    "panda_joint5": 0.45,
    "panda_joint6": 0.80,
    "panda_joint7": 0.30,
}

# High-friction contact material reused by the cube and the global sim default.
_HIGH_FRICTION_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    friction_combine_mode="multiply",
    restitution_combine_mode="multiply",
    static_friction=1.0,
    dynamic_friction=1.0,
    restitution=0.0,
)


def _make_newton_cfg() -> NewtonCfg:
    """MuJoCo-Warp (Newton) physics tuned for stable grasp contact (mirrors franka_cube)."""
    return NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            solver="newton",
            integrator="implicitfast",
            njmax=2000,
            nconmax=1000,
            impratio=100.0,
            cone="elliptic",
            update_data_interval=2,
            iterations=20,
            ls_iterations=100,
            ccd_iterations=80,
            ls_parallel=True,
            use_mujoco_contacts=False,
        ),
        num_substeps=5,
        debug_mode=False,
    )


##
# Physics backend presets
##


@configclass
class TestSimCfg(PresetCfg):
    """Selectable simulation backends for this task.

    A ``PresetCfg`` lets you swap the whole simulation config from the command line with
    ``presets=physx`` or ``presets=newton`` (``default`` is used when nothing is passed).

    The task targets the MuJoCo-Warp (Newton) backend, so ``default`` and ``newton`` use the
    tuned Newton solver (5 substeps, ``impratio=100``, CCD on) plus a high-friction global
    contact material. All presets run at dt=1/120 s with ``decimation=2`` -> 60 Hz control.
    """

    default: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=2,
        physics=_make_newton_cfg(),
        physics_material=_HIGH_FRICTION_MATERIAL,
    )
    physx: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=2,
        physics=PhysxCfg(),
        physics_material=_HIGH_FRICTION_MATERIAL,
    )
    newton: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=2,
        physics=_make_newton_cfg(),
        physics_material=_HIGH_FRICTION_MATERIAL,
    )


##
# Scene definition
##


@configclass
class TestSceneCfg(InteractiveSceneCfg):
    """Everything that physically exists in each parallel environment.

    ``{ENV_REGEX_NS}`` is a placeholder the scene expands to a per-environment USD path
    (e.g. ``/World/envs/env_0/Robot``), so every asset is cloned across all envs.
    """

    # the actuator-tuned Franka Panda arm (the robot we control)
    robot: ArticulationCfg = FRANKA_PANDA_TUNED_CFG

    # the TCP / grasp frame: `panda_hand` shifted to the fingertip grasp point.
    ee_frame: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/panda_hand",
                name="end_effector",
                offset=OffsetCfg(pos=(0.0, 0.0, 0.1034)),
            ),
        ],
    )

    # left/right fingertip contact frames (the finger body origins shifted to the pad). These
    # drive the grasp metrics (enclosure, balance, reach-to-midpoint).
    lf_frame: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
                name="left_finger",
                offset=OffsetCfg(pos=(0.0, 0.0, 0.046)),
            ),
        ],
    )
    rf_frame: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
                name="right_finger",
                offset=OffsetCfg(pos=(0.0, 0.0, 0.046)),
            ),
        ],
    )

    # the cube to pick up: a small 0.05 m rigid cube with high friction and damped, well-iterated
    # contacts so it grips in the fingers and resists being knocked away.
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.42, 0.0, 0.025), rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(0.05, 0.05, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=2,
                linear_damping=0.1,
                angular_damping=0.2,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(density=400.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
        ),
    )

    # ground plane at z=0, on which the robot base and resting cube sit.
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        spawn=GroundPlaneCfg(),
    )

    # scene lighting
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2000.0),
    )

    def __post_init__(self) -> None:
        """Attach a small coordinate-axes marker so the end-effector frame can be visualized in
        the GUI (purely cosmetic; has no effect on training)."""
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.ee_frame.visualizer_cfg = marker_cfg


##
# MDP settings
##


@configclass
class ActionsCfg:
    """What the policy can control each step (its 8-dim action vector).

    7 arm joints are driven by absolute position control around the default pose (per-joint
    scale), and a single gripper command opens/closes both fingers. The gripper is held open
    during the approach and only allowed to close once the cube is enclosed between the
    fingertips (see :class:`mdp.GripperApproachAction`).
    """

    arm_action = mdp.ArmAbsolutePositionActionCfg(
        asset_name="robot",
        joint_names=["panda_joint[1-7]"],
        scale=ARM_ACTION_SCALE,
    )
    gripper_action = mdp.GripperApproachActionCfg(
        asset_name="robot",
        joint_names=["panda_finger_joint.*"],
        open_pos=0.04,
        close_pos=0.0,
    )


@configclass
class ObservationsCfg:
    """What the policy "sees" each step."""

    @configclass
    class PolicyCfg(ObsGroup):
        """The single observation group fed to the policy network.

        Concatenated into one flat 41-D vector: 9 joint pos (rel to default) + 9 joint vel +
        15 grasp-relative terms (cube relative to grasp/left/right/midpoint, open fraction,
        enclosure gate, grasp quality) + 8 last action.
        """

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel)
        grasp_state = ObsTerm(func=mdp.grasp_observation)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Things that happen at episode boundaries (randomized resets)."""

    # restore robot/cube to their default state at the start of each episode
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    # add small noise to the arm joints so the start pose varies across episodes
    reset_arm = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.1, 0.1),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint[1-7]"]),
        },
    )

    # randomize the cube position so the policy must locate and reach it
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.08, 0.03), "y": (-0.2, 0.2), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class RewardsCfg:
    """Staged grasp-and-lift reward.

    A single term computes the whole shaped reward (reach to fingertip midpoint, enclosure,
    grasp, lift-progress, lift-to-height) so the grasp metrics and the gripper close-enable
    latch stay consistent. Component scales are applied inside the term, so ``weight=1.0``.
    """

    grasp_lift = RewTerm(func=mdp.franka_grasp_lift_reward, weight=1.0)


@configclass
class TerminationsCfg:
    """Conditions that end an episode early."""

    # end after the time budget (episode_length_s) elapses
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # end (and reset) if the cube falls below the ground, so we don't waste steps
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")}
    )


##
# Environment configuration
##


@configclass
class TestEnvCfg(ManagerBasedRLEnvCfg):
    """Top-level config that ties all the pieces above into one trainable environment."""

    # Scene settings (4096 parallel envs is typical for fast GPU training)
    scene: TestSceneCfg = TestSceneCfg(num_envs=4096, env_spacing=4.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    # Simulation config (backend + timestep). This is a preset, so the physics engine and
    # dt are chosen at launch via `presets=physx` / `presets=newton`; see TestSimCfg.
    sim: TestSimCfg = TestSimCfg()

    def __post_init__(self) -> None:
        """Set timing/viewer knobs after the fields above are populated."""
        # dt=1/120 * decimation=2 -> 60 Hz control rate.
        self.decimation = 2
        self.episode_length_s = 3.0
        # viewer settings (camera placement when running with a GUI)
        self.viewer.eye = (3.5, 3.5, 3.5)
        self.viewer.lookat = (0.5, 0.0, 0.2)
        # NOTE: dt / render_interval / physics engine are defined per-backend in TestSimCfg.


@configclass
class TestEnvCfg_PLAY(TestEnvCfg):
    """Lighter config for watching/evaluating a trained policy (few envs)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 32
        self.scene.env_spacing = 4.0
