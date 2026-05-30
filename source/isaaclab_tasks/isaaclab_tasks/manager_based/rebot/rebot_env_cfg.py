# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka cube pick-and-place task (manager-based RL environment).

This is a "manager-based" environment: instead of writing one big step function,
the task is assembled from small, declarative pieces (scene, actions, observations,
rewards, ...). Each piece is a ``@configclass`` and the framework's "managers" wire
them together at runtime. The goal here is for a Franka arm to reach a cube on a
table, grasp it, lift it, and carry it to a randomly sampled goal pose.
"""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.sim import SimulationCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_tasks.utils import PresetCfg

# `mdp` collects all the building-block functions used below (rewards, observations,
# events, action/command cfgs). Local helpers live in this package's `mdp/` folder;
# anything not found there falls back to the shared library `isaaclab.envs.mdp`.
from . import mdp

##
# Pre-defined configs
##

from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip
from rebot import REBOT_CFG  # isort: skip


##
# Physics backend presets
##


@configclass
class RebotSimCfg(PresetCfg):
    """Selectable simulation backends for this task.

    A ``PresetCfg`` lets you swap the whole simulation config from the command line with
    ``presets=physx`` or ``presets=newton`` (``default`` is used when nothing is passed).
    See ``isaaclab_tasks/utils/hydra.py`` for how presets are resolved.

    The full :class:`~isaaclab.sim.SimulationCfg` is wrapped (not just the physics engine)
    so each backend can carry its own timestep/solver. Both run at dt=1/240 s; combined
    with ``decimation=4`` (see :class:`TestEnvCfg`) this gives a 60 Hz control rate on
    either backend. Keeping the control rate fixed (and close to the ~50 Hz used by the
    ``lift`` example) matters for RL: the PPO settings and ``gamma`` assume an episode of
    a few hundred control steps, so a much higher rate makes the policy too myopic to learn.
    MuJoCo-Warp (Newton) additionally uses 2 solver substeps for stable grasp contact.
    """

    default: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=2,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                solver="newton",
                integrator="implicitfast",
                njmax=2000,
                nconmax=1000,
                impratio=1000.0,
                cone="elliptic",
                update_data_interval=2,
                iterations=20,
                ls_iterations=100,
                ls_parallel=True,
            ),
            num_substeps=2,  # 2 substeps -> 240 Hz solver for stable grasp/rest contact
            debug_mode=False,
        ),
    )
    physx: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=2,
        physics=PhysxCfg(),
    )
    newton: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=2,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                solver="newton",
                integrator="implicitfast",
                njmax=2000,
                nconmax=1000,
                impratio=1000.0,
                cone="elliptic",
                update_data_interval=2,
                iterations=20,
                ls_iterations=100,
                ls_parallel=True,
            ),
            num_substeps=2,  # 2 substeps -> 240 Hz solver for stable grasp/rest contact
            debug_mode=False,
        ),
    )


##
# Scene definition
##


@configclass
class RebotSceneCfg(InteractiveSceneCfg):
    """Everything that physically exists in each parallel environment.

    ``{ENV_REGEX_NS}`` is a placeholder the scene expands to a per-environment USD path
    (e.g. ``/World/envs/env_0/Robot``), so every asset is cloned across all envs.
    """

    # the Franka Panda arm (the robot we control)
    robot: ArticulationCfg = REBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # tracks the world pose of the gripper. The offset shifts the reported frame from
    # `panda_hand` to roughly the fingertip grasp point, which rewards/observations use.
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

    # the cube to pick up. It is a free-moving rigid body (RigidObjectCfg), not part of
    # the robot articulation, so physics — not the policy — decides how it moves.
    object: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        # rot is a (w, x, y, z) quaternion; (1,0,0,0) means "no rotation". The cube has no
        # joints, so the joint-state dicts are emptied (the default ``{".*": 0.0}`` would fail
        # to resolve against an empty joint list).
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.5, 0.0, 0.055), rot=(1.0, 0.0, 0.0, 0.0), joint_pos={}, joint_vel={}
        ),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
            scale=(0.8, 0.8, 0.8),
            mass_props=sim_utils.MassPropertiesCfg(density=400.0),
        ),
        actuators={},
        articulation_root_prim_path="",
    )

    # The table is a simple kinematic box (a primitive collider). We deliberately do NOT
    # use the nicer SeattleLabTable mesh here: its triangle-mesh collider is unstable under
    # MuJoCo-Warp (the resting cube bounces and sinks through it), and its collision cannot
    # be disabled because the asset is instanceable. A box gives clean, stable contact on
    # both backends. It is 0.4 m thick and centered at z=-0.2 so its top surface is at z=0,
    # which is the height the cube and robot coordinates assume.
    #
    # The footprint (1.4 m x 1.2 m centered at x=0.35) spans from behind the robot base
    # (x=0) out past the cube workspace (x~0.7), so the robot sits ON the table rather than
    # floating beside it. The robot is a fixed-base articulation, so it is pinned in the air
    # regardless; widening the table is what makes it visually rest on the surface.
    table: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.35, 0.0, -0.2)),
        spawn=sim_utils.CuboidCfg(
            size=(1.4, 1.2, 0.4),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),  # fixed in place
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.7, dynamic_friction=0.5, restitution=0.0
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.45, 0.3)),  # wood-ish
        ),
    )

    # ground plane at z=-0.4 (the bottom of the 0.4 m-thick table box), so the table rests
    # on the floor. The table's top surface is at z=0, where cube/robot coordinates assume.
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.4)),
        spawn=GroundPlaneCfg(),
    )

    # scene lighting
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )

    def __post_init__(self) -> None:
        """Attach a small coordinate-axes marker so the end-effector frame can be
        visualized in the GUI (purely cosmetic; has no effect on training)."""
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.ee_frame.visualizer_cfg = marker_cfg


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Goal signals given to the policy (resampled periodically during an episode)."""

    # the target pose to carry the cube to, sampled uniformly within the ranges below
    # (relative to the robot base). This is the "place" location and changes each episode.
    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="panda_hand",
        resampling_time_range=(5.0, 5.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.4, 0.6), pos_y=(-0.25, 0.25), pos_z=(0.25, 0.5), roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0)
        ),
    )


@configclass
class ActionsCfg:
    """What the policy can control each step (its 8-dim action vector)."""

    # 7 arm joints, controlled as position targets. `use_default_offset` means the
    # network outputs deltas around the robot's default pose; `scale` keeps them small.
    arm_action = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        scale=0.5,
        use_default_offset=True,
    )
    # the gripper as a single learned open/close command: one action value maps to either
    # the open width (0.04 m per finger) or fully closed (0.0). This is what lets the
    # policy decide *when* to grasp — the heart of "pick" and "place".
    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["joint_left", "joint_right"],
        open_command_expr={"panda_finger_.*": 0.04},
        close_command_expr={"panda_finger_.*": 0.0},
    )


@configclass
class ObservationsCfg:
    """What the policy "sees" each step."""

    @configclass
    class PolicyCfg(ObsGroup):
        """The single observation group fed to the policy network.

        Terms are concatenated into one flat vector (here: 9 joint pos + 9 joint vel
        + 3 cube position + 7 goal pose + 8 last action = 36 values). Small `Unoise`
        adds uniform noise so the policy is robust to imperfect real-world sensing.
        """

        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        # cube position expressed in the robot's base frame (local helper in mdp/observations.py)
        object_position = ObsTerm(
            func=mdp.object_position_in_robot_root_frame,
            noise=Unoise(n_min=-0.002, n_max=0.002),
        )
        # the current goal pose from CommandsCfg, so the policy knows where to place the cube
        target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
        # the previous action, which helps the policy produce smoother motion
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = True  # apply the noise defined above (training only)
            self.concatenate_terms = True  # merge all terms into one flat vector

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Things that happen at episode boundaries (here: randomized resets)."""

    # restore robot/cube to their default state at the start of each episode
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    # then nudge the cube to a random spot on the table, so the policy can't just
    # memorize one position and must actually learn to locate and reach the cube.
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.25, 0.25), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object", body_names="Object"),
        },
    )


@configclass
class RewardsCfg:
    """Shaped reward that guides learning through the stages of the task.

    Weights set each term's relative importance; the staged design (reach -> lift ->
    carry to goal) gives the policy a smooth gradient instead of one sparse success bit.
    """

    # stage 1: get the gripper close to the cube (tanh kernel -> smooth 0..1 reward)
    reaching_object = RewTerm(func=mdp.object_ee_distance, params={"std": 0.1}, weight=1.0)

    # stage 2: bonus once the cube is lifted above the table (heavily weighted)
    lifting_object = RewTerm(func=mdp.object_is_lifted, params={"minimal_height": 0.04}, weight=15.0)

    # stage 3 (coarse): once lifted, reward moving the cube toward the goal pose.
    # `success_threshold` also makes this term log `Metrics/success_rate`.
    object_goal_tracking = RewTerm(
        func=mdp.object_goal_distance,
        params={"std": 0.3, "minimal_height": 0.04, "command_name": "object_pose", "success_threshold": 0.05},
        weight=16.0,
    )

    # stage 3 (fine): a sharper version (smaller std) for precise final placement
    object_goal_tracking_fine_grained = RewTerm(
        func=mdp.object_goal_distance,
        params={"std": 0.05, "minimal_height": 0.04, "command_name": "object_pose"},
        weight=5.0,
    )

    # penalties (negative weights) that discourage jerky, energy-wasting motion
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    """Conditions that end an episode early."""

    # end after the time budget (episode_length_s) elapses
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # end (and reset) if the cube falls off the table, so we don't waste steps
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")}
    )


@configclass
class CurriculumCfg:
    """Changes applied gradually as training progresses.

    The motion penalties start gentle and are increased after 10k steps, so the policy
    first learns to solve the task and only then is pushed toward smoother control.
    """

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -1e-1, "num_steps": 10000}
    )

    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "joint_vel", "weight": -1e-1, "num_steps": 10000}
    )


##
# Environment configuration
##


@configclass
class RebotEnvCfg(ManagerBasedRLEnvCfg):
    """Top-level config that ties all the pieces above into one trainable environment."""

    # Scene settings (4096 parallel envs is typical for fast GPU training)
    scene: RebotSceneCfg = RebotSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    # Simulation config (backend + timestep). This is a preset, so the physics engine and
    # dt are chosen at launch via `presets=physx` / `presets=newton`; see TestSimCfg.
    sim: RebotSceneCfg = RebotSceneCfg()

    def __post_init__(self) -> None:
        """Set timing/viewer knobs after the fields above are populated."""
        # general settings
        # dt=1/240 * decimation=4 -> 60 Hz control rate (~5 s episode = 300 control steps),
        # matching the lift example's regime so the PPO/reward settings transfer.
        self.decimation = 4  # apply each policy action for 4 physics steps
        self.episode_length_s = 5.0  # episode length in seconds (same wall-clock for both backends)
        # viewer settings (camera placement when running with a GUI)
        self.viewer.eye = (3.5, 3.5, 3.5)
        self.viewer.lookat = (0.5, 0.0, 0.2)
        # NOTE: dt / render_interval / physics engine are defined per-backend in TestSimCfg.


@configclass
class RebotEnvCfg_PLAY(RebotEnvCfg):
    """Lighter config for watching/evaluating a trained policy (few envs, no noise)."""

    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # disable observation noise so evaluation reflects the policy's true behavior
        self.observations.policy.enable_corruption = False
