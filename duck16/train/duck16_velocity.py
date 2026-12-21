"""Duck16 walking task for mjlab (GPU, MuJoCo Warp), built on mjlab's generic velocity task.

Robot: duck16.xml from build_model.py (our own geometry only; kinematics from the
Apache-2.0 WonderDuck MJCF).  13 hobby servos modelled as position servos with their
real holding torque, stiffness and speed.

    python train/train.py Duck16-Velocity-Flat --env.scene.num-envs 2048
    python train/play.py  Duck16-Velocity-Flat
"""
import math
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DUCK = os.path.dirname(HERE)
sys.path.insert(0, DUCK)
from build_model import SERVO, JOINT_SERVO, HOME, key_of  # noqa: E402

from mjlab.actuator import BuiltinPositionActuatorCfg  # noqa: E402
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnvCfg  # noqa: E402
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg, TerrainHeightSensorCfg  # noqa: E402
from mjlab.tasks.registry import register_mjlab_task  # noqa: E402
from mjlab.tasks.velocity import mdp  # noqa: E402
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg  # noqa: E402
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner  # noqa: E402
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg  # noqa: E402
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg  # noqa: E402
from mjlab.utils.spec_config import CollisionCfg  # noqa: E402

XML = os.path.join(DUCK, "duck16.xml")


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(XML)
    for a in list(spec.actuators):          # mjlab installs its own actuators
        spec.delete(a)
    if not any(s.name == "root_angmom" for s in spec.sensors):
        s = spec.add_sensor()
        s.name = "root_angmom"
        s.type = mujoco.mjtSensor.mjSENS_SUBTREEANGMOM
        s.objtype = mujoco.mjtObj.mjOBJ_BODY
        s.objname = "trunk_base"
    return spec


def _home_height() -> float:
    """trunk height that puts the soles 2 mm above the floor in HOME."""
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    for n, v in HOME.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_forward(m, d)
    low = min(d.geom_xpos[g][2] - abs(d.geom_xmat[g].reshape(3, 3) @ m.geom_size[g])[2]
              for g in (m.geom("left_foot_collision").id, m.geom("right_foot_collision").id))
    return float(d.qpos[2] - low + 0.002)


HOME_HEIGHT = _home_height()


def _actuators():
    out = []
    for kind in ("MG996R", "MG90S", "SG90"):
        joints = sorted({k for k, v in JOINT_SERVO.items() if v == kind})
        if not joints:
            continue
        sv = SERVO[kind]
        out.append(BuiltinPositionActuatorCfg(
            target_names_expr=tuple(f"(left_|right_)?{j}$" if j not in ("neck_pitch", "head_pitch", "head_yaw")
                                    else f"{j}$" for j in joints),
            stiffness=sv["hold"] / 0.17,            # full holding torque at ~10 deg error
            damping=sv["stall"] / sv["speed"],      # torque-speed line
            effort_limit=sv["hold"],
            armature=sv["arm"],
        ))
    return tuple(out)


COLLISION = CollisionCfg(
    geom_names_expr=(r".*_collision(_0)?$",),
    # feet touch the ground and each other; everything else touches only ground and feet
    contype={r"^(left|right)_foot_collision$": 1, r".*": 0},
    conaffinity=1,
    condim={r"^(left|right)_foot_collision$": 3, r".*": 1},
    priority={r"^(left|right)_foot_collision$": 1},
    friction={r"^(left|right)_foot_collision$": (0.8,)},
)


def duck16_robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0, 0, HOME_HEIGHT),
            joint_pos={**HOME, "head_roll": 0.0},
            joint_vel={".*": 0.0},
        ),
        collisions=(COLLISION,),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=_actuators(), soft_joint_pos_limit_factor=0.9),
    )


def duck16_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_velocity_env_cfg()
    cfg.scene.entities = {"robot": duck16_robot_cfg()}
    cfg.sim.njmax = 300
    cfg.sim.nconmax = None
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.contact_sensor_maxmatch = 64

    # flat floor: no terrain scan
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.sensors = tuple(s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan")
    for g in ("actor", "critic"):
        cfg.observations[g].terms.pop("height_scan", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum.pop("terrain_levels", None)

    site_names = ("left_foot", "right_foot")
    for sensor in cfg.scene.sensors:
        if sensor.name == "foot_height_scan":
            sensor.frame = tuple(ObjRef(type="site", name=s, entity="robot") for s in site_names)
            sensor.pattern = RingPatternCfg.single_ring(radius=0.02, num_samples=6)
    feet = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="subtree", pattern=r"^(left_ankle|right_ankle)$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"), reduce="netforce", num_slots=1, track_air_time=True,
    )
    cfg.scene.sensors = cfg.scene.sensors + (feet,)

    # actions: residual around HOME, 0.25 rad per unit
    cfg.actions["joint_pos"].scale = 0.25
    cfg.viewer.body_name = "trunk_base"
    cfg.viewer.distance = 1.0

    # commands sized for a 45 cm duck (WonderDuck walks ~0.15-0.25 m/s)
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = (-0.15, 0.25)
    tw.ranges.lin_vel_y = (-0.1, 0.1)
    tw.ranges.ang_vel_z = (-0.6, 0.6)
    tw.viz.z_offset = 0.55
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
        {"step": 0, "lin_vel_x": (-0.15, 0.25), "ang_vel_z": (-0.6, 0.6)},
        {"step": 1500 * 24, "lin_vel_x": (-0.2, 0.35), "ang_vel_z": (-0.9, 0.9)},
    ]

    # events / randomisation scaled down for a 1.2 kg robot
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.01)
    cfg.events["push_robot"].params["velocity_range"] = {
        "x": (-0.15, 0.15), "y": (-0.15, 0.15), "z": (-0.1, 0.1),
        "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3), "yaw": (-0.4, 0.4)}
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = ("left_foot_collision", "right_foot_collision")
    cfg.events["foot_friction"].params["ranges"] = (0.4, 1.2)
    cfg.events["base_com"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.events["base_com"].params["ranges"] = {0: (-0.012, 0.012), 1: (-0.01, 0.01), 2: (-0.01, 0.01)}
    cfg.events["encoder_bias"].params["bias_range"] = (-0.03, 0.03)   # pot-hack feedback is noisy

    # rewards
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.01)
    cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.1)
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02
    cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
    cfg.rewards["pose"].params["std_walking"] = {
        r".*hip_pitch.*": 0.3, r".*hip_roll.*": 0.12, r".*hip_yaw.*": 0.12, r".*knee.*": 0.35,
        r".*ankle.*": 0.25, r"(neck|head).*": 0.1}
    cfg.rewards["pose"].params["std_running"] = {
        r".*hip_pitch.*": 0.45, r".*hip_roll.*": 0.18, r".*hip_yaw.*": 0.18, r".*knee.*": 0.5,
        r".*ankle.*": 0.35, r"(neck|head).*": 0.15}
    for r in ("foot_clearance", "foot_slip"):
        cfg.rewards[r].params["asset_cfg"].site_names = site_names
    cfg.rewards["foot_clearance"].params["target_height"] = 0.03
    cfg.rewards["foot_swing_height"].params["target_height"] = 0.03
    for r in ("foot_clearance", "foot_swing_height", "foot_slip", "soft_landing"):
        cfg.rewards[r].params["command_threshold"] = 0.03
    cfg.rewards["air_time"].weight = 0.5
    cfg.rewards["air_time"].params.update(threshold_min=0.08, threshold_max=0.4, command_threshold=0.03)

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        cfg.curriculum = {}
    return cfg


def duck16_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(256, 128, 64), activation="elu", obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                                              "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(256, 128, 64), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.01,
            num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
            gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0),
        experiment_name="duck16_velocity",
        logger="tensorboard",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=4000,
    )


register_mjlab_task(
    task_id="Duck16-Velocity-Flat",
    env_cfg=duck16_flat_env_cfg(),
    play_env_cfg=duck16_flat_env_cfg(play=True),
    rl_cfg=duck16_ppo_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
