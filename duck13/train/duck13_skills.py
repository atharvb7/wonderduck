"""Duck13 skills for mjlab: stand up after a fall, kick a ball, small dance.

    python train/train_skills.py Duck13-GetUp --env.scene.num-envs 4096
    python train/train_skills.py Duck13-Kick  --env.scene.num-envs 4096
    python train/train_skills.py Duck13-Dance --env.scene.num-envs 4096

Same 13 servos and torque caps as the walking task.  Differences from it:
  * the policies only see what the real duck can measure: gyro, tilt, servo angles, their own last action and a
    clock (no body velocity, no ball position);
  * the shells touch the floor with their real outlines (convex hulls of the printed parts) instead of boxes,
    because getting up depends on how the body rolls;
  * trunk mass is randomised upwards: screws, horns and cables (~0.14 kg) are not in the model.
"""
import math
import os
from dataclasses import replace

import mujoco
import numpy as np
import torch
import trimesh

import duck13_velocity as V
import build13 as B
from dance13 import DanceRef

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as emdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg as Obs
from mjlab.managers.reward_manager import RewardTermCfg as Rew
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg as Term
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import BoxFlatTerrainCfg, HfPyramidSlopedTerrainCfg, HfRandomUniformTerrainCfg, TerrainGeneratorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul
from mjlab.utils.noise import UniformNoiseCfg as Unoise

JOINTS = list(B.ACT_ORDER)
LEGS = [j for j in JOINTS if j.startswith(("left_", "right_"))]
BALL_R = 0.035                      # 7 cm ball
BALL_XY = (0.105, -0.083)           # in front of the right toe (toe tip x ~0.037), robot frame
DANCE = DanceRef()


# ---------------------------------------------------------------- robot with its real outline
HULLS = {"trunk": ("odm_body_front", "odm_body_back", "odm_body_middle_top", "odm_body_middle_bottom"),
         "head_yaw": ("head_top", "head_base", "ear_l", "ear_r"),
         "neck_pitch": ("neck_sleeve", "neck"),
         "left_hip_pitch": ("odm_left_cache", "left_thigh"), "right_hip_pitch": ("odm_right_cache", "right_thigh")}


def _hull_points(body, n=60):
    """extreme points of the printed parts in n directions, in the body's frame (m)."""
    v = np.vstack([trimesh.load(os.path.join(V.DUCK, "parts", f"{p}.stl")).vertices for p in HULLS[body]])
    k = np.arange(n) + 0.5
    ph, th = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k
    dirs = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
    pts = v[np.unique((dirs @ v.T).argmax(1))]
    return (pts - B.body_origin(body)) / 1000


_POINTS = {b: _hull_points(b) for b in HULLS}


# How far the printed parts really let the joints go (swept with fit13.check on 2026-12-25: nothing touches in this
# range; hip pitch touches at -0.9 / 1.0, the knee at 1.5 on the hip cover, the ankle at -1.8).  build13.RANGE is tighter.
# Standing up needs the extra ankle and hip travel: the lowest balanced crouch comes down from 41 to 18 mm off the floor.
TRUE_RANGE = {"hip_pitch": (-0.8, 0.9), "knee": (-0.7, 1.4), "ankle": (-1.6, 1.3)}


def skill_spec() -> mujoco.MjSpec:
    spec = V.get_spec()
    for j in spec.joints:
        k = B.key_of(j.name)
        if k in TRUE_RANGE:
            j.range = list(TRUE_RANGE[k])
    for b, pts in _POINTS.items():
        mesh = spec.add_mesh()
        mesh.name = f"{b}_hull"; mesh.uservert = pts.astype(float).ravel().tolist()
        old = "head_collision" if b == "head_yaw" else f"{b}_collision"
        for g in list(spec.body(b).geoms):
            if g.name == old:
                spec.delete(g)
        g = spec.body(b).add_geom()
        g.name = old; g.type = mujoco.mjtGeom.mjGEOM_MESH; g.meshname = mesh.name
        g.mass = 0; g.group = 3; g.contype = 0; g.conaffinity = 1; g.friction = [0.4, 0.005, 0.0001]
    for g in spec.geoms:
        if g.name.endswith("foot_collision"):
            g.contype, g.conaffinity, g.condim, g.priority = 1, 1, 3, 1
            g.friction = [0.8, 0.005, 0.0001]
        elif g.name.endswith("_collision"):
            g.contype, g.conaffinity, g.condim = 0, 1, 3
    return spec


REAL = os.environ.get("DUCK_REAL", "1") == "1"       # train with servo lag, weak servos and a tilted sensor
LAG = (1, 12)                                          # 5-60 ms between command and servo, in 5 ms physics steps


def add_lag(c: EntityCfg):
    """hobby servos read a 50 Hz pulse and then think about it: every duck gets its own changing lag."""
    if REAL:
        c.articulation.actuators = tuple(
            replace(a, delay_min_lag=LAG[0], delay_max_lag=LAG[1], delay_hold_prob=0.0, delay_update_period=200) for a in c.articulation.actuators)
    return c


def burst(c: EntityCfg, k):
    """let the servos pull k x their all-day holding torque (0.65 Nm for the MG996R; it stalls at 1.08)."""
    c.articulation.actuators = tuple(replace(a, effort_limit=a.effort_limit * k, stiffness=a.stiffness * k) for a in c.articulation.actuators)
    return c


def robot_cfg() -> EntityCfg:
    c = V.duck13_robot_cfg()
    c.spec_fn = skill_spec
    c.collisions = ()
    return add_lag(c)


# ---- the tilt sensor is never mounted perfectly: a fixed random rotation for every duck
def _mount(env, deg=4.0):
    if not hasattr(env, "_imu_mount"):
        a = (torch.rand(env.num_envs, 3, device=env.device) - 0.5) * 2 * math.radians(deg if REAL else 0.0)
        env._imu_mount = quat_from_euler_xyz(a[:, 0], a[:, 1], a[:, 2] * 0.5)
    return env._imu_mount


def imu_gyro(env):
    return quat_apply(_mount(env), mdp.builtin_sensor(env, "robot/imu_ang_vel"))


def imu_gravity(env):
    return quat_apply(_mount(env), mdp.projected_gravity(env))


def servo_events():
    """weak and strong servos: torque and stiffness 70-110 % of the nominal value."""
    if not REAL:
        return {}
    cfg = lambda: SceneEntityCfg("robot", actuator_names=(".*",))
    return {"servo_gain": EventTermCfg(mode="startup", func=dr.pd_gains, params={"asset_cfg": cfg(), "kp_range": (0.7, 1.1), "kd_range": (0.8, 1.2)}),
            "servo_torque": EventTermCfg(mode="startup", func=dr.effort_limits, params={"asset_cfg": cfg(), "effort_limit_range": (0.7, 1.1)})}


def ball_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    b = spec.worldbody.add_body(name="ball")
    b.add_freejoint(name="ball_joint")
    g = b.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(BALL_R, 0, 0), mass=0.03,
                   rgba=(0.95, 0.35, 0.1, 1))
    g.contype = g.conaffinity = 1
    g.condim = 6
    g.friction = [0.5, 0.003, 0.0004]
    return spec


# ---------------------------------------------------------------- small helpers
def _robot(env):
    return env.scene["robot"]


def _body(env, name):
    c = env.__dict__.setdefault("_duck_bodies", {})
    if name not in c:
        c[name] = _robot(env).body_names.index(name)
    return c[name]


def _joint_ids(env, names):
    c = env.__dict__.setdefault("_duck_joints", {})
    key = tuple(names)
    if key not in c:
        jn = list(_robot(env).joint_names)
        c[key] = torch.tensor([jn.index(n) for n in names], device=env.device)
    return c[key]


def _t(env):
    return env.episode_length_buf * env.step_dt


def upness(env):
    """1 upright, 0.5 lying, 0 upside down."""
    return (1 - _robot(env).data.projected_gravity_b[:, 2]) / 2


def head_z(env):
    return _robot(env).data.body_link_pos_w[:, _body(env, "head_yaw"), 2]


def trunk_z(env):
    return _robot(env).data.root_link_pos_w[:, 2]


def leg_err(env):
    r, i = _robot(env), _joint_ids(env, LEGS)
    return (r.data.joint_pos - r.data.default_joint_pos)[:, i].square().mean(1)


def feet_down(env):
    f = env.scene["feet_ground_contact"].data.found
    return (f.reshape(env.num_envs, 2, -1) > 0).any(-1).float()


def standing(env):
    """0..1: upright, at full height, legs in the standing pose, both feet down."""
    s = torch.exp(-((1 - upness(env)) / 0.03)) * torch.exp(-((trunk_z(env) - V.HOME_HEIGHT) / 0.02).square())
    return s * torch.exp(-leg_err(env) / 0.05) * feet_down(env).mean(1)


# ---------------------------------------------------------------- shared configuration
def base_cfg(play, episode_s, action, clock=None, clock_params=None) -> ManagerBasedRlEnvCfg:
    cfg = V.duck13_flat_env_cfg(play=play)
    cfg.scene.entities = {"robot": robot_cfg()}
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name == "feet_ground_contact")
    cfg.sim.njmax, cfg.sim.nconmax = 220, 60
    cfg.commands, cfg.curriculum, cfg.metrics = {}, {}, {}
    cfg.episode_length_s = 1e9 if play else episode_s
    cfg.actions = {"joint_pos": action}

    actor = {
        "gyro": Obs(func=imu_gyro, noise=Unoise(n_min=-.2, n_max=.2)),
        "gravity": Obs(func=imu_gravity, noise=Unoise(n_min=-.05, n_max=.05)),
        "joint_pos": Obs(func=mdp.joint_pos_rel, noise=Unoise(n_min=-.03, n_max=.03)),
        "joint_vel": Obs(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.0, n_max=1.0), scale=0.1),
        "actions": Obs(func=mdp.last_action),
    }
    if clock is not None:
        actor["clock"] = Obs(func=clock, params=clock_params or {})
    critic = {**{k: Obs(func=v.func, params=v.params, scale=v.scale) for k, v in actor.items()},
              "lin_vel": Obs(func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}),
              "heights": Obs(func=lambda env: torch.stack([trunk_z(env), head_z(env)], 1)),
              "feet": Obs(func=feet_down)}
    cfg.observations = {"actor": ObservationGroupCfg(terms=actor, concatenate_terms=True, enable_corruption=not play),
                        "critic": ObservationGroupCfg(terms=critic, concatenate_terms=True, enable_corruption=False)}

    keep = {k: cfg.events[k] for k in ("reset_base", "reset_robot_joints", "foot_friction", "encoder_bias", "base_com")}
    keep["reset_base"].params["pose_range"] = {"z": (0.0, 0.008)}
    keep["foot_friction"].params["ranges"] = (0.5, 1.2)
    keep["trunk_mass"] = EventTermCfg(mode="startup", func=dr.body_mass, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)), "operation": "add", "ranges": (0.0, 0.16)})
    if not play:
        keep["push_robot"] = cfg.events["push_robot"]
        keep["push_robot"].interval_range_s = (1.5, 4.0)
    keep.update(servo_events())
    cfg.events = keep
    cfg.rewards = {
        "dof_pos_limits": Rew(func=mdp.joint_pos_limits, weight=-1.0),
        "action_rate_l2": Rew(func=mdp.action_rate_l2, weight=-0.05),
        "joint_vel": Rew(func=emdp.joint_vel_l2, weight=-0.002),
    }
    cfg.terminations = {"time_out": Term(func=mdp.time_out, time_out=True)}
    return cfg


def fell(env, limit=0.72):
    return upness(env) < limit                       # about 64 degrees


# ================================================================ 1. stand up after a fall
POSES = ((0.0, math.pi / 2), (0.0, -math.pi / 2), (-math.pi / 2, 0.0), (math.pi / 2, 0.0))   # front, back, left, right (tests)
POSE_Z = (0.10, 0.19, 0.17, 0.17)
BANK = os.path.join(V.HERE, "fall_bank.npz")


BIN = 12.0                         # degrees of starting lean per bin; bins run from -84 (back) to +96 (front)
NB = 15
HELP = float(os.environ.get("DUCK_HELP", "0"))     # 1 = lift most of the ducks a little (see assist)
NM = 8                              # and the found stand-up movements, cut into 8 stretches from start to end


def reset_fallen(env, env_ids, lying=0.3, leaning=0.08, stand=0.05):
    """start poses from fall_bank.py.  Lying after a fall, leaning any way, a few standing; the rest are flat-footed poses
    on the way up, picked mostly at the leans where it succeeds about half the time, so that it practises at its own edge."""
    dev, r, n = env.device, _robot(env), len(env_ids)
    if not hasattr(env, "_bank"):
        z = np.load(BANK)
        env._bank = [torch.tensor(z[k], device=dev) for k in ("k0", "k1")]
        w = torch.tensor(np.vstack([z["k2"], z["k3"]]), device=dev)
        b = ((torch.rad2deg(2 * torch.atan2(w[:, 3], w[:, 1])) + 84) / BIN).long().clamp(0, NB - 1)
        mv = torch.tensor(z["moves"], device=dev); c = (mv[:, -1] * NM).long().clamp(0, NM - 1)
        env._way = [w[b == k] for k in range(NB)] + [mv[c == k][:, :-1] for k in range(NM)]
        env._bin_ok = torch.full((NB + NM,), 0.3, device=dev)
        env._fall_kind = torch.full((env.num_envs,), -1, dtype=torch.long, device=dev)     # 0 lying, 1 leaning, 2 standing, 10+ bin
        env._share = torch.rand(env.num_envs, device=dev).mul(4 / 3).sub(1 / 3).clamp(min=0) * HELP
        env._ok, env._up_now = [0.0, 0.0], torch.zeros(env.num_envs, device=dev)
    else:                                                        # how did the finished episodes end? (ducks without help only)
        full = (env.episode_length_buf[env_ids] > 0.9 * env.max_episode_length) & (env._share[env_ids] == 0)
        up, k = env._up_now[env_ids], env._fall_kind[env_ids]      # noted one step ago: the state is already cleared here
        for b in range(NB + NM):
            m = full & (k == 10 + b)
            if m.any():
                c = 0.98 ** int(m.sum()); env._bin_ok[b] = c * env._bin_ok[b] + (1 - c) * up[m].mean()
        for q in (0, 1):
            m = full & (k == q)
            if m.any():
                c = 0.99 ** int(m.sum()); env._ok[q] = c * env._ok[q] + (1 - c) * float(up[m].mean())
        env._fall_kind[env_ids] = -1
    p = env._bin_ok
    w = 4 * p * (1 - p) + 0.08
    w[NB - 2:NB + 4] += 0.35                                     # the first half of the push-up, whatever the score there
    w = torch.where(torch.tensor([len(x) > 0 for x in env._way], device=dev), w, torch.zeros_like(w))
    u = torch.rand(n, device=dev)
    kind = 10 + torch.multinomial(w, n, replacement=True)
    kind = torch.where(u < lying, 0, torch.where(u < lying + leaning, 1, torch.where(u < lying + leaning + stand, 2, kind)))
    nj = r.data.joint_pos.shape[1]
    s = torch.zeros(n, 11 + 2 * nj, device=dev)
    for k, src in [(0, env._bank[0]), (1, env._bank[1])] + [(10 + b, x) for b, x in enumerate(env._way)]:
        m = kind == k
        if m.any():
            s[m] = src[torch.randint(len(src), (int(m.sum()),), device=dev)]
    m = kind == 2
    s[m, 0], s[m, 1] = V.HOME_HEIGHT + 0.003, 1.0
    s[m, 5:5 + nj] = r.data.default_joint_pos[env_ids][m] + (torch.rand(int(m.sum()), nj, device=dev) - 0.5) * 0.2
    yaw = (torch.rand(n, device=dev) - 0.5) * 6.28
    s[:, 1:5] = s[:, 1:5] / s[:, 1:5].norm(dim=1, keepdim=True)
    quat = quat_mul(quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw), s[:, 1:5])
    pos = env.scene.env_origins[env_ids].clone(); pos[:, 2] += s[:, 0]
    vel = torch.randn(n, 6, device=dev) * torch.tensor([.1, .1, .05, .5, .5, .3], device=dev) * ((kind > 0) & (kind != 2))[:, None]
    rv, c, sn = s[:, 5 + nj:11 + nj].clone(), torch.cos(yaw), torch.sin(yaw)           # turn the recorded speeds with the duck
    for a in (0, 3):
        x, y = rv[:, a].clone(), rv[:, a + 1].clone(); rv[:, a], rv[:, a + 1] = c * x - sn * y, sn * x + c * y
    vel = vel + rv
    noise = (torch.rand(n, nj, device=dev) - 0.5) * 0.1 * (kind >= 10 + NB)[:, None]
    r.write_root_link_pose_to_sim(torch.cat([pos, quat], 1), env_ids=env_ids)
    r.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
    r.write_joint_state_to_sim(s[:, 5:5 + nj] + noise, s[:, 11 + nj:], env_ids=env_ids)
    env._fall_kind[env_ids] = kind


def tall(env):
    """0 when lying (90 degrees over or more), 1 upright."""
    return ((upness(env) - 0.5) * 2).clamp(0, 1)


def rise(env):
    """head off the floor and body upright; steep near the top, so that sitting up is not worth much."""
    return (head_z(env) / HEAD_Z).clamp(0, 1).pow(3) * upness(env)


def _feet(env):
    r = _robot(env)
    return [r.site_names.index(f"{s}_foot") for s in ("left", "right")]


def legs_under(env):
    """hips above the feet: 1 standing, about 0 when sitting or lying."""
    r = _robot(env)
    hip = r.data.body_link_pos_w[:, [_body(env, "left_hip_pitch"), _body(env, "right_hip_pitch")], 2].mean(1)
    foot = r.data.site_pos_w[:, _feet(env), 2].mean(1)
    return ((hip - foot) / LEG_Z).clamp(0, 1) * tall(env)


def weight_over_feet(env):
    """balance point above the middle of the feet, which must be on the floor."""
    r, f = _robot(env), _feet(env)
    com = r.data.data.subtree_com[:, r.data.indexing.root_body_id]
    foot = r.data.site_pos_w[:, f].mean(1)
    d2 = (com[:, :2] - foot[:, :2]).square().sum(1)
    return torch.exp(-d2 / 0.08 ** 2) * tall(env) * (r.data.site_pos_w[:, f, 2].max(1).values < 0.03)


def body_clear(env):
    """lowest point of the shells (body, head, neck, hip covers) off the floor, full marks at 5 cm, feet down."""
    r = _robot(env)
    if not hasattr(env, "_hulls"):
        env._hulls = [(_body(env, b), torch.tensor(p, dtype=torch.float, device=env.device)) for b, p in _POINTS.items()]
    low = torch.stack([(quat_apply(r.data.body_link_quat_w[:, None, b].expand(-1, len(p), -1), p.expand(env.num_envs, -1, -1))[..., 2].min(1).values
                        + r.data.body_link_pos_w[:, b, 2]) for b, p in env._hulls], 1).min(1).values
    return (low / 0.05).clamp(0, 1) * tall(env) * (r.data.site_pos_w[:, _feet(env), 2].min(1).values < 0.03)


def soles_flat(env):
    """soles facing the floor and near it, averaged over the feet."""
    r, f = _robot(env), _feet(env)
    q = r.data.site_quat_w[:, f]
    up = (1 - 2 * (q[..., 1].square() + q[..., 2].square())).clamp(0, 1)            # z axis of the foot, upwards part
    return (up * torch.exp(-r.data.site_pos_w[:, f, 2].clamp(min=0) / 0.05)).mean(1) * tall(env)


def still_when_up(env):
    r = _robot(env)
    v = r.data.root_link_lin_vel_w.square().sum(1) * 4 + r.data.root_link_ang_vel_w.square().sum(1) * 0.1
    return (v + 0.01 * r.data.joint_vel.square().sum(1)).clamp(max=4) * (upness(env) > 0.95)


def hips_up(env):
    """hips high with the feet on the floor, however far the body is tipped: the way to the head-as-a-prop pose, where the
    body is more face-down than when lying."""
    r = _robot(env)
    z = r.data.body_link_pos_w[:, [_body(env, "left_hip_pitch"), _body(env, "right_hip_pitch")], 2].mean(1)
    front = (_robot(env).data.projected_gravity_b[:, 0] > -0.3).float()              # not while lying on the back
    return ((z - 0.07) / (LEG_Z - 0.07)).clamp(0, 1) * front * (r.data.site_pos_w[:, _feet(env), 2].max(1).values < 0.05)


def on_front(env):
    """lying on the front beats lying on the back or a side: only from there can it push itself up."""
    return _robot(env).data.projected_gravity_b[:, 0].clamp(0, 1) * (1 - tall(env)) + tall(env)


def out_of_reach(env):
    """asking a servo for an angle past its stop does nothing; without a price on it the exploration noise grows forever."""
    r = _robot(env); t = r.data.joint_pos_target; lim = r.data.joint_pos_limits
    return ((lim[..., 0] - 0.2 - t).clamp(min=0) + (t - lim[..., 1] - 0.2).clamp(min=0)).square().sum(1).clamp(max=20)


def home_when_up(env):
    return torch.exp(-leg_err(env) / 0.15) * (upness(env) > 0.9)


class assist:
    """a helping hand: a lift on the trunk, a different share for every duck (a quarter get none), that fades out only
    once ducks without help get up from lying."""

    def __init__(self, cfg, env):
        self.level = 1.0

    def __call__(self, env, env_ids, start=0.6):
        env._up_now = (standing(env) > 0.4).float()
        if env._ok[0] > 0.4:
            self.level = max(0.0, self.level - 1 / (200 * 24))
        log = env.extras.setdefault("log", {})
        log["StoodUp/lying"], log["StoodUp/leaning"], log["StoodUp/assist"] = env._ok[0], env._ok[1], self.level
        for b in range(NB):
            log[f"StoodUp/from{int(-84 + BIN * (b + .5)):+04d}"] = float(env._bin_ok[b])
        for b in range(NM):
            log[f"StoodUp/move{b}"] = float(env._bin_ok[NB + b])
        r = _robot(env)
        f = torch.zeros(env.num_envs, 1, 3, device=env.device)
        f[:, 0, 2] = self.level * start * env._share * 1.62 * 9.81 * (legs_under(env) < 0.93)
        r.write_external_wrench_to_sim(f, torch.zeros_like(f), body_ids=[_body(env, "trunk")])


def _head_home():
    return float(V.HOME_HEIGHT + (B.body_origin("head_yaw") - B.body_origin("trunk"))[2] / 1000)


HEAD_Z = _head_home()
LEG_Z = 0.177                       # hip axis above the soles in the standing pose


GETUP_POWER = float(os.environ.get("DUCK_POWER", "1.0"))


def getup_cfg(play=False):
    act = JointPositionActionCfg(entity_name="robot", actuator_names=(".*",), scale=0.5, use_default_offset=True)
    cfg = base_cfg(play, 6.0, act)
    burst(cfg.scene.entities["robot"], GETUP_POWER)
    for k in ("reset_base", "reset_robot_joints"):
        cfg.events.pop(k)
    cfg.events["reset_fallen"] = EventTermCfg(func=reset_fallen, mode="reset", params={})
    if not play:
        cfg.events["assist"] = EventTermCfg(func=assist, mode="step", params={})
    cfg.rewards.update({
        "rise": Rew(func=rise, weight=2.0),
        "upright": Rew(func=lambda env: upness(env).square(), weight=0.5),
        "legs_under": Rew(func=legs_under, weight=1.5),
        "weight_over_feet": Rew(func=weight_over_feet, weight=2.0),
        "body_clear": Rew(func=body_clear, weight=4.0),
        "hips_up": Rew(func=hips_up, weight=2.0),
        "on_front": Rew(func=on_front, weight=0.8),
        "soles_flat": Rew(func=soles_flat, weight=1.0),
        "standing": Rew(func=standing, weight=6.0),
        "home_when_up": Rew(func=home_when_up, weight=1.0),
        "still_when_up": Rew(func=still_when_up, weight=-0.5),
        "out_of_reach": Rew(func=out_of_reach, weight=-0.3),
    })
    cfg.rewards["action_rate_l2"].weight = -0.02
    cfg.rewards["joint_vel"].weight = -0.0005
    return cfg


# ================================================================ 1b. the push-up from the front, guided
# The movement comes from tune_push.py; the policy adds corrections to it, so that it also works with other weights,
# floors, servo strengths and lags.  After the movement the guide is simply the standing pose.
PUSH_T = 2.4


def _push_table(joint_names):
    z = np.load(os.path.join(V.DUCK, "policy", "getup_moves.npz")); ix = list(joint_names).index; Bc = []
    for j in ("hip_pitch", "knee", "ankle", "hip_roll", "hip_yaw"):
        v = np.zeros(13); v[ix("left_" + j)] = 1; v[ix("right_" + j)] = 1 if j not in ("hip_roll", "hip_yaw") else -1; Bc.append(v)
    for j in ("neck_pitch", "head_pitch"):
        v = np.zeros(13); v[ix(j)] = 1; Bc.append(v)
    K, dt = z["push"].reshape(7, -1), float(z["push_dt"]); home = np.array([V.HOME[j] for j in joint_names])
    n = int(round(PUSH_T * 50)); off = np.array([[np.interp(i * .02, np.arange(K.shape[1]) * dt, c) for c in K] for i in range(n)]) @ np.array(Bc)
    return np.vstack([home + off, home[None]])


def push_ref(env):
    if not hasattr(env, "_push_q"):
        env._push_q = torch.tensor(_push_table(_robot(env).joint_names), dtype=torch.float, device=env.device)
        env._push_t0 = torch.zeros(env.num_envs, device=env.device)
    t = _t(env) + env._push_t0
    return env._push_q[(t * 50).round().long().clamp(max=len(env._push_q) - 1)], t


class PushAction(JointPositionAction):
    """target = guide(t) + scale * action."""

    def process_actions(self, actions):
        self._raw_actions[:] = actions
        self._processed_actions = self._raw_actions * self._scale + push_ref(self._env)[0][:, self._target_ids]


class PushActionCfg(JointPositionActionCfg):
    def build(self, env):
        return PushAction(self, env)


def push_clock(env):
    ref, t = push_ref(env)
    return torch.cat([ref - _robot(env).data.default_joint_pos, (t / PUSH_T).clamp(max=1.0)[:, None]], 1)


def reset_push(env, env_ids, from_start=0.55):
    dev, r, n = env.device, _robot(env), len(env_ids); push_ref(env)
    if not hasattr(env, "_pb"):
        z = np.load(os.path.join(V.HERE, "push_bank.npz")); env._pb = [torch.tensor(z[k], device=dev) for k in ("lying", "way")]
        env._up_now, env._ok = torch.zeros(env.num_envs, device=dev), 0.0
    else:
        m = (env.episode_length_buf[env_ids] > 0.9 * env.max_episode_length) & (env._push_t0[env_ids] == 0)
        if m.any():
            c = 0.998 ** int(m.sum()); env._ok = c * env._ok + (1 - c) * float(env._up_now[env_ids][m].mean())
    a = torch.rand(n, device=dev) < from_start
    s = env._pb[1][torch.randint(len(env._pb[1]), (n,), device=dev)]
    s[a] = env._pb[0][torch.randint(len(env._pb[0]), (int(a.sum()),), device=dev)]
    nj = r.data.joint_pos.shape[1]; yaw = (torch.rand(n, device=dev) - 0.5) * 6.28; z0 = torch.zeros_like(yaw)
    quat = quat_mul(quat_from_euler_xyz(z0, z0, yaw), s[:, 1:5] / s[:, 1:5].norm(dim=1, keepdim=True))
    pos = env.scene.env_origins[env_ids].clone(); pos[:, 2] += s[:, 0] + 0.001
    rv, c, sn = s[:, 5 + nj:11 + nj].clone(), torch.cos(yaw), torch.sin(yaw)
    for k in (0, 3):
        x, y = rv[:, k].clone(), rv[:, k + 1].clone(); rv[:, k], rv[:, k + 1] = c * x - sn * y, sn * x + c * y
    r.write_root_link_pose_to_sim(torch.cat([pos, quat], 1), env_ids=env_ids)
    r.write_root_link_velocity_to_sim(rv, env_ids=env_ids)
    r.write_joint_state_to_sim(s[:, 5:5 + nj] + (torch.rand(n, nj, device=dev) - 0.5) * 0.06, s[:, 11 + nj:11 + 2 * nj], env_ids=env_ids)
    env._push_t0[env_ids] = torch.where(a, torch.zeros(n, device=dev), s[:, -1])


def note_up(env, env_ids):
    if hasattr(env, "_up_now"):
        env._up_now = (standing(env) > 0.4).float()
        env.extras.setdefault("log", {})["StoodUp/from_lying"] = env._ok


def track_push(env):
    i = _joint_ids(env, LEGS); ref, t = push_ref(env)
    return torch.exp(-(_robot(env).data.joint_pos - ref)[:, i].square().mean(1) / 0.3 ** 2)


def push_cfg(play=False):
    act = PushActionCfg(entity_name="robot", actuator_names=(".*",), scale=0.35, use_default_offset=True)
    cfg = base_cfg(play, 5.0, act, clock=push_clock)
    burst(cfg.scene.entities["robot"], 1.3)                                   # 0.76-0.93 Nm with the spread below
    for k, a, b in (("servo_gain", "kp_range", (0.9, 1.1)), ("servo_torque", "effort_limit_range", (0.9, 1.1))):
        if k in cfg.events: cfg.events[k].params[a] = b
    for k in ("reset_base", "reset_robot_joints"):
        cfg.events.pop(k)
    cfg.events["reset_push"] = EventTermCfg(func=reset_push, mode="reset", params={"from_start": 1.0 if play else 0.55})
    cfg.events["note_up"] = EventTermCfg(func=note_up, mode="step", params={})
    if not play:
        cfg.events["push_robot"].params["velocity_range"] = {"x": (-.08, .08), "y": (-.08, .08), "yaw": (-.2, .2)}
    cfg.rewards.update({
        "track": Rew(func=track_push, weight=1.0),
        "rise": Rew(func=rise, weight=2.0), "weight_over_feet": Rew(func=weight_over_feet, weight=2.0),
        "body_clear": Rew(func=body_clear, weight=3.0), "standing": Rew(func=standing, weight=8.0),
        "home_when_up": Rew(func=home_when_up, weight=1.5), "still_when_up": Rew(func=still_when_up, weight=-1.0),
        "out_of_reach": Rew(func=out_of_reach, weight=-0.3),
    })
    return cfg


# ================================================================ 2. kick a ball with the right foot
KICK_S = 2.0                       # the kick is over by then; afterwards: stand still


def kick_clock(env):
    return (_t(env) / KICK_S).clamp(max=1.0)[:, None]


def reset_ball(env, env_ids, noise=0.022):
    b, n = env.scene["ball"], len(env_ids)
    p = env.scene.env_origins[env_ids].clone()
    j = (torch.rand(n, 2, device=env.device) - 0.5) * 2 * noise
    p[:, 0] += BALL_XY[0] + j[:, 0]; p[:, 1] += BALL_XY[1] + j[:, 1]; p[:, 2] += BALL_R
    q = torch.zeros(n, 4, device=env.device); q[:, 0] = 1
    b.write_root_link_pose_to_sim(torch.cat([p, q], 1), env_ids=env_ids)
    b.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=env_ids)


def ball_forward(env, vmax=1.2):
    v = env.scene["ball"].data.root_link_lin_vel_w
    straight = torch.exp(-(v[:, 1] / (v[:, 0].abs() + 0.15)).square() / 0.1)
    return (v[:, 0].clamp(0, vmax) / vmax) * straight


def ball_state(env):
    b, r = env.scene["ball"].data, _robot(env).data
    return torch.cat([b.root_link_pos_w - r.root_link_pos_w, b.root_link_lin_vel_w], 1)


def left_foot_down(env):
    return feet_down(env)[:, 0] * (_t(env) < KICK_S)


def settle(env):
    return standing(env) * (_t(env) > 0.7 * KICK_S)


def drift(env):
    d = _robot(env).data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return (d.square().sum(1) / 0.05 ** 2).clamp(max=4)


def heading(env):
    return _robot(env).data.heading_w.square().clamp(max=1)


def kick_cfg(play=False):
    act = JointPositionActionCfg(entity_name="robot", actuator_names=(".*",), scale=0.35, use_default_offset=True)
    cfg = base_cfg(play, 4.0, act, clock=kick_clock)
    cfg.scene.entities["ball"] = EntityCfg(spec_fn=ball_spec, init_state=EntityCfg.InitialStateCfg(
        pos=(BALL_XY[0], BALL_XY[1], BALL_R), joint_pos={}, joint_vel={}))
    cfg.observations["critic"].terms["ball"] = Obs(func=ball_state)
    cfg.events["reset_base"].params["pose_range"].update(yaw=(-0.09, 0.09), roll=(-0.04, 0.04), pitch=(-0.04, 0.04))
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.06, 0.06)
    cfg.events["reset_ball"] = EventTermCfg(func=reset_ball, mode="reset", params={})
    cfg.events["ball_mass"] = EventTermCfg(mode="startup", func=dr.body_mass, params={
        "asset_cfg": SceneEntityCfg("ball", body_names=("ball",)), "operation": "scale", "ranges": (0.5, 2.0)})
    if not play:
        cfg.events["push_robot"].params["velocity_range"] = {"x": (-.08, .08), "y": (-.08, .08), "yaw": (-.2, .2)}
    cfg.rewards.update({
        "alive": Rew(func=mdp.is_alive, weight=1.0),
        "ball_forward": Rew(func=ball_forward, weight=12.0),
        "left_foot_down": Rew(func=left_foot_down, weight=1.0),
        "upright": Rew(func=lambda env: torch.exp(-(1 - upness(env)) / 0.02), weight=1.5),
        "settle": Rew(func=settle, weight=4.0),
        "drift": Rew(func=drift, weight=-0.3),
        "heading": Rew(func=heading, weight=-1.0),
        "fell": Rew(func=mdp.is_terminated, weight=-100.0),
    })
    cfg.terminations["fell"] = Term(func=fell)
    return cfg


# ================================================================ 3. dance
class DanceAction(JointPositionAction):
    """target = choreography(t) + scale * action."""

    def process_actions(self, actions):
        self._raw_actions[:] = actions
        self._processed_actions = self._raw_actions * self._scale + dance_ref(self._env)[0][:, self._target_ids]


class DanceActionCfg(JointPositionActionCfg):
    def build(self, env):
        return DanceAction(self, env)


def _dance_t(env):
    if not hasattr(env, "_dance_t0"):
        env._dance_t0 = torch.zeros(env.num_envs, device=env.device)
        jn = list(_robot(env).joint_names)
        env._dance_q = torch.tensor(DANCE.table(jn), dtype=torch.float, device=env.device)
        env._dance_feet = torch.tensor(DANCE.feet_table(), dtype=torch.float, device=env.device)
    return (_t(env) + env._dance_t0) % DANCE.T


def dance_ref(env):
    """(joint angles in the robot's joint order, feet that should be down) at the current time."""
    t = _dance_t(env)
    i = (t / DANCE.dt).round().long() % len(env._dance_q)
    return env._dance_q[i], env._dance_feet[i]


def dance_clock(env):
    p = 2 * math.pi * _dance_t(env)
    r = _robot(env)
    ref = dance_ref(env)[0] - r.data.default_joint_pos
    return torch.cat([ref, torch.stack([torch.sin(p / DANCE.T), torch.cos(p / DANCE.T),
                                        torch.sin(p / DANCE.beat / 2), torch.cos(p / DANCE.beat / 2)], 1)], 1)


def reset_dance(env, env_ids, from_start=0.3):
    _dance_t(env)
    n = len(env_ids)
    t0 = torch.rand(n, device=env.device) * DANCE.T
    t0[torch.rand(n, device=env.device) < from_start] = 0.0
    # only start in the middle where both feet are down
    i = (t0 / DANCE.dt).long() % len(env._dance_q)
    t0 = torch.where(env._dance_feet[i].min(1).values > 0.5, t0, torch.zeros_like(t0))
    env._dance_t0[env_ids] = t0
    i = (t0 / DANCE.dt).long() % len(env._dance_q)
    q = env._dance_q[i] + (torch.rand(n, env._dance_q.shape[1], device=env.device) - 0.5) * 0.06
    _robot(env).write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)


def track_joints(env, names, std):
    i = _joint_ids(env, names)
    e = (_robot(env).data.joint_pos - dance_ref(env)[0])[:, i].square().mean(1)
    return torch.exp(-e / std ** 2)


def feet_on_beat(env):
    return (feet_down(env) == dance_ref(env)[1]).float().mean(1)


def foot_lift(env):
    """height of the foot that should be up, full marks at 2 cm."""
    ref = dance_ref(env)[1]
    r = _robot(env)
    z = torch.stack([r.data.site_pos_w[:, r.site_names.index(f"{s}_foot"), 2] for s in ("left", "right")], 1)
    return ((z / 0.02).clamp(0, 1) * (1 - ref)).sum(1)


def feet_slip(env):
    r = _robot(env)
    v = torch.stack([r.data.site_lin_vel_w[:, r.site_names.index(f"{s}_foot"), :2] for s in ("left", "right")], 1)
    return (v.square().sum(-1) * feet_down(env)).sum(1)


def dance_cfg(play=False):
    act = DanceActionCfg(entity_name="robot", actuator_names=(".*",), scale=0.2, use_default_offset=True)
    cfg = base_cfg(play, 10.0, act, clock=dance_clock)
    cfg.events["reset_dance"] = EventTermCfg(func=reset_dance, mode="reset", params={"from_start": 1.0 if play else 0.3})
    if not play:
        cfg.events["push_robot"].params["velocity_range"] = {"x": (-.1, .1), "y": (-.1, .1), "yaw": (-.2, .2)}
    head = ["neck_pitch", "head_pitch", "head_yaw"]
    cfg.rewards.update({
        "alive": Rew(func=mdp.is_alive, weight=1.0),
        "legs": Rew(func=track_joints, weight=3.0, params={"names": LEGS, "std": 0.15}),
        "head": Rew(func=track_joints, weight=1.5, params={"names": head, "std": 0.15}),
        "feet_on_beat": Rew(func=feet_on_beat, weight=1.5),
        "foot_lift": Rew(func=foot_lift, weight=6.0),
        "upright": Rew(func=lambda env: torch.exp(-(1 - upness(env)) / 0.02), weight=1.5),
        "feet_slip": Rew(func=feet_slip, weight=-0.5),
        "drift": Rew(func=drift, weight=-0.2),
        "heading": Rew(func=heading, weight=-0.5),
        "fell": Rew(func=mdp.is_terminated, weight=-100.0),
    })
    cfg.terminations["fell"] = Term(func=fell)
    return cfg


# ================================================================ 4. walk again, this time for the real world
def past_actions(env):
    """the two commands before the last one: with a lag of up to 3 control steps these are still on their way to the servos."""
    a = env.action_manager
    return torch.cat([a.prev_action, a.prev_prev_action], 1)


class lag_ramp:
    """start with 20 ms of lag at most and allow more only while the duck still walks as fast as it is told to."""

    def __init__(self, cfg, env):
        self.max, self.q = 4.0, 0.5

    def __call__(self, env, env_ids):
        cmd = env.command_manager.get_command("twist"); go = cmd[:, :2].norm(dim=1) > 0.08
        late = go & (env.episode_length_buf > 50)
        if late.any():
            e = (_robot(env).data.root_link_lin_vel_b[:, :2] - cmd[:, :2])[late].norm(dim=1) / cmd[late, :2].norm(dim=1)
            self.q = 0.998 * self.q + 0.002 * float((1 - e).clamp(min=0).mean())          # 1 = exactly as told, 0 = standing still
        self.max = min(LAG[1], self.max + 8 / (400 * 24)) if self.q > 0.45 else max(4.0, self.max - 8 / (800 * 24)) if self.q < 0.35 else self.max
        for a in _robot(env).actuators:
            if a._delay_buffer is not None: a._delay_buffer.max_lag = int(self.max)
        log = env.extras.setdefault("log", {}); log["Walk/lag_ms"], log["Walk/obeys"] = 5 * int(self.max), self.q


def walk_cfg(play=False):
    """the walking task without the body-speed reading and with everything a cheap robot on a real floor throws at it."""
    cfg = V.duck13_flat_env_cfg(play=play)
    add_lag(cfg.scene.entities["robot"])
    a, c = cfg.observations["actor"].terms, cfg.observations["critic"].terms
    a.pop("base_lin_vel")
    a["base_ang_vel"].func, a["base_ang_vel"].params = imu_gyro, {}
    a["projected_gravity"].func, a["projected_gravity"].params = imu_gravity, {}
    a["joint_pos"].noise = Unoise(n_min=-.03, n_max=.03)
    a["past_actions"] = Obs(func=past_actions)
    for act in cfg.scene.entities["robot"].articulation.actuators:
        object.__setattr__(act, "delay_update_period", 800)                    # a servo's lag is its own; redraw it every 4 s
    if not play and REAL:
        cfg.events["lag_ramp"] = EventTermCfg(func=lag_ramp, mode="step", params={})
    cfg.rewards["track_linear_velocity"].params["std"] = 0.14
    cfg.rewards["track_linear_velocity"].weight = 3.0
    cfg.events.update(servo_events())
    cfg.events["trunk_mass"] = EventTermCfg(mode="startup", func=dr.body_mass, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)), "operation": "add", "ranges": (0.0, 0.2)})
    cfg.events["foot_friction"].params["ranges"] = (0.3, 1.2)
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(6.0, 6.0), border_width=4.0, num_rows=6, num_cols=6, curriculum=False, sub_terrains={
            "flat": BoxFlatTerrainCfg(proportion=0.4),
            "bumps": HfRandomUniformTerrainCfg(proportion=0.4, noise_range=(0.0, 0.008), noise_step=0.001, horizontal_scale=0.1, vertical_scale=0.001),
            "slope": HfPyramidSlopedTerrainCfg(proportion=0.2, slope_range=(0.0, 0.07), platform_width=0.5, horizontal_scale=0.1, vertical_scale=0.001)})
    cfg.sim.njmax, cfg.sim.nconmax = 300, 80
    if play:
        cfg.scene.terrain.terrain_type, cfg.scene.terrain.terrain_generator = "plane", None
    return cfg


def ppo(name, iters, std=1.0, ent=0.005, gamma=0.99):
    c = V.duck13_ppo_cfg()
    c.experiment_name, c.max_iterations = name, iters
    c.actor.distribution_cfg["init_std"] = std
    c.algorithm.entropy_coef, c.algorithm.gamma = ent, gamma
    return c


for _id, _f, _c in (("Duck13-PushUp", push_cfg, ppo("duck13_pushup", 1500, 0.35, 0.002, 0.995)),
                    ("Duck13-GetUp", getup_cfg, ppo("duck13_getup", 2500, 0.8, 0.001, 0.995)),
                    ("Duck13-Kick", kick_cfg, ppo("duck13_kick", 1200, 0.8)),
                    ("Duck13-Dance", dance_cfg, ppo("duck13_dance", 1200, 0.5)),
                    ("Duck13-WalkReal", walk_cfg, ppo("duck13_walkreal", 1500, 0.5, 0.005))):
    register_mjlab_task(task_id=_id, env_cfg=_f(), play_env_cfg=_f(play=True), rl_cfg=_c, runner_cls=VelocityOnPolicyRunner)
