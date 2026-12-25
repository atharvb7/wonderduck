"""One Duck13 in plain MuJoCo (CPU), switching between its trained skills.

This is a second simulator loop, independent of the training code: every skill gets its observations rebuilt here
from the simulated sensors, the way the robot's own firmware will have to do it.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import torch

import duck13_skills as S
from mjlab.scene import Scene

V = S.V
POL = os.path.join(V.DUCK, "policy")
FILES = {"walk": "duck13_walk_4000.pt", "getup": "duck13_getup.pt", "kick": "duck13_kick.pt", "dance": "duck13_dance.pt",
         "pushup": "duck13_pushup.pt", "walkreal": "duck13_walkreal.pt"}


class Policy:
    def __init__(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
        self.mean, self.std = (sd[f"obs_normalizer._{k}"].numpy()[0] for k in ("mean", "std"))
        ks = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.")})
        self.layers = [(sd[f"mlp.{k}.weight"].numpy(), sd[f"mlp.{k}.bias"].numpy()) for k in ks]

    def __call__(self, o):
        x = (o - self.mean) / (self.std + 0.01)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))          # ELU
        return x


class DuckSim:
    DT, DEC = 0.005, 4                                                       # 200 Hz physics, 50 Hz control

    def __init__(self, files=None, seed=0, friction=0.8, extra_mass=0.0, ball_mass=0.03, noise=True):
        cfg = S.kick_cfg(play=True)
        scene = Scene(cfg.scene, "cpu")
        self._light(scene.spec)
        m = self.m = scene.compile()
        m.opt.timestep = self.DT; m.opt.iterations = 10; m.opt.ls_iterations = 20
        m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
        for s in ("left", "right"):
            m.geom(f"robot/{s}_foot_collision").friction[0] = friction
        t = m.body("robot/trunk").id
        m.body_mass[t] += extra_mass
        b = m.body("ball/ball").id
        m.body_inertia[b] *= ball_mass / m.body_mass[b]; m.body_mass[b] = ball_mass
        self.d = mujoco.MjData(m)
        self.rng, self.noise = np.random.default_rng(seed), noise
        r = scene["robot"]
        self.jn = list(r.joint_names)
        self.act_j = [int(i) for i in r.find_joints_by_actuator_names((".*",))[0]]      # joint of each action
        self.qa = np.array([m.jnt_qposadr[m.joint(f"robot/{j}").id] for j in self.jn])
        self.va = np.array([m.jnt_dofadr[m.joint(f"robot/{j}").id] for j in self.jn])
        self.ctrl_of = np.array([m.actuator(f"robot/{self.jn[j]}").id for j in self.act_j])
        self.home = np.array([V.HOME[j] for j in self.jn])
        self.root_q = m.jnt_qposadr[m.joint("robot/root").id]; self.root_v = m.jnt_dofadr[m.joint("robot/root").id]
        self.ball_q = m.jnt_qposadr[m.joint("ball/ball_joint").id]; self.ball_v = m.jnt_dofadr[m.joint("ball/ball_joint").id]
        self.trunk, self.head = t, m.body("robot/head_yaw").id
        self.dance_q = S.DANCE.table(self.jn)
        self.pol = {}
        for k, f in {**FILES, **(files or {})}.items():
            p = f if os.path.isabs(f) else os.path.join(POL, f)
            if os.path.exists(p):
                self.pol[k] = Policy(p)
        self.reset()

    @staticmethod
    def _light(spec):
        spec.visual.headlight.ambient = [0.4, 0.4, 0.4]; spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
        T = mujoco.mjtTexture
        for t in list(spec.textures):
            if t.type == T.mjTEXTURE_SKYBOX:
                spec.delete(t)
        spec.add_texture(name="sky_light", type=T.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[.90, .94, .98], rgb2=[.70, .80, .90], width=256, height=1536)
        spec.add_texture(name="floor_light", type=T.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[.86, .88, .91], rgb2=[.78, .81, .85], width=512, height=512)
        mat = spec.add_material(name="floor_light", texrepeat=[4, 4], texuniform=True, reflectance=0.05)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_light"
        for g in spec.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
                g.material = "floor_light"; g.rgba = [1, 1, 1, 1]

    # ---- state
    def reset(self, pos=(0, 0), rpy=(0, 0, 0), z=None, q=None, ball=None):
        mujoco.mj_resetData(self.m, self.d)
        d = self.d
        d.qpos[self.root_q:self.root_q + 2] = pos
        d.qpos[self.root_q + 2] = V.HOME_HEIGHT if z is None else z
        quat = np.zeros(4); mujoco.mju_euler2Quat(quat, np.array(rpy, float), "XYZ")
        d.qpos[self.root_q + 3:self.root_q + 7] = quat
        d.qpos[self.qa] = self.home if q is None else q
        self.place_ball(*(ball or (3.0, 3.0)))
        d.ctrl[self.ctrl_of] = d.qpos[self.qa][self.act_j]
        mujoco.mj_forward(self.m, d)
        self.last = np.zeros(13); self.mode = None; self._buf = []; self._rec = None; self.t_skill = 0.0; self.t = 0.0

    def place_ball(self, x, y):
        self.d.qpos[self.ball_q:self.ball_q + 7] = [x, y, S.BALL_R, 1, 0, 0, 0]
        self.d.qvel[self.ball_v:self.ball_v + 6] = 0

    @property
    def R(self): return self.d.xmat[self.trunk].reshape(3, 3)
    @property
    def pos(self): return self.d.xpos[self.trunk].copy()
    @property
    def yaw(self): return math.atan2(self.R[1, 0], self.R[0, 0])
    @property
    def up(self): return (1 + self.R[2, 2]) / 2
    @property
    def ball(self): return self.d.qpos[self.ball_q:self.ball_q + 3].copy()
    @property
    def ball_vel(self): return self.d.qvel[self.ball_v:self.ball_v + 3].copy()

    def sensor(self, n):
        s = self.m.sensor(f"robot/{n}")
        return self.d.sensordata[s.adr[0]:s.adr[0] + s.dim[0]].copy()

    def is_standing(self):
        v = np.linalg.norm(self.d.qvel[self.root_v:self.root_v + 3])
        return self.up > 0.985 and abs(self.pos[2] - V.HOME_HEIGHT) < 0.025 and v < 0.35

    lag = 0                                              # servo lag in 20 ms ticks, for tests

    def drive(self, target):
        """send joint targets (robot joint order), let 20 ms pass."""
        self._buf = (getattr(self, "_buf", []) + [np.asarray(target, float)])[-8:]
        self.d.ctrl[self.ctrl_of] = self._buf[max(0, len(self._buf) - 1 - self.lag)][self.act_j]
        mujoco.mj_step(self.m, self.d, self.DEC); self.t += self.DT * self.DEC; self.t_skill += self.DT * self.DEC

    # ---- one 50 Hz control step
    def step(self, skill, cmd=(0, 0, 0)):
        if skill != self.mode:
            self.mode, self.t_skill, self.last, self.last2, self.last3 = skill, 0.0, np.zeros(13), np.zeros(13), np.zeros(13)
        n = (lambda a, k: a + self.rng.uniform(-k, k, a.shape)) if self.noise else (lambda a, k: a)
        q, qd = self.d.qpos[self.qa], self.d.qvel[self.va]
        gyro, grav = n(self.sensor("imu_ang_vel"), .2), n(-self.R[2], .05)
        ref = self.home
        if skill == "walk":
            o = [n(self.sensor("imu_lin_vel"), .1), gyro, grav, n(q - self.home, .01), n(qd, 1.0), self.last, np.array(cmd, float)]
            scale = 0.25
        elif skill == "walkreal":                                # no body-speed reading: what the real duck can sense
            o = [gyro, grav, n(q - self.home, .03), n(qd, 1.0), self.last, np.array(cmd, float), self.last2, self.last3]
            scale = 0.25
        else:
            o = [gyro, grav, n(q - self.home, .02), n(qd, 1.0) * 0.1, self.last]
            scale = {"getup": 0.5, "kick": 0.35, "dance": 0.2, "pushup": 0.35}[skill]
            if skill == "kick":
                o.append(np.array([min(self.t_skill / S.KICK_S, 1.0)]))
            if skill == "pushup":
                if not hasattr(self, "_push"): self._push = S._push_table(self.jn)
                ref = self._push[min(int(round(self.t_skill / .02)), len(self._push) - 1)]
                o += [ref - self.home, np.array([min(self.t_skill / S.PUSH_T, 1.0)])]
            if skill == "dance":
                D = S.DANCE
                tt = self.t_skill % D.T; ref = self.dance_q[int(round(tt / D.dt)) % len(self.dance_q)]
                p = 2 * math.pi * tt
                o += [ref - self.home, np.array([math.sin(p / D.T), math.cos(p / D.T), math.sin(p / D.beat / 2), math.cos(p / D.beat / 2)])]
        a = self.pol[skill](np.concatenate(o))
        self.last3, self.last2, self.last = self.last2, self.last, a
        full = np.array(ref, float); full[self.act_j] += scale * a
        self.drive(full)

    def shove(self, vx=0, vy=0, wx=0, wy=0):
        self.d.qvel[self.root_v:self.root_v + 6] += [vx, vy, 0, wx, wy, 0]

    # ---- getting up: which way is it lying -> roll onto the front -> push up -> the learned policy catches it
    BURST = 1.4                                          # short pulls up to 0.91 Nm (the MG996R stalls at 1.08)

    def power(self, k):
        if not hasattr(self, "_nom"):
            self._nom = [a.copy() for a in (self.m.actuator_forcerange, self.m.actuator_gainprm[:, 0], self.m.actuator_biasprm[:, 1])]
        self.m.actuator_forcerange[:] = self._nom[0] * k; self.m.actuator_gainprm[:, 0] = self._nom[1] * k; self.m.actuator_biasprm[:, 1] = self._nom[2] * k

    def _moves(self):
        z = np.load(os.path.join(POL, "getup_moves.npz")); ix = self.jn.index; B7, B13 = [], []
        for j in ("hip_pitch", "knee", "ankle", "hip_roll", "hip_yaw"):
            v = np.zeros(13); v[ix("left_" + j)] = 1; v[ix("right_" + j)] = 1 if j not in ("hip_roll", "hip_yaw") else -1; B7.append(v)
            for x in ("left_", "right_"): v = np.zeros(13); v[ix(x + j)] = 1; B13.append(v)
        for j in ("neck_pitch", "head_pitch", "head_yaw"):
            v = np.zeros(13); v[ix(j)] = 1; B13.append(v)
            if j != "head_yaw": B7.append(v)
        lim = np.array([self.m.joint(f"robot/{j}").range for j in self.jn]); out = {}
        for k, B in (("push", B7), ("back", B13), ("left", B13)):
            K = z[k].reshape(len(B), -1); dt = float(z[k + "_dt"]); n = int((K.shape[1] - 1) * dt * 50)
            off = np.array([[np.interp(i * .02, np.arange(K.shape[1]) * dt, c) for c in K] for i in range(n)]) @ np.array(B)
            out[k] = np.clip(self.home + off, lim[:, 0] - .15, lim[:, 1] + .15)
        M = np.zeros((13, 13))                           # mirror image: left <-> right, sideways joints change sign
        for j, n in enumerate(self.jn):
            o = n.replace("left_", "R_").replace("right_", "left_").replace("R_", "right_"); M[ix(o), j] = -1 if ("roll" in n or "yaw" in n) else 1
        out["right"] = out["left"] @ M.T
        return out

    def recover_step(self):
        """one 20 ms step of getting up.  Returns a word for what it is doing, or 'up' once it stands steadily."""
        if not hasattr(self, "_mv"): self._mv = self._moves()
        st = self.__dict__.setdefault("_rec", None)
        if st is None: st = self._rec = dict(phase="look", i=0, ok=0, tries=0, q0=self.d.qpos[self.qa].copy()); self.power(self.BURST)
        g, i = self.R[2], st["i"]; st["i"] += 1                                      # g: world up seen from the body = accelerometer at rest
        def go(p): st.update(phase=p, i=0, q0=self.d.qpos[self.qa].copy())
        if st["phase"] == "look":                                                    # legs home, settle, then read the tilt sensor
            if i == 0 and self.up > .80: go("catch"); return "catching its balance"
            self.drive(st["q0"] + (self.home - st["q0"]) * min(1, i / 25))
            if i >= 45:
                st["tries"] += 1
                if self.up > .8: go("catch")
                elif -g[0] > .75: go("push")
                elif abs(g[1]) > .3: go("left" if g[1] < 0 else "right")              # on a side, or half on a side
                else: go("back")
            return "where am I?"
        if st["phase"] == "push" and "pushup" in self.pol:                           # guided push-up with corrections
            if i == 0: self.mode = None
            self.step("pushup"); st["ok"] = st["ok"] + 1 if self.is_standing() else 0
            if st["ok"] >= 25: self.tries = st["tries"]; self._rec = None; self.power(1.0); return "up"
            if i > 150 and self.up < .7 or i > 260: go("look")
            return "pushing up" if self.t_skill < 1.9 else "catching its balance"
        if st["phase"] in ("back", "left", "right", "push"):
            k = st["phase"]; self.drive(self._mv[k][i])
            if i == len(self._mv[k]) - 1: go("look" if k != "push" else "catch"); self.mode = None
            return "pushing up" if k == "push" else "rolling onto its front"
        self.step("getup"); st["ok"] = st["ok"] + 1 if self.is_standing() else 0
        if st["ok"] >= 25: self.tries = st["tries"]; self._rec = None; self.power(1.0); return "up"
        if i > 40 and self.up < .7 or i > 200: go("look")
        return "catching its balance"

    # ---- camera
    def renderer(self, w=1280, h=720):
        self._r = mujoco.Renderer(self.m, h, w); self._o = mujoco.MjvOption()
        self._o.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self._look = self.pos

    def frame(self, az=140, el=-14, dist=1.15, look=None):
        t = np.array(look if look is not None else [*self.pos[:2], 0.2]); self._look = self._look * 0.94 + t * 0.06
        c = mujoco.MjvCamera(); c.azimuth, c.elevation, c.distance = az, el, dist; c.lookat[:] = self._look
        self._r.update_scene(self.d, c, self._o); return self._r.render()
