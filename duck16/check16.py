"""Can the 13 servos (8 MG996R, 2 MG90S, 3 SG90) carry the 1.6x WonderDuck look-alike?

1. stands on the floor in WonderDuck's home pose (real contacts, our servo models);
2. one-leg stance worked out statically (COM kept over the stance sole by the
   policy; 30 mm fore-aft / 20 mm sideways freedom), over several swing poses;
3. neck and head held out at every angle in their ranges (servo load on top of the
   counterbalance springs).
    python check16.py
"""
import itertools
import numpy as np
import mujoco
from build_model import SERVO, JOINT_SERVO, key_of

m = mujoco.MjModel.from_xml_path("scene16.xml")
d = mujoco.MjData(m)
names = [m.actuator(i).name for i in range(m.nu)]
idx = {n: i for i, n in enumerate(names)}
hold = {n: SERVO[JOINT_SERVO[key_of(n)]]["hold"] for n in names}
G = np.array([0, 0, -9.81])
HOME = {"left_hip_yaw": -0.0107, "left_hip_roll": -0.0736, "left_hip_pitch": -0.3866, "left_knee": 0.0,
        "left_ankle": 0.3866, "neck_pitch": 0.4111, "head_pitch": 0.3497, "head_yaw": 0.0,
        "right_hip_yaw": 0.0107, "right_hip_roll": 0.0736, "right_hip_pitch": 0.3866, "right_knee": 0.0,
        "right_ankle": -0.3866}


def below(b, root):
    while b > 0:
        if b == root:
            return True
        b = m.body_parentid[b]
    return False


def grav_torque(jname, d):
    """torque joint must hold against the weight of everything on the trunk side of it,
    for a chain standing on the left foot (or, for neck joints, everything beyond them)."""
    jid = m.joint(jname).id
    child = m.jnt_bodyid[jid]
    if jname.startswith("left_"):
        bodies = [b for b in range(1, m.nbody) if not below(b, child)]
    else:
        bodies = [b for b in range(1, m.nbody) if below(b, child)]
    t = sum(np.cross(d.xipos[b] - d.xanchor[jid], m.body_mass[b] * G) for b in bodies)
    return abs(d.xaxis[jid] @ t)


def set_pose(q):
    mujoco.mj_resetData(m, d)
    for n, v in q.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_forward(m, d)


worst = {n: 0.0 for n in names}
W = sum(m.body_mass) * 9.81

# 1. stand on the floor
mujoco.mj_resetData(m, d)
for n, v in HOME.items():
    d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
d.qpos[2] = 0.30
ctrl = np.array([HOME[n] for n in names])
for _ in range(1500):
    d.ctrl[:] = ctrl
    mujoco.mj_step(m, d)
stand = {n: abs(d.actuator_force[idx[n]]) for n in names}
up = d.xmat[m.body("trunk_base").id].reshape(3, 3)[2, 2] > 0.9
height = max(d.geom_xpos[g][2] for g in range(m.ngeom) if m.geom_bodyid[g] > 0)

# 2. one leg (left), statically
leg = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle"]
for lift, bend in itertools.product((0.2, 0.5), (-0.2, 0.0, 0.3)):
    q = dict(HOME)
    q["right_hip_pitch"] = HOME["right_hip_pitch"] + lift
    q["left_hip_pitch"] = HOME["left_hip_pitch"] - bend
    q["left_ankle"] = HOME["left_ankle"] + bend
    set_pose(q)
    for j in ("left_hip_yaw", "left_hip_pitch", "left_knee"):
        worst[j] = max(worst[j], grav_torque(j, d))
    worst["left_ankle"] = max(worst["left_ankle"], W * 0.030)
    child = m.jnt_bodyid[m.joint("left_hip_roll").id]
    w_above = sum(m.body_mass[b] for b in range(1, m.nbody) if not below(b, child)) * 9.81
    ry = d.xanchor[m.joint("left_hip_roll").id][1]
    com_y = d.subtree_com[m.body("trunk_base").id][1]
    worst["left_hip_roll"] = max(worst["left_hip_roll"], w_above * (abs(ry - com_y) + 0.020))

# 3. neck and head at every angle: what the servo must add on top of the counterbalance spring
def neck_need(j):
    dof = m.jnt_dofadr[m.joint(j).id]
    return abs(d.qfrc_bias[dof] - d.qfrc_spring[dof])


rng = {n: m.jnt_range[m.joint(n).id] for n in ("neck_pitch", "head_pitch")}
for a in np.linspace(*rng["neck_pitch"], 13):
    for b in np.linspace(*rng["head_pitch"], 13):
        q = dict(HOME)
        q["neck_pitch"], q["head_pitch"] = a, b
        set_pose(q)
        for j in ("neck_pitch", "head_pitch", "head_yaw"):
            worst[j] = max(worst[j], neck_need(j))
neck_typ = {"neck_pitch": 0.0, "head_pitch": 0.0}
for a in np.linspace(-0.6, 0.6, 7):
    for b in np.linspace(-0.6, 0.6, 7):
        q = dict(HOME)
        q["neck_pitch"] += a
        q["head_pitch"] += b
        set_pose(q)
        for j in neck_typ:
            neck_typ[j] = max(neck_typ[j], neck_need(j))

print(f"mass {sum(m.body_mass)*1000:.0f} g, height ~{height*1000:.0f} mm, stands in home pose: {up}\n")
print(f"{'joint':16s} {'servo':7s} {'hold':>5s} {'stand':>6s} {'worst':>6s}  load")
for n in names:
    if n.startswith("right"):
        continue
    w = max(stand[n], worst[n])
    print(f"{n:16s} {JOINT_SERVO[key_of(n)]:7s} {hold[n]:5.2f} {stand[n]:6.3f} {worst[n]:6.3f}  {100*w/hold[n]:4.0f}%")
print("\nneck within +-0.6 rad of home:  " + "  ".join(f"{j} {v:.3f} Nm ({100*v/hold[j]:.0f}%)" for j, v in neck_typ.items()))
