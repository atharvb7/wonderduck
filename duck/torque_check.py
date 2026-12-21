"""Can the servos hold the duck (duck.xml)?

1. crouched stand on both feet (real floor contact);
2. one-leg stance on the left foot, worked out statically over a range of
   crouch / lean / swing-leg poses, assuming the policy keeps the centre of
   mass over the sole (with 30 mm fore-aft and 20 mm sideways freedom).
   Walking adds acceleration on top, so one-leg load should stay well under ~60 %.
    python torque_check.py
"""
import numpy as np
import mujoco
from servos import SERVOS

m = mujoco.MjModel.from_xml_path("duck.xml")
names = [m.actuator(i).name for i in range(m.nu)]
idx = {n: i for i, n in enumerate(names)}
KIND = {"hip_yaw": "MG90S", "hip_roll": "MG996R", "hip_pitch": "MG996R", "knee": "MG996R", "ankle": "MG996R",
        "neck_pitch": "SG90", "head_pitch": "SG90", "head_yaw": "SG90"}
kind = {n: KIND[n[2:] if n[:2] in ("l_", "r_") else n] for n in names}


def pose(crouch=0.45, lean=0.0, lift=0.0):
    c = np.zeros(m.nu)
    for s in "lr":
        a = crouch + (lift if s == "r" else 0)
        c[idx[f"{s}_hip_pitch"]] = -a
        c[idx[f"{s}_knee"]] = 2 * a
        c[idx[f"{s}_ankle"]] = -a
    c[idx["l_hip_roll"]] = lean          # stance hip tilts the body over the left foot
    c[idx["r_hip_roll"]] = 0.15          # swing leg swings out a little
    return c


def run(m, d, ctrl, secs):
    pk = np.zeros(m.nu)
    for _ in range(int(secs / m.opt.timestep)):
        d.ctrl[:] = ctrl
        mujoco.mj_step(m, d)
        np.maximum(pk, np.abs(d.actuator_force), out=pk)
    return pk


def _below(m, b, root):
    """True if body b is root or a descendant of root."""
    while b > 0:
        if b == root:
            return True
        b = m.body_parentid[b]
    return False


def upright(m, d):
    return d.xmat[m.body("torso").id].reshape(3, 3)[2, 2] > 0.9


# --- 1. crouched stand on the floor
results = {}
for crouch in (0.3, 0.45, 0.6):
    d = mujoco.MjData(m)
    d.qpos[2] = 0.42
    run(m, d, pose(crouch), 2.0)
    results[crouch] = (run(m, d, pose(crouch), 1.0), upright(m, d), d.qpos.copy())
stand = np.max([r[0] for r in results.values()], axis=0)
stand_ok = all(r[1] for r in results.values())

# --- 2. one-leg stance, worked out statically.
# Standing on the left foot, each left-leg joint must hold the weight of
# everything on the torso side of it.  For joint j at point p with axis a:
#     tau_j = a . sum_b (c_b - p) x (m_b g)      over bodies not below j.
# The ankle also has to push the centre of pressure around the sole; we allow
# the COM to sit up to 30 mm in front of / behind the ankle.
G = np.array([0, 0, -9.81])
d = mujoco.MjData(m)
worst = np.zeros(m.nu)
chain = ["l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ankle"]
for crouch in (0.3, 0.45, 0.6):
    for lean in (-0.3, -0.15, 0.0, 0.15, 0.3):
        for lift in (0.2, 0.5):
            mujoco.mj_resetData(m, d)
            for i, n in enumerate(names):
                d.qpos[m.jnt_qposadr[m.joint(n).id]] = pose(crouch, lean, lift)[i]
            mujoco.mj_forward(m, d)
            below = set()
            tau = {}
            for j in reversed(chain):              # from the foot up
                jid = m.joint(j).id
                child = m.jnt_bodyid[jid]
                sub = [b for b in range(m.nbody) if b == child or child in _anc(m, b)] if False else None
                pj = d.xanchor[jid]
                aj = d.xaxis[jid]
                bodies = [b for b in range(1, m.nbody) if not _below(m, b, child)]
                t = sum(np.cross(d.xipos[b] - pj, m.body_mass[b] * G) for b in bodies)
                tau[j] = abs(aj @ t)
            W = sum(m.body_mass) * 9.81
            tau["l_ankle"] = W * 0.030              # COP freedom, not the lever of this exact pose
            # hip roll: balanced means the COM (near the centre line) sits over the sole, so the
            # weight above the roll joint acts at the hip's sideways offset; allow 20 mm more
            child = m.jnt_bodyid[m.joint("l_hip_roll").id]
            w_above = sum(m.body_mass[b] for b in range(1, m.nbody) if not _below(m, b, child)) * 9.81
            com_y = d.subtree_com[m.body("torso").id][1]
            ry = d.xanchor[m.joint("l_hip_roll").id][1]
            tau["l_hip_roll"] = w_above * (abs(ry - com_y) + 0.020)
            for j, v in tau.items():
                worst[idx[j]] = max(worst[idx[j]], v)

print(f"total mass {sum(m.body_mass)*1000:.0f} g   crouched stands upright: {stand_ok}\n")
print(f"{'joint':12s} {'servo':7s} {'hold':>5s} {'stand':>6s} {'1-leg':>6s}  load")
for n in names:
    h = SERVOS[kind[n]]["hold"]
    w = max(stand[idx[n]], worst[idx[n]])
    print(f"{n:12s} {kind[n]:7s} {h:5.2f} {stand[idx[n]]:6.3f} {worst[idx[n]]:6.3f}  {100*w/h:4.0f}%")
