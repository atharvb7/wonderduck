"""Servo loads while Duck13 stands at home and while it is pushed through a squat/sway.
    python check13.py"""
import os
import numpy as np, mujoco
import build13 as B
m = mujoco.MjModel.from_xml_path(os.path.join(B.HERE, "scene13.xml")); d = mujoco.MjData(m)
H = B.home_q(m)
for n, v in H.items():
    d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
mujoco.mj_forward(m, d)
d.qpos[2] -= min(d.site_xpos[m.site(f"{s}_foot").id][2] for s in ("left", "right")) - 0.001
names = [m.actuator(i).name for i in range(m.nu)]
base = np.array([H[n] for n in names])
worst = np.zeros(m.nu); stand = np.zeros(m.nu)
T = 4000
for t in range(T):
    c = base.copy()
    if t > 1000:      # slow squat + sway + neck nod
        ph = 2 * np.pi * (t - 1000) / 1500
        for i, n in enumerate(names):
            k = B.key_of(n)
            if k == "hip_pitch": c[i] += -0.2 * (1 - np.cos(ph)) / 2
            if k == "knee": c[i] += 0.4 * (1 - np.cos(ph)) / 2
            if k == "ankle": c[i] += -0.2 * (1 - np.cos(ph)) / 2
            if k == "hip_roll": c[i] += 0.08 * np.sin(ph)
            if k == "neck_pitch": c[i] += 0.3 * np.sin(ph)
            if k == "head_pitch": c[i] += -0.3 * np.sin(ph)
    d.ctrl[:] = c
    mujoco.mj_step(m, d)
    f = np.abs(d.actuator_force)
    if 600 < t < 1000: stand = np.maximum(stand, f)
    if t > 1000: worst = np.maximum(worst, f)
up = d.xmat[1].reshape(3, 3)[2, 2]
print(f"mass {sum(m.body_mass)*1000:.0f} g, upright after test {up:.3f}")
print(f"{'joint':16s} {'servo':7s} hold  stand  worst  load")
for i, n in enumerate(names):
    if n.startswith("right_"): continue
    k = B.JOINT_SERVO[B.key_of(n)]; h = B.SERVO[k]["hold"]
    print(f"{n:16s} {k:7s} {h:.2f}  {stand[i]:.3f}  {worst[i]:.3f}  {100*worst[i]/h:4.0f}%")
