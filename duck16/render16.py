"""Render the 1.6x look-alike standing in WonderDuck's home pose -> renders/"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, imageio
from check16 import HOME  # noqa  (also prints the check)
m = mujoco.MjModel.from_xml_path("scene16.xml"); d = mujoco.MjData(m)
names = [m.actuator(i).name for i in range(m.nu)]
for n, v in HOME.items():
    d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
d.qpos[2] = 0.30
ctrl = np.array([HOME[n] for n in names])
for _ in range(1500):
    d.ctrl[:] = ctrl; mujoco.mj_step(m, d)
os.makedirs("renders", exist_ok=True)
r = mujoco.Renderer(m, 960, 960)
for n, az, el in (("iso", 140, -15), ("side", 90, -8), ("front", 180, -8)):
    c = mujoco.MjvCamera(); c.azimuth, c.elevation, c.distance = az, el, 1.0
    c.lookat[:] = d.subtree_com[1] + np.array([0, 0, 0.05])
    r.update_scene(d, c); imageio.imwrite(f"renders/duck16_{n}.png", r.render())
