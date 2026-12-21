"""Close-up / hero renders of Duck13 standing at home -> renders/<tag>_hero.png, <tag>_face.png"""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, imageio
import build13 as B
tag = sys.argv[1] if len(sys.argv) > 1 else "duck13"
m = mujoco.MjModel.from_xml_path(os.path.join(B.HERE, "scene13.xml")); d = mujoco.MjData(m)
H = B.home_q(m)
for n, v in H.items():
    d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
mujoco.mj_forward(m, d)
d.qpos[2] -= min(d.site_xpos[m.site(f"{s}_foot").id][2] for s in ("left", "right")) - 0.001
ctrl = np.array([H.get(m.actuator(i).name, 0.0) for i in range(m.nu)])
for _ in range(800):
    d.ctrl[:] = ctrl; mujoco.mj_step(m, d)
r = mujoco.Renderer(m, 1200, 1200)
for name, az, el, dist, z in (("hero", 160, -8, 0.95, 0.25), ("face", 175, -5, 0.42, 0.43)):
    c = mujoco.MjvCamera(); c.azimuth, c.elevation, c.distance = az, el, dist
    c.lookat[:] = [d.xpos[1][0], d.xpos[1][1], z]
    r.update_scene(d, c); imageio.imwrite(f"renders/{tag}_{name}.png", r.render())
