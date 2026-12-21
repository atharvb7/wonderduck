"""Render Duck13 standing in its home pose -> renders/<tag>_grid.png (+ single views).
    python render13.py [tag] [--zero]"""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, imageio
from PIL import Image
import build13 as B

tag = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "duck13"
m = mujoco.MjModel.from_xml_path(os.path.join(B.HERE, "scene13.xml")); d = mujoco.MjData(m)
H = {} if "--zero" in sys.argv else B.home_q(m)
for n, v in H.items():
    d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
mujoco.mj_forward(m, d)
lowest = min(d.site_xpos[m.site(f"{s}_foot").id][2] for s in ("left", "right"))
d.qpos[2] -= lowest - 0.001
ctrl = np.array([H.get(m.actuator(i).name, 0.0) for i in range(m.nu)])
for _ in range(1000):
    d.ctrl[:] = ctrl; mujoco.mj_step(m, d)
up = d.xmat[1].reshape(3, 3)[2, 2]
print(f"trunk height {d.xpos[1][2]*1000:.0f} mm, upright {up:.3f}, stands: {up > 0.95}")
r = mujoco.Renderer(m, 700, 700)
ims = []
for n, az, el in (("iso", 150, -12), ("front", 180, -4), ("side", 90, -4), ("back", 330, -12)):
    c = mujoco.MjvCamera(); c.azimuth, c.elevation, c.distance = az, el, 1.05
    c.lookat[:] = [d.xpos[1][0], d.xpos[1][1], 0.24]
    r.update_scene(d, c); img = r.render(); ims.append(Image.fromarray(img))
    imageio.imwrite(f"renders/{tag}_{n}.png", img)
g = Image.new("RGB", (1400, 1400))
for i, im in enumerate(ims): g.paste(im, ((i % 2) * 700, (i // 2) * 700))
g.save(f"renders/{tag}_grid.png")
