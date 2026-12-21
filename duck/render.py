"""Render duck.xml standing in a crouch, plus every printable part laid out -> renders/*.png"""
import os, json
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, imageio
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
os.makedirs("renders", exist_ok=True)

m = mujoco.MjModel.from_xml_path("duck.xml")
d = mujoco.MjData(m)
r = mujoco.Renderer(m, 960, 960)
names = [m.actuator(i).name for i in range(m.nu)]
ctrl = np.zeros(m.nu)
for s in "lr":
    ctrl[names.index(f"{s}_hip_pitch")] = -0.4
    ctrl[names.index(f"{s}_knee")] = 0.8
    ctrl[names.index(f"{s}_ankle")] = -0.4
ctrl[names.index("neck_pitch")] = 0.35        # head forward like a duck
ctrl[names.index("head_pitch")] = -0.35
d.qpos[2] = 0.42
for _ in range(1500):
    d.ctrl[:] = ctrl
    mujoco.mj_step(m, d)
top = max(d.geom_xpos[i][2] for i in range(m.ngeom))
print(f"standing (crouched) height ~{top*1000:.0f} mm, mass {sum(m.body_mass)*1000:.0f} g, upright "
      f"{d.xmat[m.body('torso').id].reshape(3,3)[2,2] > 0.9}")
for n, az, el in (("front", 180, -8), ("side", 90, -8), ("iso", 140, -18), ("back", 20, -12)):
    cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = az, el, 1.05
    cam.lookat[:] = (0, 0, 0.24)
    r.update_scene(d, cam); imageio.imwrite(f"renders/duck_{n}.png", r.render())

# parts laid out on a plate
parts = [p for p in json.load(open("parts.json")) if not p.startswith("_")]
cols = 5
xml = ['<mujoco><compiler meshdir="parts"/><visual><global offwidth="1600" offheight="1200"/></visual><asset>']
xml += [f'<mesh name="{p}" file="{p}.stl" scale="0.001 0.001 0.001"/>' for p in parts]
xml += ['</asset><worldbody><light pos="0 0 3" dir="0 0 -1"/><geom type="plane" size="2 2 .1" rgba=".25 .3 .35 1"/>']
for i, p in enumerate(parts):
    x, y = (i % cols) * 0.16 - 0.32, -(i // cols) * 0.16 + 0.24
    xml.append(f'<body pos="{x} {y} 0.06"><geom type="mesh" mesh="{p}" rgba="1 .78 .12 1"/></body>')
xml.append('</worldbody></mujoco>')
mp = mujoco.MjModel.from_xml_string("".join(xml))
dp = mujoco.MjData(mp); mujoco.mj_forward(mp, dp)
rp = mujoco.Renderer(mp, 1200, 1600)
cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = 90, -60, 1.25; cam.lookat[:] = (0, 0.02, 0)
rp.update_scene(dp, cam); imageio.imwrite("renders/parts_plate.png", rp.render())
print("parts:", ", ".join(parts))
