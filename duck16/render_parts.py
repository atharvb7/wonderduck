"""Render the printed structure + servos assembled in the home pose, and the parts laid out.
    python render_parts.py  -> renders/assembly_*.png, renders/parts_plate16.png
"""
import os, json, tempfile
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, imageio
import fit16 as F
import parts16 as P

tmp = tempfile.mkdtemp()
pose = F.poses(F.HOME)
lo_z = 1e9
geoms, assets = [], []
for name, (man, link) in F.items.items():
    w = F.moved(man, link, pose)
    lo_z = min(lo_z, w.bounding_box()[2])
    fn = name.replace(":", "_")
    P.save(w, os.path.join(tmp, fn + ".stl"))
    assets.append(f'<mesh name="{fn}" file="{fn}.stl" scale=".001 .001 .001"/>')
    import shells16 as _S
    base = name.split(":", 1)[-1]
    col = _S.COLOUR.get(base, "cream") if name.startswith("shell:") else (
        "orange" if base.endswith("_foot") else "black" if name.startswith("servo:") else "graphite")
    rgba = {"cream": "0.95 0.93 0.88 1", "graphite": "0.22 0.23 0.26 1", "orange": "1 0.52 0.1 1",
            "white": "1 1 1 1", "black": "0.06 0.06 0.07 1"}[col]
    geoms.append(f'<geom type="mesh" mesh="{fn}" rgba="{rgba}"/>')
xml = f"""<mujoco><compiler meshdir="{tmp}"/>
<visual><global offwidth="1200" offheight="1200"/><headlight ambient=".35 .35 .35"/></visual>
<asset>{''.join(assets)}</asset>
<worldbody><light pos=".3 -.5 1.5" dir="-.2 .3 -1" directional="true"/>
<geom type="plane" size="1 1 .1" rgba=".2 .27 .33 1" pos="0 0 {lo_z/1000:.4f}"/>
<body>{''.join(geoms)}</body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 1100, 1100)
os.makedirs("renders", exist_ok=True)
import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "assembly"
for n, az, el in (("iso", 140, -18), ("front", 180, -5), ("side", 90, -5), ("back", 35, -25)):
    c = mujoco.MjvCamera(); c.azimuth, c.elevation, c.distance = az, el, 1.0
    c.lookat[:] = (-0.02, 0, (lo_z / 1000) + 0.22)
    r.update_scene(d, c); imageio.imwrite(f"renders/{TAG}_{n}.png", r.render())
print("assembly rendered")
