"""Place Open Duck Mini v2's body shells and hip pods (Apache-2.0, ../odm_source) on Duck13.

Duck13 keeps Open Duck Mini's joint axes 1:1, so its covers sit where they sat on the
original, in the zero pose.  Files are written in the zero-pose world frame (mm) as
parts/odm_<name>.stl, unchanged except for that placement.

    python odm_covers.py
"""
import os
import json
import numpy as np
import mujoco
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "odm_source", "robot.xml")
OUT = os.path.join(HERE, "parts", "odm_raw")      # carve13.py writes the fitted copies to parts/

# Open Duck Mini mesh -> Duck13 link
COVERS = {"body_front": "trunk", "body_middle_bottom": "trunk", "body_middle_top": "trunk", "body_back": "trunk",
          "battery_pack_lid": "trunk", "left_cache": "left_hip_pitch", "right_cache": "right_hip_pitch"}
COLOUR = {"left_cache": "cream", "right_cache": "cream", "body_front": "cream", "body_middle_top": "cream",
          "body_middle_bottom": "cream", "body_back": "cream", "battery_pack_lid": "graphite"}


def placed():
    m = mujoco.MjModel.from_xml_path(SRC)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    out = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        name = m.mesh(mid).name
        if name not in COVERS:
            continue
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        v = (m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]) * 1000
        f = m.mesh_face[fa:fa + fn]
        out[name] = trimesh.Trimesh(v, f, process=True)
    # the right hip pod is the left one mirrored (Open Duck Mini's right copy sits ~1 mm off)
    r = out["left_cache"].copy()
    r.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))
    out["right_cache"] = r
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    info = {}
    for name, t in placed().items():
        t.export(os.path.join(OUT, f"odm_{name}.stl"))
        info[f"odm_{name}"] = dict(kind="cover", link=COVERS[name], source="Open Duck Mini v2 (Apache-2.0)",
                                   grams=round(abs(t.volume) / 1000 * 1.24 * 0.45, 1),
                                   size_mm=[round(float(x), 1) for x in t.extents], watertight=bool(t.is_watertight),
                                   colour=COLOUR[name])
        print(name, info[f"odm_{name}"])
    path = os.path.join(HERE, "parts.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(info)
    json.dump(old, open(path, "w"), indent=1)
