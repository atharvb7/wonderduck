"""Duck13 neck sleeve (our design): a soft rounded sleeve over the neck link's brackets,
cut wherever the body or head-mount would pass through it across the neck ranges.
Prints as two halves split on the y = 0 plane; glue them around the neck.

    python neck13.py     (after build13.py)  -> parts/neck_sleeve.stl, parts/print/neck_sleeve_a|b.stl
"""
import json
import os
import numpy as np
import manifold3d as mf

import build13 as B
import parts13 as P
import carve13 as C

M = mf.Manifold
PAD, WALL = 4.0, 1.2


def sphere_pts(r, n=60):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return r * np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def inflate(m, r):
    v = np.asarray(m.hull().to_mesh().vert_properties)[:, :3]
    return M.hull_points((v[:, None, :] + sphere_pts(r)[None]).reshape(-1, 3))


if __name__ == "__main__":
    its = {k: (v[0], v[1]) for k, v in B.items().items() if k not in ("screen_preview", "screen_bg", "neck_sleeve")}
    core = M.batch_boolean([g for g, l in its.values() if l == "neck_pitch"], mf.OpType.Add)
    sleeve = inflate(core, PAD) - inflate(core, PAD - WALL)
    movers = {k: v for k, v in its.items() if v[1] in ("trunk", "head_pitch", "head_yaw")}
    import itertools
    grid = [{**C.HOME, "neck_pitch": a, "head_pitch": h, "head_yaw": 0.0}
            for a, h in itertools.product(C.lin("neck_pitch", 11), C.lin("head_pitch", 13))]
    out, n = C.carve(sleeve, "neck_pitch", movers, grid)
    P.save(out, os.path.join(P.OUT, "neck_sleeve.stl"))
    os.makedirs(os.path.join(P.OUT, "print"), exist_ok=True)
    P.save(out ^ P.box(-300, 300, 0, 300, 0, 900), os.path.join(P.OUT, "print", "neck_sleeve_a.stl"))
    P.save(out ^ P.box(-300, 300, -300, 0, 0, 900), os.path.join(P.OUT, "print", "neck_sleeve_b.stl"))
    info = json.load(open(os.path.join(B.HERE, "parts.json")))
    b = np.array(out.bounding_box())
    info["neck_sleeve"] = dict(kind="shell", link="neck_pitch", design="own", colour="cream",
                               grams=round(out.volume() / 1000 * 1.24, 1),
                               size_mm=[round(float(v), 1) for v in b[3:] - b[:3]], watertight=True,
                               note="two halves in parts/print/, glue around the neck")
    json.dump(info, open(os.path.join(B.HERE, "parts.json"), "w"), indent=1)
    print("neck_sleeve", info["neck_sleeve"], f"({n} swept solids)")
