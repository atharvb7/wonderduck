"""Duck13 shell clean-up, run after the covers are carved and cut (carve13, mounts13, elec13, neck13).

Carving a shell around the moving parts leaves knife edges where the cut grazes the wall: wedges that taper to
nothing.  A printer cannot make them (a 0.4 mm nozzle lays lines 0.4-0.45 mm wide), slicers drop or shred them,
and they are what snags first.  This removes every bit of a cover that is thinner than MIN_WALL - a morphological
opening: shrink the solid by MIN_WALL / 2, grow it back by the same.  What is left is always INSIDE the old shape,
so no clearance that was checked before can get worse; holes and inside corners keep their exact size.

    python clean13.py   -> rewrites the carved covers in parts/ (and the neck sleeve's print halves)
"""
import json
import os
import sys
import time

import manifold3d as mf
import numpy as np
import trimesh

import parts13 as P

M = mf.Manifold
MIN_WALL = 0.5
COVERS = ("odm_left_cache", "odm_right_cache", "odm_body_middle_bottom", "odm_body_middle_top", "neck_sleeve")


def load(path):
    t = trimesh.load(path)
    return M(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def opened(m, r=MIN_WALL / 2):
    ball = M.sphere(r, 8)
    out = m.minkowski_difference(ball).minkowski_sum(ball) ^ m       # ^ m: never outside the original, exactly
    bodies = sorted(out.decompose(), key=lambda b: -b.volume())
    keep = [b for b in bodies if b.volume() >= 30.0]
    return M.batch_boolean(keep, mf.OpType.Add), len(bodies) - len(keep)


if __name__ == "__main__":
    info = json.load(open(os.path.join(P.HERE, "parts.json")))
    names = sys.argv[1:] or COVERS
    for n in names:
        f = os.path.join(P.OUT, f"{n}.stl")
        t0 = time.time()
        m = load(f)
        o, dropped = opened(m)
        P.save(o, f)
        scale = info[n]["grams"] / max(m.volume(), 1e-9)
        info[n]["grams"] = round(o.volume() * scale, 1)
        if n == "neck_sleeve":
            P.save(o ^ P.box(-300, 300, 0, 300, 0, 900), os.path.join(P.OUT, "print", "neck_sleeve_a.stl"))
            P.save(o ^ P.box(-300, 300, -300, 0, 0, 900), os.path.join(P.OUT, "print", "neck_sleeve_b.stl"))
        print(f"{n:26s} removed {m.volume() - o.volume():7.1f} mm3 of feather edges ({100 * (1 - o.volume() / m.volume()):.2f} %), "
              f"{dropped} loose specks, {len(o.decompose())} solid, {time.time() - t0:.0f} s")
    json.dump(info, open(os.path.join(P.HERE, "parts.json"), "w"), indent=1)
