"""Duck13 manufacturing QA (runs after the build; fit13 covers moving-part collisions):
  1. every part is ONE solid (no floating bits; specks < 30 mm3 are dropped from the STL)
  2. no servo body (with tabs and horn) intrudes into ANY printed part, its own carrier included
Exit code 1 on any failure.
"""
import glob
import os
import sys
import numpy as np
import trimesh
import manifold3d as mf
import parts13 as P

HERE = os.path.dirname(os.path.abspath(__file__))
M = mf.Manifold
SPECK = 30.0
SKIP = ("screen_preview", "screen_bg")


def files():
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "parts", "*.stl")) + glob.glob(os.path.join(HERE, "parts", "print", "*.stl"))):
        n = os.path.basename(f)[:-4]
        if n in SKIP or (n == "neck_sleeve" and "print" not in f):
            continue
        out[n] = f
    return out


def main():
    bad = 0
    mans = {}
    for n, f in files().items():
        t = trimesh.load(f)
        bodies = [b for b in t.split(only_watertight=False)]
        keep = [b for b in bodies if abs(b.volume) >= SPECK]
        if len(keep) != len(bodies):
            t = trimesh.util.concatenate(keep)
            t.export(f)
        if len(keep) > 1 and not n.startswith("comp_"):      # comp_*: envelopes of bought parts, never printed
            bad += 1
            print(f"FAIL {n}: {len(keep)} separate solids " + ", ".join(f"{b.volume:.0f}mm3@{np.round(b.centroid, 0).tolist()}" for b in keep))
        mans[n] = M(mf.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))
    for name, (man, link, k) in P.servo_bodies().items():
        for pn, pm in mans.items():
            v = (man ^ pm).volume()
            if v > 0.5:
                bad += 1
                print(f"FAIL servo {name} ({k}) intrudes {v:.1f} mm3 into {pn}")
    # 3. assembly: each caged servo must slide into its cage along its shaft direction (the cage's open side)
    from servokit import place, servo_body, mirror_T, M as MM
    import servokit as K
    for j, (k, T) in P.SV.items():
        if j == "hip_yaw":
            continue                      # stands on floor pads: lowered straight down onto the floor
        sides = (("left", T), ("right", mirror_T(T))) if j in P.LEG else (("", T),)
        for side, TT in sides:
            sw = place(K.insertion_sweep(k), TT)
            carrier = P.link_name(P.CARRIER[j], side)
            for pn, pm in mans.items():
                if P.LINK_OF.get(pn.split("_", 1)[1] if pn.startswith(("left_", "right_")) else pn) is None:
                    continue
                if P.part_link(pn) != carrier:
                    continue
                v = (sw ^ pm).volume()
                if v > 1.0:
                    bad += 1
                    bbx = np.round(np.array((sw ^ pm).bounding_box()), 1).tolist()
                    print(f"FAIL insert {side}_{j} ({k}): path blocked by {pn} {v:.0f} mm3 at {bbx}")
    # 4. no two printed parts occupy the same space in the assembled (zero) pose
    import itertools
    names = [n for n in mans if n != "neck_sleeve"]
    boxes = {n: np.array(mans[n].bounding_box()) for n in names}
    for a, b in itertools.combinations(names, 2):
        A, B = boxes[a], boxes[b]
        if np.any(A[:3] > B[3:]) or np.any(B[:3] > A[3:]):
            continue
        v = (mans[a] ^ mans[b]).volume()
        if v > 0.5:
            bad += 1
            print(f"FAIL overlap {a} x {b}: {v:.1f} mm3 at {np.round(np.array((mans[a] ^ mans[b]).bounding_box()), 1).tolist()}")
    print("QA:", "all parts single solids, servo pockets clear, every servo slides in, no part overlaps another" if not bad else f"{bad} problems")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
