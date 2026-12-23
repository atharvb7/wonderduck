"""Fit Open Duck Mini's covers to Duck13's own brackets.

Each cover keeps its shape; only where one of our moving parts would pass through it
(sampled across the joint ranges, plus CLEAR mm) is material removed.
Reads parts/odm_raw/odm_*.stl (from odm_covers.py), writes parts/odm_*.stl.

    python carve13.py      (after parts13.py, odm_covers.py, build13.py)
"""
import itertools
import json
import os
import numpy as np
import manifold3d as mf
import mujoco

import build13 as B
import parts13 as P

M = mf.Manifold
CLEAR = 1.2
RAW = os.path.join(P.OUT, "odm_raw")
m = mujoco.MjModel.from_xml_path(os.path.join(B.HERE, "duck13.xml"))
d = mujoco.MjData(m)


def poses(q):
    mujoco.mj_resetData(m, d)
    for n, v in q.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_forward(m, d)
    return {m.body(b).name: (d.xpos[b] * 1000, d.xmat[b].reshape(3, 3).copy()) for b in range(1, m.nbody)}


ZERO = poses({})
HOME = B.home_q(m)


def rel(pose, src, dst):
    """map: src-link solid (zero-pose world) -> where it is, seen from dst link (zero-pose world)."""
    p0s, R0s = ZERO[src]; ps, Rs = pose[src]
    p0d, R0d = ZERO[dst]; pd, Rd = pose[dst]
    A = R0d @ Rd.T @ Rs @ R0s.T
    b = R0d @ Rd.T @ (ps - Rs @ R0s.T @ p0s - pd) + p0d
    return np.hstack([A, b[:, None]])


def lin(n, k):
    return list(np.linspace(*m.jnt_range[m.joint(n).id], k))


def leg_grid(s):
    J = lambda j: f"{s}_{j}"
    out = []
    for y, r, p in itertools.product(lin(J("hip_yaw"), 5), lin(J("hip_roll"), 5), lin(J("hip_pitch"), 7)):
        out.append({**HOME, J("hip_yaw"): y, J("hip_roll"): r, J("hip_pitch"): p})
    for p, k in itertools.product(lin(J("hip_pitch"), 5), lin(J("knee"), 15)):
        out.append({**HOME, J("hip_pitch"): p, J("knee"): k})
    return out


def neck_grid():
    return [{**HOME, "neck_pitch": n, "head_pitch": h, "head_yaw": y}
            for n, h, y in itertools.product(lin("neck_pitch", 9), lin("head_pitch", 5), (0.0,))]


SHIFTS = [np.zeros(3)] + [s * CLEAR * e for e in np.eye(3) for s in (-1, 1)]


def carve(cover, link, movers, grid):
    cb = np.array(cover.bounding_box())
    pieces, seen = [], set()
    for q in grid:
        pose = poses(q)
        for name, (man, mlink) in movers.items():
            if mlink == link:
                continue
            T = rel(pose, mlink, link)
            key = (name, tuple(np.round(T.ravel(), 2)))
            if key in seen:
                continue
            seen.add(key)
            w = man.transform(T)
            wb = np.array(w.bounding_box())
            if np.any(wb[3:] + CLEAR < cb[:3]) or np.any(wb[:3] - CLEAR > cb[3:]):
                continue
            if (w ^ cover).volume() < 0.01 and all((w.translate(tuple(s)) ^ cover).volume() < 0.01 for s in SHIFTS[1:]):
                continue
            for s in SHIFTS:
                pieces.append(w.translate(tuple(s)))
    if not pieces:
        return cover, 0
    cut = M.batch_boolean(pieces, mf.OpType.Add)
    out = cover - cut
    parts = sorted(out.decompose(), key=lambda q: -q.volume())
    return parts[0] + M.batch_boolean(parts[1:], mf.OpType.Add) if len(parts) > 1 and parts[1].volume() > 50 else parts[0], len(pieces)


if __name__ == "__main__":
    its = {k: (v[0], v[1]) for k, v in B.items().items() if k not in ("screen_preview", "screen_bg")}
    its.update(P.hardware())                # the covers must clear screw heads and bushings too
    info = json.load(open(os.path.join(B.HERE, "parts.json")))
    legs = {k: v for k, v in its.items() if v[1].startswith(("left_", "right_"))}
    neck = {k: v for k, v in its.items() if v[1] in ("neck_pitch", "head_pitch", "head_yaw")}
    for name in sorted(n for n in info if n.startswith("odm_")):
        cover = B.load(os.path.join(RAW, f"{name}.stl"))
        link = info[name]["link"]
        if link == "trunk":
            grid = leg_grid("left") + leg_grid("right") + neck_grid()
            movers = {**legs, **{k: v for k, v in its.items() if v[1] in ("neck_pitch", "head_pitch")}}
        else:
            s = link.split("_")[0]
            grid = leg_grid(s)
            movers = {k: v for k, v in legs.items() if v[1].startswith(s + "_")}
        before = cover.volume()
        out, n = carve(cover, link, movers, grid)
        P.save(out, os.path.join(P.OUT, f"{name}.stl"))
        info[name]["grams"] = round(out.volume() / 1000 * 1.24 * 0.45, 1)
        info[name]["note"] = f"Open Duck Mini v2 (Apache-2.0), cut {before - out.volume():.0f} mm3 to clear Duck13's brackets"
        print(f"{name:26s} removed {before - out.volume():7.0f} mm3  ({n} swept solids)", flush=True)
    json.dump(info, open(os.path.join(B.HERE, "parts.json"), "w"), indent=1)
