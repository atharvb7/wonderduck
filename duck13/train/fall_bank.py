"""Start poses for the stand-up task, computed once on the CPU -> fall_bank.npz.
  kind 0  lying: dropped in a random direction with random legs and left to settle for 1.2 s
  kind 1  leaning: tilted 0-100 degrees in any direction, legs anywhere, lowest point just touching the floor
  kind 2  on the way up from the front: soles flat, body leaning 0-95 degrees forward, down to the head as a prop
  kind 3  on the way up from the back: soles flat, leaning 0-80 degrees backward, down to sitting on the tail
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))

def tilt_quat(angle, az):
    return np.array([np.cos(angle / 2), -np.sin(az) * np.sin(angle / 2), np.cos(az) * np.sin(angle / 2), 0])   # falls towards azimuth az

def make(a):
    kind, n, seed = a
    sys.path.insert(0, HERE)
    import mujoco, duck_sim as D
    s = D.DuckSim(files={}, seed=seed); m, d, r = s.m, s.d, np.random.default_rng(seed)
    lim = np.array([m.joint(f"robot/{j}").range for j in s.jn]); out = []
    hull = [g for g in range(m.ngeom) if m.geom(g).name.startswith("robot/") and m.geom(g).name.endswith("_collision")]
    def lowest():
        z = []
        for g in hull:
            R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                i = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
                z.append((v @ R[2]).min() + p[2])
            else: z.append(p[2] - np.abs(R[2]) @ m.geom_size[g])
        return min(z)
    row = lambda _=0: np.r_[d.qpos[s.root_q + 2:s.root_q + 7], d.qpos[s.qa], np.zeros(19)]
    while len(out) < n:
        if kind >= 2:                                                       # spread evenly over lean and over how far the weight is off the feet
            q = s.home + r.uniform(-.05, .05, 13); hp, kn, an = (r.uniform(*lim[s.jn.index(f"left_{j}")]) for j in ("hip_pitch", "knee", "ankle"))
            p = -(hp + kn + an)
            if not ((0 if kind == 2 else -1.4) < p < (1.70 if kind == 2 else 0)): continue
            for x in ("left", "right"):
                for j, v in (("hip_pitch", hp), ("knee", kn), ("ankle", an)): q[s.jn.index(f"{x}_{j}")] = np.clip(v + r.uniform(-.06, .06), *lim[s.jn.index(f"{x}_{j}")])
            q[s.jn.index("neck_pitch")], q[s.jn.index("head_pitch")] = r.uniform(-.35, .6), r.uniform(-.7, .7)
            s.reset(q=q); d.qpos[s.root_q + 3:s.root_q + 7] = [np.cos(p / 2), 0, np.sin(p / 2), 0]; d.qpos[s.root_q + 2] = .5
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); ft = d.site_xpos[[m.site(f"robot/{x}_foot").id for x in ("left", "right")]].mean(0)
            x = d.subtree_com[s.trunk][0] - ft[0]
            if not -.16 < x < .13: continue
            cell = (int(abs(p) / .15), int((x + .16) / .03)); cells = getattr(s, "cells", {}); s.cells = cells
            if cells.get(cell, 0) >= max(3, n // 60): s.miss = getattr(s, "miss", 0) + 1; \
                cells.update({c: 0 for c in cells}) if s.miss % 4000 == 0 else None; continue
            lo = lowest()
            if ft[2] - lo > .02: continue                                        # feet on or nearly on the floor
            cells[cell] = cells.get(cell, 0) + 1
            d.qpos[s.root_q + 2] += .003 - lo; out.append(row()); continue
        q = s.home + (r.uniform(lim[:, 0], lim[:, 1]) - s.home) * r.uniform(0, 1)
        if r.random() < .6:                                                 # mirrored legs, more like a real fall
            for j in ("hip_pitch", "knee", "ankle"): q[s.jn.index(f"right_{j}")] = q[s.jn.index(f"left_{j}")]
        ang = r.uniform(np.radians(60), np.radians(110)) if kind == 0 else np.radians(100) * r.uniform(0, 1)
        s.reset(q=q); d.qpos[s.root_q + 3:s.root_q + 7] = tilt_quat(ang, r.uniform(-np.pi, np.pi)); d.qpos[s.root_q + 2] = 0.5
        mujoco.mj_kinematics(m, d); d.qpos[s.root_q + 2] += .003 - lowest()
        if kind == 0:
            d.ctrl[s.ctrl_of] = q[s.act_j]
            for _ in range(240): mujoco.mj_step(m, d)
            if s.up > .9: continue
        out.append(row(kind == 1))
    return kind, np.array(out)

def moves():
    """every moment of the stand-up movements found by search_getup.py, with their speeds -> rows + how far along (0..1)."""
    import glob, search_getup as G
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, "moves", "up_*.npz"))):
        z = np.load(f); os.environ["DUCK_RANGE"] = "wide"; G.KT = float(z["KT"]) if "KT" in z else .12; G.init(str(z["where"]), float(z["power"]), len(z["q"]) * .02)
        s = G.W["s"]; q, v = G.roll(z["x"], rec="vel"); n = len(q)
        for i in range(n):
            up = 1 - 2 * (q[i][s.root_q + 4] ** 2 + q[i][s.root_q + 5] ** 2)
            w = v[i][s.root_v:s.root_v + 6]; R = np.zeros(9); G.W["mj"].mju_quat2Mat(R, q[i][s.root_q + 3:s.root_q + 7])
            out.append(np.r_[q[i][s.root_q + 2:s.root_q + 7], q[i][s.qa], w[:3], R.reshape(3, 3) @ w[3:], v[i][s.va], i / n])
        print(os.path.basename(f), n, "moments, ends upright", round(up, 2))
    return np.array(out, np.float32)

if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(make, [(k, 500, 100 * k + i) for k in range(4) for i in range(8)]))
    A = {f"k{k}": np.vstack([x for kk, x in R if kk == k]).astype(np.float32) for k in range(4)}
    A["moves"] = moves()
    np.savez_compressed(os.path.join(HERE, "fall_bank.npz"), **A); print({k: v.shape for k, v in A.items()}, "lying: mean z", A["k0"][:, 0].mean().round(3))
