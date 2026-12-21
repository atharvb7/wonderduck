"""Clearance check: sweep every joint through its range (others at home) plus combined
leg poses, and report any two solids on different links that intersect.
    python fit13.py"""
import itertools, os, sys
import numpy as np, mujoco
import build13 as B

m = mujoco.MjModel.from_xml_path(os.path.join(B.HERE, "duck13.xml")); d = mujoco.MjData(m)
ITEMS = {k: (v[0], v[1]) for k, v in B.items().items() if k not in ("screen_preview", "screen_bg")}
HOME = B.home_q(m)


def poses(q):
    mujoco.mj_resetData(m, d)
    for n, v in q.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_forward(m, d)
    return {m.body(b).name: (d.xpos[b] * 1000, d.xmat[b].reshape(3, 3).copy()) for b in range(1, m.nbody)}


ZERO = poses({})


def moved(man, link, pose):
    p0, R0 = ZERO[link]; p1, R1 = pose[link]
    R = R1 @ R0.T
    return man.transform(np.hstack([R, (p1 - R @ p0)[:, None]]))


def check(q, label, hits, only=None):
    pose = poses(q)
    world = {k: moved(man, link, pose) for k, (man, link) in ITEMS.items() if only is None or only(k, link)}
    links = {k: ITEMS[k][1] for k in world}
    bbs = {k: np.array(w.bounding_box()) for k, w in world.items()}
    for a, b in itertools.combinations(world, 2):
        if links[a] == links[b]:
            continue
        ba, bb_ = bbs[a], bbs[b]
        if np.any(ba[3:] < bb_[:3]) or np.any(bb_[3:] < ba[:3]):
            continue
        v = (world[a] ^ world[b]).volume()
        if v > 2.0:
            key = tuple(sorted((a, b)))
            if key not in hits or hits[key][0] < v:
                hits[key] = (v, label)


def rng(n):
    return m.jnt_range[m.joint(n).id]


if __name__ == "__main__":
    hits = {}
    check(HOME, "home", hits); check({}, "zero", hits)
    n_steps = 7
    for j in HOME:
        if j.startswith("right_"):
            continue
        for v in np.linspace(*rng(j), n_steps):
            q = dict(HOME); q[j] = v
            check(q, f"{j}={v:+.2f}", hits)
    # combined extremes on the left leg
    combos = [("left_hip_pitch", "left_knee"), ("left_knee", "left_ankle"), ("left_hip_roll", "left_hip_pitch"),
              ("left_hip_yaw", "left_hip_roll"), ("neck_pitch", "head_pitch")]
    for a, b in combos:
        for va in rng(a):
            for vb in rng(b):
                q = dict(HOME); q[a] = va; q[b] = vb
                check(q, f"{a}={va:+.2f},{b}={vb:+.2f}", hits)
    if not hits:
        print("no collisions anywhere in the joint ranges")
    for (a, b), (v, label) in sorted(hits.items(), key=lambda kv: -kv[1][0]):
        print(f"{v:8.0f} mm3  {a:26s} x {b:26s} worst at {label}")
