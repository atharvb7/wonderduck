"""Clearance check: move every joint through its range and look for any printed part or
servo body hitting a part/servo on another link.  Also renders the bare structure.
    python fit16.py
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import itertools
import numpy as np
import mujoco
import parts16 as P

m = mujoco.MjModel.from_xml_path(os.path.join(P.HERE, "duck16.xml"))
d = mujoco.MjData(m)
HOME = {"left_hip_yaw": -0.0107, "left_hip_roll": -0.0736, "left_hip_pitch": -0.3866, "left_knee": 0.0,
        "left_ankle": 0.3866, "neck_pitch": 0.4111, "head_pitch": 0.3497, "head_yaw": 0.0,
        "right_hip_yaw": 0.0107, "right_hip_roll": 0.0736, "right_hip_pitch": 0.3866, "right_knee": 0.0,
        "right_ankle": -0.3866}

parts = P.build_structure()
items = {}
for name, man in parts.items():
    link = P.LINK_OF[name.split("_", 1)[1] if name.startswith(("left_", "right_")) else name]
    if name.startswith(("left_", "right_")) and link != "trunk_base":
        link = name.split("_")[0] + "_" + link
    items[name] = (man, link)
for name, (man, link) in P.servo_bodies().items():
    items["servo:" + name] = (man, link)
try:
    import shells16
    for name, (man, link) in shells16.placed_shells().items():
        items["shell:" + name] = (man, link)
except ImportError:
    pass


def poses(q):
    mujoco.mj_resetData(m, d)
    for n, v in q.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_forward(m, d)
    return {m.body(b).name: (d.xpos[b].copy() * 1000, d.xmat[b].reshape(3, 3).copy()) for b in range(1, m.nbody)}


zero = poses({})


def moved(man, link, pose):
    p0, R0 = zero[link]
    p1, R1 = pose[link]
    R = R1 @ R0.T
    T = np.eye(4)[:3]
    T = np.hstack([R, (p1 - R @ p0)[:, None]])
    return man.transform(T)


def check(q, label, hits):
    pose = poses(q)
    world = {k: moved(man, link, pose) for k, (man, link) in items.items()}
    links = {k: link for k, (_, link) in items.items()}
    for a, b in itertools.combinations(world, 2):
        if links[a] == links[b]:
            continue
        ba, bb_ = np.array(world[a].bounding_box()), np.array(world[b].bounding_box())
        if np.any(ba[3:] < bb_[:3]) or np.any(bb_[3:] < ba[:3]):
            continue
        v = (world[a] ^ world[b]).volume()
        if v > 2.0:
            key = tuple(sorted((a, b)))
            if key not in hits or hits[key][0] < v:
                hits[key] = (v, label)


if __name__ == "__main__":
    hits = {}
    check(HOME, "home", hits)
    check({}, "zero", hits)
    for j in HOME:
        if j.startswith("right_"):
            continue
        lo, hi = m.jnt_range[m.joint(j).id]
        for v in np.linspace(lo, hi, 7):
            q = dict(HOME); q[j] = v
            check(q, f"{j}={v:+.2f}", hits)
    if not hits:
        print("no collisions anywhere in the joint ranges")
    for (a, b), (v, label) in sorted(hits.items(), key=lambda kv: -kv[1][0]):
        print(f"{v:8.0f} mm3  {a:28s} x {b:28s}  worst at {label}")
