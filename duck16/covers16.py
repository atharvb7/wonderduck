"""Fully covered Duck16: leg covers, neck sleeves and the carved body skin.

Each cover is a rounded skin around one moving segment (its brackets + servos), WALL mm
thick and PAD mm outside them.  Openings are not drawn by hand: every neighbouring part
is swept through the walking joint ranges (build_model.WALK_CAP), inflated by CLEAR mm,
and subtracted.  Priority: body > thigh > shin, neck > head-mount; a cover is also
carved by the (already carved) covers of higher priority.

Covers print as two halves split on the segment's mid-plane (parts/print/*_a/_b.stl);
the whole cover is also saved (parts/<name>.stl) for the sim and renders.

    python covers16.py      (after parts16.py, shells16.py and build_model.py)
"""
import os
import json
import numpy as np
import mujoco
import manifold3d as mf

import parts16 as P
import shells16 as S
from build_model import HOME, WALK_CAP, key_of

M = mf.Manifold
HERE = P.HERE
PRINT_DIR = os.path.join(P.OUT, "print")
PAD, WALL, CLEAR = 3.5, 1.2, 1.5

m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "duck16.xml"))
d = mujoco.MjData(m)


def body_poses(q):
    mujoco.mj_resetData(m, d)
    for n, v in q.items():
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
    mujoco.mj_forward(m, d)
    return {m.body(b).name: (d.xpos[b] * 1000, d.xmat[b].reshape(3, 3).copy()) for b in range(1, m.nbody)}


ZERO = body_poses({})


def rel(pose, src, dst):
    """4x3 map: src-link geometry (zero-pose world coords) -> dst-link frame (zero-pose world coords)."""
    p0s, R0s = ZERO[src]; ps, Rs = pose[src]
    p0d, R0d = ZERO[dst]; pd, Rd = pose[dst]
    A = R0d @ Rd.T @ Rs @ R0s.T
    b = R0d @ Rd.T @ (ps - Rs @ R0s.T @ p0s - pd) + p0d
    return np.hstack([A, b[:, None]])


def rng(j):
    lo, hi = m.jnt_range[m.joint(j).id]
    return lo, hi


def lin(j, n):
    lo, hi = rng(j)
    return list(np.linspace(lo, hi, n))


def paths():
    """joint-space paths (lists of poses); consecutive poses are hulled into sweeps."""
    out = []
    for side in ("left", "right"):
        J = lambda k: f"{side}_{k}"
        cy, cr = WALK_CAP["hip_yaw"], WALK_CAP["hip_roll"]
        for y in (-cy, 0, cy):
            for r in (-cr, 0, cr):
                out.append([{**HOME, J("hip_yaw"): y, J("hip_roll"): r, J("hip_pitch"): p} for p in lin(J("hip_pitch"), 17)])
        for p in lin(J("hip_pitch"), 5):
            out.append([{**HOME, J("hip_pitch"): p, J("hip_roll"): r} for r in lin(J("hip_roll"), 9)])
            out.append([{**HOME, J("hip_pitch"): p, J("hip_yaw"): y} for y in lin(J("hip_yaw"), 9)])
        for p in lin(J("hip_pitch"), 4):
            out.append([{**HOME, J("hip_pitch"): p, J("knee"): k} for k in lin(J("knee"), 17)])
        for k in lin(J("knee"), 4):
            out.append([{**HOME, J("knee"): k, J("ankle"): a} for a in lin(J("ankle"), 13)])
    for hp in lin("head_pitch", 3):
        out.append([{**HOME, "head_pitch": hp, "neck_pitch": n} for n in lin("neck_pitch", 13)])
    for n in lin("neck_pitch", 3):
        out.append([{**HOME, "neck_pitch": n, "head_pitch": hp} for hp in lin("head_pitch", 13)])
        out.append([{**HOME, "neck_pitch": n, "head_yaw": y} for y in lin("head_yaw", 25)])
    return out


PATHS = [[body_poses(q) for q in path] for path in paths()]


def hull_pts(m_):
    return np.asarray(m_.hull().to_mesh().vert_properties)[:, :3]


def sphere_pts(r, n=40):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return r * np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def inflate(m_, r):
    """convex hull of m_ grown by r (rounded)."""
    v = hull_pts(m_)
    return M.hull_points((v[:, None, :] + sphere_pts(r)[None]).reshape(-1, 3))


def sweep_carve(dst, items, region):
    """union of every item (on another link) swept along all paths, as seen from link dst."""
    rb = np.array(region.bounding_box())
    pieces, seen = [], set()
    for name, (geo, link) in items.items():
        if link == dst:
            continue
        pts = hull_pts(inflate(geo, CLEAR))
        for path in PATHS:
            Ts = [rel(pose, link, dst) for pose in path]
            key = tuple(np.round(np.concatenate([T.ravel() for T in Ts]), 1))
            if (name, key) in seen:
                continue
            seen.add((name, key))
            for T0, T1 in zip(Ts[:-1], Ts[1:]):
                both = np.vstack([pts @ T0[:, :3].T + T0[:, 3], pts @ T1[:, :3].T + T1[:, 3]])
                lo, hi = both.min(0), both.max(0)
                if np.any(hi < rb[:3]) or np.any(lo > rb[3:]):
                    continue
                pieces.append(M.hull_points(both))
    print(f"    {dst}: {len(pieces)} swept hulls", flush=True)
    return M.batch_boolean(pieces, mf.OpType.Add) if pieces else M()


def structure_items():
    """brackets + servos with the body each rides on (same mapping as fit16)."""
    items = {}
    for name, man in P.build_structure().items():
        side = name.split("_")[0] if name.startswith(("left_", "right_")) else ""
        base = name[len(side) + 1:] if side else name
        link = P.LINK_OF[base]
        items[name] = (man, f"{side}_{link}" if side and link != "trunk_base" else link)
    for name, (man, link) in P.servo_bodies().items():
        items["servo:" + name] = (man, link)
    return items


def joint_drum(joint, link_axis_part, r_inner_clear):
    """cylinder about a joint axis (y) wide enough to hold that joint's U bracket inside,
    radius chosen so the cover's inner skin clears the bracket's bridge by CLEAR."""
    jx, jy, jz = P.J[joint]
    k, T = P.SV[joint]
    (h0, h1), (i0, i1) = P.cheek_y(k)
    y0, y1 = T[1, 3] + i0 - 3.0, T[1, 3] + h1 + 3.0
    r = r_inner_clear + CLEAR - (PAD - WALL)
    return P.cyl_y(r, y0, y1, x=jx, z=jz)


# hip-pitch U bridge reaches 38+4 mm from the axis, knee U 34+4 mm
DRUMS = {"left_hip_pitch": ("hip_pitch", 42.0), "left_knee": ("knee", 38.0)}


def segment_cover(items, link):
    own = [g for g, l in items.values() if l == link]
    if link in DRUMS:
        own.append(joint_drum(*DRUMS[link][:1], None, DRUMS[link][1]) if False else joint_drum(DRUMS[link][0], None, DRUMS[link][1]))
    core = M.batch_boolean(own, mf.OpType.Add)
    outer = inflate(core, PAD)
    inner = inflate(core, PAD - WALL)
    return outer, inner


def split_halves(cover, link):
    """split on the segment's mid-plane (normal y for legs, y for the neck too)."""
    b = np.array(cover.bounding_box())
    yc = (b[1] + b[4]) / 2
    return cover ^ P.box(-500, 500, -500, yc, -500, 900), cover ^ P.box(-500, 500, yc, 500, -500, 900)


SEGMENTS = [  # wrap-around sleeves (neck); each is carved by the covers made before it
    ("head_mount_cover", "neck_pitch"),
    ("neck_cover", "head_pitch"),
]


def side_guard(items, link, y_plane, dome=7.0, grow=4.0, posts=()):
    """domed, hollow pad on the outer (+y) side of a leg segment (a cute 'drumstick' cover).
    Outline = the segment's side silhouette grown by `grow`, rounded over by a quarter-ellipse
    `dome` mm high; open towards the leg.  `posts` are (x, z, y_from) webs to the cage ears."""
    own = [g for g, l in items.values() if l == link]
    pts = np.vstack([hull_pts(g) for g in own])[:, [0, 2]]
    sil = mf.CrossSection.hull_points(pts).offset(grow, mf.JoinType.Round, quality=48)
    to_world = np.array([[1, 0, 0, 0], [0, 0, 1, y_plane], [0, 1, 0, 0]], float)   # (x, z_sil, h) -> (x, y, z)

    def domed(inset, height, base=0.0):
        layers = []
        for th in np.linspace(0, np.pi / 2, 9):
            off = -inset - 1.4 * dome * (1 - np.cos(th))
            h = base + height * np.sin(th)
            layers.append(sil.offset(off, mf.JoinType.Round, quality=48).extrude(0.01).translate((0, 0, h)))
        return M.batch_hull(layers).transform(to_world)

    outer = domed(0.0, dome)
    inner = domed(WALL, dome - WALL, base=-0.02)
    pad = outer - inner
    for x, z, y_from in posts:
        web = P.box(x - 3, x + 3, y_from, y_plane + dome, z - 6, z + 6) ^ outer
        pad += web
    return pad


def max_y(m_):
    return float(np.array(m_.bounding_box())[4])


def main():
    os.makedirs(PRINT_DIR, exist_ok=True)
    items = structure_items()
    head = {n: v for n, v in S.placed_shells().items() if v[1] in ("head_roll", "mouth")}
    info, done = {}, {}

    for name, link in SEGMENTS:
        print(name, flush=True)
        outer, inner = segment_cover(items, link)
        cover = outer - inner
        carve_by = dict(items)
        carve_by.update({k: (g, l) for k, (g, l) in done.items()})
        if name in ("neck_cover", "head_mount_cover"):
            carve_by.update(head)
        cover = S.biggest(cover - sweep_carve(link, carve_by, outer))
        done[name] = (cover, link)
        if name.startswith("left_"):
            mirror = cover.mirror((0, 1, 0))
            done["right_" + name[5:]] = (mirror, "right_" + link[5:])

    # leg guards (left; mirrored for the right)
    thigh_y = max(max_y(items["left_hip_roll"][0]), max_y(items["left_shin"][0])) + 2.0
    hip, knee = P.J["hip_pitch"], P.J["knee"]
    mid = (hip + knee) / 2
    ear_y = P.SV["hip_pitch"][1][1, 3] - (P.CAD["MG996R"]["Hb"] - P.CAD["MG996R"]["tab_u"])
    thigh = side_guard(items, "left_hip_pitch", thigh_y, dome=8.0, posts=[(mid[0], mid[2], ear_y)])
    shin_y = thigh_y + 1.5
    ank = P.J["ankle"]
    low = knee + 0.65 * (ank - knee)
    shin = side_guard(items, "left_knee", shin_y, dome=6.0, grow=3.0,
                      posts=[(low[0], low[2], max_y(items["left_shin"][0]) - 0.5)])
    thigh = S.biggest(thigh - sweep_carve("left_hip_pitch", {"shin_pad": (shin, "left_knee")}, thigh))
    for name, g, link in (("left_thigh_cover", thigh, "left_hip_pitch"), ("left_shin_cover", shin, "left_knee")):
        done[name] = (g, link)
        done["right_" + name[5:]] = (g.mirror((0, 1, 0)), "right_" + link[5:])

    print("body_shell", flush=True)
    body = S.load_file(os.path.join(HERE, "body_base.stl"))
    neck_only = {k: v for k, v in {**items, **done}.items() if v[1] in ("head_pitch", "neck_pitch", "head_yaw")}
    body = S.biggest(body - sweep_carve("trunk_base", neck_only, body))
    done = {"body_shell": (body, "trunk_base"), **done}

    for name, (cover, link) in done.items():
        S.save(name, cover, info, note="sleeve; print the two halves in parts/print/" if name in dict(SEGMENTS)
               else "leg pad: dome up on tree supports" if "cover" in name else "print open side down, no supports")
        if name in dict(SEGMENTS):                       # wrap-around sleeves print as two halves
            a, b = split_halves(cover, link)
            P.save(a, os.path.join(PRINT_DIR, f"{name}_a.stl"))
            P.save(b, os.path.join(PRINT_DIR, f"{name}_b.stl"))
    S.write_info(info)


if __name__ == "__main__":
    main()
