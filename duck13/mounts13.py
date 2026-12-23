"""Duck13 cover mounting: screw tabs from the trunk frame to every body shell, plus the
battery hatch and the hip covers.  Runs after carve13.py (edits the STLs in parts/ in place,
idempotent).  Every fastener is an M2 self-tapping screw (M2 x 8 unless noted), inserted from
outside: a 2.4 mm clearance hole in the shell, a 1.7 mm pilot in the part behind it.

    python mounts13.py      -> updates parts/*.stl, writes mounts.json (the screw list)
"""
import json
import os
import numpy as np
import manifold3d as mf
import trimesh
from servokit import box, cyl_z, save, bb, M2_PILOT, M2_CLEAR, FREE, BUSH, M
import parts13 as P

HERE = os.path.dirname(os.path.abspath(__file__))
PD = os.path.join(HERE, "parts")
TAB_W, TAB_H = 10.0, 9.0


def grown(man, g, d=None):
    """man, made g mm bigger: all round, or (d given) towards -d and sideways - what a tab reaching out along d
    has to stay clear of."""
    if d is None:
        vs = [(sx * g, sy * g, sz * g) for sx in (-1, 0, 1) for sy in (-1, 0, 1) for sz in (-1, 0, 1)]
    else:
        d = np.asarray(d, float)
        side = np.array([abs(d[1]), abs(d[0]), 0.0])
        vs = [(0, 0, 0), tuple(-g * d)] + [tuple(-g * d * 0.5 + g * s * v) for v in (side, np.array([0, 0, 1.0])) for s in (1, -1)]
    return M.batch_boolean([man.translate(tuple(v)) for v in vs], mf.OpType.Add)


def load(name):
    t = trimesh.load(os.path.join(PD, f"{name}.stl"))
    return M(mf.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32))), t


def ray_hits(t, o, d):
    """distances along ray o + s d (s>0) where it crosses mesh t (Moller-Trumbore, all triangles)."""
    v0, v1, v2 = (t.vertices[t.faces[:, i]] for i in range(3))
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(d, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-9
    inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = o - v0
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    v = (q * d).sum(1) * inv
    w = (e2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (w > 1e-6)
    return np.sort(w[hit])


def rod(p0, d, length, r):
    """cylinder of radius r from p0 along unit d (any direction)."""
    c = M.cylinder(length, r, r, 32)
    z = np.array([0, 0, 1.0]); d = np.asarray(d, float)
    v = np.cross(z, d); s = np.linalg.norm(v); cth = z @ d
    if s < 1e-9:
        R = np.eye(3) if cth > 0 else np.diag([1, -1, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - cth) / s ** 2)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p0
    return c.transform(T[:3, :])


def tab(p_edge, d, reach, zc):
    """horizontal tab starting 1 mm inside the frame edge, running `reach` mm along d (x or y)."""
    d = np.asarray(d, float)
    a = np.array(p_edge, float) - d * 1.0
    b = np.array(p_edge, float) + d * reach
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    perp = np.array([abs(d[1]), abs(d[0]), 0.0])
    lo = lo - perp * TAB_W / 2; hi = hi + perp * TAB_W / 2
    return box(lo[0], hi[0], lo[1], hi[1], zc - TAB_H / 2, zc + TAB_H / 2)


def main():
    frame, frame_t = load("trunk_frame")
    covers = {n: load(n) for n in ("odm_body_front", "odm_body_back", "odm_body_middle_top",
                                    "odm_body_middle_bottom", "odm_battery_pack_lid")}
    screws = []
    fx0, fx1 = P.FLOOR["x"]; fy0, fy1 = P.FLOOR["y"]
    FT = P.FLOOR_TOP
    zt = FT + 4.0                                     # tab centre height above the floor (shells meet at ~451)

    # (cover, edge point on the frame, outward direction)
    anchors = []
    for x in (-95.0, -55.0, -15.0):
        for sy in (1, -1):
            anchors.append(("odm_body_middle_top", (x, sy * fy1, zt), (0, sy, 0)))
    for sy in (1, -1):
        anchors.append(("odm_body_front", (fx1, sy * 30.0, zt), (1, 0, 0)))
        anchors.append(("odm_body_back", (fx0, sy * 38.0, zt), (-1, 0, 0)))
    # (the middle-bottom shell is held by 4 screws up into the pivot plate; nothing hangs under the floor,
    #  so the frame prints in two support-light halves, see print13.split_frame)

    tabs, cover_cuts = [], {n: [] for n in covers}
    for cname, pe, d in anchors:
        man, t = covers[cname]
        hits = ray_hits(t, np.array(pe, float), np.array(d, float))
        if len(hits) < 2:
            raise SystemExit(f"no wall for {cname} at {pe}")
        t_in, t_out = hits[0], hits[1]
        # the tab follows the shell's inner face and stops FREE (0.3 mm) short of it: the shell always goes on,
        # whatever the printer adds, and the screw pulls the wall onto the tab
        tb = tab(pe, d, t_in + 0.5 * (t_out - t_in), pe[2]) - grown(man, FREE, d)
        tb = max(tb.decompose(), key=lambda m: m.volume())          # a slanted wall can leave a corner outside: drop it
        pilot = rod(np.array(pe) + np.array(d) * (t_in - 9.0), d, 9.5, M2_PILOT / 2)
        tabs.append(tb - pilot)
        cover_cuts[cname].append(rod(np.array(pe) + np.array(d) * (t_in - 0.5), d, t_out - t_in + 1.5, M2_CLEAR / 2))
        screws.append(dict(join=f"{cname} -> trunk_frame", screw="M2 x 8 self-tapping, pan head",
                           at_mm=[round(float(v), 1) for v in np.array(pe) + np.array(d) * t_out],
                           wall_mm=round(float(t_out - t_in), 1)))

    # middle-bottom: Open Duck's solid floor sits where our pivot plate is -> pocket it (FREE clearance)
    # and open a hole under each hip-yaw pivot: the bushing's flange, its thrust washers and the bolt head
    # hang below the plate there, and the bolt is fitted from below with the shell on.
    mb_man, mb_t = covers["odm_body_middle_bottom"]
    lz0, lz1 = P.LOWER["z"]
    lx0, lx1 = P.LOWER["x"]; ly0, ly1 = P.LOWER["y"]
    region = frame ^ box(lx0 - 8, lx1 + 15, ly0 - 14, ly1 + 14, lz0 - 8, lz1 + 3)
    g = FREE
    pocket = M.batch_boolean([region.translate(v) for v in
                              [(0, 0, 0), (g, 0, 0), (-g, 0, 0), (0, g, 0), (0, -g, 0), (0, 0, -g), (0, 0, 0.6), (g, g, -g), (-g, -g, -g), (g, -g, -g), (-g, g, -g)]],
                             mf.OpType.Add)
    mb_man = mb_man - pocket
    for sy in (1, -1):
        x, y = P.J["hip_yaw"][0], sy * P.J["hip_yaw"][1]
        mb_man = mb_man - cyl_z(BUSH["flange_r"] + 1.2, 340.0, lz0 + 0.1, x=x, y=y)
    covers["odm_body_middle_bottom"] = (mb_man, mb_t)
    screws.append(dict(join="hip_yaw pivot (x2)", screw=f"M3 x {int(P.PIVOT_BOLT)} from below with an M3 washer, through the {P.PIVOT_BUSH:g} mm printed bushing, cutting its own thread in the hip-yaw link's boss; printed thrust washers on the bushing take up the up-down play",
                       at_mm=[float(P.J["hip_yaw"][0]), "±35", lz0]))
    for x in (-32.0, -4.0):
        for y in (15.0, -15.0):
            hits = ray_hits(mb_t, np.array([x, y, 300.0]), np.array([0, 0, 1.0]))
            zb = 300.0 + hits[0]
            frame -= cyl_z(M2_PILOT / 2, lz0 - 0.5, lz1 - 0.8, x=x, y=y)
            cover_cuts["odm_body_middle_bottom"].append(cyl_z(M2_CLEAR / 2, zb - 1, lz0 + 0.5, x=x, y=y))
            screws.append(dict(join="odm_body_middle_bottom -> pivot plate", screw=f"M2 x {int(round(lz0 - zb + 4))} self-tapping",
                               at_mm=[x, y, round(float(zb), 1)]))

    # battery hatch: two screws up through the back shell's lower lip into the hatch's bottom edge
    lid_man, lid_t = covers["odm_battery_pack_lid"]
    back_man, back_t = covers["odm_body_back"]
    lb = bb(lid_man)
    xl = (lb[0] + lb[3]) / 2
    for y in (15.0, -15.0):
        h_back = ray_hits(back_t, np.array([xl, y, 300.0]), np.array([0, 0, 1.0]))
        zb = 300.0 + h_back[0]
        cover_cuts["odm_body_back"].append(cyl_z(M2_CLEAR / 2, zb - 1, lb[2] + 0.5, x=xl, y=y))
        cover_cuts["odm_battery_pack_lid"].append(cyl_z(M2_PILOT / 2, lb[2] - 1, lb[2] + 8, x=xl, y=y))
        screws.append(dict(join="battery hatch -> odm_body_back", screw=f"M2 x {int(round(lb[2] - zb + 6))} self-tapping",
                           at_mm=[round(float(xl), 1), y, round(float(zb), 1)]))

    frame = M.batch_boolean([frame] + tabs, mf.OpType.Add)
    save(frame, os.path.join(PD, "trunk_frame.stl"))
    for n, cuts in cover_cuts.items():
        if cuts:
            save(covers[n][0] - M.batch_boolean(cuts, mf.OpType.Add), os.path.join(PD, f"{n}.stl"))

    # hip covers ("cache") rest on the thigh's horn cheek: 2 screws each, through the cover into the cheek
    for side, sy in (("left", 1), ("right", -1)):
        th, _ = load(f"{side}_thigh")
        ca, ca_t = load(f"odm_{side}_cache")
        ca = ca - grown(th, FREE)                     # FREE all round the cheek it sits on; its two screws pull it down
        tb = bb(th)
        y_face = tb[4] if sy > 0 else tb[1]           # outer face of the horn cheek
        cuts_th, cuts_ca = [], []
        for x, z in ((-42.0, 380.0), (-28.0, 380.0)):
            o = np.array([x, y_face - sy * 5.0, z])                       # pilot right through the 4 mm cheek
            cuts_th.append(rod(o, (0, sy, 0), 5.5, M2_PILOT / 2))
            cuts_ca.append(rod(o + np.array([0, sy * 4.5, 0]), (0, sy, 0), 30.0, M2_CLEAR / 2))
            screws.append(dict(join=f"odm_{side}_cache -> {side}_thigh", screw="M2 x 6 self-tapping, pan head", at_mm=[x, round(float(y_face), 1), z]))
        save(th - M.batch_boolean(cuts_th, mf.OpType.Add), os.path.join(PD, f"{side}_thigh.stl"))
        save(ca - M.batch_boolean(cuts_ca, mf.OpType.Add), os.path.join(PD, f"odm_{side}_cache.stl"))

    # checks: every tab touches nothing it shouldn't (the shells are the same rigid link)
    fr, _ = load("trunk_frame")
    for n in covers:
        cm, _ = load(n)
        v = (fr ^ cm).volume()
        print(f"{n:26s} overlap with frame {v:6.1f} mm3")
    json.dump(screws, open(os.path.join(HERE, "mounts.json"), "w"), indent=1)
    print(len(screws), "cover screws")


if __name__ == "__main__":
    main()
