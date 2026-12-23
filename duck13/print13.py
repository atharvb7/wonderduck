"""Duck13 print set for a Bambu Lab A1 (256 x 256 x 256 mm): every printable part laid in its print orientation,
checked, and packed as STL files (one per part), ready-arranged plates (3MF), a fit-test kit and the printed
hardware set (pivot bushings, thrust washers, horn shims).

    python print13.py   -> print/stl/*.stl, print/plates/*.3mf, print/duck13_all_parts.3mf, print/fit_test/*.stl,
                           print/parts_list.csv, print/print_report.json
"""
import csv
import json
import os
import numpy as np
import trimesh
import manifold3d as mf
from servokit import (CAD, cage, cage_cut, horn_plate, horn_cut, idler_cut, bushing, washer, bush_len, box, cyl_y, cyl_z,
                      save, M, M2_PILOT, M2_CLEAR, M3_PILOT, M3_CLEAR, M3_NUT_AF, M3_NUT_R, M3_NUT_H, M3_HEAD_R, M3_HEAD_H,
                      NUT_WEB, SLIDE, BUSH, CHEEK_T, IDLER_HOLE, CLR, ROOF, place)
import servokit as K

HERE = os.path.dirname(os.path.abspath(__file__))
PD = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "print")
BED = (256.0, 256.0, 256.0)          # Bambu Lab A1
PLATE = 236.0                         # the square of the bed the plates are packed into (room for a brim)
PLA = 1.24                            # g/cm3

# part -> (material, colour, walls, infill %)
STRUCT = ("PETG", "any (hidden)", 4, 40)
COVER = ("PLA", "cream", 3, 15)
SPEC = {
    "trunk_frame_upper": STRUCT, "trunk_frame_lower": STRUCT, "deck": STRUCT, "neck": STRUCT, "head_mount": STRUCT, "head_plate": STRUCT,
    "left_hip_yaw": STRUCT, "right_hip_yaw": STRUCT, "left_pelvis": STRUCT, "right_pelvis": STRUCT,
    "left_thigh": STRUCT, "right_thigh": STRUCT, "left_shin": STRUCT, "right_shin": STRUCT,
    "left_foot": STRUCT, "right_foot": STRUCT,
    "odm_body_front": COVER, "odm_body_back": COVER, "odm_body_middle_top": COVER, "odm_body_middle_bottom": COVER,
    "odm_left_cache": COVER, "odm_right_cache": COVER, "odm_battery_pack_lid": ("PLA", "graphite", 3, 15),
    "head_top": COVER, "head_base": COVER, "neck_sleeve_a": COVER, "neck_sleeve_b": COVER,
    "top_hatch": ("PLA", "graphite", 3, 20),
    "face_plate": ("PLA", "graphite / black", 3, 15), "ear_l": ("PLA", "graphite", 3, 15), "ear_r": ("PLA", "graphite", 3, 15),
}
# "down" direction on the print bed, in the model frame, for every part whose orientation matters.  The structure
# parts are laid so that (a) layers run ALONG every cheek and web, never across one, (b) every bolt, pivot and
# self-tapping hole that carries load is either upright or cut across the layers with its nut seat flat, and
# (c) each servo pocket has ONE ceiling face - the face parts13.ROOF_OF gives the extra ROOF clearance to.
PREF = {
    "trunk_frame_upper": (0, 0, -1),     # floor on the bed; neck cage and deck posts stand up
    "trunk_frame_lower": (0, 0, -1),     # pivot plate on the bed; keel stands, flange on top
    "deck": (0, 0, -1), "head_plate": (0, 0, -1), "left_foot": (0, 0, -1), "right_foot": (0, 0, -1),
    "left_hip_yaw": (0, 0, 1), "right_hip_yaw": (0, 0, 1),      # horn plate on the bed (upside down)
    "left_pelvis": (0, 0, 1), "right_pelvis": (0, 0, 1),        # roof plate on the bed (upside down)
    "left_thigh": (1, 0, 0), "right_thigh": (1, 0, 0),          # lying on its front edge: both cheeks stand as walls
    "left_shin": (1, 0, 0), "right_shin": (1, 0, 0),
    "neck": (1, 0, 0),
    "head_mount": (0, 0, 1),             # cage mouth on the bed, cheeks stand up
    "head_base": (0, 0, -1), "head_top": (0, 0, -1),
    # the body's back cover: open rim on the bed, 40 mm tall.  (Left to the scoring it stood 125 mm tall on an
    # edge with no flat face on the bed at all.)
    "odm_body_back": (1, 0, 0),
    # the deeper half of the neck sleeve: both rims on the bed, like the other half.  (Lying on one flank, the
    # other flank hung 22 mm above it: 17 cm2 of ceiling that no support from the bed can reach.)
    "neck_sleeve_b": (0, 1, 0),
}
# MG996R pockets that print with a SIDE face as their ceiling (the links that lie on their front edge, and the
# pelvis): 27 x 42 mm of flat ceiling, far too long to bridge.  Each gets a break-away prop (roof_prop).
PROPPED = {"hip_pitch": "pelvis", "knee": "thigh", "ankle": "shin"}
PROP_GAP = 0.25                       # between the prop and the ceiling: the bridge rests on it without welding
SPAN_MAX = 25.0                       # the longest flat ceiling inside a part that may be left to bridge, mm
SRC = {"neck_sleeve_a": "print/neck_sleeve_a.stl", "neck_sleeve_b": "print/neck_sleeve_b.stl"}
GROUP = {"PETG": "structure_petg"}


def check_roofs():
    """the pocket face that gets the ROOF clearance must be the one that prints as the ceiling."""
    import parts13 as P
    V = {"x+": (1, 0, 0), "x-": (-1, 0, 0), "z+": (0, 0, 1), "z-": (0, 0, -1)}
    bad = []
    for j, (k, T) in P.SV.items():
        r = P.ROOF_OF.get(j)
        if not r:
            continue
        up = T[:3, :3] @ np.array(V[r], float)               # the ceiling face looks this way in the model
        carrier = P.CARRIER[j]
        part = {"trunk": "trunk_frame_upper"}.get(carrier, {v: k_ for k_, v in P.LINK_OF.items()}.get(carrier))
        name = part if part in PREF else f"left_{part}"
        if not np.allclose(-np.array(PREF[name], float), up, atol=1e-6):     # ceiling looks up = away from the bed
            bad.append((j, name, PREF[name], up.tolist()))
    return bad


def rotations():
    """24 axis-aligned orientations."""
    out = []
    axes = np.eye(3)
    for down in (axes[0], -axes[0], axes[1], -axes[1], axes[2], -axes[2]):
        R = trimesh.geometry.align_vectors(down, [0, 0, -1])
        for k in range(4):
            out.append(trimesh.transformations.rotation_matrix(k * np.pi / 2, [0, 0, 1]) @ R)
    return out


def score(t):
    """support burden: area of faces overhanging more than 45 deg that are not on the bed, plus a little height."""
    zmin = t.bounds[0, 2]
    n = t.face_normals
    c = t.triangles_center
    over = (n[:, 2] < -0.707) & (c[:, 2] > zmin + 0.3)
    on_bed = (n[:, 2] < -0.99) & (c[:, 2] <= zmin + 0.3)
    o, b = t.area_faces[over].sum(), t.area_faces[on_bed].sum()
    # biggest flat face down first (stable, strong layers along cheeks/plates), then fewer supports, then lower
    return -b + 0.3 * o + 3.0 * t.extents[2], o, b


def orient(t, down=None):
    if down is not None:
        tt = t.copy()
        tt.apply_transform(trimesh.geometry.align_vectors(np.array(down, float), [0, 0, -1]))
        _, over, bed = score(tt)
        if tt.extents[2] > min(tt.extents[:2]) and tt.extents[0] > tt.extents[1] + 1e-3:    # taller than it is wide: see below
            tt.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1]))
        tt.apply_translation([-tt.bounds[0, 0] - tt.extents[0] / 2, -tt.bounds[0, 1] - tt.extents[1] / 2, -tt.bounds[0, 2]])
        return tt, over, bed
    best = None
    seen = set()
    for R in rotations():
        key = tuple(np.round(R[:3, :3], 3).ravel())
        if key in seen:
            continue
        seen.add(key)
        tt = t.copy(); tt.apply_transform(R)
        s = score(tt)
        if tt.extents[0] > BED[0] or tt.extents[1] > BED[1] or tt.extents[2] > BED[2]:
            s = (s[0] + 1e6,) + s[1:]
        if best is None or s[0] < best[0][0]:
            best = (s, tt)
    (_, over, bed), tt = best
    # Which way the part is turned ON the bed makes no difference to the score, so the search took whichever of
    # the equal rotations came first, and a change of a few triangles in a carved cover turned it a quarter turn:
    # the same parts then needed 11 plates where 10 do.  One rule instead: the long side lies along Y, the axis
    # the A1 moves its bed on, so a tall narrow part (neck sleeve, face plate) is rocked along its length.
    if tt.extents[0] > tt.extents[1] + 1e-3:
        tt.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1]))
    tt.apply_translation([-tt.bounds[0, 0] - tt.extents[0] / 2, -tt.bounds[0, 1] - tt.extents[1] / 2, -tt.bounds[0, 2]])
    return tt, over, bed


def thickness(t, n=800, seed=0):
    """local wall thickness: from points on the surface, the distance straight in to the opposite surface.
    Only counted where that surface is roughly parallel (a real wall, both skins facing away from each other);
    the tip of a sharp edge is not a thin wall."""
    pts, fid = trimesh.sample.sample_surface(t, n, seed=seed)
    nrm = -t.face_normals[fid]
    v0, v1, v2 = (t.vertices[t.faces[:, i]] for i in range(3))
    e1, e2 = v1 - v0, v2 - v0
    fn = t.face_normals
    out, keep = [], []
    for o, d in zip(pts + nrm * 1e-3, nrm):
        p = np.cross(d, e2); det = (e1 * p).sum(1)
        ok = np.abs(det) > 1e-9
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = o - v0
        u = (s * p).sum(1) * inv
        q = np.cross(s, e1)
        v = (q * d).sum(1) * inv
        w = (e2 * q).sum(1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (w > 1e-4)
        if not hit.any():
            continue
        i = np.where(hit)[0][np.argmin(w[hit])]
        if fn[i] @ d > 0.8:                      # exit face looks the way we travel: the far skin of a wall
            out.append(w[i]); keep.append(o)
    return np.array(out), np.array(keep).reshape(-1, 3)


# ---------------------------------------------------------------- frame split
def hull(*ms):
    return M.batch_hull(list(ms))


def split_frame():
    """trunk frame -> upper (floor and everything above, printed floor-down) + lower (keel, its flange and the hip
    pivot plate, printed plate-down).  They meet under the floor: a 4 x 2 mm tenon on the flange sits in a socket
    in the floor (SLIDE fit) and locates them; 4 x M3 x 8 bolts go down through the floor, heads sunk flush, into
    nuts that slide into the flange from its sides."""
    import parts13 as P
    t = trimesh.load(os.path.join(PD, "trunk_frame.stl"))
    f = M(mf.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))
    zs = P.FLOOR_TOP - P.FLOOR["t"]
    big = 1000.0
    up = f ^ box(-big, big, -big, big, zs, big)
    lo = f ^ box(-big, big, -big, big, -big, zs)
    kx0, kx1 = P.KEEL["x"]
    tw, th = P.KEEL["tenon"]
    x0, x1 = kx0 + 2.0, kx1 - 2.0
    lo += hull(box(x0, x1, -tw, tw, zs - 0.01, zs + th - 0.5),                       # tenon, top edges eased
               box(x0 + 0.5, x1 - 0.5, -tw + 0.5, tw - 0.5, zs + th - 0.01, zs + th))
    g = SLIDE
    sock = box(x0 - g, x1 + g, -tw - g, tw + g, zs - 0.01, zs + th + 0.3)
    # the socket's mouth is on the print bed: eased 0.5 mm, so first-layer spread cannot close it
    sock += hull(box(x0 - g - 0.5, x1 + g + 0.5, -tw - g - 0.5, tw + g + 0.5, zs - 0.02, zs - 0.01),
                 box(x0 - g, x1 + g, -tw - g, tw + g, zs + 0.5, zs + 0.51))
    up -= sock
    z1 = zs - NUT_WEB
    for x, y in P.FRAME_BOLTS:
        sy = 1.0 if y > 0 else -1.0
        up -= cyl_z(M3_CLEAR / 2, zs - 1, P.FLOOR_TOP + 1, x=x, y=y)
        up -= cyl_z(M3_HEAD_R, P.FLOOR_TOP - M3_HEAD_H, P.FLOOR_TOP + 1, x=x, y=y)
        lo -= cyl_z(M3_CLEAR / 2, zs - 8.0, zs + 1, x=x, y=y)
        ya, yb = sorted([y - sy * (M3_NUT_R + 0.3), sy * (P.KEEL["flange"] + 1.0)])
        lo -= box(x - M3_NUT_AF / 2, x + M3_NUT_AF / 2, ya, yb, z1 - M3_NUT_H, z1)   # nut slides in from the side
    out = {}
    for n, m in (("trunk_frame_upper", up), ("trunk_frame_lower", lo)):
        mesh = m.to_mesh()
        out[n] = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
    return out


# ---------------------------------------------------------------- fit-test kit
R_SIDE = np.array([[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], float)     # servo +x -> up: the cage lies on its side
R_MOUTH = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0]], float)    # servo +y (shaft) -> down: cage mouth on the bed


def roof_prop(kind, roof):
    """PRINT-ONLY break-away prop under a pocket ceiling (S frame, roof 'x+' or 'x-').  A cross of two 0.9 mm
    ribs standing on the pocket's lower wall on six small feet, its crest PROP_GAP under the ceiling: the 42 mm
    bridge becomes spans of 13-20 mm.  Rock it with pliers and it snaps off at the feet.
    Returns (prop, probes, up): probes = the wall just under each foot, up = the print's up direction."""
    s, zc, y_tab, _, _ = K._dims(kind)
    sg = 1.0 if roof == "x+" else -1.0
    lo, hi = -(s["W"] / 2 + CLR), s["W"] / 2 + CLR + ROOF - PROP_GAP          # measured along 'up'
    bx = (lambda u0, u1, *r: box(u0, u1, *r)) if sg > 0 else (lambda u0, u1, *r: box(-u1, -u0, *r))
    t, arm, f = 0.45, 8.0, 0.4
    y0, y1 = -s["Hb"] + 1.2, y_tab - 1.0
    ym = (y0 + y1) / 2

    def rib(ya, yb, za, zb, cy, cz):         # body, then a crest that narrows to one extrusion line
        return bx(lo + 0.4, hi - 0.6, ya, yb, za, zb) + M.batch_hull(
            [bx(hi - 0.61, hi - 0.6, ya, yb, za, zb), bx(hi - 0.01, hi, ya + cy, yb - cy, za + cz, zb - cz)])

    prop = rib(y0, y1, zc - t, zc + t, 0.0, 0.2) + rib(ym - t, ym + t, zc - arm, zc + arm, 0.2, 0.0)
    feet = [(y, zc, f, t) for y in np.linspace(y0 + f, y1 - f, 4)] + [(ym, zc + d * (arm - f), t, f) for d in (-1, 1)]
    probes = []
    for y, z, hy, hz in feet:
        prop += bx(lo - 0.05, lo + 0.4, y - hy, y + hy, z - hz, z + hz)
        probes.append(bx(lo - 0.55, lo - 0.05, y - hy, y + hy, z - hz, z + hz))
    return prop, probes, (sg, 0.0, 0.0)


def to_man(t):
    return M(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def to_tm(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=True)


def props_for(name, t):
    """(part with its props, [failures]) for a part that carries a propped pocket; (t, []) for any other."""
    import parts13 as P
    side, _, base = name.partition("_")
    js = [j for j, b in PROPPED.items() if b == base and side in ("left", "right")]
    if not js:
        return t, []
    part, out, bad = to_man(t), to_man(t), []
    for j in js:
        k, T = P.SV[j]
        prop, probes, up = roof_prop(k, P.ROOF_OF[j])
        prop, probes = place(prop, T), [place(q, T) for q in probes]
        up = T[:3, :3] @ np.array(up)
        if side == "right":                  # right-hand parts are mirror images of the left-hand ones
            prop, probes, up = prop.mirror((0, 1, 0)), [q.mirror((0, 1, 0)) for q in probes], up * np.array([1, -1, 1])
        v = lambda d: (part ^ prop.translate(tuple(up * d))).volume()
        fused, under = v(0.0), min((part ^ q).volume() / q.volume() for q in probes)
        side_ways = max((part ^ prop.translate(tuple(0.5 * np.array(d)))).volume() for d in np.eye(3)[np.abs(up) < 0.5])
        if not (0.05 < fused < 1.0 and under > 0.95 and v(PROP_GAP - 0.05) < 0.01 and v(PROP_GAP + 0.05) > 0.01
                and side_ways < fused + 0.05):
            bad.append(f"{name}: prop in the {j} pocket (fused {fused:.2f} mm3, wall under feet {100 * under:.0f}%, "
                       f"free at +{PROP_GAP - 0.05:.2f}: {v(PROP_GAP - 0.05):.2f}, touches at +{PROP_GAP + 0.05:.2f}: {v(PROP_GAP + 0.05):.2f})")
        out += prop
    return to_tm(out), bad


def overhangs(t, cosang=0.866):
    """flat overhangs (within 30 deg of level) of a part AS IT LIES ON THE BED, as connected patches:
    area mm2, wmin = its narrowest width (what a bridge has to span), bed = the share of it that has nothing
    but the bed underneath (a support from the build plate can reach it)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n, c, a = t.face_normals, t.triangles_center, t.area_faces
    sel = np.where((n[:, 2] < -cosang) & (c[:, 2] > 0.35))[0]
    if not len(sel):
        return []
    v0, v1, v2 = (t.vertices[t.faces[:, i]] for i in range(3))
    e1, e2 = v1 - v0, v2 - v0
    d = np.array([0, 0, -1.0])
    p = np.cross(d, e2); det = (e1 * p).sum(1); ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    over_bed = np.ones(len(sel), bool)
    for i, f in enumerate(sel):
        s = c[f] + d * 1e-3 - v0
        u = (s * p).sum(1) * inv
        q = np.cross(s, e1)
        hit = ok & (u >= -1e-9) & ((q * d).sum(1) * inv >= -1e-9) & (u + (q * d).sum(1) * inv <= 1 + 1e-9) & ((e2 * q).sum(1) * inv > 1e-4)
        hit[f] = False
        over_bed[i] = not hit.any()
    idx = -np.ones(len(t.faces), int); idx[sel] = np.arange(len(sel))
    adj = t.face_adjacency
    m = (idx[adj[:, 0]] >= 0) & (idx[adj[:, 1]] >= 0)
    g = coo_matrix((np.ones(m.sum()), (idx[adj[m, 0]], idx[adj[m, 1]])), shape=(len(sel), len(sel)))
    nc, lab = connected_components(g, directed=False)
    dirs = [np.array([np.cos(w), np.sin(w)]) for w in np.linspace(0, np.pi, 36, endpoint=False)]
    out = []
    for i in range(nc):
        fs = sel[lab == i]
        pts = t.triangles[fs].reshape(-1, 3)[:, :2]
        out.append(dict(area=float(a[fs].sum()), wmin=float(min((pts @ u).max() - (pts @ u).min() for u in dirs)),
                        bed=float(a[fs][over_bed[lab == i]].sum() / a[fs].sum())))
    return out


LAYER = 0.2                           # the layer height everything but the hardware set is printed at


def _man(t):
    return M(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def hanging(tt, trim=False, lh=LAYER, reach=1.5):
    """Layer by layer, as the part lies on the bed: every patch the printer would have to START IN MID-AIR - a
    patch of a layer with nothing of the layer below under it.  A support from the build plate holds one that has
    only the bed underneath (bed=True); one that hangs over the part itself cannot be reached that way (bed=False).

    trim=True (covers only): what cannot be reached is cut away, up to where it meets held material - and where
    all that then joins it to the part is a tongue held at one end, the tongue too.  A bridge (held at both ends)
    stays.  Returns (patches: list of dict(z, area, bed, size), the trimmed mesh or None, mm3 cut away)."""
    Rd, CS = mf.JoinType.Round, mf.CrossSection
    union = lambda L: CS.batch_boolean(L, mf.OpType.Add) if L else CS()
    m = _man(tt)
    zs = np.arange(lh / 2, float(tt.bounds[1, 2]), lh)
    S = m.slice(float(zs[0]))             # the layer below, as far as it is held
    shadow = S                            # everything printed so far, seen from above
    Dp = CS()                             # what was cut away from the layer below
    found, cuts = [], []
    for z in zs[1:]:
        cs = m.slice(float(z))
        touch = S.offset(0.05, Rd)
        dgrow = Dp if Dp.is_empty() else Dp.offset(0.05, Rd)
        held, D = [], []
        for c in cs.decompose():
            a = c.area()
            if a < 0.15:                                          # less than one dot of a 0.4 mm nozzle: no slicer lays it
                continue
            on_cut = (not dgrow.is_empty()) and (c ^ dgrow).area() > 0.02
            if (c ^ touch).area() < 0.02:                         # nothing held under it
                if on_cut:                                        # more of a patch that is already being cut away
                    D.append(c)
                    continue
                bed = (c - shadow).area() >= 0.5 * a
                b = c.bounds()
                found.append(dict(z=round(float(z - lh / 2), 2), area=round(a, 2), bed=bool(bed),
                                  size=[round(b[2] - b[0], 1), round(b[3] - b[1], 1)]))
                (D if (trim and not bed) else held).append(c)
                continue
            if on_cut:                                            # rests on held material AND on what was cut away
                for u in (c - touch).decompose():                 # ... its pieces with nothing held under them
                    if (u ^ dgrow).area() < 0.02:
                        continue
                    ends = [k for k in (u.offset(0.3, Rd) ^ S).decompose() if k.area() > 0.01]
                    if len(ends) < 2 and (u - S.offset(reach, Rd)).area() > 0.02:
                        D.append(u)
                        c = c - u
            held.append(c)
        S, Dp, shadow = union(held), union(D), shadow + cs
        cuts += [u.offset(0.1, Rd).extrude(lh + 0.02).translate((0, 0, float(z) - lh / 2 - 0.01)) for u in D]
    if not cuts:
        return found, None, 0.0
    o = max((m - M.batch_boolean(cuts, mf.OpType.Add)).decompose(), key=lambda b: b.volume())
    q = o.to_mesh()
    out = trimesh.Trimesh(vertices=np.asarray(q.vert_properties)[:, :3], faces=np.asarray(q.tri_verts), process=True)
    return found, out, m.volume() - o.volume()


def ceilings(tt, lh=LAYER, deep=3.0, amin=10.0):
    """Every flat ceiling of a part as it lies on the bed that reaches more than `deep` mm out from the layers
    below it: is it a BRIDGE (held at both ends; span = how long, mm) or a LEDGE held on one side only (span None),
    and has it only the bed underneath (bed=True: a support from the build plate reaches it)?
    The narrowest width of a patch says nothing here: a free-standing bar is bridged along its LENGTH."""
    Rd, CS = mf.JoinType.Round, mf.CrossSection
    union = lambda L: CS.batch_boolean(L, mf.OpType.Add) if L else CS()
    dirs = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, np.pi, 12, endpoint=False)]

    def span_of(u, A):
        b = u.bounds()
        for L in (3, 6, 10, 15, 20, 25, 30, 45):
            Ac = A ^ CS.square((b[2] - b[0] + 2 * L + 2, b[3] - b[1] + 2 * L + 2)).translate((b[0] - L - 1, b[1] - L - 1))
            if Ac.is_empty():
                continue
            st = np.arange(0.4, L + 0.01, 0.4)
            for d in dirs:                    # held material within L mm on BOTH sides, along one direction
                P_ = union([Ac.translate(tuple(d * k)) for k in st]) ^ union([Ac.translate(tuple(-d * k)) for k in st])
                if (u - P_.offset(0.3, Rd)).area() < 0.03 * u.area() + 0.05:
                    return L
        return None

    m = _man(tt)
    zs = np.arange(lh / 2, float(tt.bounds[1, 2]), lh)
    prev = [m.slice(float(zs[0]))] * 2
    shadow, seen, out = prev[0], [], []
    for z in zs[1:]:
        cs = m.slice(float(z))
        A = prev[0] + prev[1]                 # two layers down: a prop stops PROP_GAP short of its ceiling
        for u in (cs - A.offset(0.25, Rd)).decompose():
            a = u.area()
            if a < amin or (u - A.offset(deep, Rd)).area() < 0.3:
                continue
            b = u.bounds()
            key = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            again = any(abs(k[0] - key[0]) < 3 and abs(k[1] - key[1]) < 3 and z - k[2] < 1.5 for k in seen)
            seen.append(key + (z,))
            if again:                         # the same ceiling, a layer further up
                continue
            out.append(dict(z=round(float(z - lh / 2), 2), area=round(a, 1), span=span_of(u, A),
                            bed=bool((u - shadow).area() >= 0.5 * a), size=[round(b[2] - b[0], 1), round(b[3] - b[1], 1)]))
        prev, shadow = [cs, prev[0]], shadow + cs
    return out


def fit_kit():
    """small coupons to print FIRST, in the same material and settings as the robot.  Each is cut by the SAME
    functions as the real parts and lies the same way on the bed, so what fits here fits there."""
    kit = {}
    # servo pockets: the servo drops in; MG996R: an M3 nut slides down each channel from the pocket and stays put
    # while its bolt is tightened; an M3 nut drops into the hex in the pocket floor
    kit["fit_MG996R_pocket"] = (cage("MG996R", roof="x+") + roof_prop("MG996R", "x+")[0]).transform(R_SIDE)   # with its prop
    kit["fit_MG90S_pocket"] = cage("MG90S", roof="x+").transform(R_SIDE)
    kit["fit_SG90_pocket"] = cage("SG90", idler=False).transform(R_MOUTH)
    # joint coupon (prints standing, like every cheek): the aluminium disc horn bolts onto the cross at one end,
    # a bushing must turn freely in the hole at the other end with its flange in the recess
    c = box(-13, 13, 0, CHEEK_T, -13, 33) - horn_cut("MG996R", (0, -1), 0.0, CHEEK_T)
    c -= (cyl_y(IDLER_HOLE / 2, -1, CHEEK_T + 1, z=22.0) + cyl_y(BUSH["flange_r"] + 0.4, CHEEK_T - BUSH["rec"], CHEEK_T + 1, z=22.0))
    c += box(-13, 13, 0, 10, -17, -13)                                                 # foot it stands on
    kit["fit_joint_coupon"] = c.transform(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 17.0]], float))
    kit["fit_small_horn_plate"] = horn_plate("SG90", (40, 14)).transform(
        np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]], float))                    # horn recess on the bed, as printed
    # screw strip (left -> right): M2 pilot, M2 clearance, M3 clearance + sunk head, M3 nut side slot, then on
    # the end face an upright M3 pilot (the hip-yaw pivot's thread).  Notches 1..4 mark the first four.
    strip = box(0, 60, 0, 14, 0, 8)
    xs = [6, 18, 30, 44]
    strip -= cyl_z(M2_PILOT / 2, -1, 9, x=xs[0], y=7)
    strip -= cyl_z(M2_CLEAR / 2, -1, 9, x=xs[1], y=7)
    strip -= cyl_z(M3_CLEAR / 2, -1, 9, x=xs[2], y=7) + cyl_z(M3_HEAD_R, 8 - M3_HEAD_H, 9, x=xs[2], y=7)
    strip -= cyl_z(M3_CLEAR / 2, -1, 9, x=xs[3], y=7)
    strip -= box(xs[3] - M3_NUT_AF / 2, xs[3] + M3_NUT_AF / 2, -1, 7 + M3_NUT_R + 0.3, 8 - NUT_WEB - M3_NUT_H, 8 - NUT_WEB)
    strip += cyl_z(5.0, 0, 16, x=55, y=7) - cyl_z(M3_PILOT / 2, 2, 17, x=55, y=7)
    for i in range(4):
        for j in range(i + 1):
            strip -= box(xs[i] - 3 + j * 1.6, xs[i] - 2.2 + j * 1.6, 13.0, 14.1, 7.0, 8.1)
    kit["fit_screw_strip"] = strip
    # slide pair: the frame's tenon and socket, 30 mm long.  The tenon must drop in by hand and not rattle.
    tw, th = 2.0, 2.0
    a = box(0, 34, -8, 8, 0, 4) + hull(box(2, 32, -tw, tw, 3.99, 4 + th - 0.5), box(2.5, 31.5, -tw + 0.5, tw - 0.5, 4 + th - 0.01, 4 + th))
    b = box(0, 34, -8, 8, 0, 4) - box(2 - SLIDE, 32 + SLIDE, -tw - SLIDE, tw + SLIDE, -0.01, th + 0.3)
    b -= hull(box(2 - SLIDE - 0.5, 32 + SLIDE + 0.5, -tw - SLIDE - 0.5, tw + SLIDE + 0.5, -0.02, -0.01),
              box(2 - SLIDE, 32 + SLIDE, -tw - SLIDE, tw + SLIDE, 0.5, 0.51))
    kit["fit_slide_pair"] = a + b.translate((0, 20, 0))
    # one of each bushing and two thrust washers, to try in the joint coupon
    import parts13 as P
    kit["fit_bushings"] = M.batch_boolean(
        [bushing(bush_len("MG996R")), bushing(bush_len("MG90S")).translate((16, 0, 0)), bushing(P.PIVOT_BUSH).translate((32, 0, 0)),
         washer(6.0, 4.2, 0.5).translate((0, 16, 0)), washer(6.0, 4.2, 1.0).translate((16, 16, 0))], mf.OpType.Add)
    return kit


BUSH_QTY = {"MG996R": 10, "MG90S": 3, "pivot": 3}        # 8 + 2 + 2 used; the rest are spares
RISERS = [1.5, 1.5, 1.5, 3.0, 3.0]                        # mm: any height from 0 to 6 in 1.5 mm steps, and a spare
SHIM_R = 12.0                                             # horn shim: inside the 25 mm cheek, 1.8 mm outside the slots
HARDWARE_PIECES = [0]                                     # how many separate pieces hardware_set() laid out


def hardware_set():
    """one bed of small printed hardware, all flat, 100 % infill:
      - pivot bushings: 10 x leg idler (shortest), 3 x neck/head idler, 3 x hip-yaw pivot (longest)
      - thrust washers for the hip-yaw pivots: 8 x 0.5 mm, 8 x 1.0 mm (12 mm dia, 8.4 mm hole)
      - MG996R horn shims (between the aluminium disc horn and the bracket; the bolts pass through the slots):
        10 x 0.5 mm, 10 x 1.0 mm, 6 x 2.0 mm - notches on the rim = thickness in 0.5 mm steps.  24 mm discs with
        the same cross of slots as the bracket's cheek, closed by a 1.8 mm rim.  (Before, the slots ran out
        through a 21 mm disc's edge and every shim came off the bed as four loose quarters.)
      - risers: bars 27.2 x 1.8 mm that drop into the ESP32-CAM's slot (or onto the display's stop) under the
        board, to bring its camera (or its lit area) up to the opening: 3 x 1.5 mm, 2 x 3.0 mm high
      - display wedges x 4: pushed down behind each side of the display module until it sits still"""
    import parts13 as P
    out = []
    small = [bushing(P.PIVOT_BUSH if kind == "pivot" else bush_len(kind)) for kind, n in BUSH_QTY.items() for _ in range(n)]
    small += [washer(6.0, 4.2, 0.5 if i < 8 else 1.0) for i in range(16)]
    for i, m in enumerate(small):                              # 8 columns x 4 rows, 15 mm pitch
        out.append(m.translate(((i % 8) * 15.0, (i // 8) * 15.0, 0)))
    t_h = [0.5] * 10 + [1.0] * 10 + [2.0] * 6
    hn = K.HORN["MG996R"]
    for i, t in enumerate(t_h):                                # 9 columns x 3 rows, 26 mm pitch
        cx, cy = (i % 9) * 26.0 + 6.0, 70.0 + (i // 9) * 26.0
        d = cyl_z(SHIM_R, 0, t, x=cx, y=cy) - cyl_z(4.6, -1, t + 1, x=cx, y=cy)
        for k in range(4):                                     # the cheek's slots (servokit.horn_cut), rim left whole
            a = np.pi / 4 + k * np.pi / 2
            d -= M.batch_hull([cyl_z(M3_CLEAR / 2, -1, t + 1, x=cx + r * np.cos(a), y=cy + r * np.sin(a))
                               for r in (hn["hub_r"] - 1.0, hn["r_holes"][1])])
        for j in range(int(round(t / 0.5))):
            d -= box(cx + SHIM_R - 1.0, cx + SHIM_R + 1.0, cy - 4.0 + j * 2.0, cy - 3.0 + j * 2.0, -1, t + 1)
        out.append(d)
    for i, h in enumerate(RISERS):
        out.append(box(-6.0 + i * 31.0, -6.0 + i * 31.0 + 27.2, 138.0, 138.0 + h, 0, 1.8))
    wedge = mf.CrossSection([[(0, 0), (24, 0), (24, 4.0), (20, 4.0), (20, 1.6), (0, 0.5)]]).extrude(1.6)
    for i in range(4):
        out.append(wedge.translate((-6.0 + i * 31.0, 146.0, 0)))
    HARDWARE_PIECES[0] = len(out)
    return M.batch_boolean(out, mf.OpType.Add)


def pack(sizes, side=PLATE, gap=6.0):
    """shelf-pack rectangles (name -> (w, d)) into square plates; returns [ {name: (x, y)} ] with x, y the centre."""
    plates, cur, x, y, row = [], {}, 0.0, 0.0, 0.0
    for n, (w, d) in sorted(sizes.items(), key=lambda kv: -kv[1][1]):
        if x + w > side and x > 0:
            x, y, row = 0.0, y + row + gap, 0.0
        if y + d > side and cur:
            plates.append(cur)
            cur, x, y, row = {}, 0.0, 0.0, 0.0
        cur[n] = (x + w / 2 - side / 2, y + d / 2 - side / 2)
        x, row = x + w + gap, max(row, d)
    if cur:
        plates.append(cur)
    return plates


def export(obj, path):
    """obj.export(path), tried again if Windows is holding the old file for a moment (virus scanner, indexer)."""
    import time
    for k in range(10):
        try:
            return obj.export(path)
        except OSError:
            if k == 9:
                raise
            time.sleep(0.5)


def main():
    import shutil
    for d in ("stl", "fit_test", "plates"):
        shutil.rmtree(os.path.join(OUT, d), ignore_errors=True)
        os.makedirs(os.path.join(OUT, d))
    bad = check_roofs()
    for j, name, down, up in bad:
        print(f"FAIL {name}: prints with {down} down, but the {j} pocket's relieved (ceiling) face looks {up}")
    rows, report, scene, laid = [], {}, trimesh.Scene(), {}
    halves = split_frame()
    for name, (mat, colour, walls, infill) in SPEC.items():
        t = halves[name] if name in halves else trimesh.load(os.path.join(PD, SRC.get(name, f"{name}.stl")))
        pat = overhangs(orient(t, PREF.get(name))[0])            # of the bare part: what has to be bridged or supported
        inside = [q for q in pat if q["bed"] < 0.5 and q["area"] >= 30]
        span = max((q["wmin"] for q in inside), default=0.0)
        from_bed = sum(q["area"] * q["bed"] for q in pat)
        t, pbad = props_for(name, t)
        for msg in pbad:
            bad.append(name)
            print("FAIL " + msg)
        propped = t.volume > 0 and name.partition("_")[2] in PROPPED.values()
        if span > SPAN_MAX and not propped and mat == "PETG":
            bad.append(name)
            print(f"FAIL {name}: a flat ceiling {span:.1f} mm wide inside the part, with no prop under it")
        tt, over, bed = orient(t, PREF.get(name))
        # nothing may start in mid-air where no support from the build plate reaches.  In the structure that is a
        # design fault; a cover is trimmed (a carved shell can be left with a tab hanging by a thread).
        hang, trimmed, cut_mm3 = hanging(tt, trim=(mat != "PETG"))
        if trimmed is not None:
            tt = t = trimmed
            tt.apply_translation([0, 0, -tt.bounds[0, 2]])
            hang = hanging(tt)[0]
        loose = [q for q in hang if not q["bed"]]
        if loose or cut_mm3 > 1500:
            bad.append(name)
            print(f"FAIL {name}: " + (f"{len(loose)} place(s) would start printing in mid-air, e.g. {loose[0]}" if loose
                                      else f"{cut_mm3:.0f} mm3 would have to be trimmed off to print it"))
        bodies = len(t.split(only_watertight=False))
        th, tp = thickness(t)
        thin = tp[th < 0.8]
        fits = bool(np.all(tt.extents <= np.array(BED)))
        grams = t.volume / 1000 * PLA
        # structure: supports from the build plate only (nothing may grow in a pocket or a nut channel; ceilings
        # inside are short bridges or stand on their prop).  Covers: everywhere, if a ceiling inside needs it.
        supports = ("everywhere" if (mat != "PETG" and span > 8.0) else "build plate only" if from_bed > 60 else "none")
        if supports == "none" and any(q["bed"] for q in hang):       # starts above the bed: only a support holds it
            supports = "build plate only"
        # a cover with a ceiling over its own walls that is no short bridge - a ledge held on one side, or a bar
        # bridged over more than 20 mm - gets supports everywhere: none from the build plate can reach under it
        ceil = [q for q in ceilings(tt) if not q["bed"]] if mat != "PETG" else []
        hard = [q for q in ceil if q["span"] is None or q["span"] > 20]
        if hard:
            supports = "everywhere"
        # a brim where the part stands on little: under 6 cm2 of flat contact, or under 15 cm2 and taller than 40 mm
        brim = "yes" if (bed < 600 or (bed < 1500 and tt.extents[2] > 40)) else "no"
        if bed < 50:
            bad.append(name)
            print(f"FAIL {name}: only {bed / 100:.2f} cm2 of flat contact with the bed in this orientation")
        export(tt, os.path.join(OUT, "stl", f"{name}.stl"))
        scene.add_geometry(tt, node_name=name, geom_name=name)
        laid[name] = tt
        r = dict(material=mat, colour=colour, walls=walls, infill_pct=infill,
                 size_mm=[round(float(v), 1) for v in tt.extents], fits_a1_bed=fits,
                 solid_grams_pla=round(grams, 1), bodies=bodies, watertight=bool(t.is_watertight),
                 overhang_cm2=round(over / 100, 1), bed_contact_cm2=round(bed / 100, 1), supports=supports, brim=brim,
                 flat_overhang_over_bed_cm2=round(from_bed / 100, 1), widest_ceiling_inside_mm=round(span, 1),
                 break_away_props=int(propped),
                 starts_in_mid_air=len(loose), held_by_supports_from_the_plate=sum(1 for q in hang if q["bed"]),
                 trimmed_mm3=round(float(cut_mm3), 1),
                 ceilings_no_plate_support_reaches=[dict(q, kind="ledge" if q["span"] is None else "bridge") for q in hard],
                 height_mm=round(float(tt.extents[2]), 1),
                 wall_min_mm=round(float(np.percentile(th, 1)), 2) if len(th) else None,
                 wall_p5_mm=round(float(np.percentile(th, 5)), 2) if len(th) else None)
        report[name] = r
        rows.append([name, 1, mat, colour, walls, infill, supports, brim, "x".join(f"{v:.0f}" for v in tt.extents), r["solid_grams_pla"]])
        print(f"{name:24s} {r['size_mm']}  bodies={bodies} wt={r['watertight']} sup={supports:10s} brim={brim:3s} over={r['overhang_cm2']:5.1f} bed={r['bed_contact_cm2']:5.1f} ceiling inside={span:4.1f}{'P' if propped else ' '} wall p1={r['wall_min_mm']} p5={r['wall_p5_mm']}")
        if bodies != 1 or not fits:
            bad.append(name)
            print(f"FAIL {name}: bodies={bodies} fits={fits}")
        if cut_mm3 > 0:
            print(f"    trimmed {cut_mm3:.0f} mm3 that would have started in mid-air over the part itself")
        for q in hard:
            print(f"    supports everywhere: at z {q['z']} a {'ledge held on one side' if q['span'] is None else 'bridge of up to %d mm' % q['span']}, {q['size'][0]} x {q['size'][1]} mm, over the part itself")
        if len(thin):
            print(f"    thin (<0.8 mm) at {len(thin)}/{len(th)} samples, e.g. " + "; ".join(str(np.round(q, 0).tolist()) for q in thin[:4]))
    export(scene, os.path.join(OUT, "duck13_all_parts.3mf"))
    hw = hardware_set()
    t = save(hw, os.path.join(OUT, "stl", "hardware_set.stl"))
    if len(hw.decompose()) != HARDWARE_PIECES[0]:              # a washer or shim that falls apart, or two that touch
        bad.append("hardware_set")
        print(f"FAIL hardware_set: {len(hw.decompose())} separate solids for {HARDWARE_PIECES[0]} pieces")
    laid["hardware_set"] = t
    if hanging(t, lh=0.1)[0]:
        bad.append("hardware_set")
        print(f"FAIL hardware_set: starts in mid-air at {hanging(t, lh=0.1)[0][:3]}")
    print(f"hardware_set             {np.round(t.extents, 1).tolist()}  {t.volume / 1000 * PLA:.1f} g  (PETG, 100% infill)")
    rows.append(["hardware_set", 1, "PETG", "any", "solid", 100, "none", "no", "x".join(f"{v:.0f}" for v in t.extents), round(t.volume / 1000 * PLA, 1)])
    for name, m in fit_kit().items():
        t = save(m, os.path.join(OUT, "fit_test", f"{name}.stl"))
        t.apply_translation([-t.bounds[0, 0], -t.bounds[0, 1], -t.bounds[0, 2]])
        export(t, os.path.join(OUT, "fit_test", f"{name}.stl"))
        laid[name] = t
        print(f"{name:24s} {np.round(t.extents, 1).tolist()}  {t.volume / 1000 * PLA:.1f} g")
        if hanging(t)[0]:
            bad.append(name)
            print(f"FAIL {name}: starts in mid-air at {hanging(t)[0][:3]}")
    # ready-arranged plates, one set per filament
    groups = {"0_fit_test": [n for n in laid if n.startswith("fit_")],
              "1_structure_petg": [n for n in SPEC if SPEC[n][0] == "PETG"] + ["hardware_set"],
              "2_covers_cream": [n for n in SPEC if SPEC[n][1] == "cream"],
              "3_trim_graphite": [n for n in SPEC if "graphite" in SPEC[n][1]]}
    plates = {}
    for gname, names in groups.items():
        sizes = {n: (laid[n].extents[0], laid[n].extents[1]) for n in names}
        for i, pl in enumerate(pack(sizes), 1):
            sc = trimesh.Scene()
            for n, (x, y) in pl.items():
                g = laid[n].copy()
                g.apply_translation([x - (g.bounds[0, 0] + g.bounds[1, 0]) / 2, y - (g.bounds[0, 1] + g.bounds[1, 1]) / 2, -g.bounds[0, 2]])
                sc.add_geometry(g, node_name=n, geom_name=n)
            fn = f"plate_{gname}_{i}.3mf"
            export(sc, os.path.join(OUT, "plates", fn))
            plates[fn] = sorted(pl)
            print(f"{fn:34s} {len(pl):2d} parts: " + ", ".join(sorted(pl)))
    with open(os.path.join(OUT, "parts_list.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "qty", "material", "colour", "walls", "infill_%", "supports", "brim", "size_mm", "solid_g_PLA"])
        w.writerows(rows)
    report["_plates"] = plates
    json.dump(report, open(os.path.join(OUT, "print_report.json"), "w"), indent=1)
    print("total solid PLA %.0f g" % sum(r["solid_grams_pla"] for k, r in report.items() if not k.startswith("_")))
    if bad:
        raise SystemExit(f"print set: {len(bad)} problems")


if __name__ == "__main__":
    main()
