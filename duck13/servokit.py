"""Servo bracket toolkit (from Duck16's parts16.py): servo envelopes, cages, U brackets,
horn plates, frames and mirroring.  All lengths in mm."""
import numpy as np
import manifold3d as mf
import trimesh

M = mf.Manifold
Q = 40

# Servo envelopes from the TowerPro drawings (towerpro.com.tw: A total, B length, C case height incl. the gear
# tower, D width, E tab span, F bottom -> tab underside) and Components101's drawings, taking the LARGEST value
# of any source so every brand/clone fits.  The servo is clamped at its TABS, so everything is set from them:
#   below  = case bottom -> tab underside        (MG996R 26.6-26.8, SG90 16-17, MG90S 18.5-21)
#   above  = tab underside -> top of case/tower  (MG996R 10.0-10.2, SG90 ~10, MG90S ~10)
#   horn   = tab underside -> top of the horn, (min, max) over horns/clones
#            MG996R 15.9 (spline top) .. 19 (aluminium disc); SG90 13.8..15.5; MG90S 14..15.5
#   Hb = below + above (case incl. tower), tab_u = below, ht = horn max - above (horn top above case top).
# Horn-height spread: MG996R -> printed shim disc on the horn side; SG90/MG90S -> idler-side gap + shim washers.
_SV = {  # L, W, below, above, horn(min,max), hole spacing, hole slot +-, tab thickness, shaft->end, wall, mass, rb
    "MG996R": (41.0, 20.1, 27.0, 10.5, (15.9, 19.0), 49.5, 1.0, 2.5, 10.0, 2.4, 55.0, 37.0),
    "MG90S": (23.0, 12.5, 21.0, 10.5, (14.0, 15.5), 27.8, 0.6, 2.0, 6.0, 2.0, 13.4, 21.0),
    "SG90": (23.1, 12.3, 17.0, 11.0, (13.8, 15.5), 27.8, 0.6, 2.0, 6.0, 2.0, 9.0, 21.0),
}
CAD = {}
for _k, (_L, _W, _bel, _abv, (_hmin, _hmax), _hs, _sl, _tt, _off, _w, _g, _rb) in _SV.items():
    CAD[_k] = dict(L=_L, W=_W, Hb=_bel + _abv, ht=_hmax - _abv, tab_u=_bel,
                   holes=(_hs, 10.0 if _k == "MG996R" else 0.0), slot=_sl, tab_t=_tt, off=_off, w=_w, g=_g, rb=_rb,
                   # MG996R: horn-height spread is taken up by a printed shim disc between horn and cheek, so the
                   # idler side only needs assembly play; small servos: their nested horn needs the spread + 1.2
                   id_gap=1.0 if _k == "MG996R" else round(_hmax - _hmin + 1.2, 2))
CLR = 0.3            # pocket clearance per side (FDM, 0.4 mm nozzle)

# ---- fasteners (diameters, mm).  Print-tested values for PLA/PETG on a 0.4 mm nozzle.
M2_PILOT, M3_PILOT = 1.7, 2.6          # self-tapping screw into plastic
M3_CLEAR = 3.4                          # M3 passes freely
M3_NUT_R, M3_NUT_H = 3.35, 2.8          # hex nut trap: 5.5 mm AF nut (circumradius 3.18 + clearance)
M3_HEAD_R, M3_HEAD_H = 3.1, 1.8         # M3 button-head counterbore
TAB_T = {"MG996R": 6.0, "MG90S": 4.0, "SG90": 4.0}    # thickness of the ledge the servo tabs sit on

# ---- servo horns the brackets are designed for
# MG996R: 25T aluminium round disc horn, 20 mm dia, 4 x M3 tapped holes on a 14 mm circle (r = 7).
# SG90 / MG90S: the stock plastic double-arm horn stays on the spline (with its screw); the bracket's
#               1.2 mm recess drops over it, and two M2 self-tappers go in from outside through slots
#               along the arms into whichever arm holes line up.
HORN = {
    "MG996R": dict(kind="disc", r_holes=(6.5, 9.0), n=4, hub_r=4.2),
    "MG90S": dict(kind="arm", arm=16.0, tip_r=2.5, hub_r=3.9, depth=1.2, slot=(7.0, 15.0), screw_r=3.2),
    "SG90": dict(kind="arm", arm=16.0, tip_r=2.5, hub_r=3.9, depth=1.2, slot=(7.0, 15.0), screw_r=3.2),
}

# ---------------------------------------------------------------- helpers
def box(x0, x1, y0, y1, z0, z1):
    lo = np.minimum([x0, y0, z0], [x1, y1, z1])
    hi = np.maximum([x0, y0, z0], [x1, y1, z1])
    return M.cube(tuple(hi - lo)).translate(tuple(lo))


def cyl_y(r, y0, y1, x=0.0, z=0.0):
    c = M.cylinder(y1 - y0, r, r, Q)
    c = c.transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]], float))
    return c.translate((x, y0, z))


def cyl_z(r, z0, z1, x=0.0, y=0.0):
    return M.cylinder(z1 - z0, r, r, Q).translate((x, y, z0))


def S(origin, y_axis, z_axis):
    """servo frame: shaft along y_axis, body extends along z_axis, origin on the shaft axis at the top face."""
    y = np.asarray(y_axis, float); y /= np.linalg.norm(y)
    z = np.asarray(z_axis, float); z -= y * (z @ y); z /= np.linalg.norm(z)
    x = np.cross(y, z)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = origin
    return T


def place(m, T):
    return m.transform(T[:3, :])


def servo_pieces(kind):
    """convex pieces of the servo envelope: case, tab bar, spline/horn stack."""
    s = CAD[kind]
    body = box(-s["W"] / 2, s["W"] / 2, -s["Hb"], 0, -s["off"], s["L"] - s["off"])
    zc = s["L"] / 2 - s["off"]
    y_tab = -(s["Hb"] - s["tab_u"])
    tabs = box(-s["W"] / 2, s["W"] / 2, y_tab, y_tab + 2.5, zc - s["holes"][0] / 2 - 3.5, zc + s["holes"][0] / 2 + 3.5)
    horn = cyl_y(5.0 if kind == "MG996R" else 3.5, 0, s["ht"])
    return [body, tabs, horn]


def servo_body(kind):
    b, t, h = servo_pieces(kind)
    return b + t + h


def insertion_sweep(kind, travel=80.0):
    """space the servo passes through when slid in along its shaft (+y) direction, minus its final place."""
    ps = servo_pieces(kind)
    sw = M.batch_boolean([M.batch_hull([p, p.translate((0, travel, 0))]) for p in ps], mf.OpType.Add)
    return sw - servo_body(kind)


def cage(kind):
    s = CAD[kind]
    W, L, Hb, off, w = s["W"], s["L"], s["Hb"], s["off"], s["w"]
    zc = L / 2 - off
    y_tab = -(Hb - s["tab_u"])
    xo = W / 2 + CLR + w
    shell = box(-xo, xo, -Hb - 3, y_tab, zc - L / 2 - CLR - w, zc + L / 2 + CLR + w)
    hz = s["holes"][0] / 2 + 3.5
    tt = TAB_T[kind]
    c = shell + box(-xo, xo, y_tab - tt, y_tab, zc - hz, zc + hz) + cyl_y(5.0, -Hb - 6, -Hb - 3)
    c -= box(-W / 2 - CLR, W / 2 + CLR, -Hb - 0.01, 9, zc - L / 2 - CLR, zc + L / 2 + CLR)
    for dz in (-1, 1):
        for dx in ((-1, 1) if s["holes"][1] else (0,)):
            x, z = dx * s["holes"][1] / 2, zc + dz * s["holes"][0] / 2
            sl = s["slot"]              # hole spacing differs between brands: slot along the servo's length
            def slot(fn, *a, **k):
                return M.batch_hull([fn(*a, x=x, z=z - sl), fn(*a, x=x, z=z + sl)])
            if kind == "MG996R":        # M3 bolt down through the tab, hex nut trapped from below
                c -= slot(cyl_y, M3_CLEAR / 2, y_tab - tt - 1, y_tab + 1)
                # nut trap runs through to the ledge end and into the servo pocket (no paper-thin skins): the nut
                # slides in from the end; the servo case and the bolt keep it there
                c -= M.batch_hull([hex_y(M3_NUT_R, y_tab - tt - 1, y_tab - tt + M3_NUT_H, x=x, z=zz)
                                   for zz in (z - sl, z + sl, z + dz * (hz - s["holes"][0] / 2 + 2.0), z - dz * (sl + 1.5))])
            else:                       # stock M2 self-tapping screw (bites the slot's sides)
                c -= slot(cyl_y, M2_PILOT / 2, y_tab - tt - 1, y_tab + 1)
    for e in (-1, 1):                   # cable exit at both ends (cable side differs between brands)
        ze = zc + e * (L / 2 + CLR + w / 2)
        c -= box(-4, 4, -Hb - 0.5, -Hb + 7, ze - w, ze + w)
    c -= cyl_y(M3_PILOT / 2, -Hb - 6.5, -Hb + 0.5)                                 # idler bolt (M3 self-tap)
    return c


def tab_pads(kind, y_floor=0.0):
    """for a servo whose TOP face rests on a plate (shaft through it): two pads from the plate up to the
    underside of the mounting tabs, each with a self-tapping pilot (screws go down through the tabs).
    Returns (pads, pilots) in the S frame; the plate surface is at y = y_floor."""
    s = CAD[kind]
    zc = s["L"] / 2 - s["off"]
    y_under = -(s["Hb"] - s["tab_u"]) + 2.5            # tab underside (shaft side)
    pads, pilots = [], []
    for dz in (-1, 1):
        z_in, z_out = zc + dz * (s["L"] / 2 + CLR), zc + dz * (s["holes"][0] / 2 + 3.5)
        pads.append(box(-s["W"] / 2, s["W"] / 2, y_under + 0.1, y_floor + 0.5, min(z_in, z_out), max(z_in, z_out)))
        zh = zc + dz * s["holes"][0] / 2
        pilots.append(M.batch_hull([cyl_y(M2_PILOT / 2, y_under - 0.5, y_floor + 3.4, z=zh + e * s["slot"]) for e in (-1, 1)]))
    return M.batch_boolean(pads, mf.OpType.Add), M.batch_boolean(pilots, mf.OpType.Add)


def hex_y(r, y0, y1, x=0.0, z=0.0):
    c = M.cylinder(y1 - y0, r, r, 6)
    c = c.transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]], float))
    return c.translate((x, y0, z))


def horn_cut(kind, dir_S=(0.0, -1.0), y0=None, y1=None):
    """everything cut from a horn-side cheek/plate (S frame): hub/screw access, screw holes,
    and for the small servos the nested horn recess.  dir_S: (x,z) direction the horn arms lie along."""
    s, h = CAD[kind], HORN[kind]
    y0 = s["ht"] if y0 is None else y0
    y1 = s["ht"] + 4 if y1 is None else y1
    d = np.asarray(dir_S, float); d /= np.linalg.norm(d)
    out = []
    if h["kind"] == "disc":
        out.append(cyl_y(h["hub_r"], y0 - 1, y1 + 1))
        r0, r1 = h["r_holes"]           # radial slots: any 4-hole disc horn with its holes on r 6.5..9 mm (14-18 mm circles)
        for k in range(h["n"]):
            a = np.pi / 4 + k * 2 * np.pi / h["n"]
            c, sn = np.cos(a), np.sin(a)
            out.append(M.batch_hull([cyl_y(M3_CLEAR / 2, y0 - 1, y1 + 1, x=r * c, z=r * sn) for r in (r0, r1)]))
            out.append(M.batch_hull([cyl_y(M3_HEAD_R, y1 - M3_HEAD_H, y1 + 6, x=r * c, z=r * sn) for r in (r0, r1)]))
    else:
        out.append(cyl_y(h["screw_r"], y0 - 1, y1 + 1))                      # spline screw goes in through here
        a, b = d * h["arm"], -d * h["arm"]
        rec = M.batch_hull([cyl_y(h["hub_r"], y0 - 0.01, y0 + h["depth"]),
                            cyl_y(h["tip_r"], y0 - 0.01, y0 + h["depth"], x=a[0], z=a[1]),
                            cyl_y(h["tip_r"], y0 - 0.01, y0 + h["depth"], x=b[0], z=b[1])])
        out.append(rec)
        r0, r1 = h["slot"]
        for sg in (1, -1):                                                   # M2 clearance slots along both arms
            p0, p1 = sg * d * r0, sg * d * r1
            out.append(M.batch_hull([cyl_y(1.15, y0 - 1, y1 + 1, x=p0[0], z=p0[1]),
                                     cyl_y(1.15, y0 - 1, y1 + 1, x=p1[0], z=p1[1])]))
    return M.batch_boolean(out, mf.OpType.Add)


def cheek_y(kind):
    """(horn cheek y0,y1), (idler cheek y0,y1) in the servo frame."""
    s = CAD[kind]
    yi1 = -s["Hb"] - 6 - s["id_gap"]
    return (s["ht"], s["ht"] + 4), (yi1 - 4, yi1)


def u_bracket(kind, bridge_dir_S, rb=None, width=None):
    """U around the servo, built in its S frame.  bridge_dir_S: unit (x,z) direction of the bridge."""
    s = CAD[kind]
    rb = rb or s["rb"]
    width = width or (s["W"] + 6)
    hr = width / 2 + 1
    (h0, h1), (i0, i1) = cheek_y(kind)
    # R_y(a) takes the default bridge direction (0,0,-1) to (-sin a, 0, -cos a)
    a = np.arctan2(-bridge_dir_S[0], -bridge_dir_S[1])
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    T = np.eye(4); T[:3, :3] = R

    def cheek(y0, y1):
        return M.batch_hull([cyl_y(hr, y0, y1), box(-width / 2, width / 2, y0, y1, -rb - 4, -rb)])
    u = cheek(h0, h1) + cheek(i0, i1) + box(-width / 2, width / 2, i0, h1, -rb - 4, -rb).transform(np.eye(4)[:3])
    u = u.transform(T[:3, :])
    holes = horn_cut(kind, bridge_dir_S, h0, h1) + cyl_y(M3_CLEAR / 2, i0 - 1, i1 + 1)
    return u - holes


def horn_plate(kind, size):
    """plate on a horn: horn arms along the plate's long (x) side."""
    s = CAD[kind]
    p = box(-size[0] / 2, size[0] / 2, s["ht"], s["ht"] + 4, -size[1] / 2, size[1] / 2)
    return p - horn_cut(kind, (1.0, 0.0))


def to_S(T, v):
    """world direction -> S-frame (x,z) components."""
    v = T[:3, :3].T @ np.asarray(v, float)
    return np.array([v[0], v[2]]) / np.linalg.norm([v[0], v[2]])


def hull_join(a, b):
    """solid web joining the facing regions of two parts (convex hull of their bounding boxes' overlap band)."""
    return M.batch_hull([a, b])


def bb(m):
    return np.array(m.bounding_box())


# ---------------------------------------------------------------- mirroring
MIR = np.diag([1.0, -1.0, 1.0, 1.0])


def mirror_T(T):
    """mirror a servo frame across y=0 and keep it right-handed (flip the S x axis)."""
    Tm = MIR @ T
    Tm[:3, 0] *= -1
    return Tm


def mirror(m):
    return m.mirror((0, 1, 0))


def save(m, path):
    mesh = m.to_mesh()
    t = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
    t.export(path)
    return t


