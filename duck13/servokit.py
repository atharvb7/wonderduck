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
    "MG996R": (41.0, 20.1, 27.0, 10.5, (15.9, 19.0), 49.5, 0.5, 2.5, 10.0, 2.4, 55.0, 37.0),
    "MG90S": (23.0, 12.5, 21.0, 10.5, (14.0, 15.5), 27.8, 0.35, 2.0, 6.0, 2.0, 13.4, 21.0),
    "SG90": (23.1, 12.3, 17.0, 11.0, (13.8, 15.5), 27.8, 0.35, 2.0, 6.0, 2.0, 9.0, 21.0),
}
CAD = {}
for _k, (_L, _W, _bel, _abv, (_hmin, _hmax), _hs, _sl, _tt, _off, _w, _g, _rb) in _SV.items():
    CAD[_k] = dict(L=_L, W=_W, Hb=_bel + _abv, ht=_hmax - _abv, tab_u=_bel,
                   holes=(_hs, 10.0 if _k == "MG996R" else 0.0), slot=_sl, tab_t=_tt, off=_off, w=_w, g=_g, rb=_rb)
# ---------------------------------------------------------------- fits
# One fit scheme for the whole robot, for FDM on a 0.4 mm nozzle (Bambu Lab A1 class: +-0.2 mm, holes print
# 0.15-0.2 mm small, the face on the bed spreads ~0.15 mm).  All values are per side.
CLR = 0.3            # pocket around a bought part (the part is already taken at its largest size)
ROOF = 0.35          # extra on the one pocket face that prints as a ceiling (bridged or on supports: it sags)
SLIDE = 0.25         # printed part sliding into a printed part: tenon/socket, lip, plug
FREE = 0.3           # printed shell against a printed tab or seat; its screw pulls it up
RUN = 0.3            # radial clearance of a printed pivot: 8.0 mm journal in an 8.6 mm hole

# ---- fasteners (diameters, mm), for PLA/PETG on a 0.4 mm nozzle
M2_PILOT, M2_CLEAR = 1.7, 2.4           # M2 self-tapping screw into plastic / passing freely
M3_PILOT = 2.7                          # M3 bolt cutting its own thread in plastic (hip-yaw pivot only)
M3_CLEAR = 3.4                          # M3 passes freely
M3_NUT_AF, M3_NUT_H = 5.8, 2.8          # slot for an M3 hex nut (5.5 mm across flats, 2.4 mm thick)
M3_NUT_R = M3_NUT_AF / 3 ** 0.5         # circumradius of that hex (3.35)
M3_HEAD_R, M3_HEAD_H = 3.1, 1.8         # M3 button-head counterbore
TAB_T = {"MG996R": 6.4, "MG90S": 4.0, "SG90": 4.0}    # thickness of the ledge the servo tabs sit on
NUT_WEB = 2.4                           # plastic between a servo tab and its nut
LUG = {"MG996R": 4.5, "MG90S": 3.5, "SG90": 3.5}      # ledge length past the tab hole centre
FLOOR_T = 3.0                           # cage floor under the servo
BOSS_R = 5.5                            # idler boss behind the cage floor
BOSS_H = {"MG996R": 3.4, "MG90S": 4.2, "SG90": 4.2}
NUT_REC = 3.6                           # depth of the idler nut's hex recess in the pocket floor (nut 2.4 + bolt tip)
CHEEK_T = 4.0                           # U bracket cheek thickness

# ---- idler pivot (the side of a U bracket opposite the horn)
# A printed flanged bushing is clamped to the cage's boss by an M3 bolt into a nut that lies in a hex recess in
# the pocket floor, under the servo.  The idler cheek turns on the bushing's 8 mm barrel; the flange sits in a
# recess in the cheek's outer face.  The bolt is clamped solid (it never turns, so it cannot work loose), and the
# bushing's bore is 4.2 mm: it is tightened wherever the bracket puts it, so the pivot lines up with the real
# servo shaft whatever the servo's place in its pocket (no binding).
BUSH = dict(od=8.0, bore=4.2, flange_r=6.0, flange_t=1.2, rec=1.4, washer=0.5, head=(2.85, 1.65))
IDLER_HOLE = BUSH["od"] + 2 * RUN

# ---- servo horns the brackets are designed for
# MG996R: 25T aluminium round disc horn, 20 mm dia, 4 x M3 tapped holes on a 14 mm circle (r = 7).
# SG90 / MG90S: the stock plastic double-arm horn stays on the spline (with its screw); the bracket's
#               1.2 mm recess drops over it, and two M2 self-tappers go in from outside through slots
#               along the arms into whichever arm holes line up.
HORN = {
    "MG996R": dict(kind="disc", r_holes=(6.5, 8.5), n=4, hub_r=4.2),      # 13-17 mm hole circles (the usual one is 14)
    "MG90S": dict(kind="arm", arm=16.0, tip_r=2.5, hub_r=3.9, depth=1.2, slot=(7.0, 15.0), screw_r=3.2),
    "SG90": dict(kind="arm", arm=16.0, tip_r=2.5, hub_r=3.9, depth=1.2, slot=(7.0, 15.0), screw_r=3.2),
}
for _k in CAD:
    _arm = HORN[_k]["kind"] == "arm"
    # gap between the cage's boss and the idler cheek, as modelled (tallest horn):
    #   MG996R: play to slide the bracket on (horn height is shimmed on the horn side);
    #   small servos: the 1.2 mm the bracket lifts to drop over the horn, + 0.3
    CAD[_k]["id_gap"] = HORN[_k]["depth"] + 0.3 if _arm else 0.6
    # the model shows the TALLEST horn; a shorter one lets a small-servo bracket sit this much closer to the servo
    CAD[_k]["spread"] = round(_SV[_k][4][1] - _SV[_k][4][0], 2) if _arm else 0.0
    # horn cheek inner face: on the horn's outer face (disc), or 1.2 mm below it, because the horn nests (arm)
    CAD[_k]["h0"] = round(CAD[_k]["ht"] - (HORN[_k]["depth"] if _arm else 0.0), 3)


def bush_len(kind):
    """barrel length of the idler bushing: through the cheek (less the flange recess) + gap + end float."""
    s = CAD[kind]
    return round(CHEEK_T - BUSH["rec"] + s["id_gap"] + s["spread"] + (0.3 if s["spread"] else 0.4), 2)


def idler_bolt(kind):
    """longest M3 bolt (under the head) that stays below the pocket floor, and the length that fills the nut."""
    grip = BUSH["washer"] + BUSH["flange_t"] + bush_len(kind) + BOSS_H[kind] + FLOOR_T - NUT_REC
    return grip + NUT_REC - 0.2, grip + 2.4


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


def hex_y(r, y0, y1, x=0.0, z=0.0):
    """hexagonal prism along y; two of its corners point along x."""
    c = M.cylinder(y1 - y0, r, r, 6)
    c = c.transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]], float))
    return c.translate((x, y0, z))


def _dims(kind):
    s = CAD[kind]
    zc = s["L"] / 2 - s["off"]                 # middle of the case, along its length
    y_tab = -(s["Hb"] - s["tab_u"])            # the ledge top: the servo's tabs rest on it
    xo = s["W"] / 2 + CLR + s["w"]             # half width of the cage
    hz = s["holes"][0] / 2 + LUG[kind]         # half length of the ledge
    return s, zc, y_tab, xo, hz


def tab_holes(kind):
    """(x, z, dz) of every tab screw, S frame; dz = +-1: which end of the servo."""
    s, zc, _, _, _ = _dims(kind)
    return [(dx * s["holes"][1] / 2, zc + dz * s["holes"][0] / 2, dz)
            for dz in (-1, 1) for dx in ((-1, 1) if s["holes"][1] else (0,))]


def cage_cut(kind, roof=None, idler=True):
    """every opening of a cage (S frame): the servo pocket, tab screw holes, nut slots, cable exits and the
    idler bolt with its nut recess.  A part that joins anything to a cage subtracts this again AFTERWARDS, so a
    web can never fill a hole or a nut slot.  roof: the pocket face that prints as a ceiling ('x+', 'x-', 'z+',
    'z-'); it gets ROOF mm more room."""
    s, zc, y_tab, xo, hz = _dims(kind)
    W, L, Hb, w = s["W"], s["L"], s["Hb"], s["w"]
    tt = TAB_T[kind]
    px0 = px1 = W / 2 + CLR
    pz0 = pz1 = L / 2 + CLR
    if roof == "x+": px1 += ROOF
    if roof == "x-": px0 += ROOF
    if roof == "z+": pz1 += ROOF
    if roof == "z-": pz0 += ROOF
    out = [box(-px0, px1, -Hb, y_tab + 0.01, zc - pz0, zc + pz1)]
    sl = s["slot"]                              # hole spacing differs between brands: slots along the servo's length
    for x, z, dz in tab_holes(kind):
        def slot(r, y0, y1):
            return M.batch_hull([cyl_y(r, y0, y1, x=x, z=z - sl), cyl_y(r, y0, y1, x=x, z=z + sl)])
        if kind == "MG996R":
            # M3 bolt down through the tab into a hex nut.  (Bolt slot +-0.5 mm only: the servo's own tab holes are
            # 4.4 mm, which already gives +-0.7; a longer slot only takes plastic from under the nut.)
            # The nut lies in a slot 2.4 mm under the tab: it is
            # 5.8 mm wide, so the nut's flats ride on its walls and it cannot turn; it runs along the servo's
            # length from the servo pocket (always open before the servo goes in - the servo's case then keeps
            # the nut in) out to the end of the ledge, with 1.2 mm of floor under it.
            out.append(slot(M3_CLEAR / 2, y_tab - tt - 4.0, y_tab + 1))
            za, zb = zc + dz * (L / 2 + CLR - 1.0), zc + dz * (hz + 0.02)
            out.append(box(x - M3_NUT_AF / 2, x + M3_NUT_AF / 2, y_tab - NUT_WEB - M3_NUT_H, y_tab - NUT_WEB, za, zb))
        else:                                   # stock M2 self-tapping screw (bites the sides of its slot)
            out.append(slot(M2_PILOT / 2, y_tab - tt - 4.0, y_tab + 1))
    for e in (-1, 1):                           # cable exit at both ends (cable side differs between brands)
        ze = zc + e * (L / 2 + CLR + w / 2)
        out.append(box(-4, 4, -Hb - 0.5, -Hb + 7, ze - w, ze + w))
    if idler:
        out.append(cyl_y(M3_CLEAR / 2, -Hb - FLOOR_T - BOSS_H[kind] - 1, -Hb + 0.5))
        out.append(hex_y(M3_NUT_R, -Hb - NUT_REC, -Hb + 0.5))
    return M.batch_boolean(out, mf.OpType.Add)


def tab_end_room(kind, travel=80.0):
    """room for the two ends of the tab bar, from the tab ledge upwards and right across the part: nothing stands
    beside an end, and nothing closer than CLR beyond it.  A carrier whose body starts straight behind the cage's
    end wall (thigh, shin, neck) is cut by the servo's bare envelope there, which left the bar's end in a notch
    that touched it on both sides and at the end - no room at all on a part the pocket gives CLR - between two
    stubs, one of which printed as a ledge hanging over the notch.  The stubs carry nothing: they end in mid-air
    at the cage, whose walls stop at the tab ledge."""
    s, zc, y_tab, xo, hz = _dims(kind)
    half = s["holes"][0] / 2 + 3.5                     # half the length of the tab bar (servo_pieces)
    out = []
    for e in (-1, 1):
        za, zb = sorted((zc + e * (s["L"] / 2 + CLR), zc + e * (half + CLR)))
        out.append(box(-200, 200, y_tab, y_tab + 2.5 + travel, za, zb))
    return out[0] + out[1]


def cage(kind, roof=None, idler=True):
    """box the servo drops into (shaft up, along +y): walls up to the tabs, a ledge under the tabs that
    overhangs both ends, a floor, and behind the floor the boss the idler bushing is clamped to."""
    s, zc, y_tab, xo, hz = _dims(kind)
    L, Hb, w = s["L"], s["Hb"], s["w"]
    y_fl = -Hb - FLOOR_T
    c = box(-xo, xo, y_fl, y_tab, zc - L / 2 - CLR - w, zc + L / 2 + CLR + w)
    c += box(-xo, xo, y_tab - TAB_T[kind], y_tab, zc - hz, zc + hz)
    if idler:
        c += cyl_y(BOSS_R, y_fl - BOSS_H[kind], y_fl)
    return c - cage_cut(kind, roof, idler)


def tab_pads(kind, y_floor=0.0, t_floor=3.5):
    """for a servo whose TOP face rests in a plate (shaft through it): two pads from the plate up to the
    underside of the mounting tabs, each with a self-tapping pilot that runs on through the plate (screws go
    down through the tabs).  Returns (pads, pilots) in the S frame; the plate surface is at y = y_floor."""
    s = CAD[kind]
    zc = s["L"] / 2 - s["off"]
    y_under = -(s["Hb"] - s["tab_u"]) + 2.5            # tab underside (shaft side)
    pads, pilots = [], []
    for dz in (-1, 1):
        z_in, z_out = zc + dz * (s["L"] / 2 + CLR), zc + dz * (s["holes"][0] / 2 + 3.5)
        pads.append(box(-s["W"] / 2, s["W"] / 2, y_under + 0.1, y_floor + 0.5, min(z_in, z_out), max(z_in, z_out)))
        zh = zc + dz * s["holes"][0] / 2
        pilots.append(M.batch_hull([cyl_y(M2_PILOT / 2, y_under - 0.5, y_floor + t_floor + 1, z=zh + e * s["slot"]) for e in (-1, 1)]))
    return M.batch_boolean(pads, mf.OpType.Add), M.batch_boolean(pilots, mf.OpType.Add)


def cheek_y(kind):
    """(horn cheek y0,y1), (idler cheek y0,y1) in the servo frame."""
    s = CAD[kind]
    yi1 = -s["Hb"] - FLOOR_T - BOSS_H[kind] - s["id_gap"]
    return (s["h0"], s["h0"] + CHEEK_T), (yi1 - CHEEK_T, yi1)


def horn_cut(kind, dir_S=(0.0, -1.0), y0=None, y1=None):
    """everything cut from a horn-side cheek/plate (S frame): hub/screw access, screw holes,
    and for the small servos the nested horn recess.  dir_S: (x,z) direction the horn arms lie along."""
    s, h = CAD[kind], HORN[kind]
    y0 = s["h0"] if y0 is None else y0
    y1 = y0 + CHEEK_T if y1 is None else y1
    d = np.asarray(dir_S, float); d /= np.linalg.norm(d)
    out = []
    if h["kind"] == "disc":
        out.append(cyl_y(h["hub_r"], y0 - 1, y1 + 1))
        r0, r1 = h["r_holes"]           # radial slots: any 4-hole disc horn with its holes on a 13-17 mm circle
        for k in range(h["n"]):
            a = np.pi / 4 + k * 2 * np.pi / h["n"]
            c, sn = np.cos(a), np.sin(a)
            # each slot is a hole of its own, with a ring of material left round the hub hole (0.6 mm at its
            # thinnest point, 0.9 mm or more across any one layer).  Run in to the hub hole they made ONE
            # cross-shaped opening, and on a cheek that is printed standing up the wedge between the two upper
            # slots then hung free: 3.6 mm of it had to be printed in mid-air before it met anything.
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
            out.append(M.batch_hull([cyl_y(M2_CLEAR / 2, y0 - 1, y1 + 1, x=p0[0], z=p0[1]),
                                     cyl_y(M2_CLEAR / 2, y0 - 1, y1 + 1, x=p1[0], z=p1[1])]))
    return M.batch_boolean(out, mf.OpType.Add)


def idler_cut(kind):
    """cut from an idler-side cheek (S frame): the hole the bushing's barrel runs in, and on the outer face the
    recess its flange sits in (cut on outwards, so nothing joined there can cover the bolt head)."""
    _, (i0, i1) = cheek_y(kind)
    return cyl_y(IDLER_HOLE / 2, i0 - 1, i1 + 1) + cyl_y(BUSH["flange_r"] + 0.4, i0 - 8, i0 + BUSH["rec"])


def bushing(length):
    """flanged pivot bushing, flange down (as printed): 8 mm barrel, 4.2 mm bore."""
    r, ft = BUSH["od"] / 2, BUSH["flange_t"]
    b = M.cylinder(ft, BUSH["flange_r"], BUSH["flange_r"], 48)
    b += M.cylinder(length - 0.5 + 0.01, r, r, 48).translate((0, 0, ft - 0.01))
    b += M.cylinder(0.5, r, r - 0.4, 48).translate((0, 0, ft + length - 0.5))      # lead-in
    return b - M.cylinder(ft + length + 2, BUSH["bore"] / 2, BUSH["bore"] / 2, 32).translate((0, 0, -1))


def washer(r_out, r_in, t):
    return M.cylinder(t, r_out, r_out, 48) - M.cylinder(t + 2, r_in, r_in, 32).translate((0, 0, -1))


def idler_hw(kind):
    """the idler pivot's hardware as fitted (S frame): bushing, steel washer and bolt head.  It is clamped to the
    CAGE, so it belongs to the cage's link in clearance checks."""
    s = CAD[kind]
    yb = -s["Hb"] - FLOOR_T - BOSS_H[kind]
    n = bush_len(kind)
    hr, hh = BUSH["head"]
    y1 = yb - n - BUSH["flange_t"]
    return (cyl_y(BUSH["od"] / 2, yb - n, yb) + cyl_y(BUSH["flange_r"], y1, yb - n)
            + cyl_y(3.5, y1 - BUSH["washer"], y1) + cyl_y(hr, y1 - BUSH["washer"] - hh, y1 - BUSH["washer"]))


def tab_hw(kind):
    """heads of the tab screws as fitted (S frame), with a washer under each M3."""
    s, zc, y_tab, _, _ = _dims(kind)
    r, h = (3.5, 2.2) if kind == "MG996R" else (2.2, 1.6)
    return M.batch_boolean([cyl_y(r, y_tab + 2.5, y_tab + 2.5 + h, x=x, z=z) for x, z, _ in tab_holes(kind)], mf.OpType.Add)


def tab_access(kind, reach=45.0):
    """room above every tab screw for its head, a washer and the driver (S frame): cut from the cage's own part."""
    s, zc, y_tab, _, _ = _dims(kind)
    r, sl = (3.8 if kind == "MG996R" else 2.6), s["slot"]
    return M.batch_boolean([M.batch_hull([cyl_y(r, y_tab + 2.5, y_tab + reach, x=x, z=z - sl),
                                          cyl_y(r, y_tab + 2.5, y_tab + reach, x=x, z=z + sl)])
                            for x, z, _ in tab_holes(kind)], mf.OpType.Add)


def u_bracket(kind, bridge_dir_S, rb=None, width=None, hr=None):
    """U around the servo, built in its S frame.  bridge_dir_S: unit (x,z) direction of the bridge."""
    s = CAD[kind]
    rb = rb or s["rb"]
    width = width or (s["W"] + 6)
    hr = hr or (width / 2 + 1)
    (h0, h1), (i0, i1) = cheek_y(kind)
    # R_y(a) takes the default bridge direction (0,0,-1) to (-sin a, 0, -cos a)
    a = np.arctan2(-bridge_dir_S[0], -bridge_dir_S[1])
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    T = np.eye(4); T[:3, :3] = R

    def cheek(y0, y1):
        return M.batch_hull([cyl_y(hr, y0, y1), box(-width / 2, width / 2, y0, y1, -rb - 4, -rb)])
    u = cheek(h0, h1) + cheek(i0, i1) + box(-width / 2, width / 2, i0, h1, -rb - 4, -rb).transform(np.eye(4)[:3])
    u = u.transform(T[:3, :])
    return u - horn_cut(kind, bridge_dir_S, h0, h1) - idler_cut(kind)


def horn_plate(kind, size):
    """plate on a horn: horn arms along the plate's long (x) side."""
    s = CAD[kind]
    p = box(-size[0] / 2, size[0] / 2, s["h0"], s["h0"] + CHEEK_T, -size[1] / 2, size[1] / 2)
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
    import os, time
    mesh = m.to_mesh()
    t = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
    data = t.export(file_type=os.path.splitext(path)[1][1:].lower())
    for k in range(10):          # on Windows a virus scanner or the indexer can hold the old file for a moment
        try:
            with open(path, "wb") as f:
                f.write(data)
            break
        except OSError:
            if k == 9:
                raise
            time.sleep(0.5)
    return t


