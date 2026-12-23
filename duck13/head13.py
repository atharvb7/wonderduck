"""Duck13 head: our own design, in Open Duck Mini's wide-flat-head proportions (not its BDX head).

A soft rounded box (superellipsoid), 120 wide x 92 deep x 58 tall. The front holds a recessed
dark face panel inside a cream bezel. The 1.3" display sits behind a window in the middle of
the panel, so only the glowing eyes it draws show. The ESP32-CAM looks out through a small
round lens port on the left of the screen. Two dark round ear pods sit on the sides; the
right one carries the VC-02 mic.

  head_top     upper shell with the bezel, locating lip to the base
  head_base    floor + short skirt; screws onto the head plate (M2 from below), camera cradle
  face_plate   dark recessed face panel; display window, camera port, display rails
  ear_l/ear_r  dark side pods (ear_r has the mic hole)

DISPLAY picks the window and module size: "oled13" (1.3" SH1106 128x64 OLED, default) or
"ips13" (1.3" ST7789 240x240 IPS).

    python head13.py      -> parts/<name>.stl, parts.json
"""
import json
import os
import numpy as np
import manifold3d as mf

import parts13 as P
from sdfkit import smin, grid, solid, slab, _h
from servokit import box, cyl_z, save, M2_PILOT, M2_CLEAR, SLIDE, FREE

M = mf.Manifold
HERE, OUT = P.HERE, P.OUT
WALL = 1.6                                # 4 perimeters on a 0.4 mm nozzle
PLA = 1.24

DISPLAYS = {  # visible area (y, z), module board (y, z), board+glass thickness  (mm)
    "oled13": dict(active=(29.5, 14.8), board=(35.6, 33.8), thick=3.6),
    "ips13": dict(active=(23.5, 23.5), board=(28.0, 39.5), thick=3.4),
}
DISPLAY = "oled13"
DSP = DISPLAYS[DISPLAY]
# The module is a bought part whose thickness and layout differ from maker to maker (2.7 to 3.8 mm thick; the lit
# area sits 1 to 3 mm above the middle of the board).  The mount allows for all of them:
DSP_GAP = 4.0        # depth of the channel the module slides down in; two printed wedges take up what is left
DSP_DROP = 2.0       # the board's middle sits this far below the window's middle
DSP_MARGIN = 1.0     # the window is this much larger than the lit area, each side (the glass round it is black)

FLOOR_Z = P.bb(P.part_head_plate())[5]   # top of the head plate bosses
BOTTOM = FLOOR_Z - 2.0                   # flat underside
HR = np.array([50.0, 70.0, 31.0])        # half sizes: 100 deep, 140 wide, 62 tall
HC = np.array([8.0, 0.0, BOTTOM + HR[2] - 1.0])
NPOW = 3.6                               # superellipsoid power: 2 = ellipsoid, higher = boxier
Z_SPLIT = FLOOR_Z + 6.5                  # 1.5 mm below the face opening: the top half's rim is a closed ring under it
BEZEL = 3.5                              # cream rim around the dark face
RECESS = 6.0                             # face panel sits this far behind the head's front
FACE_X = HC[0] + HR[0] - RECESS
FACE_T = 1.6
SCREEN_Z = HC[2] + 2.0                   # display window centre
# ESP32-CAM (27 x 40.5 mm) stands upright on a seat cut as low as the head's curved floor allows.  Its camera is
# on a ribbon and ends up 29.5 to 36.5 mm above the board's lower edge, so the port is placed for 35.5 mm and
# printed risers (1.5 mm steps) under the board bring a lower camera up to it.
CAM_Y = 34.0                             # camera port, left of the screen (robot's right is -y)
CAM_SEAT = FLOOR_Z + 3.2                 # the board's lower edge (1.5 mm of skin is left under it at the outer corner)
CAM_LENS = 35.5                          # lens centre above the board's lower edge, without a riser
CAM_Z = CAM_SEAT + CAM_LENS
CAM_X1 = FACE_X - FACE_T - 11.0          # front face of the board: an 8 mm tall camera ends 3 mm behind the face plate
CAM_T = 2.0                              # slot for the board (1.0 to 1.6 mm thick)
CAM_HALF = 13.5                          # half the board's width
EAR_R, EAR_X = 17.0, HC[0] - 4.0
COLLAR = 4.0                              # height of the collar that locates the top half on the base
TOP_SCREW_X = EAR_X - 20.0                # 2 x M2 x 10 self-tapping, from below, one each side behind the ears: base -> top


def smax(a, b, k):
    return -smin(-a, -b, k)


def head_sdf(X, Y, Z):
    px, py, pz = (np.abs(X - HC[0]) / HR[0], np.abs(Y - HC[1]) / HR[1], np.abs(Z - HC[2]) / HR[2])
    F = (px ** NPOW + py ** NPOW + pz ** NPOW) ** (1 / NPOW) - 1.0
    g = np.gradient(F, _h[0])
    d = F / np.maximum(np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2), 1e-6)    # ~ distance in mm
    return smax(d, BOTTOM - Z, 4)


def rrect_x(y0, y1, z0, z1, r, x0, x1):
    """rounded rectangle in the y-z plane, extruded along x."""
    C = mf.CrossSection
    s = C.square((y1 - y0 - 2 * r, z1 - z0 - 2 * r)).translate((y0 + r, z0 + r)).offset(r, mf.JoinType.Round)
    return s.extrude(x1 - x0).transform(np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]], float))


def x_cyl(y, z, r, x0, x1):
    return M.cylinder(x1 - x0, r, r, 64).transform(np.array([[0, 0, 1, x0], [0, 1, 0, y], [1, 0, 0, z]], float))


def x_cone(y, z, r0, r1, x0, x1):
    return M.cylinder(x1 - x0, r0, r1, 64).transform(np.array([[0, 0, 1, x0], [0, 1, 0, y], [1, 0, 0, z]], float))


def y_cyl(x, z, r, y0, y1):
    return M.cylinder(y1 - y0, r, r, 64).transform(np.array([[1, 0, 0, x], [0, 0, 1, y0], [0, 1, 0, z]], float))


def xs_slice(m, x0, x1):
    return m ^ box(x0, x1, -300, 300, 0, 900)


def make_head():
    lo = HC - HR - (6, 6, 6); lo[2] = BOTTOM - 4
    X, Y, Z, o = grid(lo, HC + HR + (6, 6, 6), 0.7)
    d = head_sdf(X, Y, Z)
    outer, inner = solid(d, o), solid(d, o, -WALL)
    skin_in = lambda k: solid(d, o, -WALL - k)
    shell = outer - inner

    # recessed face: the head's cross-section at the face plane, shrunk by the bezel, is the opening
    def prism(level, x0, x1=None):
        pr = xs_slice(solid(d, o, level), x0, x0 + 0.4)
        return M.hull(pr + pr.translate(((x1 or x0 + 80) - x0, 0, 0)))
    opening = prism(-BEZEL, FACE_X - FACE_T)
    shell -= opening
    shell += (prism(-BEZEL + 2.0, FACE_X - FACE_T - 1) - prism(-BEZEL, FACE_X - FACE_T - 3)) ^ outer   # recess side wall (2 mm)
    face = prism(-BEZEL - SLIDE, FACE_X - FACE_T, FACE_X - 0.4)                  # SLIDE all round in its opening
    # glue ledge behind the panel: a frame 4 mm wide inside the opening's edge (its hole is a straight prism, so
    # nothing of it can stray in behind the display window)
    ring = xs_slice(skin_in(-0.2), FACE_X - FACE_T - 1.6, FACE_X - FACE_T) - prism(-BEZEL - 4, FACE_X - FACE_T - 3)
    shell += ring

    (aw, ah), (bw, bh), th = DSP["active"], DSP["board"], DSP["thick"]
    mg = DSP_MARGIN
    face -= rrect_x(-aw / 2 - mg, aw / 2 + mg, SCREEN_Z - ah / 2 - mg, SCREEN_Z + ah / 2 + mg, 1.2, FACE_X - 5, FACE_X + 1)
    xb = FACE_X - FACE_T
    # camera port: 8.8 mm at the back of the plate, opening out to 10.4 mm at the front of its ring, so neither
    # edge shades the corners of the picture (the lens sits about 3 mm behind the plate)
    port = x_cone(CAM_Y, CAM_Z, 4.4, 5.2, xb, FACE_X + 1.2)
    port += x_cyl(CAM_Y, CAM_Z, 4.4, FACE_X - 5, xb + 0.01) + x_cyl(CAM_Y, CAM_Z, 5.2, FACE_X + 1.19, FACE_X + 3)
    face += x_cyl(CAM_Y, CAM_Z, 6.0, FACE_X - 0.01, FACE_X + 1.2)                 # lens ring
    face -= port
    room = skin_in(0.0)
    th = DSP_GAP
    z0 = SCREEN_Z - DSP_DROP - bh / 2          # the board's lower edge rests here
    z1 = z0 + bh + 2.0                         # rails: open at the top, the module slides down them
    for s in (1, -1):
        y_edge = s * (bw / 2 + 0.3)
        rail = box(xb - th - 1.4, xb, y_edge, y_edge + s * 2.4, z0, z1)
        rail += box(xb - th - 1.4, xb - th, y_edge - s * 2.0, y_edge + s * 2.4, z0, z1)
        face += rail ^ room
    face += box(xb - th, xb, -bw / 2 + 4, bw / 2 - 4, z0 - 1.5, z0) ^ room
    # the room the module itself needs, with a 1.5 mm riser under it: nothing of the head may stand in it
    dsp_room = box(xb - th - 0.25, xb + 0.01, -bw / 2 - 0.3, bw / 2 + 0.3, z0 - 0.25, z0 + bh + 2.0)

    # ear pods: dark caps on the sides, 2 mm proud; the right one (-y) has the mic hole + pocket
    ears = []
    for sgn in (1, -1):
        half = box(-300, 300, 0, 300, 0, 900) if sgn > 0 else box(-300, 300, -300, 0, 0, 900)
        # cap = the visible 34 mm disc, 2 mm proud, on a 30 mm plug.  The plug drops into a hole SLIDE bigger and
        # the disc's 2 mm rim seats on the head's skin: a positive stop and a glue face (before, the cap was the
        # exact size of its hole, with nothing behind it)
        cyl = y_cyl(EAR_X, HC[2], EAR_R, -200, 200) ^ half
        plug = y_cyl(EAR_X, HC[2], EAR_R - 2.0, -200, 200) ^ half
        cap = (cyl ^ (solid(d, o, 2.0) - outer)) + (plug ^ (solid(d, o, 0.5) - inner))
        shell -= y_cyl(EAR_X, HC[2], EAR_R - 2.0 + SLIDE, -200, 200) ^ half
        if sgn < 0:
            cap -= y_cyl(EAR_X, HC[2], 1.3, -200, 0)
            yr = HC[1] - HR[1]
            cap += (y_cyl(EAR_X, HC[2], 4.6, yr, yr + 9) - y_cyl(EAR_X, HC[2], 3.15, yr - 1, yr + 10)) ^ outer
        ears.append(cap)

    top = shell ^ slab(Z_SPLIT, 900)
    base = shell ^ slab(0, Z_SPLIT)
    # bottom: solid from the outside up to the floor top, with a pocket the head plate nests in
    floor = outer ^ slab(BOTTOM - 1, FLOOR_Z + 2.0)
    plate = P.part_head_plate()
    pb = P.bb(plate)
    pocket = box(pb[0] - 0.3, pb[3] + 0.3, pb[1] - 0.3, pb[4] + 0.3, BOTTOM - 2, pb[5] - 1.0 + 0.2)
    # the two M2 x 6 that hold the plate on the yaw horn stand 1.5 mm proud of it: room for their heads
    for sg in (1, -1):
        pocket += M.batch_hull([cyl_z(2.6, BOTTOM - 2, pb[5] + 0.7, x=P.J["head_yaw"][0], y=sg * e) for e in (7.0, 15.0)])
    for x, y in P.HEAD_POSTS:
        pocket += cyl_z(3.8, BOTTOM - 2, pb[5] + 0.2, x=x, y=y)                 # the plate's low bosses
    floor -= pocket
    for x, y in P.HEAD_POSTS:                                                  # screw bosses: 6 mm of thread for M2 x 10
        floor += cyl_z(3.5, FLOOR_Z + 1.0, FLOOR_Z + 6.0, x=x, y=y) ^ solid(d, o, -0.5)
        floor -= cyl_z(M2_PILOT / 2, FLOOR_Z - 1, FLOOR_Z + 6.5, x=x, y=y)      # right through: no 0.5 mm cap
    wires = M.batch_hull([cyl_z(6.0, BOTTOM - 2, FLOOR_Z + 4, x=-20, y=0),     # servo / display / camera wires: one
                          cyl_z(9.0, BOTTOM - 2, FLOOR_Z + 4, x=-30, y=0)])    # smooth slot (two holes left cusps)
    floor -= wires
    base = (base - slab(0, FLOOR_Z + 2.0)) + floor
    # ---- joint between the halves.  The head's wall leans outwards here, so a lip that follows it cannot be
    # passed by the top's rim.  Instead: the base carries a STRAIGHT collar, and the top gets a straight land
    # inside its rim (its wall thickened inwards over the collar's height).  Collar in land = SLIDE all round,
    # over COLLAR mm of height: that centres the top, and the seam outside closes flush.
    Rj = mf.JoinType.Round
    rim = inner.slice(Z_SPLIT + 0.05)
    ring2 = lambda a, b: rim.offset(a, Rj) - rim.offset(b, Rj)
    # thicker rim under the collar.  The wall is nearly flat where it meets the floor, so a rim that follows it
    # runs out there in a long feather: cut the feather off 0.6 mm above the floor and stand what is left on a
    # plinth (straight down to the floor), so no edge is thinner than 3 layers and nothing hangs over a gap
    lip = (skin_in(-0.2) - skin_in(1.6)) ^ slab(FLOOR_Z + 2.6, Z_SPLIT)
    foot = (lip ^ slab(FLOOR_Z + 2.6, FLOOR_Z + 2.7)).project()
    # over the wire slot (open up to FLOOR_Z + 4) the rim would end in a knife edge hanging over the hole:
    # there keep only the columns where it is at least 0.8 mm thick
    over = wires.project().extrude(Z_SPLIT - FLOOR_Z).translate((0, 0, FLOOR_Z))
    stout = (lip ^ slab(FLOOR_Z + 4.8, FLOOR_Z + 4.9)).project().extrude(Z_SPLIT - FLOOR_Z).translate((0, 0, FLOOR_Z))
    lip -= (lip ^ over ^ slab(0, FLOOR_Z + 4.8)) - stout
    base += lip + ((foot.extrude(0.7).translate((0, 0, FLOOR_Z + 1.95)) ^ outer) - over)
    base -= wires
    for x, y in P.HEAD_POSTS:
        base -= cyl_z(M2_PILOT / 2, FLOOR_Z - 1, FLOOR_Z + 6.5, x=x, y=y)
    collar = (ring2(-SLIDE, -SLIDE - 1.6).extrude(COLLAR - 0.3).translate((0, 0, Z_SPLIT - 0.3))
              + ring2(-SLIDE - 0.6, -SLIDE - 1.6).extrude(0.6).translate((0, 0, Z_SPLIT + COLLAR - 0.6)))   # stepped lead-in
    # never across the face opening - and ended squarely beside it: cut along x only, the collar (which runs
    # nearly parallel to the cut there) tapered to a 6 mm long knife point
    xc = FACE_X - FACE_T - 2.5
    yc = (rim.offset(-SLIDE, Rj) ^ mf.CrossSection.square((0.2, 400.0)).translate((xc - 0.1, 0.0))).bounds()[3]
    collar -= box(xc, 300, -300, 300, 0, 900) + box(0, 300, -yc - 0.3, yc + 0.3, 0, 900)
    base += collar
    top += (skin_in(-0.2) ^ slab(Z_SPLIT, Z_SPLIT + COLLAR + 0.6)) - rim.extrude(COLLAR + 2).translate((0, 0, Z_SPLIT - 1))
    # the top prints rim down: ease the land's first layers, where they spread on the bed (elephant foot)
    # (only where the land faces the collar: behind the face opening the wall is thicker - the glue ledge -
    # and the same ring would cut a groove through its foot, leaving a 0.25 mm fin)
    top -= ring2(0.2, -1.0).extrude(0.6).translate((0, 0, Z_SPLIT - 0.01)) - box(FACE_X - FACE_T - 2.5 + 0.4, 300, -300, 300, 0, 900)
    # two screws hold the halves together (before, nothing did): M2 x 10 from below through a column in the
    # base into a boss of the top that stands inside the collar and is tied to the wall above it
    strip = rim ^ mf.CrossSection.square((0.5, 400.0)).translate((TOP_SCREW_X - 0.25, 0.0))
    yb = strip.bounds()[3] - 2 * SLIDE - 1.6 - 3.4 - 2.6                              # from the rim's y at the screws' x
    screws = []
    for sy in (1, -1):
        x, y = TOP_SCREW_X, sy * yb
        tb = cyl_z(3.4, Z_SPLIT, Z_SPLIT + 9.5, x=x, y=y)
        tb += box(x - 2.5, x + 2.5, y, y + sy * 14, Z_SPLIT + COLLAR + 0.6, Z_SPLIT + 9.5) ^ skin_in(-0.2)
        top += tb
        top -= cyl_z(M2_PILOT / 2, Z_SPLIT - 0.01, Z_SPLIT + 8.5, x=x, y=y)
        base += cyl_z(3.4, BOTTOM, Z_SPLIT, x=x, y=y) ^ outer
        base -= cyl_z(M2_CLEAR / 2, BOTTOM - 5, Z_SPLIT + 1, x=x, y=y)
        base -= cyl_z(2.4, BOTTOM - 5, Z_SPLIT - 2.8, x=x, y=y)                      # head sinks into the underside
        screws.append((round(x, 1), round(y, 1)))
    make_head.screws = screws
    # ESP32-CAM upright behind the camera port, in two rails, standing on a seat.
    # Before, the board's lower edge was drawn 2.5 mm BELOW the floor's top (so it really stood 4 to 5 mm too
    # high and the lens missed the port), and the rails caught 0.5 mm of each edge with 1.1 mm of side play.
    xs1, xs0, e = CAM_X1, CAM_X1 - CAM_T, CAM_HALF
    inside = solid(d, o, -0.2)
    rtop = CAM_SEAT + 24.0
    yo = e + 0.25 + 2.65                         # rail's outer face
    base += box(xs0 - 2.0, xs1 + 2.0, CAM_Y - yo, CAM_Y + yo, FLOOR_Z + 1.0, CAM_SEAT) ^ inside      # the seat
    for s in (-1, 1):
        # in front of the board the lip reaches in to 12.7 (the header pins' solder points end at 12.3);
        # behind it only to 13.0 (the pin headers' plastic ends at 12.7); the slot's bottom is 0.25 from the edge
        rail = box(xs0 - 2.0, xs1 + 2.0, CAM_Y + s * 12.7, CAM_Y + s * yo, FLOOR_Z + 1.0, rtop)
        rail -= box(xs0 - 3.0, xs0 + 0.01, CAM_Y + s * 12.0, CAM_Y + s * 13.0, FLOOR_Z, 900)
        slot = (CAM_Y + s * 12.0, CAM_Y + s * (e + 0.25))
        rail -= box(xs0, xs1, slot[0], slot[1], CAM_SEAT, 900)
        rail -= M.batch_hull([box(xs0, xs1, slot[0], slot[1], rtop - 2.0, rtop - 1.99),          # lead-in
                              box(xs0 - 0.8, xs1 + 0.8, slot[0], CAM_Y + s * (e + 0.6), rtop, rtop + 0.01)])
        base += rail ^ inside
    # the board's slot is clear down to the seat (on the outer side this cuts 1.5 mm into the rising floor)
    base -= box(xs0, xs1, CAM_Y - e - 0.25, CAM_Y + e + 0.25, CAM_SEAT, 900)
    # separate printed parts must not overlap: clear the face plate (and its display rails) out of both
    # shell halves with SLIDE, and the base's collar out of the top half with SLIDE (sideways only)
    def grow(m, g, dirs):
        return M.batch_boolean([m] + [m.translate(tuple(g * np.array(v))) for v in dirs], mf.OpType.Add)
    six = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    fg = grow(face, SLIDE, six)
    # ... and out of the whole path the face plate takes when it is pushed in from the front: its display
    # rails hook behind the glue ledge, so the ledge is notched where they pass
    path = M.batch_boolean([fg.translate((0.8 * k, 0, 0)) for k in range(18)], mf.OpType.Add)
    top, base = top - path - dsp_room, base - path - dsp_room
    # the glue ledge's top bar hangs from the dome while the top half is printed (open side down).  The rails'
    # path notches it at both ends, 0.25 mm higher than the display's room cuts it in between - which left the
    # middle 32 mm of the bar to be printed one layer BEFORE anything it could hang from.  Its lower edge is cut
    # level from notch to notch: the printer lays it as one bridge, held at both ends.
    yn = bw / 2 + 0.3 + 2.4 + SLIDE
    top -= box(xb - 1.9, xb + 0.01, -yn, yn, z1 - 4.0, z1 + SLIDE)
    base -= grow(top, SLIDE - 0.05, [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (.7, .7, 0), (-.7, .7, 0), (.7, -.7, 0), (-.7, -.7, 0)])
    _h[0] = 0.7
    return top, base, face, ears


def screen_preview():
    """render-only stand-in for the display showing two eyes (not printed)."""
    (aw, ah) = DSP["active"]
    x0 = FACE_X - FACE_T - 0.6
    eye_w, eye_h = aw * 0.26, ah * 0.72
    eyes = [rrect_x(c - eye_w / 2, c + eye_w / 2, SCREEN_Z - eye_h / 2, SCREEN_Z + eye_h / 2, 2.2, x0, x0 + 0.5)
            for c in (-aw * 0.24, aw * 0.24)]
    bw, bh = DSP["board"]
    zc = SCREEN_Z - DSP_DROP
    bg = rrect_x(-bw / 2, bw / 2, zc - bh / 2, zc + bh / 2, 0.8, x0 - 0.4, x0)
    bg += x_cyl(CAM_Y, CAM_Z, 4.3, FACE_X - FACE_T - 2.5, FACE_X - FACE_T - 2.0)      # camera lens
    return eyes[0] + eyes[1], bg


SHELLS = {"head_top": "cream", "head_base": "cream", "face_plate": "graphite", "ear_l": "graphite", "ear_r": "graphite"}
OLD = ("visor", "eye_lens_l", "eye_lens_r", "pupil_l", "pupil_r", "beak_nub", "blush_l", "blush_r")


if __name__ == "__main__":
    top, base, face, ears = make_head()
    info = {}
    for name, m in (("head_top", top), ("head_base", base), ("face_plate", face), ("ear_l", ears[0]), ("ear_r", ears[1])):
        t = save(m, os.path.join(OUT, f"{name}.stl"))
        b = np.array(m.bounding_box())
        info[name] = dict(kind="shell", link="head_yaw", design="own", colour=SHELLS[name],
                          grams=round(m.volume() / 1000 * PLA, 1),
                          size_mm=[round(float(v), 1) for v in b[3:] - b[:3]], watertight=bool(t.is_watertight))
        print(name, info[name])
    prev, bg = screen_preview()
    for nm, mm, col in (("screen_preview", prev, "screen"), ("screen_bg", bg, "black")):
        save(mm, os.path.join(OUT, f"{nm}.stl"))
        info[nm] = dict(kind="preview", link="head_yaw", colour=col, grams=0.0, note="render only: the display, not a printed part")
    path = os.path.join(HERE, "parts.json")
    old = json.load(open(path))
    for k in OLD:
        old.pop(k, None)
        f = os.path.join(OUT, f"{k}.stl")
        if os.path.exists(f):
            os.remove(f)
    old.update(info)
    json.dump(old, open(path, "w"), indent=1)
