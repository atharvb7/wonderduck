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
from servokit import box, cyl_z, save, M2_PILOT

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

FLOOR_Z = P.bb(P.part_head_plate())[5]   # top of the head plate bosses
BOTTOM = FLOOR_Z - 2.0                   # flat underside
HR = np.array([50.0, 70.0, 31.0])        # half sizes: 100 deep, 140 wide, 62 tall
HC = np.array([8.0, 0.0, BOTTOM + HR[2] - 1.0])
NPOW = 3.6                               # superellipsoid power: 2 = ellipsoid, higher = boxier
Z_SPLIT = FLOOR_Z + 8.0
BEZEL = 3.5                              # cream rim around the dark face
RECESS = 6.0                             # face panel sits this far behind the head's front
FACE_X = HC[0] + HR[0] - RECESS
FACE_T = 1.6
SCREEN_Z = HC[2] + 2.0                   # display window centre
CAM_Y, CAM_Z = 34.0, SCREEN_Z            # camera port, left of the screen (robot's right is -y)
EAR_R, EAR_X = 17.0, HC[0] - 4.0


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
    face = prism(-BEZEL - 0.15, FACE_X - FACE_T, FACE_X - 0.4)
    ring = xs_slice(skin_in(-0.2) - solid(d, o, -BEZEL - 4), FACE_X - FACE_T - 1.6, FACE_X - FACE_T)
    shell += ring                                                                    # glue ledge behind the panel

    (aw, ah), (bw, bh), th = DSP["active"], DSP["board"], DSP["thick"]
    face -= rrect_x(-aw / 2 - 0.4, aw / 2 + 0.4, SCREEN_Z - ah / 2 - 0.4, SCREEN_Z + ah / 2 + 0.4, 1.2, FACE_X - 5, FACE_X + 1)
    face -= x_cyl(CAM_Y, CAM_Z, 4.4, FACE_X - 5, FACE_X + 1)
    face += x_cyl(CAM_Y, CAM_Z, 6.5, FACE_X - 0.01, FACE_X + 1.2) - x_cyl(CAM_Y, CAM_Z, 4.4, FACE_X - 2, FACE_X + 2)  # lens ring
    xb = FACE_X - FACE_T
    room = skin_in(0.0)
    z0, z1 = SCREEN_Z - bh / 2 - 1.0, SCREEN_Z + bh / 2 + 1.0
    for s in (1, -1):
        y_edge = s * (bw / 2 + 0.3)
        rail = box(xb - th - 1.4, xb, y_edge, y_edge + s * 2.4, z0, z1)
        rail += box(xb - th - 1.4, xb - th, y_edge - s * 2.0, y_edge + s * 2.4, z0, z1)
        face += rail ^ room
    face += box(xb - th, xb, -bw / 2 + 4, bw / 2 - 4, z0 - 1.5, z0) ^ room

    # ear pods: dark caps on the sides, 2 mm proud; the right one (-y) has the mic hole + pocket
    ears = []
    for sgn in (1, -1):
        half = box(-300, 300, 0, 300, 0, 900) if sgn > 0 else box(-300, 300, -300, 0, 0, 900)
        cyl = y_cyl(EAR_X, HC[2], EAR_R, -200, 200) ^ half
        cap = cyl ^ (solid(d, o, 2.0) - inner)
        shell -= cyl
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
    for x, y in P.HEAD_POSTS:
        pocket += cyl_z(3.8, BOTTOM - 2, pb[5] + 0.2, x=x, y=y)                 # the plate's low bosses
    floor -= pocket
    for x, y in P.HEAD_POSTS:                                                  # screw bosses: 6 mm of thread for M2 x 10
        floor += cyl_z(3.5, FLOOR_Z + 1.0, FLOOR_Z + 6.0, x=x, y=y) ^ solid(d, o, -0.5)
        floor -= cyl_z(M2_PILOT / 2, FLOOR_Z - 1, FLOOR_Z + 5.5, x=x, y=y)
    floor -= cyl_z(6.0, BOTTOM - 2, FLOOR_Z + 4, x=-20, y=0)                  # servo / display / camera wires
    floor -= cyl_z(9.0, BOTTOM - 2, FLOOR_Z + 4, x=-30, y=0)                  # one lightening hole (rim holes left knife edges)
    base = (base - slab(0, FLOOR_Z + 2.0)) + floor
    base += (skin_in(0.1) - skin_in(1.6)) ^ slab(FLOOR_Z + 2, Z_SPLIT + 5)   # locating lip, 0.1 mm slide fit in the top
    # ESP32-CAM upright behind the camera port: lens ~30 mm above the board's lower edge
    cx = xb - 10.0
    bz = CAM_Z - 30.5
    for s in (-1, 1):
        rail = box(cx - 5, cx + 1, CAM_Y + s * 13.0, CAM_Y + s * 17.5, FLOOR_Z + 2.0, bz + 16)
        rail -= box(cx - 3.0, cx - 1.0, CAM_Y + s * 12.0, CAM_Y + s * 14.6, bz, bz + 30)   # 2 mm board slot
        rail -= box(cx - 3.0, cx + 1.1, CAM_Y - 12.0, CAM_Y + 12.0, bz, bz + 30)
        base += rail ^ solid(d, o, -0.2)
    # separate printed parts must not overlap: clear the face plate (and its display rails) out of both
    # shell halves with 0.2 mm, and the base's lip out of the top half with 0.15 mm (sideways only)
    def grow(m, g, dirs):
        return M.batch_boolean([m] + [m.translate(tuple(g * np.array(v))) for v in dirs], mf.OpType.Add)
    six = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    fg = grow(face, 0.2, six)
    top, base = top - fg, base - fg
    base -= grow(top, 0.15, [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (.7, .7, 0), (-.7, .7, 0), (.7, -.7, 0), (-.7, -.7, 0)])
    for i, e in enumerate(ears):                       # ear caps glue onto the pods: no overlap either
        top, base = top - e, base - e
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
    bg = rrect_x(-bw / 2, bw / 2, SCREEN_Z - bh / 2, SCREEN_Z + bh / 2, 0.8, x0 - 0.4, x0)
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
