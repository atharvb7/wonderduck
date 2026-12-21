"""Duck13: Open Duck Mini v2 layout, rebuilt for 13 hobby servos.

Joint axes are Open Duck Mini v2's (Apache-2.0, odm_source/), 1:1, in the world frame of
its zero pose (legs straight, mm).  The brackets here are our own, sized for
MG996R / MG90S / SG90.  Same pattern as Duck16: each servo sits in a CAGE on one link;
the next link grabs it with a U (horn cheek + M3 idler bolt into the cage's back boss).

  trunk      : 2 x SG90 hip yaw (shaft down), lower pivot plate, MG90S neck-pitch cage
  hip_yaw    : SG90 horn plate + hip-roll MG996R cage (shaft forward) + bottom pivot pin
  hip_roll   : "pelvis": U on the roll servo + hip-pitch MG996R cage (shaft outboard)
  hip_pitch  : "thigh": U on the hip-pitch servo + knee MG996R cage
  knee       : "shin":  U on the knee servo + ankle MG996R cage
  ankle      : "foot":  U on the ankle servo + sole
  neck_pitch : U on the neck-pitch servo + head-pitch MG90S cage
  head_pitch : U on the head-pitch servo + head-yaw SG90 cage (shaft up)
  head_yaw   : head plate on the yaw horn (carries our own head, head13.py)
Right-side parts are mirror images.

    python parts13.py      -> parts/*.stl, parts.json
"""
import json
import os
import numpy as np
import manifold3d as mf
from servokit import *          # noqa: F401,F403  (box, cyl_y, cyl_z, S, place, cage, u_bracket, ...)
import servokit as K

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "parts")
M = mf.Manifold

# ---------------------------------------------------------------- Open Duck Mini v2 joints (left, zero pose, mm)
J = {
    "hip_yaw": np.array([-19.0, 35.0, 446.0]),       # yaw horn plane
    "hip_roll": np.array([0.0, 35.0, 400.0]),
    "hip_pitch": np.array([-35.1, 101.0, 400.0]),
    "knee": np.array([-35.1, 101.0, 321.3]),
    "ankle": np.array([-35.1, 101.0, 242.6]),
    "neck_pitch": np.array([1.0, 8.0, 490.0]),
    "head_pitch": np.array([1.0, 8.0, 556.0]),
    "head_yaw": np.array([1.0, 0.0, 613.0]),         # yaw horn plane
}
AXIS = {"hip_yaw": (0, 0, 1), "hip_roll": (1, 0, 0), "hip_pitch": (0, 1, 0), "knee": (0, 1, 0),
        "ankle": (0, 1, 0), "neck_pitch": (0, 1, 0), "head_pitch": (0, 1, 0), "head_yaw": (0, 0, 1)}
SOLE_Z = 204.0
LEG_W = 22.0                     # U width on the leg servos (cheek disk radius 12)

SV = {
    "hip_yaw": ("SG90", S(J["hip_yaw"] + [0, 0, CAD["SG90"]["ht"]], [0, 0, -1], [-1, 0, 0])),
    "hip_roll": ("MG996R", S([-2.0, 35.0, 400.0], [1, 0, 0], [0, 0, 1])),
    "hip_pitch": ("MG996R", S(J["hip_pitch"], [0, 1, 0], [1, 0, 0])),
    "knee": ("MG996R", S(J["knee"], [0, 1, 0], [0, 0, 1])),
    "ankle": ("MG996R", S(J["ankle"], [0, 1, 0], [0, 0, 1])),
    "neck_pitch": ("MG90S", S(J["neck_pitch"], [0, 1, 0], [0, 0, -1])),
    "head_pitch": ("MG90S", S(J["head_pitch"], [0, 1, 0], [0, 0, -1])),
    "head_yaw": ("SG90", S(J["head_yaw"] - [0, 0, CAD["SG90"]["ht"]], [0, 0, 1], [1, 0, 0])),
}
FLOOR_TOP = 452.5                                         # trunk floor top (the hip-yaw SG90 tops sit in openings in it)
FLOOR = dict(x=(-108.0, 16.0), y=(-48.0, 48.0), t=3.5)
LOWER = dict(x=(-40.0, 4.0), y=(-35.0, 35.0), z=(371.0, 376.0))   # pivot plate under the hip yaw links
PIVOT_Z = LOWER["z"][1]


def cage_at(j):
    k, T = SV[j]
    return place(cage(k), T)


def body_at(j):
    """the servo's envelope PLUS the path it slides in along (shaft direction): cut from its carrier."""
    k, T = SV[j]
    return place(servo_body(k) + insertion_sweep(k), T)


def u_at(j, bridge_world, rb=None, width=None):
    k, T = SV[j]
    return place(u_bracket(k, to_S(T, bridge_world), rb, width), T)


def cheeks_at(j, width=LEG_W, h_extra=0.0):
    """the two cheek disks of a U on servo j (no bridge), world frame, plus their y spans."""
    k, T = SV[j]
    hr = width / 2 + 1
    (h0, h1), (i0, i1) = cheek_y(k)
    disk = lambda y0, y1: cyl_y(hr, y0, y1)
    return place(disk(h0, h1), T), place(disk(i0, i1), T), (h0, h1), (i0, i1)


def bolt_holes(j, arm_world=(0, 0, -1)):
    """horn-side cut (horn screws / recess / hub) + idler bolt, world frame.
    arm_world: the direction the cheek runs away from the axis (small horns lie along it)."""
    k, T = SV[j]
    (h0, h1), (i0, i1) = cheek_y(k)
    cut = horn_cut(k, to_S(T, arm_world), h0, h1) + cyl_y(M3_CLEAR / 2, i0 - 1, i1 + 1)
    return place(cut, T)


def hull(*ms):
    return M.batch_hull(list(ms))


# ---------------------------------------------------------------- leg parts (left)
def part_hip_yaw():
    k, T = SV["hip_yaw"]
    plate = place(horn_plate("SG90", (40, 26)), T)            # on the yaw horn, under the trunk floor (arms along y)
    c = cage_at("hip_roll")
    pb, cb = bb(plate), bb(c)
    web = box(max(pb[0], cb[0]) + 2, min(pb[3], cb[3]) - 2, max(pb[1], cb[1]) + 1, min(pb[4], cb[4]) - 1, cb[5] - 3, pb[2] + 1)
    x, y = J["hip_yaw"][:2]
    pin = cyl_z(5.0, PIVOT_Z + 2.0, cb[2] + 2, x=x, y=y)    # 2 mm gap: absorbs horn-height spread - cyl_z(M3_CLEAR / 2, PIVOT_Z - 1, cb[2] + 1, x=x, y=y)   # M3 pivot bolt, free fit
    return plate + web + c + pin - body_at("hip_roll")


def part_pelvis():
    """U on the roll servo + cage for the hip-pitch servo, tied by a roof plate that stays
    above the thigh's inner cheek and outside the roll cage's swing."""
    kr, Tr = SV["hip_roll"]
    hr = 13.0
    (h0, h1), (i0, i1) = cheek_y(kr)
    front = place(cyl_y(hr, h0, h1), Tr)                       # disks in the y-z plane (servo y = world x)
    back = place(cyl_y(hr, i0, i1), Tr)
    xf0, xf1 = sorted([Tr[0, 3] + h0, Tr[0, 3] + h1])
    xb0, xb1 = sorted([Tr[0, 3] + i0, Tr[0, 3] + i1])
    yc, zc = J["hip_roll"][1], J["hip_roll"][2]
    pc = cage_at("hip_pitch")
    pcb = bb(pc)
    roof_y0 = yc + 23.5                                        # 1.3 mm past the thigh's inner cheek
    roof = box(xb0, xf1, roof_y0, pcb[4], pcb[5] - 2, pcb[5] + 2)
    # front arm: straight out from the front disk to the cage, at roll-axis height
    farm = hull(front ^ box(xf0, xf1, yc, yc + 20, 0, 900), box(xf0, xf1, roof_y0 - 2, pcb[4], zc - 9, pcb[5] + 2))
    # back arm: up and over the thigh's inner cheek (which sits at y ~53-57, z < 414)
    barm = hull(back ^ box(xb0, xb1, yc, yc + 20, zc + 9, 900), box(xb0, xb1, roof_y0, roof_y0 + 6, pcb[5] - 2, pcb[5] + 2))
    p = front + back + farm + barm + roof + pc
    p -= body_at("hip_pitch")
    return p - bolt_holes("hip_roll", (0, 1, 0))


def leg_link(top_joint, cage_joint, web_gap=3.0):
    """U on top_joint's servo whose two cheeks run down to the cage of cage_joint's servo."""
    kc, Tc = SV[cage_joint]
    c = cage_at(cage_joint)
    cbx = bb(c)
    hcheek, icheek, _, _ = cheeks_at(top_joint)
    k, T = SV[top_joint]
    x0, z0 = J[top_joint][0], J[top_joint][2]
    zt = cbx[5] + web_gap                                       # webs sit just above the lower cage
    sheets = []
    for disk in (hcheek, icheek):
        db = bb(disk)
        foot = box(x0 - LEG_W / 2, x0 + LEG_W / 2, db[1], db[4], zt, zt + 8)
        sheets.append(hull(disk, foot))
    hb, ib = bb(sheets[0]), bb(sheets[1])
    web_in = box(x0 - LEG_W / 2, x0 + LEG_W / 2, ib[1], cbx[1] + 6, cbx[5] - 14, zt + 8)    # overlaps the cage shell (which ends ~5 mm below the tab ledge)
    web_out = box(x0 - LEG_W / 2, x0 + LEG_W / 2, cbx[4] - 6, hb[4], cbx[5] - 4, zt + 8)
    link = sheets[0] + sheets[1] + web_in + web_out + c
    return link - body_at(cage_joint) - bolt_holes(top_joint)


def part_thigh():
    return leg_link("hip_pitch", "knee")


def part_shin():
    return leg_link("knee", "ankle")


def foot_outline(yc):
    """rounded toy-duck foot: heel + three soft toes, the footprint of Open Duck Mini's foot."""
    C = mf.CrossSection
    X0, X1 = -75.0, 29.0
    heel = C.circle(20, 64).translate((X0 + 20, yc))
    toes = [(X1 - 11, yc - 17, 11), (X1 - 4, yc, 11), (X1 - 11, yc + 17, 11)]
    shape = C.batch_hull([heel] + [C.circle(r, 48).translate((x, y)) for x, y, r in toes])
    for y in (yc - 9, yc + 9):
        shape -= C.circle(4.5, 48).translate((X1 + 2.5, y))
    return shape


def part_foot():
    hcheek, icheek, _, _ = cheeks_at("ankle")
    x0 = J["ankle"][0]
    hb, ib = bb(hcheek), bb(icheek)
    yc = (hb[1] + ib[4]) / 2
    sole_top = SOLE_Z + 5
    sheets = [hull(dk, box(x0 - LEG_W / 2, x0 + LEG_W / 2, bb(dk)[1], bb(dk)[4], sole_top - 1, sole_top + 4)) for dk in (hcheek, icheek)]
    out = foot_outline(yc)
    sole = out.extrude(5).translate((0, 0, SOLE_Z))
    sole -= out.offset(-3, mf.JoinType.Round).extrude(1.2).translate((0, 0, SOLE_Z - 0.01))    # rubber pad recess
    sole += out.offset(-2, mf.JoinType.Round).extrude(2).translate((0, 0, SOLE_Z + 5))       # soft top edge
    saddle = box(x0 - LEG_W / 2, x0 + LEG_W / 2, min(hb[1], ib[1]), max(hb[4], ib[4]), SOLE_Z + 2, sole_top + 4)
    return sole + saddle + sheets[0] + sheets[1] - bolt_holes("ankle")


# ---------------------------------------------------------------- neck parts
def part_neck():
    """U on the neck-pitch MG90S, cheeks up to the head-pitch MG90S cage."""
    c = cage_at("head_pitch")
    cbx = bb(c)
    hcheek, icheek, _, _ = cheeks_at("neck_pitch", width=18)
    x0 = J["neck_pitch"][0]
    zb = cbx[2] - 2
    sheets = [hull(dk, box(x0 - 9, x0 + 9, bb(dk)[1], bb(dk)[4], zb - 6, zb + 4)) for dk in (hcheek, icheek)]
    hb, ib = bb(sheets[0]), bb(sheets[1])
    tie = box(x0 - 9, x0 + 9, ib[1], hb[4], zb - 3, zb + 4)
    return sheets[0] + sheets[1] + tie + c - body_at("head_pitch") - bolt_holes("neck_pitch", (0, 0, 1))


def part_head_mount():
    u = u_at("head_pitch", [0, 0, 1], rb=24, width=18)
    c = cage_at("head_yaw")
    ub, cbx = bb(u), bb(c)
    web = box(max(ub[0], cbx[0]), min(ub[3], cbx[3]), max(ub[1], cbx[1]), min(ub[4], cbx[4]), ub[5] - 3, cbx[2] + 3)
    return u + web + c - body_at("head_yaw")


HEAD_POSTS = [(1 + dx, dy) for dx in (-22, 22) for dy in (-22, 22)]


def part_head_plate():
    k, T = SV["head_yaw"]
    p = place(horn_plate("SG90", (60, 60)), T)
    pb = bb(p)
    for x, y in HEAD_POSTS:                     # 4 low bosses: M2 screws from below into the head floor
        p += cyl_z(3.5, pb[5] - 0.5, pb[5] + 1.0, x=x, y=y)
        p -= cyl_z(1.2, pb[2] - 1, pb[5] + 2, x=x, y=y)        # M2 clearance (2.4); screws bite the head floor
    return p


# ---------------------------------------------------------------- trunk
def part_trunk_frame(right_yaw_T):
    x0, x1 = FLOOR["x"]; y0, y1 = FLOOR["y"]
    f = box(x0, x1, y0, y1, FLOOR_TOP - FLOOR["t"], FLOOR_TOP)
    for Ty in (SV["hip_yaw"][1], right_yaw_T):
        # hip-yaw SG90 stands upside down ON the floor (top face down, spline through the floor hole);
        # two pads rise to its tabs and M2 screws go down through the tabs into them.
        y_fl = -(FLOOR_TOP - Ty[2, 3])                             # floor top in the servo frame (S y points down)
        pads, pilots = tab_pads("SG90", y_fl)
        f += place(pads, Ty)
        f -= place(servo_body("SG90"), Ty)
        s9 = CAD["SG90"]
        f -= place(box(-s9["W"] / 2 - 0.4, s9["W"] / 2 + 0.4, y_fl - 3, y_fl + FLOOR["t"] + 1,
                       -s9["off"] - 0.4, s9["L"] - s9["off"] + 0.4), Ty)   # case top + gear tower pass into the floor
        f -= place(cyl_y(7.0, -1, 12), Ty)                     # spline + horn through the floor
        f -= place(pilots, Ty)
    # keel: a central wall from the floor down to the pivot plate (legs swing clear of |y| < 9)
    lx0, lx1 = LOWER["x"]; ly0, ly1 = LOWER["y"]; lz0, lz1 = LOWER["z"]
    f += box(lx0, lx1 + 8, -5, 5, lz0, FLOOR_TOP - 1)
    plate = box(lx0, lx1, ly0, ly1, lz0, lz1)
    for sy in (1, -1):
        x, y = J["hip_yaw"][0], sy * J["hip_yaw"][1]
        plate += cyl_z(5.0, lz0, PIVOT_Z + 0.1, x=x, y=y)                        # pivot boss
        plate -= cyl_z(M3_PILOT / 2, lz0 - 1, lz1 + 2, x=x, y=y)          # M3 x 12 pivot bolt from below threads into the plate
    f += plate
    # neck: MG90S cage on a post from the floor
    c = cage_at("neck_pitch")
    cbx = bb(c)
    f += c + box(cbx[0] + 1.5, cbx[3], cbx[1] + 1.5, cbx[4], FLOOR_TOP - 1, cbx[2] + 1) - body_at("neck_pitch")   # post kept clear of the hip-yaw SG90 tabs
    # battery bay: a standard 2 x 18650 holder (up to 80 x 42 x 22 mm) slides in from the back hatch between
    # two rails, against a front stop; a hook-and-loop strap goes through the two floor slots and around it
    for yy in (-BATT["w"] / 2 - 1.5, BATT["w"] / 2 + 1.5):
        f += box(BATT["x"][0], BATT["x"][1] + 3, yy - 1.5, yy + 1.5, FLOOR_TOP, FLOOR_TOP + 8)
    f += box(BATT["x"][1] + 0.5, BATT["x"][1] + 3.5, -BATT["w"] / 2, BATT["w"] / 2, FLOOR_TOP, FLOOR_TOP + 8)   # front stop
    for xs in (-80.0, -44.0):
        for sy in (1, -1):
            f -= box(xs - 3, xs + 3, sy * (BATT["w"] / 2 + 3.5) - 2.5, sy * (BATT["w"] / 2 + 3.5) + 2.5, FLOOR_TOP - 5, FLOOR_TOP + 9)
    # electronics deck pillars (ESP32 + PCA/driver + IMU + VC-02 on a deck above the battery)
    for (x, y) in DECK_POSTS:
        f += cyl_z(4, FLOOR_TOP, DECK_Z, x=x, y=y) - cyl_z(0.8, DECK_Z - 10, DECK_Z + 1, x=x, y=y)
    # cover tabs: the Open Duck body shells clamp/glue onto these rim lips
    for x in (x0 + 2, x1 - 2):
        f += box(x - 2, x + 2, y0 + 6, y1 - 6, FLOOR_TOP, FLOOR_TOP + 6)
    return f


BATT = dict(x=(-104.0, -21.0), w=45.0, h=22.0)    # 2 x 18650 holder bay: x range, inner width, height
DECK_Z = 482.0
DECK = dict(x=(-106.0, -14.0), y=(-46.0, 46.0), t=3.0)
DECK_POSTS = [(-100.0, -40.0), (-100.0, 40.0), (-52.0, -40.0), (-52.0, 40.0)]   # clear of the hip-yaw SG90 cages


IMU = dict(x=-60.0, y=0.0, board=(21.6, 16.6))     # MPU6050 (GY-521, 20.3-21.2 x 15.6-16 mm) tray at the deck centre


def part_deck():
    """electronics deck: 3.2 mm hole grid (zip ties, or M3 nylon standoffs) for the ESP32, servo driver, buck
    converter and VC-02 board, and a keyed tray that holds the MPU6050 square to the robot (X forward)."""
    x0, x1 = DECK["x"]; y0, y1 = DECK["y"]; z = DECK_Z; t = DECK["t"]
    d = box(x0, x1, y0, y1, z, z + t)
    ix, iy = IMU["x"], IMU["y"]
    bw, bh = IMU["board"]
    holes = [cyl_z(1.6, z - 1, z + t + 1, x=x, y=y)
             for x in np.arange(x0 + 6, x1 - 3, 10.0) for y in np.arange(y0 + 6, y1 - 3, 10.0)
             if not (abs(x - ix) < bw / 2 + 9 and abs(y - iy) < bh / 2 + 9)]
    d -= M.batch_boolean(holes, mf.OpType.Add)
    for (x, y) in DECK_POSTS:
        d -= cyl_z(1.2, z - 1, z + t + 1, x=x, y=y)
    # IMU tray: raised pad, pocket for the board, zip-tie slots either side, arrow pointing forward (+x)
    pad = box(ix - bw / 2 - 4, ix + bw / 2 + 4, iy - bh / 2 - 6, iy + bh / 2 + 6, z + t, z + t + 3.0)
    pad -= box(ix - bw / 2, ix + bw / 2, iy - bh / 2, iy + bh / 2, z + t + 1.4, z + t + 3.1)
    for sy in (1, -1):
        d -= box(ix - 2, ix + 2, iy + sy * (bh / 2 + 1.0) - 0.9, iy + sy * (bh / 2 + 1.0) + 0.9, z - 1, z + t + 3.1)
        pad -= box(ix - 2, ix + 2, iy + sy * (bh / 2 + 1.0) - 0.9, iy + sy * (bh / 2 + 1.0) + 0.9, z - 1, z + t + 3.1)
    arrow = M.batch_hull([cyl_z(0.6, z + t + 2.4, z + t + 3.1, x=ix + bw / 2 + 3.0, y=iy),
                          cyl_z(0.6, z + t + 2.4, z + t + 3.1, x=ix + bw / 2 + 0.8, y=iy + 2.2),
                          cyl_z(0.6, z + t + 2.4, z + t + 3.1, x=ix + bw / 2 + 0.8, y=iy - 2.2)])
    return d + pad - arrow


# ---------------------------------------------------------------- build
LINK_OF = {"trunk_frame": "trunk", "deck": "trunk", "hip_yaw": "hip_yaw", "pelvis": "hip_roll", "thigh": "hip_pitch",
           "shin": "knee", "foot": "ankle", "neck": "neck_pitch", "head_mount": "head_pitch", "head_plate": "head_yaw"}
CARRIER = {"hip_yaw": "trunk", "hip_roll": "hip_yaw", "hip_pitch": "hip_roll", "knee": "hip_pitch",
           "ankle": "knee", "neck_pitch": "trunk", "head_pitch": "neck_pitch", "head_yaw": "head_pitch"}
LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")


def link_name(base, side=""):
    return f"{side}_{base}" if side and base in LEG else base


def build_structure():
    right_yaw_T = mirror_T(SV["hip_yaw"][1])
    parts = {"trunk_frame": part_trunk_frame(right_yaw_T), "deck": part_deck(), "neck": part_neck(),
             "head_mount": part_head_mount(), "head_plate": part_head_plate()}
    for name, fn in (("hip_yaw", part_hip_yaw), ("pelvis", part_pelvis), ("thigh", part_thigh),
                     ("shin", part_shin), ("foot", part_foot)):
        p = fn()
        parts[f"left_{name}"] = p
        parts[f"right_{name}"] = mirror(p)
    return parts


def part_link(name):
    side = name.split("_")[0] if name.startswith(("left_", "right_")) else ""
    base = name[len(side) + 1:] if side else name
    return link_name(LINK_OF[base], side)


def servo_bodies():
    out = {}
    for j, (k, T) in SV.items():
        if j in LEG:
            for side, TT in (("left", T), ("right", mirror_T(T))):
                out[f"{side}_{j}"] = (place(servo_body(k), TT), link_name(CARRIER[j], side), k)
        else:
            out[j] = (place(servo_body(k), T), CARRIER[j], k)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    info = {}
    for name, m in build_structure().items():
        t = save(m, os.path.join(OUT, f"{name}.stl"))
        b = bb(m)
        info[name] = dict(kind="structure", link=part_link(name), grams=round(m.volume() / 1000 * 0.85, 1),
                          size_mm=[round(float(v), 1) for v in b[3:] - b[:3]], watertight=bool(t.is_watertight))
        print(name, info[name])
    path = os.path.join(HERE, "parts.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(info)
    json.dump(old, open(path, "w"), indent=1)
