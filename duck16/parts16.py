"""Printable structure for Duck16 (1.6x WonderDuck look-alike, 13 hobby servos).

Every servo is placed on WonderDuck's own joint axes (scaled 1.6x), in the world
frame of the zero pose.  Pattern, as in duck v1:
  * a servo sits in a CAGE that belongs to one link;
  * the neighbouring link grabs it with a U: horn cheek on one side, M3 idler bolt
    into the cage's back boss on the other.

Which link carries which servo follows WonderDuck:
  trunk      : 2 x SG90 hip yaw, MG90S neck mount (U), battery, electronics
  hip_yaw    : SG90 horn plate + hip-roll MG996R cage
  hip_roll   : U on the roll servo + U on the hip-pitch servo (one part)
  thigh      : hip-pitch MG996R cage + knee MG996R cage, back to back
  shin       : U on the knee servo + ankle MG996R cage
  foot       : U on the ankle servo + sole
  neck       : neck-pitch MG90S cage + head-pitch MG90S cage + column
  head_mount : U on the head-pitch servo + head-yaw SG90 cage
  head_plate : on the head-yaw horn, carries the head shells
Right-side parts are mirror images of the left ones.

    python parts16.py          -> parts/*.stl, parts.json   (shells: python shells16.py)
"""
import json
import os
import numpy as np
import manifold3d as mf
import trimesh

M = mf.Manifold
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "parts")
Q = 40

CAD = {
    "MG996R": dict(L=40.7, W=19.7, Hb=37.0, ht=8.0, tab_u=26.5, holes=(49.5, 10.0), off=10.0, w=2.4, g=55.0, rb=37.0),
    "MG90S": dict(L=22.8, W=12.2, Hb=22.7, ht=6.5, tab_u=15.9, holes=(27.8, 0.0), off=6.0, w=2.0, g=13.4, rb=21.0),
    "SG90": dict(L=22.2, W=11.8, Hb=22.7, ht=6.5, tab_u=15.9, holes=(27.6, 0.0), off=6.0, w=2.0, g=9.0, rb=21.0),
}
CLR = 0.4

# joint positions of the 1.6x model at the zero pose (mm, world) – from duck16.xml
HEAD_RAISE = 31.0          # head yaw sits this much higher than WonderDuck's so its SG90 clears the head-pitch servo
J = {
    "hip_yaw": np.array([0.0, 28.0, 178.2]),
    "hip_roll": np.array([0.3, 28.0, 159.2]),
    "hip_pitch": np.array([0.3, 88.1, 159.2]),
    "knee": np.array([-57.0, 92.6, 124.0]),
    "ankle": np.array([-57.0, 79.7, 56.8]),
    "neck_pitch": np.array([32.0, 0.0, 242.4]),
    "head_pitch": np.array([32.0, 0.0, 322.4]),
    "head_yaw": np.array([32.0, 0.0, 350.5 + HEAD_RAISE]),
}
SOLE_Z = J["ankle"][2] - 40.3          # bottom of WonderDuck's foot, scaled
TRUNK = dict(x=(-95.0, 36.0), y=(-50.0, 50.0), z=(181.0, 257.0))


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


def servo_body(kind):
    s = CAD[kind]
    body = box(-s["W"] / 2, s["W"] / 2, -s["Hb"], 0, -s["off"], s["L"] - s["off"])
    # tabs and the spline/horn stack, so clearance checks see the whole servo
    zc = s["L"] / 2 - s["off"]
    y_tab = -(s["Hb"] - s["tab_u"])
    tabs = box(-s["W"] / 2, s["W"] / 2, y_tab, y_tab + 2.5, zc - s["holes"][0] / 2 - 3, zc + s["holes"][0] / 2 + 3)
    horn = cyl_y(5.0 if kind == "MG996R" else 3.5, 0, s["ht"])
    return body + tabs + horn


def cage(kind):
    s = CAD[kind]
    W, L, Hb, off, w = s["W"], s["L"], s["Hb"], s["off"], s["w"]
    zc = L / 2 - off
    y_tab = -(Hb - s["tab_u"])
    xo = W / 2 + CLR + w
    shell = box(-xo, xo, -Hb - 3, y_tab, zc - L / 2 - CLR - w, zc + L / 2 + CLR + w)
    hz = s["holes"][0] / 2 + 3.5
    c = shell + box(-xo, xo, y_tab - 4, y_tab, zc - hz, zc + hz) + cyl_y(5.0, -Hb - 6, -Hb - 3)
    c -= box(-W / 2 - CLR, W / 2 + CLR, -Hb - 0.01, 9, zc - L / 2 - CLR, zc + L / 2 + CLR)
    for dz in (-1, 1):
        for dx in ((-1, 1) if s["holes"][1] else (0,)):
            c -= cyl_y(1.3, y_tab - 5, y_tab + 1, x=dx * s["holes"][1] / 2, z=zc + dz * s["holes"][0] / 2)
    c -= box(-4, 4, -Hb - 0.5, -Hb + 7, zc + L / 2 - 1, zc + L / 2 + CLR + w + 1)    # cable exit
    c -= cyl_y(1.3, -Hb - 6.5, -Hb + 0.5)                                           # idler bolt
    return c


def cheek_y(kind):
    """(horn cheek y0,y1), (idler cheek y0,y1) in the servo frame."""
    s = CAD[kind]
    yi1 = -s["Hb"] - 6 - 0.8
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
    holes = M()
    hp = (7.0, 10.0) if kind == "MG996R" else (5.0, 7.0)
    for r in hp:
        for ang in range(0, 360, 90):
            holes += cyl_y(0.9, h0 - 1, h1 + 1, x=r * np.cos(np.radians(ang)), z=r * np.sin(np.radians(ang)))
    holes += cyl_y(4.2 if kind == "MG996R" else 3.2, h0 - 1, h1 + 1) + cyl_y(1.7, i0 - 1, i1 + 1)
    return u - holes


def horn_plate(kind, size):
    s = CAD[kind]
    p = box(-size[0] / 2, size[0] / 2, s["ht"], s["ht"] + 4, -size[1] / 2, size[1] / 2)
    for r in (5.0, 7.0):
        for a in range(0, 360, 90):
            p -= cyl_y(0.9, s["ht"] - 1, s["ht"] + 5, x=r * np.cos(np.radians(a)), z=r * np.sin(np.radians(a)))
    return p - cyl_y(3.2, s["ht"] - 1, s["ht"] + 5)


def to_S(T, v):
    """world direction -> S-frame (x,z) components."""
    v = T[:3, :3].T @ np.asarray(v, float)
    return np.array([v[0], v[2]]) / np.linalg.norm([v[0], v[2]])


def hull_join(a, b):
    """solid web joining the facing regions of two parts (convex hull of their bounding boxes' overlap band)."""
    return M.batch_hull([a, b])


def bb(m):
    return np.array(m.bounding_box())


# ---------------------------------------------------------------- servo frames (left side, world, zero pose)
d_thigh = J["knee"] - J["hip_pitch"]; d_thigh[1] = 0; d_thigh /= np.linalg.norm(d_thigh)
SV = {
    "hip_yaw": ("SG90", S(J["hip_yaw"] + [0, 0, CAD["SG90"]["ht"]], [0, 0, -1], [1, 0, 0])),
    "hip_roll": ("MG996R", S(J["hip_roll"] + [12, 0, 0], [1, 0, 0], [0, 0, -1])),
    "hip_pitch": ("MG996R", S(J["hip_pitch"] + [0, 12, 0], [0, 1, 0], d_thigh)),
    "knee": ("MG996R", S(J["knee"] + [0, 12, 0], [0, 1, 0], -d_thigh)),
    "ankle": ("MG996R", S(J["ankle"] + [0, 12, 0], [0, 1, 0], [0, 0, 1])),
    "neck_pitch": ("MG90S", S(J["neck_pitch"] + [0, 6, 0], [0, 1, 0], [0, 0, 1])),
    "head_pitch": ("MG90S", S(J["head_pitch"] + [0, 6, 0], [0, 1, 0], [0, 0, -1])),
    "head_yaw": ("SG90", S(J["head_yaw"] - [0, 0, CAD["SG90"]["ht"]], [0, 0, 1], [-1, 0, 0])),
}


def cage_at(j):
    k, T = SV[j]
    return place(cage(k), T)


def body_at(j):
    k, T = SV[j]
    return place(servo_body(k), T)


def u_at(j, bridge_world, rb=None, width=None):
    k, T = SV[j]
    return place(u_bracket(k, to_S(T, bridge_world), rb, width), T)


# ---------------------------------------------------------------- parts (left side)
def part_hip_yaw():
    k, T = SV["hip_yaw"]
    plate = place(horn_plate("SG90", (34, 26)), T)          # on the yaw horn, below the trunk floor
    c = cage_at("hip_roll")
    pb, cb = bb(plate), bb(c)
    web = box(max(pb[0], cb[0]) + 2, min(pb[3], cb[3]) - 2, max(pb[1], cb[1]), min(pb[4], cb[4]), cb[5] - 3, pb[2] + 1)
    return plate + web + c - body_at("hip_roll")


def part_hip_roll():
    # U on the roll servo whose bridge (outboard, +y) IS the idler cheek of a U on the hip-pitch servo
    k, Tp = SV["hip_pitch"]
    (_, _), (i0, i1) = cheek_y("MG996R")
    rb = (Tp[1, 3] + i0) - J["hip_roll"][1]                  # roll axis -> pitch idler cheek, along y
    roll_u = u_at("hip_roll", [0, 1, 0], rb=rb, width=26)
    # pitch U bridge in front, 30 deg up: away from the thigh's swing and below the trunk floor
    pitch_u = u_at("hip_pitch", np.array([0.866, 0, 0.5]), rb=38, width=24)
    part = roll_u + pitch_u
    return part - place(cyl_y(1.7, i0 - 1, i1 + 1), Tp)       # idler bolt hole through the merged plate


def part_thigh():
    """two cages back to back, tied by a plate along their floors (the side away from the horns)."""
    a, b = cage_at("hip_pitch"), cage_at("knee")
    ab, bbx = bb(a), bb(b)
    ylo = max(ab[1], bbx[1])          # clear of the knee U's idler cheek
    floor = box(-200, 200, ylo, ylo + 6, -200, 400)
    tie = M.batch_hull([a ^ floor, b ^ floor])
    return a + b + tie - body_at("hip_pitch") - body_at("knee")


def part_shin():
    down_back = np.array([-0.34, 0, -0.94])
    u = u_at("knee", down_back, rb=34, width=26)
    c = cage_at("ankle")
    ub, cbx = bb(u), bb(c)
    web = box(max(ub[0], cbx[0]), min(ub[3], cbx[3]), max(ub[1], cbx[1]), min(ub[4], cbx[4]), cbx[5] - 6, ub[2] + 6)
    return u + web + c - body_at("ankle")


def part_foot():
    k, T = SV["ankle"]
    rb = J["ankle"][2] - SOLE_Z - 4
    u = u_at("ankle", [0, 0, -1], rb=rb, width=30)
    ub = bb(u)
    yc = (ub[1] + ub[4]) / 2
    X0, X1 = J["ankle"][0] - 32, J["ankle"][0] + 54          # WonderDuck foot footprint, scaled
    outline = webbed_outline(X0, X1, yc)
    sole = outline.extrude(4).translate((0, 0, SOLE_Z))
    pad = outline.offset(-3.5, mf.JoinType.Round).extrude(1.2).translate((0, 0, SOLE_Z - 0.01))
    sole -= pad                                                                       # rubber pad recess
    # soft rounded top edge: a second, slightly smaller layer
    sole += outline.offset(-1.5, mf.JoinType.Round).extrude(1.5).translate((0, 0, SOLE_Z + 4))
    return u + sole


def webbed_outline(X0, X1, yc):
    """duck foot: round heel, three rounded toes joined by scalloped webbing."""
    C = mf.CrossSection
    heel = C.circle(22, 64).translate((X0 + 22, yc))
    toes = [(X1 - 10, yc - 25, 10), (X1 - 3, yc, 10), (X1 - 10, yc + 25, 10)]
    shape = C.batch_hull([heel] + [C.circle(r, 48).translate((x, y)) for x, y, r in toes])
    for y in (yc - 13, yc + 13):                                    # scallops between the toes
        shape -= C.circle(7, 48).translate((X1 + 3, y))
    return shape


def part_neck():
    a, b = cage_at("neck_pitch"), cage_at("head_pitch")
    ab, bbx = bb(a), bb(b)
    col = box(J["neck_pitch"][0] - 6, J["neck_pitch"][0] + 6, ab[1] + 2, ab[1] + 14, ab[5] - 3, bbx[2] + 3)
    return a + b + col - body_at("neck_pitch") - body_at("head_pitch")


def part_head_mount():
    u = u_at("head_pitch", [0, 0, 1], rb=21, width=20)
    c = cage_at("head_yaw")
    ub, cbx = bb(u), bb(c)
    web = box(max(ub[0], cbx[0]), min(ub[3], cbx[3]), max(ub[1], cbx[1]), min(ub[4], cbx[4]), ub[5] - 3, cbx[2] + 3)
    return u + web + c - body_at("head_yaw")


# electronics deck: second level above the 2x18650 battery
DECK = dict(x=(-85.0, 15.0), y=(-35.0, 35.0), z=207.0, t=2.4)
DECK_PILLARS = [(-80.0, -30.0), (-80.0, 30.0), (8.0, -30.0), (8.0, 30.0)]
SPEAKER = dict(x=(-80.0, -40.0), y=(-33.0, -13.0))      # 40 x 20 mm speaker box, faces up to the grille


def part_deck():
    """2.4 mm plate with an 8 mm grid of M2 pilot holes: ESP32, VC-02 kit, mux and MPU6050
    mount anywhere with M2 screws or zip ties.  Speaker drops into the fenced pocket."""
    x0, x1 = DECK["x"]; y0, y1 = DECK["y"]; z = DECK["z"]; t = DECK["t"]
    d = box(x0, x1, y0, y1, z, z + t)
    sx0, sx1 = SPEAKER["x"]; sy0, sy1 = SPEAKER["y"]
    holes = []
    for x in np.arange(x0 + 6, x1 - 3, 8.0):
        for y in np.arange(y0 + 5, y1 - 3, 8.0):
            if sx0 - 3 < x < sx1 + 3 and sy0 - 3 < y < sy1 + 3:
                continue
            holes.append(cyl_z(1.0, z - 1, z + t + 1, x=x, y=y))
    d -= M.batch_boolean(holes, mf.OpType.Add)
    fence = box(sx0 - 2, sx1 + 2, sy0 - 2, sy1 + 2, z + t, z + t + 5) - box(sx0, sx1, sy0, sy1, z, z + 20)
    d += fence - box(sx0 + 8, sx1 - 8, sy0 - 3, sy1 + 3, z + t + 1.5, z + 20)      # gaps for the leads
    for x, y in DECK_PILLARS:
        d -= cyl_z(1.15, z - 1, z + t + 1, x=x, y=y)                                  # M2 into the pillars
    return d


def part_head_plate():
    k, T = SV["head_yaw"]
    p = place(horn_plate("SG90", (60, 70)), T)
    pb = bb(p)
    for sx in (-1, 1):                       # 4 posts with M3 pilot holes to screw the head lower shell on
        for sy in (-1, 1):
            x, y = J["head_yaw"][0] + sx * 22, sy * 26
            p += cyl_z(4, pb[5] - 0.5, pb[5] + 8, x=x, y=y) - cyl_z(1.3, pb[5], pb[5] + 9, x=x, y=y)
    return p


def part_trunk_frame(right_yaw_T):
    x0, x1 = TRUNK["x"]; y0, y1 = TRUNK["y"]; z0 = TRUNK["z"][0]
    k, T = SV["hip_yaw"]
    floor_top = J["hip_yaw"][2] + CAD["SG90"]["ht"]          # SG90 top face sits on the floor
    f = box(x0, x1, y0, y1, floor_top - 3.5, floor_top)
    for Ty in (T, right_yaw_T):
        f += place(cage("SG90"), Ty)
        f -= place(servo_body("SG90"), Ty)
        f -= place(cyl_y(7.0, -1, 12), Ty)                   # spline + horn through the floor
    # relief over the hips: the hip-roll brackets swing up here
    for sy in (-1, 1):
        f -= box(-42, 40, sy * 38.5, sy * 60, floor_top - 5, floor_top + 1)
    # battery bay (2 x 18650 side by side) at the back, rails + strap slots
    for yy in (-20.5, 20.5):
        f += box(-90, -20, yy - 1.5, yy + 1.5, floor_top, floor_top + 8)
    # neck mount: U on the neck servo, bridge down, column to the floor
    u = u_at("neck_pitch", [0, 0, -1], rb=22, width=22)
    ub = bb(u)
    post = box(J["neck_pitch"][0] - 6, J["neck_pitch"][0] + 6, ub[1], ub[4], floor_top - 1, ub[2] + 2)
    f += u + post
    # deck pillars (electronics deck sits above the battery)
    for (x, y) in DECK_PILLARS:
        f += cyl_z(4, floor_top, DECK["z"], x=x, y=y) - cyl_z(0.8, DECK["z"] - 10, DECK["z"] + 1, x=x, y=y)
    # 12A buck converter on the floor in front of the battery: 4 zip-tie slots
    for x in (-14.0, 10.0):
        for y in (-27.0, 27.0):
            f -= box(x - 1.5, x + 1.5, y - 3, y + 3, floor_top - 5, floor_top + 1)
    # shell screw tabs along the rim
    for x, y in ((x0 + 8, y0 + 4), (x0 + 8, y1 - 4), (-50, y0 + 4), (-50, y1 - 4), (30, -33), (30, 33)):
        # M2 clearance straight through post + floor: the body shell screws on from below
        f += cyl_z(4, floor_top, floor_top + 10, x=x, y=y)
        f -= cyl_z(1.15, floor_top - 5, floor_top + 11, x=x, y=y)
    return f


# ---------------------------------------------------------------- mirroring
MIR = np.diag([1.0, -1.0, 1.0, 1.0])


def mirror_T(T):
    """mirror a servo frame across y=0 and keep it right-handed (flip the S x axis)."""
    Tm = MIR @ T
    Tm[:3, 0] *= -1
    return Tm


def mirror(m):
    return m.mirror((0, 1, 0))


# ---------------------------------------------------------------- build
LINK_OF = {"trunk_frame": "trunk_base", "deck": "trunk_base", "hip_yaw": "hip_yaw", "hip_roll": "hip_roll", "thigh": "hip_pitch",
           "shin": "knee", "foot": "ankle", "neck": "head_pitch", "head_mount": "neck_pitch", "head_plate": "head_yaw"}


def build_structure():
    right_yaw_T = mirror_T(SV["hip_yaw"][1])
    parts = {
        "trunk_frame": part_trunk_frame(right_yaw_T),
        "neck": part_neck(),
        "head_mount": part_head_mount(),
        "head_plate": part_head_plate(),
        "deck": part_deck(),
    }
    for name, fn in (("hip_yaw", part_hip_yaw), ("hip_roll", part_hip_roll), ("thigh", part_thigh),
                     ("shin", part_shin), ("foot", part_foot)):
        p = fn()
        parts[f"left_{name}"] = p
        parts[f"right_{name}"] = mirror(p)
    return parts


def servo_bodies():
    """all 13 servo bodies in the zero pose, with the link that carries each (for clearance checks)."""
    carry = {"hip_yaw": "trunk_base", "hip_roll": "hip_yaw", "hip_pitch": "hip_pitch", "knee": "hip_pitch",
             "ankle": "knee", "neck_pitch": "head_pitch", "head_pitch": "head_pitch", "head_yaw": "neck_pitch"}
    out = {}
    for j, (k, T) in SV.items():
        if j in ("neck_pitch", "head_pitch", "head_yaw"):
            out[j] = (body_at(j), carry[j])
        else:
            out[f"left_{j}"] = (body_at(j), ("left_" + carry[j]) if carry[j] != "trunk_base" else "trunk_base")
            out[f"right_{j}"] = (place(servo_body(k), mirror_T(T)), ("right_" + carry[j]) if carry[j] != "trunk_base" else "trunk_base")
    return out


def save(m, path):
    mesh = m.to_mesh()
    t = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
    t.export(path)
    return t


if __name__ == "__main__":
    import sys
    os.makedirs(OUT, exist_ok=True)
    info = {}
    parts = build_structure()
    for name, m in parts.items():
        t = save(m, os.path.join(OUT, f"{name}.stl"))
        b = bb(m)
        info[name] = dict(kind="structure", grams=round(m.volume() / 1000 * 0.85, 1),
                          size_mm=[round(float(v), 1) for v in b[3:] - b[:3]], watertight=bool(t.is_watertight))
        print(name, info[name])
    old = json.load(open(os.path.join(HERE, "parts.json"))) if os.path.exists(os.path.join(HERE, "parts.json")) else {}
    old.update(info)
    json.dump(old, open(os.path.join(HERE, "parts.json"), "w"), indent=1)
