"""Printable parts for the 13-servo duck, and the MuJoCo model built from them.

One source of truth: every part is built in the frame of the servo it hangs
from ("S frame": shaft along +y, servo top face at y=0, servo body inside
y<0 and extending along +z from the shaft).  The same frames place the parts
in duck.xml, so the simulation is the printed robot.

Pattern used everywhere:
  * a servo sits in a CAGE (cup with screw flanges) that belongs to the link
    above it;
  * the link below grabs it with a U-BRACKET: one cheek bolted to the horn,
    the other cheek on an M3 bolt into a boss on the back of the cage, so
    every joint is held on both sides (less wobble than horn-only).

    python duck_cad.py         -> parts/*.stl, duck.xml, parts.json
Units: mm in CAD, metres in MuJoCo.
"""
import json
import os
import numpy as np
import manifold3d as mf
import trimesh

M = mf.Manifold
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "parts")

# ---- servo CAD data (mm) ---------------------------------------------------
CAD = {
    #        body L     W     Hb   horn_top tab_under hole_pitch (L, W)  shaft_off wall  mass g
    "MG996R": dict(L=40.7, W=19.7, Hb=37.0, ht=8.0, tab_u=26.5, holes=(49.5, 10.0), off=10.0, w=2.4, g=55.0),
    "MG90S":  dict(L=22.8, W=12.2, Hb=22.7, ht=6.5, tab_u=15.9, holes=(27.8, 0.0), off=6.0, w=2.0, g=13.4),
    "SG90":   dict(L=22.2, W=11.8, Hb=22.7, ht=6.5, tab_u=15.9, holes=(27.6, 0.0), off=6.0, w=2.0, g=9.0),
}
CLR = 0.4            # clearance around servo bodies
PLA_EFF = 0.80       # g/cm3: PLA 1.24 at ~4 walls + 35% infill
Q = 48               # circle segments


# ---- small helpers -----------------------------------------------------------
def box(x0, x1, y0, y1, z0, z1):
    return M.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def cyl_y(r, y0, y1, x=0.0, z=0.0):
    """cylinder along y from y0 to y1."""
    c = M.cylinder(y1 - y0, r, r, Q)                       # along z, 0..h
    c = c.transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]], float))  # swap y<->z
    return c.translate((x, y0, z))


def cyl_z(r, z0, z1, x=0.0, y=0.0):
    return M.cylinder(z1 - z0, r, r, Q).translate((x, y, z0))


def T(R=np.eye(3), p=(0, 0, 0)):
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = p
    return m


def frame(x, y, z, p):
    """frame whose axes (in parent coords) are x,y,z, origin p."""
    R = np.column_stack([x, y, z]).astype(float)
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1), "not a rotation"
    return T(R, p)


def place(m, Tm):
    return m.transform(Tm[:3, :])


def roty(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


# ---- the two building blocks ---------------------------------------------------
def servo_body(kind):
    s = CAD[kind]
    return box(-s["W"] / 2, s["W"] / 2, -s["Hb"], 0, -s["off"], s["L"] - s["off"])


def cage(kind):
    """Cup that holds the servo; screw flanges at the tab plane, M3 boss on the back."""
    s = CAD[kind]
    W, L, Hb, off, w = s["W"], s["L"], s["Hb"], s["off"], s["w"]
    zc = L / 2 - off                                  # body centre along z
    y_tab = -(Hb - s["tab_u"])                        # tab underside
    xo = W / 2 + CLR + w
    shell = box(-xo, xo, -Hb - 3, y_tab, zc - L / 2 - CLR - w, zc + L / 2 + CLR + w)
    hz = s["holes"][0] / 2 + 3.5
    flange = box(-xo, xo, y_tab - 4, y_tab, zc - hz, zc + hz)
    boss = cyl_y(5.0, -Hb - 6, -Hb - 3)
    c = shell + flange + boss
    c -= box(-W / 2 - CLR, W / 2 + CLR, -Hb - 0.01, 5, zc - L / 2 - CLR, zc + L / 2 + CLR)   # pocket
    for dz in (-1, 1):                                 # tab screw holes (M3 self-tapping in PLA)
        for dx in ((-1, 1) if s["holes"][1] else (0,)):
            c -= cyl_y(1.3, y_tab - 5, y_tab + 1, x=dx * s["holes"][1] / 2, z=zc + dz * s["holes"][0] / 2)
    c -= box(-4, 4, -Hb - 0.5, -Hb + 7, zc + L / 2 - 1, zc + L / 2 + CLR + w + 1)  # cable exit
    c -= cyl_y(1.3, -Hb - 6.5, -Hb + 0.5)              # boss hole for the idler bolt
    return c


def u_bracket(kind, rb, bridge_deg=0.0, width=None):
    """U that straddles the servo; bridge at distance rb below (-z) the shaft,
    then turned about the shaft by bridge_deg."""
    s = CAD[kind]
    width = width or (s["W"] + 6)
    hr = width / 2 + 1
    y_h0, y_h1 = s["ht"], s["ht"] + 4                  # horn cheek
    y_i1 = -s["Hb"] - 6 - 0.8
    y_i0 = y_i1 - 4                                    # idler cheek
    def cheek(y0, y1):
        disc = cyl_y(hr, y0, y1)
        foot = box(-width / 2, width / 2, y0, y1, -rb - 4, -rb)
        return M.batch_hull([disc, foot])
    u = cheek(y_h0, y_h1) + cheek(y_i0, y_i1) + box(-width / 2, width / 2, y_i0, y_h1, -rb - 4, -rb)
    # horn screw pattern: holes on two circles so standard round horns line up; drill if not
    hp = (7.0, 10.0) if kind == "MG996R" else (5.0, 7.0)
    for r in hp:
        for a in range(0, 360, 90):
            u -= cyl_y(0.9, y_h0 - 1, y_h1 + 1, x=r * np.cos(np.radians(a)), z=r * np.sin(np.radians(a)))
    u -= cyl_y(4.2 if kind == "MG996R" else 3.2, y_h0 - 1, y_h1 + 1)   # horn screw access
    u -= cyl_y(1.7, y_i0 - 1, y_i1 + 1)                                  # M3 idler bolt
    return u.transform(T(roty(bridge_deg))[:3, :]), rb + 4


def horn_plate(kind, size=(26, 26)):
    """flat plate screwed to a horn (no idler) – used for hip yaw and head yaw."""
    s = CAD[kind]
    p = box(-size[0] / 2, size[0] / 2, s["ht"], s["ht"] + 4, -size[1] / 2, size[1] / 2)
    for r in (5.0, 7.0):
        for a in range(0, 360, 90):
            p -= cyl_y(0.9, s["ht"] - 1, s["ht"] + 5, x=r * np.cos(np.radians(a)), z=r * np.sin(np.radians(a)))
    return p - cyl_y(3.2, s["ht"] - 1, s["ht"] + 5)


# ---- layout ------------------------------------------------------------------------
TORSO = (130.0, 110.0, 76.0)          # x y z outer
TRAY_H = 46.0
HIP_Y = 20.0                          # hip roll axis close to the centre line: less roll torque on one leg
THIGH = 78.0
SHIN = 78.0
NECK = 45.0
RB = {"MG996R": 37.0, "SG90": 20.0}
SOLE = (104.0, 60.0, 4.0)

# S frames of every servo, each in the frame of the part that carries it
I3 = np.eye(3)
F = {}
# torso frame = world at torso centre.  Hip yaw MG90S: shaft down, body outward.
for side, sg in (("l", 1), ("r", -1)):
    # y_S = -z_w ; z_S = sg*y_w (body outward) ; x_S = y x z
    y = np.array([0, 0, -1.0]); z = np.array([0, sg * 1.0, 0]); x = np.cross(y, z)
    F[f"{side}_hip_yaw"] = frame(x, y, z, (0, sg * HIP_Y, -TORSO[2] / 2 + 3))

# in yaw S: roll shaft points forward (+x_w), roll body runs inward
#   yaw S axes in world: x=cross(y,z), y=-z_w, z=-sg*y_w
def hip_frames(sg):
    yS = np.array([0, 0, -1.0]); zS = np.array([0, sg * 1.0, 0]); xS = np.cross(yS, zS)
    Rw = np.column_stack([xS, yS, zS])                 # yaw-S -> world
    to_yaw = Rw.T
    # roll servo: y_R = +x_w, z_R = -sg*y_w (inward), body inward
    # x_R = down (so the U bridge, at +x_R, hangs down), z_R = outward (body outward,
    # keeps the two roll servos apart), y_R = z x x -> mirror-image parts left/right
    xR = np.array([0, 0, -1.0]); zR = np.array([0, sg * 1.0, 0]); yR = np.cross(zR, xR)
    sgR = yR[0]
    roll_w = np.array([18.0 * sgR, 0, -27.0])          # roll shaft rel. yaw origin, world axes
    roll = frame(to_yaw @ xR, to_yaw @ yR, to_yaw @ zR, to_yaw @ roll_w)
    # pitch servo (in roll S): y_P = sg*y_w (outward), z_P = +z_w (body up)
    yP = np.array([0, sg * 1.0, 0]); zP = np.array([0, 0, 1.0]); xP = np.cross(yP, zP)
    to_roll = np.column_stack([xR, yR, zR]).T
    pitch_w = np.array([-18.0 * sgR, sg * 33.0, -68.0])   # rel. roll shaft: pitch under the yaw axis
    pitch = frame(to_roll @ xP, to_roll @ yP, to_roll @ zP, to_roll @ pitch_w)
    return roll, pitch

for side, sg in (("l", 1), ("r", -1)):
    F[f"{side}_hip_roll"], F[f"{side}_hip_pitch"] = hip_frames(sg)
    F[f"{side}_knee"] = T(I3, (0, 0, -THIGH))          # same orientation as pitch
    F[f"{side}_ankle"] = T(I3, (0, 0, -SHIN))

# neck: shaft +y_w, body hangs down into the lid
yN = np.array([0, 1.0, 0]); zN = np.array([0, 0, -1.0]); xN = np.cross(yN, zN)
F["neck_pitch"] = frame(xN, yN, zN, (40, -8, TORSO[2] / 2 + 9))
F["head_pitch"] = T(I3, (0, 0, -NECK))                 # -z_S is up here
# head yaw (in head_pitch S): shaft up, body backwards
F["head_yaw"] = frame(np.array([0, -1.0, 0]), np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), (-5, 0, -(RB["SG90"] + 4 + 22.7 + 6)))

SERVO_OF = {"hip_yaw": "MG90S", "hip_roll": "MG996R", "hip_pitch": "MG996R", "knee": "MG996R",
            "ankle": "MG996R", "neck_pitch": "SG90", "head_pitch": "SG90", "head_yaw": "SG90"}


def kind_of(j):
    return SERVO_OF[j[2:]] if j[:2] in ("l_", "r_") else SERVO_OF[j]


# ---- parts -------------------------------------------------------------------------
def torso_tray():
    X, Y, _ = TORSO
    w = 2.4
    t = box(-X / 2, X / 2, -Y / 2, Y / 2, -TORSO[2] / 2, -TORSO[2] / 2 + TRAY_H)
    t -= box(-X / 2 + w, X / 2 - w, -Y / 2 + w, Y / 2 - w, -TORSO[2] / 2 + 3, 99)
    for side in "lr":
        Fy = F[f"{side}_hip_yaw"]
        t += place(cage("MG90S"), Fy)
        t -= place(servo_body("MG90S"), Fy)
        t -= place(cyl_y(7.5, -1, 12), Fy)             # spline + horn clearance through the floor
    # battery rails (2x18650 pack ~70x37x19) and ESP32 standoffs
    zf = -TORSO[2] / 2 + 3
    for yy in (-21, 21):
        t += box(-45, 30, yy - 1.5, yy + 1.5, zf, zf + 8)
    for xx in (40, 40 + 48):
        for yy in (-11.5, 11.5):
            if xx < X / 2 - 3:
                t += cyl_z(3, zf, zf + 6, x=xx - 4, y=yy) - cyl_z(1.2, zf, zf + 7, x=xx - 4, y=yy)
    # lid screw bosses in the corners
    for sx in (-1, 1):
        for sy in (-1, 1):
            p = (sx * (X / 2 - 6), sy * (Y / 2 - 6))
            t += cyl_z(4, zf, -TORSO[2] / 2 + TRAY_H, x=p[0], y=p[1])
            t -= cyl_z(1.3, zf + 4, 99, x=p[0], y=p[1])
    t -= box(-X / 2 - 1, -X / 2 + 3, -8, 8, zf + 6, zf + 22)   # charge/USB port at the back
    return t


def torso_lid():
    X, Y, Z = TORSO
    w = 2.4
    z0 = -Z / 2 + TRAY_H
    l = box(-X / 2, X / 2, -Y / 2, Y / 2, z0, Z / 2) - box(-X / 2 + w, X / 2 - w, -Y / 2 + w, Y / 2 - w, z0 - 1, Z / 2 - 2.4)
    Fn = F["neck_pitch"]
    l += place(cage("SG90"), Fn)
    l -= place(servo_body("SG90"), Fn)
    for sx in (-1, 1):
        for sy in (-1, 1):
            p = (sx * (X / 2 - 6), sy * (Y / 2 - 6))
            l += cyl_z(4, Z / 2 - 12, Z / 2, x=p[0], y=p[1]) - cyl_z(1.7, z0 - 1, Z / 2 + 1, x=p[0], y=p[1])
    for i in range(5):                                  # vents over the buck converter
        l -= box(-50 + i * 9, -46 + i * 9, -30, 30, Z / 2 - 4, Z / 2 + 1)
    return l


def hip_yoke(side):
    """yaw horn plate on top, roll-servo cage underneath."""
    p = horn_plate("MG90S", (30, 30))
    Fr = F[f"{side}_hip_roll"]
    c = place(cage("MG996R"), Fr)
    lo, hi = np.array(c.bounding_box()[:3]), np.array(c.bounding_box()[3:])
    # web from the plate down onto the cage (plate is at y=6.5..10.5 in yaw S)
    web = box(max(lo[0], -15), min(hi[0], 15), CAD["MG90S"]["ht"] + 2, lo[1] + 6, max(lo[2], -15), min(hi[2], 15))
    y = p + web + c
    return y - place(servo_body("MG996R"), Fr)


def hip_cross(side):
    u, depth = u_bracket("MG996R", 30.0, bridge_deg=-90)   # bridge points down (+x_R)
    Fp = F[f"{side}_hip_pitch"]
    c = place(cage("MG996R"), Fp)
    lo, hi = np.array(c.bounding_box()[:3]), np.array(c.bounding_box()[3:])
    ub = np.array(u.bounding_box())
    web = box(depth - 4, lo[0] + 4, max(lo[1], ub[1]), min(hi[1], ub[4]), max(lo[2], ub[2]), min(hi[2], ub[5]))
    return u + web + c - place(servo_body("MG996R"), Fp)


def link(kind_top, child_frame, kind_child):
    """thigh / shin: U around the servo above, cage for the servo below."""
    u, depth = u_bracket(kind_top, RB[kind_top])
    c = place(cage(kind_child), child_frame)
    lo, hi = np.array(c.bounding_box()[:3]), np.array(c.bounding_box()[3:])
    ub = np.array(u.bounding_box())
    web = box(max(lo[0], ub[0]), min(hi[0], ub[3]), max(lo[1], ub[1]), min(hi[1], ub[4]), hi[2] - 6, -depth + 4)
    return u + web + c - place(servo_body(kind_child), child_frame)


def fwd(side):
    """+1 where the leg's S-frame x points forward (left leg), -1 where it points back (right)."""
    return 1 if side == "l" else -1


def foot(side):
    u, depth = u_bracket("MG996R", RB["MG996R"])
    ub = np.array(u.bounding_box())
    yc = (ub[1] + ub[4]) / 2
    X, Y, t = SOLE
    xc = 14 * fwd(side)
    sole = box(xc - X / 2, xc + X / 2, yc - Y / 2, yc + Y / 2, -depth - t, -depth + 0.5)
    sole -= box(xc - X / 2 + 4, xc + X / 2 - 4, yc - Y / 2 + 4, yc + Y / 2 - 4, -depth - t - 1, -depth - t + 1.2)  # rubber pad recess
    return u + sole


def neck_link():
    u, depth = u_bracket("SG90", RB["SG90"])           # bridge on -z_S = up
    c = place(cage("SG90"), F["head_pitch"])
    lo, hi = np.array(c.bounding_box()[:3]), np.array(c.bounding_box()[3:])
    ub = np.array(u.bounding_box())
    col = box(-5, 5, (ub[1] + ub[4]) / 2 - 5, (ub[1] + ub[4]) / 2 + 5, hi[2] - 3, -depth + 2)
    return u + col + c - place(servo_body("SG90"), F["head_pitch"])


def head_base():
    u, depth = u_bracket("SG90", RB["SG90"])
    c = place(cage("SG90"), F["head_yaw"])
    lo, hi = np.array(c.bounding_box()[:3]), np.array(c.bounding_box()[3:])
    ub = np.array(u.bounding_box())
    web = box(max(lo[0], ub[0]), min(hi[0], ub[3]), max(lo[1], ub[1]), min(hi[1], ub[4]), hi[2] - 4, -depth + 2)
    return u + web + c - place(servo_body("SG90"), F["head_yaw"])


def head_shell():
    """in head-yaw S: y up, forward = -z.  Holds the ESP32-CAM behind the eye hole."""
    s = CAD["SG90"]
    y0 = s["ht"]
    p = horn_plate("SG90", (24, 24))
    hx, hy, hz = 54, 50, 76                               # width(x) height(y) length(z)
    sh = box(-hx / 2, hx / 2, y0 + 4, y0 + 4 + hy, -hz / 2 - 8, hz / 2 - 8)
    sh -= box(-hx / 2 + 2, hx / 2 - 2, y0 + 6, y0 + 2 + hy, -hz / 2 - 6, hz / 2 - 10)
    sh -= cyl_z(5.5, -hz / 2 - 10, -hz / 2 - 4, x=0, y=y0 + 4 + hy * 0.62)          # camera eye
    beak = box(-20, 20, y0 + 10, y0 + 20, -hz / 2 - 8 - 28, -hz / 2 - 6)
    sh += beak
    sh -= box(-hx / 2 - 1, hx / 2 + 1, y0 + 4 + hy - 2.4, y0 + 5 + hy, -hz / 2 - 6, hz / 2 - 10)   # open top; lid = tape/press-fit
    return p + sh


def fit_test():
    """print this first: one MG996R cage + the U that grabs it, to check fit before the rest."""
    return cage("MG996R") + u_bracket("MG996R", RB["MG996R"])[0].translate((60, 0, 0))


def build_parts():
    parts = {
        "torso_tray": (torso_tray(), "torso", 1),
        "torso_lid": (torso_lid(), "torso", 1),
        "neck_link": (neck_link(), "neck", 1),
        "head_base": (head_base(), "head_p", 1),
        "head_shell": (head_shell(), "head", 1),
        "fit_test_MG996R": (fit_test(), None, 1),
    }
    for side in "lr":
        parts[f"{side}_hip_yoke"] = (hip_yoke(side), f"{side}_hip", 1)
        parts[f"{side}_hip_cross"] = (hip_cross(side), f"{side}_roll", 1)
        parts[f"{side}_thigh"] = (link("MG996R", F[f"{side}_knee"], "MG996R"), f"{side}_thigh", 1)
        parts[f"{side}_shin"] = (link("MG996R", F[f"{side}_ankle"], "MG996R"), f"{side}_shin", 1)
        parts[f"{side}_foot"] = (foot(side), f"{side}_foot", 1)
    return parts


def save_stl(m, path):
    mesh = m.to_mesh()
    tm = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
    tm.export(path)
    return tm


# ---- MuJoCo model ---------------------------------------------------------------------
def quat(R):
    q = np.zeros(4)
    import mujoco
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def mjframe(Tm):
    p = Tm[:3, 3] / 1000
    q = quat(Tm[:3, :3])
    return f'pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" quat="{q[0]:.5f} {q[1]:.5f} {q[2]:.5f} {q[3]:.5f}"'


ELEC_G = dict(battery=95, esp32=10, buck=14, mux=3, imu=3, wiring=35, misc=8)
CAM_G = 12
HOLD = {"MG996R": 0.65, "MG90S": 0.13, "SG90": 0.10}       # usable holding torque, Nm
STALL = {"MG996R": 1.08, "MG90S": 0.21, "SG90": 0.17}
SPEED = {"MG996R": 7.5, "MG90S": 10.5, "SG90": 10.5}       # rad/s at 6 V
ARM = {"MG996R": 0.0010, "MG90S": 0.0003, "SG90": 0.0002}
RANGE = {"hip_yaw": (-0.6, 0.6), "hip_roll": (-0.5, 0.5), "hip_pitch": (-1.6, 1.0), "knee": (-0.2, 2.4),
         "ankle": (-1.4, 1.4), "neck_pitch": (-0.9, 0.9), "head_pitch": (-0.9, 0.9), "head_yaw": (-1.2, 1.2)}


def AXIS(joint):
    """Mirror-symmetric commands: the same angle on both legs gives mirror-image poses.
    Right hip yaw / pitch / knee / ankle turn about -y_S; right roll's S-frame is already mirrored."""
    return -1 if joint.startswith("r_") and not joint.endswith("roll") else 1


def servo_geom(name, kind):
    s = CAD[kind]
    c = ((0, -s["Hb"] / 2, s["L"] / 2 - s["off"]))
    return (f'<geom name="{name}_servo" class="servo" type="box" size="{s["W"]/2000:.4f} {s["Hb"]/2000:.4f} {s["L"]/2000:.4f}" '
            f'pos="{c[0]/1000:.4f} {c[1]/1000:.4f} {c[2]/1000:.4f}" mass="{s["g"]/1000:.4f}"/>')


def mesh_geom(part, grams):
    return f'<geom class="print" type="mesh" mesh="{part}" mass="{grams/1000:.4f}"/>'


def write_mjcf(masses):
    def body(name, joint, Tm, inner):
        k = kind_of(joint)
        lo, hi = RANGE[joint[2:] if joint[:2] in ("l_", "r_") else joint]
        return (f'<body name="{name}" {mjframe(Tm)}>\n'
                f'  <joint name="{joint}" axis="0 {AXIS(joint)} 0" range="{lo} {hi}" armature="{ARM[k]}"/>\n{inner}\n</body>')

    def leg(s):
        sole_geom = (f'<geom name="{s}_sole" class="foot" type="box" size="{SOLE[0]/2000:.4f} {SOLE[1]/2000:.4f} 0.002" '
                     f'pos="{0.014*fwd(s):.4f} {SOLE_YC[s]/1000:.4f} {-(RB["MG996R"]+4+SOLE[2]-2)/1000:.4f}"/>'
                     f'<site name="{s}_sole_site" pos="{0.014*fwd(s):.4f} {SOLE_YC[s]/1000:.4f} {-(RB["MG996R"]+4+SOLE[2])/1000:.4f}" size="0.004"/>')
        foot_b = body(f"{s}_foot", f"{s}_ankle", F[f"{s}_ankle"], mesh_geom(f"{s}_foot", masses[f"{s}_foot"]) + sole_geom)
        shin_b = body(f"{s}_shin", f"{s}_knee", F[f"{s}_knee"],
                      mesh_geom(f"{s}_shin", masses[f"{s}_shin"]) + servo_geom(f"{s}_ankle", "MG996R") + foot_b)
        # ankle servo sits in the shin at F[ankle] -> its box must be expressed there: wrap in a frame
        shin_b = shin_b.replace(servo_geom(f"{s}_ankle", "MG996R"),
                                f'<frame {mjframe(F[f"{s}_ankle"])}>{servo_geom(f"{s}_ankle", "MG996R")}</frame>')
        thigh_inner = (mesh_geom(f"{s}_thigh", masses[f"{s}_thigh"]) +
                       f'<frame {mjframe(F[f"{s}_knee"])}>{servo_geom(f"{s}_knee", "MG996R")}</frame>' + shin_b)
        thigh_b = body(f"{s}_thigh", f"{s}_hip_pitch", F[f"{s}_hip_pitch"], thigh_inner)
        roll_inner = (mesh_geom(f"{s}_hip_cross", masses[f"{s}_hip_cross"]) +
                      f'<frame {mjframe(F[f"{s}_hip_pitch"])}>{servo_geom(f"{s}_hip_pitch", "MG996R")}</frame>' + thigh_b)
        roll_b = body(f"{s}_roll", f"{s}_hip_roll", F[f"{s}_hip_roll"], roll_inner)
        hip_inner = (mesh_geom(f"{s}_hip_yoke", masses[f"{s}_hip_yoke"]) +
                     f'<frame {mjframe(F[f"{s}_hip_roll"])}>{servo_geom(f"{s}_hip_roll", "MG996R")}</frame>' + roll_b)
        return (f'<frame {mjframe(F[f"{s}_hip_yaw"])}>{servo_geom(f"{s}_hip_yaw", "MG90S")}</frame>' +
                body(f"{s}_hip", f"{s}_hip_yaw", F[f"{s}_hip_yaw"], hip_inner))

    head_b = body("head", "head_yaw", F["head_yaw"],
                  mesh_geom("head_shell", masses["head_shell"] + CAM_G) +
                  '<camera name="eye" pos="0 0.038 -0.05" xyaxes="-1 0 0 0 0.3 -1" fovy="70"/>')
    headp_b = body("head_p", "head_pitch", F["head_pitch"],
                   mesh_geom("head_base", masses["head_base"]) +
                   f'<frame {mjframe(F["head_yaw"])}>{servo_geom("head_yaw", "SG90")}</frame>' + head_b)
    neck_b = body("neck", "neck_pitch", F["neck_pitch"],
                  mesh_geom("neck_link", masses["neck_link"]) +
                  f'<frame {mjframe(F["head_pitch"])}>{servo_geom("head_pitch", "SG90")}</frame>' + headp_b)

    meshes = "\n    ".join(f'<mesh name="{p}" file="parts/{p}.stl" scale="0.001 0.001 0.001"/>'
                           for p in masses if not p.startswith("fit_test"))
    acts = []
    for j in ["l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ankle",
              "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ankle",
              "neck_pitch", "head_pitch", "head_yaw"]:
        k = kind_of(j)
        acts.append(f'<position name="{j}" joint="{j}" kp="{HOLD[k]/0.17:.3f}" kv="{STALL[k]/SPEED[k]:.4f}" '
                    f'forcerange="{-HOLD[k]} {HOLD[k]}"/>')
    elec = sum(ELEC_G.values()) / 1000
    X, Y, Z = TORSO
    xml = f"""<mujoco model="duck13">
  <!-- generated by duck_cad.py: do not edit by hand -->
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096"/></visual>
  <default>
    <joint damping="0.05" frictionloss="0.02"/>
    <geom contype="0" conaffinity="0"/>
    <default class="servo"><geom rgba="0.12 0.12 0.14 1"/></default>
    <default class="print"><geom rgba="1 0.78 0.12 1"/></default>
    <default class="foot"><geom rgba="0.2 0.2 0.2 1" contype="1" conaffinity="1" friction="1.0 0.02 0.001" solref="0.004 1"/></default>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".2 .3 .4" rgb2=".3 .4 .5" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".5 .6 .8" rgb2=".1 .1 .15" width="256" height="256"/>
    {meshes}
  </asset>
  <worldbody>
    <light pos="0.3 -0.3 1.2" dir="-0.3 0.3 -1" diffuse="0.9 0.9 0.9" castshadow="true"/>
    <geom name="floor" type="plane" size="3 3 0.1" material="grid" contype="1" conaffinity="1"/>
    <body name="torso" pos="0 0 0.40">
      <freejoint name="root"/>
      {mesh_geom("torso_tray", masses["torso_tray"])}
      {mesh_geom("torso_lid", masses["torso_lid"])}
      <geom name="electronics" type="box" size="0.035 0.03 0.012" pos="0 0 -0.02" mass="{elec:.3f}" rgba="0.1 0.4 0.2 1"/>
      <geom name="torso_col" type="box" size="{X/2000} {Y/2000} {Z/2000}" contype="1" conaffinity="1" group="3" mass="0"/>
      <site name="imu" pos="0 0 -0.02" size="0.006"/>
      <frame {mjframe(F["neck_pitch"])}>{servo_geom("neck_pitch", "SG90")}</frame>
      {neck_b}
      {leg("l")}
      {leg("r")}
    </body>
  </worldbody>
  <actuator>
    {chr(10).join("    " + a for a in acts)}
  </actuator>
  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_acc" site="imu"/>
  </sensor>
</mujoco>
"""
    open(os.path.join(HERE, "duck.xml"), "w").write(xml)


SOLE_YC = {}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    parts = build_parts()
    masses, info = {}, {}
    for name, (m, _, n) in parts.items():
        tm = save_stl(m, os.path.join(OUT, f"{name}.stl"))
        vol = m.volume() / 1000.0
        masses[name] = vol * PLA_EFF
        bb = np.array(m.bounding_box())
        info[name] = dict(volume_cm3=round(vol, 1), grams=round(vol * PLA_EFF, 1),
                          size_mm=[round(v, 1) for v in bb[3:] - bb[:3]], watertight=bool(tm.is_watertight))
    for s in "lr":
        ub = np.array(u_bracket("MG996R", RB["MG996R"])[0].bounding_box())
        SOLE_YC[s] = (ub[1] + ub[4]) / 2
    write_mjcf(masses)
    total = sum(v["grams"] for k, v in info.items() if not k.startswith("fit_test"))
    info["_total_print_g"] = round(total, 0)
    json.dump(info, open(os.path.join(HERE, "parts.json"), "w"), indent=1)
    for k, v in info.items():
        print(k, v)
