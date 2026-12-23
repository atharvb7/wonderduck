"""Duck13, put together part by part: the whole build in the order a person does it.

Every step brings one part (or a finished group) in along its real path, with everything fitted before it already
there, and then drives its screws.  audit13 checks single paths; this checks the ORDER:
  - does the moving part (with the heads of the screws it carries) pass everything fitted so far?
  - can a driver reach every screw at the moment it is needed?
The printed parts are the files in print/stl themselves, turned back into place, not the design model.

    python assembly13.py            the check (exit 1 if a step cannot be done)
    python assembly13.py export     ... and assembly/data.json for the 3D assembly page and the films
"""
import base64
import itertools
import json
import os
import sys
import numpy as np
import manifold3d as mf
import trimesh

import head13 as H
import parts13 as P
import print13
import servokit as K
from assembly_looks import add, board_look, horn_look, servo_look
from servokit import box, cyl_z, M

HERE = P.HERE
STL = os.path.join(HERE, "print", "stl")
PROPPED = ("pelvis", "thigh", "shin")           # carry a break-away prop in the print file
X, Y, Z = np.eye(3)


def man(t):
    return M(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def load(*p):
    return man(trimesh.load(os.path.join(HERE, *p)))


def bb(m):
    return np.array(m.bounding_box())


# ---------------------------------------------------------------- the print files, back in the robot
def turns():
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            r = np.eye(3)[list(p)] * np.array(s)[:, None]
            if np.linalg.det(r) > 0:
                yield r


def printed_files():
    """name -> print file turned back into the robot; stops if one differs from the design by more than it should."""
    frame, out = print13.split_frame(), {}
    for f in sorted(os.listdir(STL)):
        n = f[:-4]
        if n == "hardware_set":
            continue
        p = load("print", "stl", f)
        w = man(frame[n]) if n in frame else load("parts", "print", f) if n.startswith("neck_sleeve") else load("parts", f)
        wb, best = bb(w), None
        for r in turns():
            q = p.transform(np.c_[r, np.zeros(3)])
            qb = bb(q)
            if np.abs((qb[3:] - qb[:3]) - (wb[3:] - wb[:3])).max() > 1.6:
                continue
            for t in itertools.product(*[sorted({round(float(wb[i] - qb[i]), 3), round(float(wb[i + 3] - qb[i + 3]), 3)}) for i in range(3)]):
                z = q.translate(t)
                c = (z ^ w).volume()
                if best is None or c > best[0]:
                    best = (c, z)
        if best is None:
            raise SystemExit(f"{n}: print file does not have the design's size")
        c, z = best
        extra, miss = z.volume() - c, w.volume() - c
        lim_e, lim_m = (760, 5) if n.endswith(PROPPED) else (5, 700) if n.endswith("cache") else (5, 5)
        if extra > lim_e or miss > lim_m:
            raise SystemExit(f"{n}: print file differs from the design (+{extra:.0f} / -{miss:.0f} mm3)")
        out[n] = w if n.endswith(PROPPED) else z         # props are snapped out before assembly
    return out


# ---------------------------------------------------------------- fasteners
def split(tag):
    side = tag.split("_")[0] if tag.startswith(("left_", "right_")) else ""
    return side, tag[len(side) + 1:] if side else tag


def frame_of(tag):
    side, j = split(tag)
    k, T = P.SV[j]
    return k, K.mirror_T(T) if side == "right" else T


def at(T, p):
    return (T @ np.array([*p, 1.0]))[:3]


def screw(kind, p, d):
    """kind, seat of its head (mm), direction it is driven in"""
    return dict(k=kind, p=[round(float(v), 2) for v in p], d=[round(float(v), 4) + 0.0 for v in d])


def tab_screws(tag):
    k, T = frame_of(tag)
    s = K.CAD[k]
    y = -(s["Hb"] - s["tab_u"])
    # from the shaft side, or, where the servo stands on its head (hip yaw), from its bottom side
    turned = split(tag)[1] == "hip_yaw"
    dn, out = T[:3, 1] if turned else -T[:3, 1], []
    for x, z, _ in K.tab_holes(k):
        if k == "MG996R":
            out += [screw("nut", at(T, (x, y - K.NUT_WEB - .2, z)), dn), screw("washer", at(T, (x, y + 3.0, z)), dn), screw("M3x8", at(T, (x, y + 3.0, z)), dn)]
        else:
            out.append(screw("S2x8", at(T, (x, y if turned else y + 2.5, z)), dn))
    return out


def pivot_nut(tag):
    k, T = frame_of(tag)
    return [screw("nut", at(T, (0, -K.CAD[k]["Hb"] - .6, 0)), -T[:3, 1])]


def horn_screws(tag):
    k, T = frame_of(tag)
    y1, dn = K.CAD[k]["h0"] + K.CHEEK_T, -T[:3, 1]
    if K.HORN[k]["kind"] == "disc":
        return [screw("M3x6", at(T, (7 * np.cos(a), y1 - K.M3_HEAD_H, 7 * np.sin(a))), dn) for a in np.pi / 4 + np.arange(4) * np.pi / 2]
    j = split(tag)[1]
    if j in ("neck_pitch", "head_pitch"):                 # one arm only: the recess round it carries the torque
        return [screw("M2x6", at(T, (0, y1, -10.7)), dn)]
    e = 14.0 if j == "hip_yaw" else 10.7                  # hip yaw: the outer holes, clear of the web
    return [screw("M2x6", at(T, (s * e, y1, 0)), dn) for s in (-1, 1)]


def bushing_at(tag):
    """idler bushing as fitted, its washer and bolt, the side it comes from, its length"""
    k, T = frame_of(tag)
    B, n = K.BUSH, K.bush_len(k)
    y0 = -K.CAD[k]["Hb"] - K.FLOOR_T - K.BOSS_H[k] - n - B["flange_t"]
    m = K.bushing(n).rotate((-90, 0, 0)).translate((0, y0, 0))
    seat = at(T, (0, y0 - B["washer"], 0))
    return K.place(m, T), [screw("washer", seat, T[:3, 1]), screw("M3x10" if k == "MG996R" else "M3x14", seat, T[:3, 1])], -T[:3, 1], n


def cover_screw(kind, cover, p, d, r=1.6):
    """a cover screw: its head seats on the first plastic it meets on its way in along d"""
    d, p = np.array(d, float), np.array(p, float)
    me = cover.to_mesh()
    t = trimesh.Trimesh(np.asarray(me.vert_properties)[:, :3], np.asarray(me.tri_verts), process=False)
    u = np.cross(d, X if abs(d[2]) > .5 else Z)
    v = np.cross(d, u)
    o = np.array([p - d * 80 + r * (np.cos(a) * u + np.sin(a) * v) for a in np.arange(12) * np.pi / 6])
    loc, _, _ = t.ray.intersects_location(o, np.repeat(d[None], 12, 0), multiple_hits=False)
    if not len(loc):
        raise SystemExit(f"cover screw at {p}: no plastic under its head")
    return screw(kind, p + d * np.min((loc - p) @ d), d)


# ---------------------------------------------------------------- components, groups, steps
def drop(d, L=90.0):
    d = np.array(d, float)
    return [d * L, d * 0]


class Build:
    def __init__(self):
        self.pr = printed_files()
        self.sv = P.servo_bodies()
        self.env = {f[:-4]: load("parts", f) for f in sorted(os.listdir(P.OUT)) if f.startswith("comp_")}
        self.look = board_look(self.env, load("parts", "screen_preview.stl"))
        self.comps, self.steps, self.groups, self.section = {}, [], {}, None

    def group(self, name, park, parent=None):
        """parts put together on the bench, at `park` from where they end up, and fitted as one"""
        self.groups[name] = dict(park=[float(v) for v in park], parent=parent)
        return name

    def comp(self, id, name, kind, meshes, solid=None, sub=None, info="", file=""):
        self.comps[id] = dict(name=name, kind=kind, meshes=meshes, solid=solid if solid is not None else add(m for _, m in meshes), sub=sub, info=info, file=file, heads=[])
        return id

    def printed(self, n, name, sub=None, info=""):
        c = "orange" if n.endswith("foot") else "cream" if n.startswith(("odm_body", "neck_sleeve")) or n in ("head_top", "head_base") or n.endswith("cache") else "graphite"
        return self.comp(n, name, "printed", [(c, self.pr[n])], sub=sub, info=info, file=n)

    def small(self, id, name, m, sub=None, info="Printed, on hardware_set"):
        return self.comp(id, name, "small", [("bush", m)], sub=sub, info=info, file="hardware_set")

    def servo(self, tag, name, sub=None):
        k, T = frame_of(tag)
        info = {"MG996R": "Bought. Metal-gear servo, 25 teeth", "MG90S": "Bought. Metal-gear micro servo", "SG90": "Bought. Micro servo"}[k]
        return self.comp("sv_" + tag, f"{k}, {name}", "servo", [(m, K.place(s, T)) for m, s in servo_look(k)], solid=self.sv[tag][0], sub=sub, info=info)

    def horn(self, tag, sub=None):
        k, T = frame_of(tag)
        disc = K.HORN[k]["kind"] == "disc"
        ms = [(m, K.place(s, T)) for m, s in horn_look(k, split(tag)[1] in ("neck_pitch", "head_pitch"))]
        return self.comp("horn_" + tag, "Aluminium horn, 25T" if disc else "Double-arm horn", "horn", ms, sub=sub, info="Bought. 20 mm disc, 25 teeth" if disc else "From the servo's bag")

    def board(self, n, name, info, sub=None):
        return self.comp(n, name, "board", self.look[n], solid=self.env[n], sub=sub, info="Bought. " + info)

    def step(self, ids, path, title, text, screws=(), join=None, tools=""):
        self.steps.append(dict(section=self.section, ids=list(ids), path=[[float(v) for v in p] for p in path], title=title, text=text,
                               screws=list(screws), join=join, tools=tools))


HEX, PHI, SPH = "2 mm hex key", "Phillips", "Small Phillips"
ONE_ARM = ("Cut one arm of the double-arm horn off, 5 mm from its centre: inside the sleeve there is no room for it. "
           "Servo at 90°, the arm that is left straight up, then the centre screw.")


def leg_steps(b, side, sy):
    S = side.capitalize()
    n = lambda j: f"{side}_{j}"
    leg = b.group(n("leg"), (0, sy * 150.0, 0))
    b.section = f"{S} leg"

    def servo_in(j, where, sub):
        tag, up = n(j), frame_of(n(j))[1][:3, 1]
        b.servo(tag, f"{side} {j.replace('_', ' ')}", sub)
        b.step(["sv_" + tag], drop(up, 80), f"{j.replace('_', '-').capitalize()} servo into the {where}",
               "Drop one M3 nut into the hexagon in the pocket floor and slide four nuts down the channels. Set the servo to 90° first, then slide it in, cable through the exit. Four M3 × 8 with washers: snug, not hard.",
               pivot_nut(tag) + tab_screws(tag), tools=HEX)
        b.step([b.horn(tag, sub)], drop(up, 40), "Horn onto the servo", "Press the horn on the spline with the servo still at 90°, then fit its centre screw.",
               [screw("M3x8", at(frame_of(tag)[1], (0, K.CAD["MG996R"]["h0"] - 2.4, 0)), -up)], tools=HEX)

    def bush_in(j):
        m, sc, d, ln = bushing_at(n(j))
        b.step([b.small("bush_" + n(j), f"Pivot bushing {ln:g} mm", m, leg)], drop(d, 40), f"{j.replace('_', '-').capitalize()} pivot bushing",
               "Push the bushing through the cheek, flange outside. Tighten the M3 × 10 fully: it clamps the bushing, and the joint still turns freely.", sc, tools=HEX)

    b.printed(n("shin"), f"{S} shin", leg, "Lower leg link, holds the ankle servo")
    b.step([n("shin")], drop(Z, 110), f"{S} shin on the bench", "Start here. Snap the thin cross out of the servo pocket first and scrape its feet flush.")
    servo_in("ankle", "shin", leg)
    b.printed(n("foot"), f"{S} foot", leg, "Sole and U bracket in one piece")
    b.step([n("foot")], drop(-Z, 90), "Foot onto the ankle", "Slide the U over the servo from below. Add horn shims until the cheek meets the horn without bending. Four M3 × 6 with threadlocker.", horn_screws(n("ankle")), tools=HEX)
    bush_in("ankle")

    th = b.group(n("thigh_group"), (0, 0, 150.0), leg)
    b.printed(n("thigh"), f"{S} thigh", th, "Upper leg link, holds the knee servo")
    b.step([n("thigh")], drop(Z, 110), f"{S} thigh on the bench", "Snap its cross out, as before.")
    servo_in("knee", "thigh", th)
    b.step([], [(0, 0, 150.0), (0, 0, 0)], "Thigh onto the shin", "Join the finished thigh and the shin's U. Shim the horn, then four M3 × 6 with threadlocker.", horn_screws(n("knee")), join=th, tools=HEX)
    bush_in("knee")

    pe = b.group(n("pelvis_group"), (0, 0, 150.0), leg)
    b.printed(n("pelvis"), f"{S} pelvis", pe, "Turns on the hip-roll servo, holds the hip-pitch servo")
    b.step([n("pelvis")], drop(Z, 110), f"{S} pelvis on the bench", "Snap its cross out, as before.")
    servo_in("hip_pitch", "pelvis", pe)
    b.step([], [(0, 0, 150.0), (0, 0, 0)], "Pelvis onto the thigh", "Slide it into the thigh's U from above. Shim, then four M3 × 6 with threadlocker.", horn_screws(n("hip_pitch")), join=pe, tools=HEX)
    bush_in("hip_pitch")

    hy = b.group(n("hip_group"), (0, -sy * 130.0, 0), leg)
    b.printed(n("hip_yaw"), f"{S} hip-yaw link", hy, "Hangs under the trunk floor, holds the hip-roll servo")
    b.step([n("hip_yaw")], drop(Z, 110), f"{S} hip-yaw link on the bench", "The last leg link. This one has no cross to remove.")
    servo_in("hip_roll", "hip-yaw link", hy)
    b.step([], [(0, -sy * 130.0, 0), (0, 0, 0)], "Hip-yaw link into the pelvis", "Slide it in from the inner side. Shim, then four M3 × 6 with threadlocker. The leg is done.", horn_screws(n("hip_roll")), join=hy, tools=HEX)
    bush_in("hip_roll")


def trunk_steps(b):
    b.section = "Trunk"
    fz = P.FLOOR_TOP
    zs = fz - P.FLOOR["t"]
    b.printed("trunk_frame_upper", "Trunk frame, upper", None, "Floor, neck servo cage and deck pillars")
    b.step(["trunk_frame_upper"], drop(Z, 120), "Upper frame", "The backbone of the body. The wide floor goes down.")
    b.printed("trunk_frame_lower", "Trunk frame, lower", None, "Keel and hip pivot plate")
    b.step(["trunk_frame_lower"], drop(-Z, 90), "Lower frame into the socket", "Slide four M3 nuts into the flange, seat the tenon in the socket under the floor, then four M3 × 8 down through the floor.",
           [s for x, y in P.FRAME_BOLTS for s in (screw("nut", (x, y, zs - K.NUT_WEB - .2), -Z), screw("M3x8", (x, y, fz - K.M3_HEAD_H), -Z))], tools=HEX)
    for side in ("left", "right"):
        tag = f"{side}_hip_yaw"
        b.servo(tag, f"{side} hip yaw")
        b.step(["sv_" + tag], drop(Z, 90), f"{side.capitalize()} hip-yaw servo", "It stands upside down on the floor, spline through the hole. Its own two screws go down into the pads.", tab_screws(tag), tools=SPH)
        b.step([b.horn(tag)], drop(-Z, 40), "Its horn, from below", "Servo at 90°. Horn arms left to right, then the small centre screw.", tools=SPH)
    b.servo("neck_pitch", "neck pitch")
    b.step(["sv_neck_pitch"], drop(Y, 80), "Neck servo into the frame", "First an M3 nut in the hexagon at the bottom of the pocket. Then the servo and its own two screws.", pivot_nut("neck_pitch") + tab_screws("neck_pitch"), tools=SPH)
    b.step([b.horn("neck_pitch")], drop(Y, 40), "Its horn, one arm cut off", ONE_ARM, tools="Side cutters, small Phillips")

    b.section = "Legs onto the trunk"
    B = K.BUSH
    for side, sy in (("left", 1.0), ("right", -1.0)):
        S, tag = side.capitalize(), f"{side}_hip_yaw"
        b.step([], [(0, sy * 150.0, -1.5), (0, 0, -1.5), (0, 0, 0)], f"{S} leg onto the trunk", "Slide the whole leg in sideways under the floor, 1.5 mm low, then lift it so the recess takes the horn. Two M2 × 6 from below into the outer holes of the horn, with a short screwdriver along the grooves.",
               horn_screws(tag), join=f"{side}_leg", tools=PHI)
        x, y = P.J["hip_yaw"][0], sy * P.J["hip_yaw"][1]
        w = cyl_z(6, 0, 1.0) + cyl_z(6, 1.02, 1.5) - cyl_z(4.2, -1, 3)
        b.step([b.small(f"wash_{side}", "Thrust washers, 1.0 + 0.5 mm", w.translate((x, y, P.PIVOT_Z + .1)))], drop(X, 50), "Thrust washers above the plate",
               "Slip washers into the gap under the link until about 0.2 mm is left. Usually 1.0 + 0.5 mm.")
        z1 = P.PIVOT_Z + P.PIVOT_GAP - P.PIVOT_BUSH - B["flange_t"]
        m = K.bushing(P.PIVOT_BUSH).translate((x, y, z1)) + w.translate((x, y, z1 + B["flange_t"] + .02))
        seat = (x, y, z1 - B["washer"])
        b.step([b.small(f"bush_{side}_pivot", "Hip pivot bushing 8.8 mm, with washers", m)], drop(-Z, 45), "Hip pivot bushing",
               "Put 1.0 + 0.5 mm of washers on the 8.8 mm bushing and push it up through the plate. M3 × 20 with a steel washer cuts its own thread in the link. The leg must still swing by hand.",
               [screw("washer", seat, Z), screw("M3x20", seat, Z)], tools=HEX)


def neck_steps(b):
    b.section = "Neck"
    off = 1.35
    b.printed("neck", "Neck link", None, "Turns on the neck servo, holds the head-pitch servo")
    b.step(["neck"], [(0, off, 90), (0, off, 0), (0, 0, 0)], "Neck onto its servo", "Lower it 1.4 mm towards the horn side, then let the recess drop over the horn. One M2 × 6 into the horn.", horn_screws("neck_pitch"), tools=PHI)
    m, sc, d, n = bushing_at("neck_pitch")
    b.step([b.small("bush_neck_pitch", f"Pivot bushing {n:g} mm", m)], drop(d, 40), "Neck pivot bushing", "M3 × 14 with a steel washer. Do this before the top shell goes on: afterwards the shell's wall is in the way.", sc, tools=HEX)
    b.servo("head_pitch", "head pitch")
    b.step(["sv_head_pitch"], drop(Y, 80), "Head-pitch servo", "M3 nut in the hexagon first, then the servo and its own two screws.", pivot_nut("head_pitch") + tab_screws("head_pitch"), tools=SPH)
    b.printed("neck_sleeve_a", "Neck sleeve, left half", None, "Has the slot for the horn screws")
    b.step(["neck_sleeve_a"], drop(Y, 70), "Left sleeve half", "The sleeve goes on now, before the head mount: its top reaches in between the mount's cheeks.")
    b.printed("neck_sleeve_b", "Neck sleeve, right half", None, "Has the round hole for the pivot bolt")
    b.step(["neck_sleeve_b"], drop(-Y, 70), "Right sleeve half", "Close the sleeve and glue the seam with a few dots of thin CA. Keep glue off the servos.", tools="CA glue")
    b.step([b.horn("head_pitch")], drop(Y, 40), "Head-pitch horn, one arm cut off", "After the sleeve, not before: the sleeve cannot slide past it. " + ONE_ARM, tools="Side cutters, small Phillips")
    b.printed("head_mount", "Head mount", None, "Turns on the head-pitch servo, holds the head-yaw servo")
    b.step(["head_mount"], [(0, off, 80), (0, off, 0), (0, 0, 0)], "Head mount onto the neck", "Lower it over the sleeve 1.4 mm towards the horn side, then let it drop over the horn. One M2 × 6 through the sleeve's slot.", horn_screws("head_pitch"), tools=PHI)
    m, sc, d, n = bushing_at("head_pitch")
    b.step([b.small("bush_head_pitch", f"Pivot bushing {n:g} mm", m)], drop(d, 40), "Head pivot bushing", "Through the round hole in the sleeve, then M3 × 14 with a steel washer.", sc, tools=HEX)
    b.servo("head_yaw", "head yaw")
    b.step(["sv_head_yaw"], drop(Z, 70), "Head-yaw servo", "Drops in from above. Its own two screws.", tab_screws("head_yaw"), tools=SPH)
    b.step([b.horn("head_yaw")], drop(Z, 40), "Its horn", "Servo at 90°. Horn arms left to right, then the centre screw.", tools=SPH)


def board_steps(b):
    b.section = "Electronics"
    b.board("comp_battery_2x18650", "Battery holder, 2 × 18650", "Up to 79 × 42 × 22 mm")
    b.step(["comp_battery_2x18650"], [(-130, 0, 1.3), (0, 0, 1.3), (0, 0, 0)], "Battery holder", "Leave the cells out for now. Slide it in from the back over the small sill, up to the front stop. One zip tie holds it.", tools="Zip tie")
    b.printed("deck", "Electronics deck", None, "Carries the boards")
    dz = P.DECK_Z + P.DECK["t"]
    b.step(["deck"], drop(Z, 80), "Electronics deck", "Onto the four pillars, four M2 × 6.", [screw("M2x6", (x, y, dz), -Z) for x, y in P.DECK_POSTS], tools=PHI)
    b.board("comp_imu_mpu6050", "Motion sensor, MPU6050", "GY-521 board")
    b.step(["comp_imu_mpu6050"], drop(Z, 60), "Motion sensor", "Into the keyed tray, level and square. The arrow on the deck points forward. Two zip ties.", tools="Zip ties")
    b.board("comp_esp32_devkit", "ESP32 DevKit", "Up to 55.5 × 28.5 mm")
    b.step(["comp_esp32_devkit"], drop(Z, 60), "ESP32 board", "Across the back of the deck, pins up, tied through the 3.2 mm holes.", tools="Zip ties")
    b.board("comp_pca9685", "Servo driver, PCA9685", "16 channels")
    b.step(["comp_pca9685"], drop(Z, 60), "Servo driver", "Across the front of the deck. Plug in every servo and test each joint now, while everything is open.", tools="Zip ties")
    b.board("comp_belly_bay", "Buck converter and voice board", "6 V, 10 A or more. Room kept: 54 × 70 × 37 mm")
    b.step(["comp_belly_bay"], drop(-Z, 60), "Buck and voice boards", "On foam tape under the floor. Set the buck to 6.0 V before anything is connected to it.", tools="Foam tape")


def shell_steps(b):
    b.section = "Body shells"
    mounts = json.load(open(os.path.join(HERE, "mounts.json"), encoding="utf-8", errors="replace"))
    pts = lambda key: [m["at_mm"] for m in mounts if m["join"].startswith(key)]
    b.printed("odm_body_middle_top", "Top shell", None, "Drops over the finished neck")
    b.step(["odm_body_middle_top"], [(0, 0, 170), (0, 0, 0)], "Top shell over the neck", "Lower it straight down over the neck and onto the frame. The wide slot in the roof passes the neck pivot. Screw it on from the sides with M2 × 8.",
           [cover_screw("M2x8", b.pr["odm_body_middle_top"], p, (0, -np.sign(p[1]), 0)) for p in pts("odm_body_middle_top")], tools=PHI)
    b.board("comp_switch_kcd1", "Rocker switch, KCD1", "19.4 × 13.2 mm cutout")
    b.step(["comp_switch_kcd1"], drop(Y, 50), "Power switch", "After the shell, not before: behind the wall it would catch on the deck. Pull its two wires out through the cutout, connect them, then push it in until the clips snap.")
    g = b.group("bottom_group", (0, 0, -330.0))
    b.printed("odm_body_middle_bottom", "Bottom shell", g, "Belly, with the speaker grille")
    b.step(["odm_body_middle_bottom"], drop(-Z, 60), "Bottom shell on the bench", "Fit the speaker in it first.")
    b.board("comp_speaker_40", "Speaker, 40 mm", "Up to 41.5 mm across", g)
    b.step(["comp_speaker_40"], drop(Z, 50), "Speaker", "Face down in the ring. Three dots of hot glue.", tools="Hot glue")
    b.step([], [(0, 0, -330), (0, 0, 0)], "Bottom shell from below", "Raise it straight up between the legs. Four M2 × 10 into the pivot plate.",
           [cover_screw("M2x10", b.pr["odm_body_middle_bottom"], p, Z) for p in pts("odm_body_middle_bottom")], join=g, tools=PHI)
    g = b.group("front_group", (170.0, 0, 0))
    b.printed("odm_body_front", "Front plate", g, "Chest, with the motion-detector window")
    b.step(["odm_body_front"], drop(X, 80), "Front plate on the bench", "Fit the motion detector in it first.")
    b.board("comp_pir_hcsr501", "Motion detector, HC-SR501", "Dome 23 mm", g)
    p = pts("HC-SR501")[0]
    b.step(["comp_pir_hcsr501"], drop(-X, 60), "Motion detector", "Dome through the window from behind, two M2 × 6. Solder the wires or use a right-angle header.",
           [screw("M2x6", (bb(b.env["comp_pir_hcsr501"])[0] + 16.0, y, p[2]), X) for y in (-14, 14)], tools=PHI)
    b.step([], [(170, 0, 0), (0, 0, 0)], "Front plate onto the body", "Push it on from the front, M2 × 8.", [cover_screw("M2x8", b.pr["odm_body_front"], p, -X) for p in pts("odm_body_front")], join=g, tools=PHI)
    g = b.group("back_group", (-170.0, 0, 0))
    b.printed("odm_body_back", "Back plate", g, "Carries the battery hatch")
    b.step(["odm_body_back"], drop(-X, 80), "Back plate on the bench", "The hatch is screwed into it first.")
    b.printed("odm_battery_pack_lid", "Battery hatch", g, "Inner lid behind the back plate")
    b.step(["odm_battery_pack_lid"], drop(X, 60), "Battery hatch into the back plate", "From the inside, two M2 × 12 up through the lower lip. It comes off together with the back plate.",
           [cover_screw("M2x12", b.pr["odm_body_back"], p, Z) for p in pts("battery hatch")], tools=PHI)
    b.step([], [(-170, 0, 0), (0, 0, 0)], "Back plate onto the body", "M2 × 8. These are the only screws you undo to reach the battery.", [cover_screw("M2x8", b.pr["odm_body_back"], p, X) for p in pts("odm_body_back")], join=g, tools=PHI)
    for side, sy in (("left", 1.0), ("right", -1.0)):
        n = f"odm_{side}_cache"
        b.printed(n, f"{side.capitalize()} hip cover", None, "Sits on the thigh and moves with it")
        b.step([n], drop(Y * sy, 80), f"{side.capitalize()} hip cover", "Onto the outer face of the thigh, two M2 × 6.", [cover_screw("M2x6", b.pr[n], p, -Y * sy) for p in pts(n)], tools=PHI)
    b.printed("top_hatch", "Roof hatch", None, "Opens to the servo driver")
    zh = bb(b.pr["top_hatch"])[5]
    b.step(["top_hatch"], drop(Z, 60), "Roof hatch", "Four M2 × 6. Leave a short USB cable under it for updates.", [cover_screw("M2x6", b.pr["top_hatch"], (p[0], p[1], zh), -Z) for p in HATCH_SCREWS(b)], tools=PHI)


def holes_through(m, x, y, z0, z1, d0, d1):
    """is there a free vertical hole of diameter d0..d1 at x, y?"""
    return (m ^ cyl_z(d0 / 2, z0, z1, x=x, y=y)).volume() < 1e-3 and (m ^ cyl_z(d1 / 2, z0, z1, x=x, y=y)).volume() > 1.0


def HATCH_SCREWS(b):
    """the hatch's four screw holes, found in the part itself"""
    m = b.pr["top_hatch"]
    z = bb(m)[5] - 1.0
    cs = m.slice(z)
    out = []
    for q in cs.to_polygons():
        q = np.asarray(q)
        a = .5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
        s = np.ptp(q, axis=0)
        if a < 0 and s.max() < 5 and abs(s[0] - s[1]) < .3:
            out.append((q[:, 0].mean(), q[:, 1].mean()))
    if len(out) != 4:
        raise SystemExit(f"roof hatch: {len(out)} screw holes found, expected 4")
    return out


def head_screws(b):
    """the two screws that hold the head's halves, found as holes right through the lower half"""
    s, x, out = b.pr["head_base"], H.TOP_SCREW_X, []
    for sy in (1, -1):
        ys = [y for y in np.arange(20, 66, .25) if (s ^ box(x - .3, x + .3, sy * y - .1, sy * y + .1, H.BOTTOM + .5, H.Z_SPLIT)).volume() < 1e-6]
        runs = [r for r in np.split(np.array(ys), np.where(np.diff(ys) > .3)[0] + 1) if len(r) and 1.0 < np.ptp(r) < 3.2]
        if not runs:
            raise SystemExit("head: closing screw hole not found")
        out.append((x, sy * float(np.mean(runs[0]))))
    return out


def head_steps(b):
    b.section = "Head"
    b.printed("head_plate", "Head plate", None, "Sits on the head-yaw horn")
    b.step(["head_plate"], drop(Z, 70), "Head plate", "The recess drops over the horn. Two M2 × 6 from above.", horn_screws("head_yaw"), tools=PHI)
    b.printed("head_base", "Head, lower half", None, "Holds the camera")
    z = bb(b.pr["head_plate"])[2]
    b.step(["head_base"], drop(Z, 80), "Lower half of the head", "Onto the plate, four M2 × 10 from below.", [cover_screw("M2x10", b.pr["head_plate"], (x, y, z), Z) for x, y in P.HEAD_POSTS], tools=PHI)
    b.board("comp_esp32cam", "Camera, ESP32-CAM", "27 × 40.5 mm")
    b.step(["comp_esp32cam"], drop(Z, 70), "Camera board", "Down the two rails, lens forward and up, onto the seat. If the lens sits low in its port, put a printed riser under the board.")
    top = b.group("head_group", (0, 0, 120.0))
    b.printed("head_top", "Head, upper half", top, "Dome of the head")
    b.step(["head_top"], drop(Z, 80), "Upper half of the head", "Work on it on the bench before it closes the head.")
    b.printed("ear_l", "Left ear cap", top, "Glued on")
    b.step(["ear_l"], drop(Y, 50), "Left ear cap", "Two dots of CA glue.", tools="CA glue")
    b.printed("ear_r", "Right ear cap", top, "Has the microphone hole")
    b.step(["ear_r"], drop(-Y, 50), "Right ear cap", "Two dots of CA glue. This one has the microphone hole.", tools="CA glue")
    face = b.group("face_group", (110.0, 0, 0), top)
    b.printed("face_plate", "Face plate", face, "Display window and camera port")
    b.step(["face_plate"], drop(X, 60), "Face plate on the bench", "The display goes in from behind.")
    b.board("comp_oled13", "Display, 1.3 inch OLED", "SH1106, up to 35.6 × 33.8 mm", face)
    b.step(["comp_oled13"], drop(Z, 60), "Display", "Slide it down the two rails, glass forward, until it rests on the stop. Plug its four wires on now. If it is loose, push in the printed wedges.")
    b.step([], [(110, 0, 0), (0, 0, 0)], "Face into the head", "Push it in from the front, display fitted. Fix it to the upper half only, with 3 or 4 small dots of glue.", join=face, tools="CA glue")
    b.step([], [(0, 0, 120), (0, 0, 0)], "Close the head", "Lead the wires down through the slot, check the lens sits in its port, then lower the top. Two M2 × 10 from below.",
           [cover_screw("M2x10", b.pr["head_base"], (x, y, H.BOTTOM), Z) for x, y in head_screws(b)], join=top, tools=PHI)


def define():
    b = Build()
    leg_steps(b, "left", 1.0)
    leg_steps(b, "right", -1.0)
    trunk_steps(b)
    neck_steps(b)
    board_steps(b)
    shell_steps(b)
    head_steps(b)
    return b


# ---------------------------------------------------------------- the check
HEAD_M3, HEAD_M2 = (2.85, 1.65), (1.9, 1.5)            # head radius and height
MIN_ROOM = 18.0                                          # short leg of a 2 mm hex key, or a stubby bit


def rod(p, d, r, L):
    """cylinder of radius r from p along d (an axis direction)"""
    c = M.cylinder(L, r, r, 24)
    i = int(np.argmax(np.abs(d)))
    s = float(np.sign(d[i]))
    c = c.rotate((-90 * s if i == 1 else 180 if i == 2 and s < 0 else 0, 90 * s if i == 0 else 0, 0))
    return c.translate(tuple(float(v) for v in p))


def hits(solid, others, tol=.4):
    b, r = bb(solid), {}
    for n, (m, mb) in others.items():
        if (b[:3] > mb[3:]).any() or (b[3:] < mb[:3]).any():
            continue
        v = (solid ^ m).volume()
        if v > tol:
            r[n] = round(v, 1)
    return r


def check(b):
    placed, done, bad, n_screws = [], set(), 0, 0

    def bench(c):
        """the groups a part is still waiting in: parts with the same answer stand together"""
        g, o = b.comps[c]["sub"], []
        while g:
            if g not in done:
                o.append(g)
            g = b.groups[g]["parent"]
        return tuple(o)
    print("\nthe whole build, in order: overlap on the way in, and a driver on every screw")
    for i, st in enumerate(b.steps, 1):
        ids = st["ids"]
        if st["join"]:
            ids = [c for c in placed if st["join"] in bench(c)]
            done.add(st["join"])
        else:
            placed += ids
        there = {}
        for c in placed:
            if c not in ids and bench(c) == bench(ids[0]):
                there[c] = (b.comps[c]["solid"], bb(b.comps[c]["solid"]))
                for k, s in enumerate(b.comps[c]["heads"]):
                    there[f"screw {k + 1} on {c}"] = (s, bb(s))
        if ids[0].startswith("horn_"):                             # the servo's solid already includes its horn
            there.pop("sv_" + ids[0][5:], None)
        mv = add([b.comps[c]["solid"] for c in ids] + [s for c in ids for s in b.comps[c]["heads"]])
        worst, pts = {}, [np.array(p) for p in st["path"]]
        for a, e in zip(pts[:-1], pts[1:]):
            L = float(np.linalg.norm(e - a))
            for s in np.unique(np.r_[np.arange(0, min(L, 8), .5), np.arange(0, L, 2.0)]):          # finer near the end
                q = e + (a - e) * s / L
                for n, v in hits(mv.translate(tuple(q)), there).items():
                    if v > worst.get(n, (0,))[0]:
                        worst[n] = (v, round(float(np.linalg.norm(q)), 1))
        ok = not worst
        # a board's envelope is a plain box: it must not count against the board's own screws
        now = {**there, **{c: (b.comps[c]["solid"], bb(b.comps[c]["solid"])) for c in ids if b.comps[c]["kind"] not in ("board", "horn")}}
        heads, tight = [], set()
        for s in st["screws"]:                                     # a straight driver, from the head outwards
            if s["k"] in ("nut", "washer"):
                continue
            n_screws += 1
            d, p = np.array(s["d"]), np.array(s["p"])
            r, h = HEAD_M3 if s["k"].startswith("M3") else HEAD_M2
            heads.append(rod(p, -d, r, h))
            drv = rod(p - d * (h + .1), -d, 1.3 if s["k"].startswith("M3") else 1.6, 90)
            free, k = 90.0, int(np.argmax(np.abs(d)))
            for n in hits(drv, now, tol=.3):
                x = bb(drv ^ now[n][0])
                f = abs((x[k + 3] if d[k] > 0 else x[k]) - p[k]) - h
                if f < free:
                    free, blk = f, n
            s["room"] = round(float(free))
            if free < 90:
                tight.add(f"{s['k']}: {free:.0f} mm of room, then {blk}")
                ok &= free >= MIN_ROOM
        b.comps[ids[0]]["heads"] += heads
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {i:3d} {st['section'][:12]:12s} {st['title']:36s}"
              + ("  hits " + ", ".join(f"{n} {v[0]} mm3 at {v[1]} mm" for n, v in worst.items()) if worst else "")
              + ("  | " + "; ".join(sorted(tight)) if tight else ""), flush=True)
    miss = [n for n in b.pr if n not in placed]
    left = [n for n in b.comps if n not in placed] + [g for g in b.groups if g not in done]
    print(f"{len(b.steps)} steps, {len(b.comps)} parts, {n_screws} screws; {len(b.pr) - len(miss)} of {len(b.pr)} printed files used"
          + (f"; NOT USED: {miss + left}" if miss or left else ""))
    print("ASSEMBLY: every step can be done in this order" if not (bad or miss or left) else f"ASSEMBLY: {bad} step(s) FAIL")
    return bad + len(miss) + len(left)


# ---------------------------------------------------------------- export
def link_of(n):
    """the moving link a part rides on (for the films)"""
    side, j = split(n)
    pre = side + "_" if side else ""
    if n.startswith("sv_") or n.startswith("bush_") and n != "bush_left_pivot" and n != "bush_right_pivot":
        side, j = split(n.split("_", 1)[1])
        c = P.CARRIER[j]
        return c if c == "trunk" or not side else f"{side}_{c}"
    if n.startswith("horn_"):
        return n[5:]
    if j in P.LINK_OF:
        return P.LINK_OF[j] if not side else pre + P.LINK_OF[j]
    if n.endswith("_cache"):
        return n[4:-6] + "_hip_pitch"
    if n.startswith("neck_sleeve"):
        return "neck_pitch"
    if n in ("head_top", "head_base", "face_plate", "ear_l", "ear_r", "comp_oled13", "comp_esp32cam"):
        return "head_yaw"
    return "trunk"


def joints():
    import build13 as B
    o = {}
    for l, (parent, j) in B.BODIES.items():
        if j:
            sy = -1 if l.startswith("right_") else 1
            o[l] = dict(parent=parent, joint=j, at=[float(v) for v in P.J[j] * (1, sy, 1)], axis=[float(v) for v in P.AXIS[j]], home=B.HOME[j])
    return o


def export(b):
    out = dict(groups=b.groups, comps={}, steps=b.steps, joints=joints())
    rows = [r.split(",") for r in open(os.path.join(HERE, "print", "parts_list.csv"), encoding="utf-8").read().splitlines()]
    tris = 0
    for id, c in b.comps.items():
        ms = []
        for mat, m in c["meshes"]:
            me = m.simplify(.05 if c["kind"] == "printed" else .02).to_mesh()
            v, f = np.asarray(me.vert_properties)[:, :3], np.asarray(me.tri_verts)
            lo, hi = v.min(0), v.max(0)
            q = np.round((v - lo) / np.maximum(hi - lo, 1e-6) * 65535).astype(np.uint16)
            wide = len(v) > 65535
            ms.append(dict(m=mat, lo=[round(float(x), 4) for x in lo], hi=[round(float(x), 4) for x in hi], n=len(v), w=int(wide),
                           v=base64.b64encode(q.tobytes()).decode(), f=base64.b64encode(f.astype(np.uint32 if wide else np.uint16).tobytes()).decode()))
            tris += len(f)
        x = bb(add(m for _, m in c["meshes"]))
        e = dict(name=c["name"], kind=c["kind"], sub=c["sub"], link=link_of(id), info=c["info"], meshes=ms, size=[round(float(v), 1) for v in x[3:] - x[:3]])
        if c["file"]:
            e["file"] = c["file"] + ".stl"
            row = next((r for r in rows if r[0].replace(".stl", "") == c["file"]), None)
            if row and c["kind"] == "printed":
                e["row"] = dict(zip(rows[0], row))
        out["comps"][id] = e
    d = os.path.join(HERE, "assembly")
    os.makedirs(d, exist_ok=True)
    s = json.dumps(out, separators=(",", ":"), ensure_ascii=False)
    open(os.path.join(d, "data.json"), "w", encoding="utf-8").write(s)
    print(f"assembly/data.json: {len(s) / 1e6:.1f} MB, {tris} triangles")


if __name__ == "__main__":
    b = define()
    r = check(b)
    if "export" in sys.argv:
        export(b)
    sys.exit(1 if r else 0)
