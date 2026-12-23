"""Duck13 tolerance and assembly audit: measures the FINISHED meshes, not the intentions in the code.

Runs after the build (run13.sh calls it last) and exits 1 on any failure.  fit13 covers collisions between
moving parts and qa13 covers single solids / overlaps; this covers what decides whether the printed parts go
together on a real FDM printer:

  1. pockets      every bought servo has its fit class of room (CLR, + ROOF on the face that prints as a ceiling)
  2. tab nuts     every MG996R tab nut can be put in (down the open pocket, along its channel), cannot turn there,
                  has plastic over it to clamp against, and its bolt and screwdriver have a clear line
  3. idlers       every idler pivot: the nut drops into its hex and cannot turn, the bolt's line is clear, the
                  bushing has its running clearance in the cheek, and the bolt head can be reached
  4. horns        every horn bolt lines up with its slot and can be reached; rims round the bolt heads
  5. brackets     every U bracket can actually be slid onto its servo and horn
  6. hip pivots   bushing, thrust washers and bolt of the two hip-yaw pivots, and the hole in the shell under them
  7. fits         printed part against printed part: clearance measured in six directions against its fit class
  8. paths        every part that is pushed, dropped or slid on has a free path to its place
  9. symmetry     right-hand parts are exact mirror images of the left-hand ones
 10. printing     pocket ceilings face up as printed (print13.check_roofs)
 11. bought boards the ESP32-CAM in its rails, the display in its channel, the boards and plugs on the deck, the
                  battery's way in and out: measured against the largest sizes on sale (elec13.board_envs)
"""
import os
import sys

import manifold3d as mf
import numpy as np
import trimesh

import parts13 as P
import servokit as K
from servokit import (CAD, CLR, ROOF, SLIDE, FREE, RUN, M3_NUT_H, NUT_WEB, NUT_REC, FLOOR_T, BOSS_H, BUSH, TAB_T, HORN,
                      CHEEK_T, M3_HEAD_R, place, mirror_T, cyl_y, cyl_z, box, bb)

M = mf.Manifold
HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 0.05                      # mm of slack in every "at least" (mesh and float noise)
NUT_AF, NUT_T = 5.5, 2.4        # a real M3 hex nut
NUT_R = NUT_AF / 3 ** 0.5
LINK_PART = {v: k for k, v in P.LINK_OF.items() if k != "deck"}
CHILDREN = {"trunk": ["neck_pitch", "hip_yaw"], "hip_yaw": ["hip_roll"], "hip_roll": ["hip_pitch"], "hip_pitch": ["knee"],
            "knee": ["ankle"], "ankle": [], "neck_pitch": ["head_pitch"], "head_pitch": ["head_yaw"], "head_yaw": []}
# the way each U bracket's mouth points (model frame): the bracket is slid on the opposite way
MOUTH = {"hip_roll": (0, -1, 0), "hip_pitch": (0, 0, 1), "knee": (0, 0, 1), "ankle": (0, 0, 1),
         "neck_pitch": (0, 0, -1), "head_pitch": (0, 0, -1)}
fails, notes = [], []


def load(name, sub="parts"):
    t = trimesh.load(os.path.join(HERE, sub, f"{name}.stl"))
    return M(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def vol(a, b):
    return (a ^ b).volume()


def check(ok, text):
    if not ok:
        fails.append(text)
    return "ok  " if ok else "FAIL"


def side_T(j, side):
    k, T = P.SV[j]
    return k, (mirror_T(T) if side == "right" else T)


def pname(link, side):
    base = LINK_PART[link]
    return f"{side}_{base}" if base in ("hip_yaw", "pelvis", "thigh", "shin", "foot") else base


def joints():
    for j in P.SV:
        for side in (("left", "right") if j in P.LEG else ("",)):
            yield j, side, (f"{side}_{j}" if side else j)


def nut_y(x, y0, z, turn=0.0, t=NUT_T):
    """M3 nut, axis along S y, lower face at y0.  turn = 0: flats face +-x (as it lies in a tab channel)."""
    c = M.cylinder(t, NUT_R, NUT_R, 6).rotate((0, 0, 30.0 + turn))
    return c.transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]], float)).translate((x, y0, z))


def subtree(j, side, parts, servos):
    """every solid that already hangs on joint j's link when the leg / neck is built from the far end inwards."""
    out, stack = {}, [j]
    while stack:
        l = stack.pop()
        n = pname(l, side)
        if n in parts:
            out[n] = parts[n]
        for c in CHILDREN[l]:
            if l == "trunk":
                continue
            s = f"{side}_{c}" if side else c
            if s in servos:
                out["servo:" + s] = servos[s]
            stack.append(c)
    return out


def main():
    import print13
    parts = {}
    for n in list(P.build_structure()) + ["odm_body_front", "odm_body_back", "odm_body_middle_top", "odm_body_middle_bottom",
                                         "odm_left_cache", "odm_right_cache", "odm_battery_pack_lid", "head_top", "head_base",
                                         "face_plate", "ear_l", "ear_r", "top_hatch", "neck_sleeve"]:
        parts[n] = load(n)
    for n, t in print13.split_frame().items():
        parts[n] = M(mf.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))
    servos = {n: man for n, (man, link, k) in P.servo_bodies().items()}
    print(f"fit classes (mm per side): bought part in pocket CLR {CLR}, pocket ceiling +ROOF {ROOF}, printed slide fit SLIDE {SLIDE}, "
          f"shell on seat FREE {FREE}, pivot RUN {RUN}")

    # ------------------------------------------------------------------ 1. pockets
    print("\n1. servo pockets: room each side of the case, and of the tab bar where anything stands near it (mm), "
          "measured by moving the piece until it touches")
    V = {"x+": (1, 0, 0), "x-": (-1, 0, 0), "z+": (0, 0, 1), "z-": (0, 0, -1)}
    for j, side, tag in joints():
        k, T = side_T(j, side)
        carrier = parts[pname(P.CARRIER[j], side)]
        case = place(K.servo_pieces(k)[0], T)
        roof = P.ROOF_OF.get(j)
        if roof and side == "right" and roof[0] == "x":          # a right-hand servo frame has its x axis flipped
            roof = "x-" if roof == "x+" else "x+"
        row, ok = [], True
        for dn, d in V.items():
            need = CLR + (ROOF if dn == roof else 0.0)
            dw = T[:3, :3] @ np.array(d, float)
            got = 0.0
            for s in (0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8):
                if vol(carrier, case.translate(tuple(dw * s))) > 0.05:
                    break
                got = s
            ok &= got >= need - EPS - 1e-9
            row.append(f"{dn} {got:.2f}{'*' if dn == roof else ''}")
        # the tab bar lies on its ledge above the pocket: whatever of the carrier stands beside it or beyond its
        # ends must leave it the same room (the case alone was measured before, and three carriers held the bar's
        # end with none)
        bar = place(K.servo_pieces(k)[1], T)
        trow = []
        for dn, d in V.items():
            dw = T[:3, :3] @ np.array(d, float)
            got = 0.0
            for s in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0):
                if vol(carrier, bar.translate(tuple(dw * s))) > 0.05:
                    break
                got = s
            ok &= got >= CLR - EPS - 1e-9
            trow.append(f"{dn} {'free' if got >= 1.0 else '%.2f' % got}")
        print(f"   {check(ok, f'pocket {tag}')} {tag:18s} {k:7s} " + "  ".join(row) + "   tab bar: " + "  ".join(trow)
              + ("   (* = ceiling as printed)" if roof else ""))

    # ------------------------------------------------------------------ 2. tab nuts and bolts
    print("\n2. MG996R tab bolts: nut goes in / cannot turn / has plastic over it / bolt and driver lines clear")
    for j, side, tag in joints():
        k, T = side_T(j, side)
        s, zc, y_tab, xo, hz = K._dims(k)
        cname = pname(P.CARRIER[j], side)
        carrier = parts[cname]
        acc = place(K.tab_access(k), T)
        v_acc = vol(carrier, acc)
        if k != "MG996R":
            core = M.batch_boolean([cyl_y(0.75, y_tab - 6.0, y_tab + 1, x=x, z=z) for x, z, _ in K.tab_holes(k)], mf.OpType.Add)
            v = vol(carrier, place(core, T))
            if j == "hip_yaw":      # stands on floor pads: screws go the other way, through the tabs into the pads
                core = M.batch_boolean([cyl_y(0.75, y_tab + 2.6, y_tab + 8.0, x=x, z=z) for x, z, _ in K.tab_holes(k)], mf.OpType.Add)
                v, v_acc = vol(carrier, place(core, T)), 0.0
            ok = v < 0.05 and v_acc < 0.05
            print(f"   {check(ok, f'tab screws {tag}')} {tag:18s} {k:7s} self-tapping pilots open ({v:.2f} mm3 in the screw cores), driver line {v_acc:.2f} mm3")
            continue
        rows, ok = [], True
        for x, z, dz in K.tab_holes(k):
            y_up = y_tab - NUT_WEB - NUT_T                  # nut pulled up against the web
            y_dn = y_tab - NUT_WEB - M3_NUT_H + 0.02        # nut lying on the channel floor
            z0 = zc + dz * (s["L"] / 2 - 5.0)               # starts inside the (still empty) pocket
            path = max(vol(carrier, place(nut_y(x, yy, zz), T)) for yy in (y_up, y_dn) for zz in np.linspace(z0, z, 25))
            drop = max(vol(carrier, place(nut_y(x, yy, z0), T)) for yy in np.linspace(y_dn, 6.0, 20))
            # the angle at which a turning nut jams on the channel walls (a free hex nut turns 60 deg and more)
            jam = next((a for a in range(2, 32, 2) if vol(carrier, place(nut_y(x, y_up, z, float(a)), T)) > 0.01), 99)
            # what the nut pulls against: its face, less the bolt slot, must be plastic right up to the tab
            sl = s["slot"]
            slot = M.batch_hull([cyl_y(1.76, y_tab - 4, y_tab + 1, x=x, z=z - sl), cyl_y(1.76, y_tab - 4, y_tab + 1, x=x, z=z + sl)])
            seat = place(nut_y(x, y_tab - NUT_WEB + 0.05, z, t=NUT_WEB - 0.1) - slot, T)
            web = vol(carrier, seat) / seat.volume()
            area = seat.volume() / (NUT_WEB - 0.1)
            bolt = max(vol(carrier, place(cyl_y(1.5, y_tab - NUT_WEB - M3_NUT_H - 1.5, y_tab + 3, x=x, z=z + e), T)) for e in (-sl + 0.1, 0.0, sl - 0.1))
            good = path < 0.02 and drop < 0.02 and jam <= 12 and web > 0.97 and bolt < 0.02
            ok &= good
            rows.append(f"{'ok' if good else 'BAD'}(in {path + drop:.2f}, jams at {jam} deg, {area:.0f} mm2 seat {100 * web:.0f}% solid, bolt {bolt:.2f})")
        ok &= v_acc < 0.05
        print(f"   {check(ok, f'tab nuts {tag}')} {tag:18s} in {cname:14s} " + " ".join(rows) + f"  driver {v_acc:.2f}")

    # ------------------------------------------------------------------ 3. idler pivots
    print("\n3. idler pivots: nut drops in / cannot turn / bolt line / bushing running clearance / reach of the bolt head")
    for j, side, tag in joints():
        if j in P.NO_IDLER or j == "hip_yaw":
            continue
        k, T = side_T(j, side)
        s = CAD[k]
        Hb = s["Hb"]
        carrier, child = parts[pname(P.CARRIER[j], side)], parts[pname(j, side)]
        y0 = -Hb - NUT_REC
        drop = max(vol(carrier, place(nut_y(0, yy, 0, 30.0), T)) for yy in np.linspace(y0 + 0.02, 6.0, 30))
        turn = vol(carrier, place(nut_y(0, y0 + 0.02, 0, 0.0), T))
        yb = -Hb - FLOOR_T - BOSS_H[k]
        n = K.bush_len(k)
        y_head = yb - n - BUSH["flange_t"] - BUSH["washer"]
        shaft = place(cyl_y(1.5, y_head - 1, -Hb - NUT_REC + NUT_T), T)
        line = vol(carrier, shaft) + vol(child, shaft)
        hw = place(K.idler_hw(k), T)
        run = 0.0
        for d in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)):
            dw = T[:3, :3] @ np.array(d, float)
            run = max(run, vol(child, hw.translate(tuple(dw * (RUN - EPS)))))
        present = dict(subtree(j, side, parts, servos))
        present[pname(P.CARRIER[j], side)] = carrier
        present["servo:" + tag] = servos[tag]
        driver = place(cyl_y(2.6, y_head - 70.0, y_head - 2.0), T)
        blockers = [nme for nme, man in present.items() if vol(man, driver) > 0.5]
        lo, full = K.idler_bolt(k)
        ok = drop < 0.02 and turn > 0.3 and line < 0.02 and run < 0.05 and not blockers
        print(f"   {check(ok, f'idler {tag}')} {tag:18s} nut in {drop:.2f} turn {turn:.1f}  bolt line {line:.2f}  bushing {n:g} mm, at +-{RUN - EPS:.2f}: {run:.2f}"
              f"  bolt <= {lo:.1f} mm  reach: {'clear' if not blockers else 'BLOCKED by ' + ', '.join(blockers)}")

    # ------------------------------------------------------------------ 4. horns
    print("\n4. horn side: bolts line up with their slots and can be reached")
    for j, side, tag in joints():
        k, T = side_T(j, side)
        h, s = HORN[k], CAD[k]
        child = parts[pname(j, side)]
        y0 = s["h0"]
        if h["kind"] == "disc":
            worst = 0.0
            for r in (6.5, 7.0, 8.0, 8.5):                         # 13, 14, 16 and 17 mm hole circles
                bolts = M.batch_boolean([cyl_y(1.5, y0 - 1, y0 + CHEEK_T + 1, x=r * np.cos(a), z=r * np.sin(a))
                                         for a in np.pi / 4 + np.arange(4) * np.pi / 2], mf.OpType.Add)
                worst = max(worst, vol(child, place(bolts, T)))
            rim = P.LEG_W / 2 - (h["r_holes"][1] + M3_HEAD_R)
            present = subtree(j, side, parts, servos)
            drv = M.batch_boolean([cyl_y(2.6, y0 + CHEEK_T + 0.5, y0 + CHEEK_T + 60, x=7 * np.cos(a), z=7 * np.sin(a))
                                   for a in np.pi / 4 + np.arange(4) * np.pi / 2], mf.OpType.Add)
            blockers = [nme for nme, man in present.items() if vol(man, place(drv, T)) > 0.5]
            ok = worst < 0.02 and rim >= 1.0 and not blockers
            print(f"   {check(ok, f'horn {tag}')} {tag:18s} disc horn: M3 bolts on 13-17 mm circles {worst:.2f} mm3, rim outside the heads {rim:.2f} mm, "
                  f"reach: {'clear' if not blockers else 'BLOCKED by ' + ', '.join(blockers)}")
        else:
            arm = M.batch_hull([cyl_y(3.6, y0 + 0.02, y0 + h["depth"] - 0.02), cyl_y(2.2, y0 + 0.02, y0 + h["depth"] - 0.02, x=15.0),
                                cyl_y(2.2, y0 + 0.02, y0 + h["depth"] - 0.02, x=-15.0)])
            best = min(vol(child, place(arm.rotate((0, a, 0)), T)) for a in (0.0, 90.0))
            print(f"   {check(best < 0.05, f'horn {tag}')} {tag:18s} stock double-arm horn in its {h['depth']} mm recess: {best:.2f} mm3")

    # ------------------------------------------------------------------ 5. brackets slide on
    print("\n5. every U bracket slides onto its servo (horn on the spline, idler bushing not yet in)")
    for j, side, tag in joints():
        if j not in MOUTH:
            continue
        k, T = side_T(j, side)
        s, h = CAD[k], HORN[k]
        child = parts[pname(j, side)]
        if h["kind"] == "disc":
            horn = cyl_y(10.2, s["h0"] - 3.0, s["h0"] - 0.02)
            lift = 0.0
        else:
            horn = M.batch_hull([cyl_y(3.6, s["h0"] - 1.0, s["ht"]), cyl_y(2.2, s["h0"] - 1.0, s["ht"], x=15.0), cyl_y(2.2, s["h0"] - 1.0, s["ht"], x=-15.0)])
            horn = horn.rotate((0, 90.0, 0)) if j in ("neck_pitch", "head_pitch") else horn
            lift = h["depth"] + 0.15
        fixed = parts[pname(P.CARRIER[j], side)] + servos[tag] + place(horn, T)
        axis = T[:3, :3] @ np.array([0, 1.0, 0])
        mouth = np.array(MOUTH[j], float) * (np.array([1, -1, 1]) if side == "right" else 1)
        worst = 0.0
        for d in np.linspace(60.0, 0.0, 61):
            worst = max(worst, vol(fixed, child.translate(tuple(axis * lift - mouth * d))))
        for a in np.linspace(lift, 0.0, 6):
            worst = max(worst, vol(fixed, child.translate(tuple(axis * a))))
        how = "straight on" if not lift else f"{lift:.2f} mm off to the idler side, then dropped onto the horn"
        print(f"   {check(worst < 0.3, f'bracket {tag}')} {tag:18s} {pname(j, side):14s} worst overlap on the way {worst:.2f} mm3 ({how})")

    # ------------------------------------------------------------------ 6. hip-yaw pivots
    print("\n6. hip-yaw pivots")
    frame = parts["trunk_frame_upper"] + parts["trunk_frame_lower"]
    hw_all = P.hardware()
    for side in ("left", "right"):
        k, T = side_T("hip_yaw", side)
        x, y = T[0, 3], T[1, 3]
        link = parts[f"{side}_hip_yaw"]
        piv = hw_all[f"hw_{side}_hip_yaw_pivot"][0]
        run = max(vol(frame, piv.translate(tuple(np.array(d) * (RUN - EPS)))) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)))
        zb = P.PIVOT_Z + P.PIVOT_GAP
        tip = zb - P.PIVOT_BUSH - BUSH["flange_t"] - 0.5 + P.PIVOT_BOLT          # where an M3 x 20's tip ends
        thread = tip - zb
        core = cyl_z(1.2, zb + 0.05, tip, x=x, y=y)
        pilot = vol(link, core)                                                    # must be open (pilot hole)
        wall = vol(link, cyl_z(2.6, zb + 0.5, tip - 0.5, x=x, y=y) - cyl_z(1.45, zb, tip, x=x, y=y))
        wall /= (cyl_z(2.6, zb + 0.5, tip - 0.5, x=x, y=y) - cyl_z(1.45, zb, tip, x=x, y=y)).volume()
        play_lo = P.PIVOT_BUSH - (P.LOWER["z"][1] - P.LOWER["z"][0]) - P.PIVOT_GAP
        hole = vol(parts["odm_body_middle_bottom"], cyl_z(BUSH["flange_r"] + 0.6, 330.0, P.LOWER["z"][0], x=x, y=y))
        # the link goes in sideways under the floor, 1.5 mm low (clear of the horn), then lifts onto the horn
        horn = place(M.batch_hull([cyl_y(3.6, CAD[k]["h0"] - 1.0, CAD[k]["ht"]), cyl_y(2.2, CAD[k]["h0"] - 1.0, CAD[k]["ht"], x=15.0),
                                   cyl_y(2.2, CAD[k]["h0"] - 1.0, CAD[k]["ht"], x=-15.0)]), T)
        fixed = frame + servos[f"{side}_hip_yaw"] + horn
        sgn = 1.0 if side == "left" else -1.0
        worst = max(vol(fixed, link.translate((0, sgn * d, -1.5))) for d in np.linspace(60.0, 0.0, 61))
        worst = max([worst] + [vol(fixed, link.translate((0, 0, -a))) for a in np.linspace(1.5, 0.0, 6)])
        ok = run < 0.05 and pilot < 0.05 and wall > 0.95 and thread >= 8.0 and hole < 0.05 and worst < 0.3
        print(f"   {check(ok, f'pivot {side}')} {side:5s} bushing {P.PIVOT_BUSH:g} mm in the plate at +-{RUN - EPS:.2f}: {run:.2f}  M3 x {P.PIVOT_BOLT:g}: {thread:.1f} mm of thread in a "
              f"solid boss ({100 * wall:.0f}% plastic round it)  thrust-washer room {P.PIVOT_GAP:.1f}-{P.PIVOT_GAP + CAD[k]['spread']:.1f} mm above the plate + "
              f"{play_lo:.1f}-{play_lo - CAD[k]['spread']:.1f} mm below = {P.PIVOT_GAP + play_lo:.1f} mm  "
              f"shell hole {hole:.2f}  link slides in {worst:.2f}")

    # ------------------------------------------------------------------ 7. printed part against printed part
    print("\n7. printed fits: how far the part can move each way before it touches (mm; free = more than 0.5)")
    D = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}

    def clr(A, B):
        out = {}
        for kk, d in D.items():
            c = 0.0
            for st in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
                if vol(A, B.translate(tuple(st * np.array(d)))) > 0.05:
                    break
                c = st
            out[kk] = c
        return out

    ear_plug = lambda n: parts[n] ^ P.cyl_y(15.1, -200, 200, x=float(__import__("head13").EAR_X), z=float(__import__("head13").HC[2]))
    FITS = [  # fixed part, moving part, class name, class value, directions in which the moving part is seated (0 expected)
        ("trunk_frame_upper", "trunk_frame_lower", "SLIDE", SLIDE, ("+z",)),
        ("head_base", "head_top", "SLIDE", SLIDE, ("-z",)),
        ("head_top", "face_plate", "SLIDE", SLIDE, ()),
        ("head_top", "ear_l plug", "SLIDE", SLIDE, ("-y",)),
        ("head_top", "ear_r plug", "SLIDE", SLIDE, ("+y",)),
        ("head_base", "head_plate", "FREE", FREE, ("+z",)),
        ("trunk_frame_upper", "odm_body_middle_top", "FREE", FREE, ("-z",)),
        ("trunk_frame_upper", "odm_body_front", "FREE", FREE, ("-x",)),
        ("trunk_frame_upper", "odm_body_back", "FREE", FREE, ("+x",)),
        ("trunk_frame_lower", "odm_body_middle_bottom", "FREE", FREE, ("+z",)),
        ("trunk_frame_upper", "deck", "FREE", FREE, ("-z",)),
        ("odm_body_middle_top", "top_hatch", "FREE", FREE, ("-z",)),
        ("left_thigh", "odm_left_cache", "FREE", FREE, ("-y",)),
        ("right_thigh", "odm_right_cache", "FREE", FREE, ("+y",)),
    ]
    for a, b, cname, cval, seats in FITS:
        B = ear_plug(b.split()[0]) if b.endswith("plug") else parts[b]
        c = clr(parts[a], B)
        bad = [kk for kk, v in c.items() if v < cval - EPS - 1e-9 and not (kk in seats)]
        txt = "  ".join(f"{kk} {'free' if v >= 0.5 else ('seat' if kk in seats and v < 0.05 else f'{v:.2f}')}" for kk, v in c.items())
        print(f"   {check(not bad, f'fit {a} / {b}: tight in ' + ','.join(bad))} {b:24s} on {a:20s} {cname} {cval:.2f}:  {txt}")

    # ------------------------------------------------------------------ 8. assembly paths
    print("\n8. assembly paths: overlap on the way to its place (mm3; 0 = free)")

    def path(mover, fixed, d, dist=45.0, n=90):
        F = M.batch_boolean(fixed, mf.OpType.Add)
        return max(vol(F, mover.translate(tuple(sd * np.array(d, float)))) for sd in np.linspace(dist / n, dist, n))

    fr = [parts["trunk_frame_upper"], parts["trunk_frame_lower"], parts["deck"]]
    legs = [parts[f"{s_}_hip_yaw"] for s_ in ("left", "right")] + [servos[f"{s_}_hip_roll"] for s_ in ("left", "right")]
    PATHS = [
        ("keel half raised into the floor's socket", "trunk_frame_lower", [parts["trunk_frame_upper"]], (0, 0, -1)),
        ("deck lowered onto its posts", "deck", [parts["trunk_frame_upper"]], (0, 0, 1)),
        ("top shell lowered over the frame", "odm_body_middle_top", fr, (0, 0, 1)),
        ("bottom shell raised from below", "odm_body_middle_bottom", fr + legs, (0, 0, -1)),
        ("front plate pushed on from the front", "odm_body_front", fr + [parts["odm_body_middle_top"], parts["odm_body_middle_bottom"]], (1, 0, 0)),
        ("back plate pushed on from behind", "odm_body_back", fr + [parts["odm_body_middle_top"], parts["odm_body_middle_bottom"]], (-1, 0, 0)),
        ("roof hatch lowered", "top_hatch", [parts["odm_body_middle_top"]], (0, 0, 1)),
        ("head base lowered onto the head plate", "head_base", [parts["head_plate"], parts["head_mount"], servos["head_yaw"]], (0, 0, 1)),
        ("head top lowered onto the base", "head_top", [parts["head_base"], parts["head_plate"]], (0, 0, 1)),
        ("face plate pushed in from the front", "face_plate", [parts["head_top"], parts["head_base"]], (1, 0, 0)),
        ("left ear cap pressed in", "ear_l", [parts["head_top"], parts["head_base"]], (0, 1, 0)),
        ("right ear cap pressed in", "ear_r", [parts["head_top"], parts["head_base"]], (0, -1, 0)),
        ("left hip cover onto the thigh", "odm_left_cache", [parts["left_thigh"]], (0, 1, 0)),
        ("right hip cover onto the thigh", "odm_right_cache", [parts["right_thigh"]], (0, -1, 0)),
    ]
    for label, mover, fixed, d in PATHS:
        v = path(parts[mover], fixed, d)
        print(f"   {check(v < 0.5, f'path: {label}')} {label:42s} {v:8.2f}")

    # ------------------------------------------------------------------ 9. symmetry
    print("\n9. symmetry")
    worst = 0.0
    for n in ("hip_yaw", "pelvis", "thigh", "shin", "foot"):
        a, b = parts[f"left_{n}"], parts[f"right_{n}"].mirror((0, 1, 0))
        worst = max(worst, (a - b).volume() + (b - a).volume())
    print(f"   {check(worst < 1.0, 'left/right parts differ')} right-hand leg parts are mirror images of the left-hand ones (largest difference {worst:.2f} mm3)")

    # ------------------------------------------------------------------ 10. printing
    print("\n10. printing")
    bad = print13.check_roofs()
    print(f"   {check(not bad, 'a pocket ceiling does not face up as printed')} every servo pocket's relieved face is its ceiling in the print orientation")
    print(f"   idler bolts: MG996R joints M3 x 10 (longest that fits {K.idler_bolt('MG996R')[0]:.1f}), MG90S joints M3 x 14 (longest {K.idler_bolt('MG90S')[0]:.1f})")

    # ------------------------------------------------------------------ 11. bought boards
    print("\n11. bought boards (largest sizes on sale, with their plugs on)")
    import elec13
    import head13 as H
    envs = {n: e for n, (e, link) in elec13.board_envs().items()}
    for n in ("comp_battery_2x18650", "comp_switch_kcd1", "comp_imu_mpu6050", "comp_pir_hcsr501", "comp_speaker_40"):
        envs[n] = load(n)
    trunk = [parts[n] for n in ("trunk_frame_upper", "trunk_frame_lower", "deck", "odm_body_middle_top", "odm_body_middle_bottom",
                                "odm_body_front", "odm_body_back", "odm_battery_pack_lid", "top_hatch")]
    trunk += [servos[n] for n in ("left_hip_yaw", "right_hip_yaw", "neck_pitch")]
    head = [parts[n] for n in ("head_top", "head_base", "face_plate", "ear_l", "ear_r", "head_plate")]
    T_, Hh = M.batch_boolean(trunk, mf.OpType.Add), M.batch_boolean(head, mf.OpType.Add)
    names = sorted(envs)
    for n in names:
        home = Hh if n in ("comp_oled13", "comp_esp32cam") else T_
        v = vol(envs[n], home)
        other = max([vol(envs[n], envs[m]) for m in names if m != n])
        print(f"   {check(v < 0.5 and other < 0.5, f'{n} does not have its room')} {n:22s} overlap with the printed parts {v:6.2f} mm3, with another bought part {other:5.2f}")

    def ray(man, o, d, far=200.0, r=0.05):
        """distance from o along axis direction d to the first surface of man (a thin probe is intersected)"""
        o, d = np.array(o, float), np.array(d, float)
        ax = int(np.argmax(np.abs(d)))
        lo, hi = o - r, o + r
        lo[ax], hi[ax] = min(o[ax], o[ax] + d[ax] * far), max(o[ax], o[ax] + d[ax] * far)
        hit = man ^ box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
        if hit.is_empty():
            return far
        b = np.array(hit.bounding_box())
        return (b[ax] - o[ax]) if d[ax] > 0 else (o[ax] - b[ax + 3])

    # ESP32-CAM: 27.0 x 40.5 mm board (26.8 to 27.2), pin-header plastic to 12.7 mm from its centre line behind it,
    # solder points to 12.3 mm in front
    base, plate, top = parts["head_base"], parts["face_plate"], parts["head_top"]
    xm, zq = H.CAM_X1 - H.CAM_T / 2, H.CAM_SEAT + 10.0
    half = [ray(base, (xm, H.CAM_Y, zq), (0, s, 0)) for s in (1, -1)]
    back = [ray(base, (H.CAM_X1 - H.CAM_T - 1.0, H.CAM_Y, zq), (0, s, 0)) for s in (1, -1)]
    front = [ray(base, (H.CAM_X1 + 1.0, H.CAM_Y, zq), (0, s, 0)) for s in (1, -1)]
    slot = ray(base, (H.CAM_X1 - H.CAM_T + 0.01, H.CAM_Y + 13.4, zq), (1, 0, 0))
    seat = [H.CAM_SEAT + 30 - ray(base, (xm, H.CAM_Y + dy, H.CAM_SEAT + 30), (0, 0, -1)) for dy in (-13.4, -7, 0, 7, 13.4)]
    def under(dy):                                 # plastic left between the seat and the head's outside
        col = np.array((base ^ box(xm - 0.05, xm + 0.05, H.CAM_Y + dy - 0.05, H.CAM_Y + dy + 0.05, H.CAM_SEAT - 15, H.CAM_SEAT)).bounding_box())
        return H.CAM_SEAT - col[2]
    skin = min(under(dy) for dy in (-13.4, -7, 0, 7, 13.4))
    rail_top = H.CAM_SEAT + 60 - ray(base, (H.CAM_X1 + 1.0, H.CAM_Y + 14.5, H.CAM_SEAT + 60), (0, 0, -1))
    roof = H.CAM_SEAT + 30 + min(ray(top, (xm, H.CAM_Y + dy, H.CAM_SEAT + 30), (0, 0, 1)) for dy in (-13.4, 0, 13.4))
    play = sum(half) - 27.0
    ok = (0.4 - EPS <= play <= 0.6 + EPS and min(back) >= 12.7 + 0.3 - EPS and max(back) <= 13.5 - 0.45 and min(front) >= 12.3 + 0.3 - EPS
          and max(front) <= 13.5 - 0.7 and 1.9 <= slot <= 2.1 and max(seat) - min(seat) < 0.05 and abs(seat[0] - H.CAM_SEAT) < 0.05
          and skin >= 1.5 - EPS and rail_top - H.CAM_SEAT >= 20 and roof - (H.CAM_SEAT + 40.5 + 6.0) >= 1.0)
    print(f"   {check(ok, 'ESP32-CAM rails')} ESP32-CAM rails: slot {sum(half):.2f} wide x {slot:.2f} for a 27.0 x 1.0-1.6 mm board (side play {play:.2f}); "
          f"lips hold {13.5 - max(back):.2f} mm of each edge behind and {13.5 - max(front):.2f} in front, {min(back) - 12.7:.2f} clear of the pin headers; "
          f"seat flat at z {seat[0]:.2f}, {skin:.2f} mm of skin under it; rails {rail_top - H.CAM_SEAT:.1f} mm tall; "
          f"{roof - (H.CAM_SEAT + 40.5 + 6.0):.1f} mm under the roof with 6 mm of risers")
    r_back = ray(plate, (H.FACE_X - H.FACE_T + 0.05, H.CAM_Y, H.CAM_Z), (0, 0, 1))
    r_front = ray(plate, (H.FACE_X + 1.15, H.CAM_Y, H.CAM_Z), (0, 1, 0))
    rim = ray(plate - box(-999, 999, -999, 999, -999, H.CAM_Z + r_front + 0.02), (H.FACE_X + 0.6, H.CAM_Y, H.CAM_Z + r_front + 0.03), (0, 0, 1), far=30)
    cone = lambda tip, deg: M.cylinder(60.0, 1.0, 1.0 + 60.0 * np.tan(np.radians(deg / 2)), 64).transform(
        np.array([[0, 0, 1, H.CAM_X1 + tip], [0, 1, 0, H.CAM_Y], [1, 0, 0, H.CAM_Z]], float))
    seen = vol(cone(8.0, 66.0), Hh)
    ok = r_back >= 4.3 and r_front >= r_back + 0.5 and seen < 0.5
    print(f"   {check(ok, 'camera port')} camera port at z {H.CAM_Z:.1f} = seat + {H.CAM_LENS:.1f} (risers of 1.5 mm bring a lower camera up): "
          f"{2 * r_back:.1f} mm at the back, {2 * r_front:.1f} at the front; a 66 deg view from an 8 mm tall camera is blocked by {seen:.2f} mm3")
    # display: boards 33.5 to 35.6 mm wide, 33.5 to 33.8 high, 2.7 to 3.8 thick, lit area 29.4 x 14.7 mm
    xb = H.FACE_X - H.FACE_T
    bw, bh = H.DSP["board"]
    aw, ah = H.DSP["active"]
    z0 = H.SCREEN_Z - H.DSP_DROP - bh / 2
    depth = ray(plate, (xb - 0.05, bw / 2 - 0.8, H.SCREEN_Z), (-1, 0, 0)) + 0.05
    wide = sum(ray(plate, (xb - 1.5, 0, z0 + 3.0), (0, s, 0)) for s in (1, -1))
    stop = z0 + 5 - ray(plate, (xb - 1.5, 0, z0 + 5), (0, 0, -1))
    win_z = [ray(plate, (xb + 0.8, 0, H.SCREEN_Z), (0, 0, s)) for s in (1, -1)]
    win_y = [ray(plate, (xb + 0.8, 0, H.SCREEN_Z), (0, s, 0)) for s in (1, -1)]
    room = box(xb - H.DSP_GAP + 0.02, xb - 0.02, -bw / 2, bw / 2, z0 + 0.02, z0 + bh + 1.5)
    drop = max(vol(Hh, room.translate((0, 0, float(dz)))) for dz in np.linspace(0, 8, 9))       # slid down from above? no: plate is glued in with it
    ok = (depth >= 3.8 + 0.15 and wide >= bw + 0.5 and abs(stop - z0) < 0.05 and min(win_z) >= ah / 2 + 0.9 and min(win_y) >= aw / 2 + 0.9
          and vol(Hh, room) < 0.5)
    print(f"   {check(ok, 'display channel')} display channel: {depth:.2f} deep for a 2.7-3.8 mm module (wedges take up the rest), {wide:.2f} wide for {bw:.1f}; "
          f"board rests at z {stop:.2f}, its middle {H.DSP_DROP:.1f} below the window's; window {2 * min(win_y):.1f} x {sum(win_z):.1f} for a lit area of {aw:.1f} x {ah:.1f}")
    # closing the head with both boards in: the top half (with plate and display) comes straight down
    mov = M.batch_boolean([parts[n] for n in ("head_top", "face_plate", "ear_l", "ear_r")] + [envs["comp_oled13"]], mf.OpType.Add)
    fix = [parts["head_base"], parts["head_plate"], envs["comp_esp32cam"]]
    v = path(mov, fix, (0, 0, 1), dist=40.0, n=40)
    print(f"   {check(v < 0.5, 'head cannot be closed with the boards in')} head top with face plate and display lowered onto the base with the camera board in: overlap on the way {v:.2f} mm3")
    # the face plate goes into the top half with the display already in its channel
    v = path(parts["face_plate"] + envs["comp_oled13"], [parts["head_top"], parts["head_base"]], (1, 0, 0))
    print(f"   {check(v < 0.5, 'face plate with the display in it cannot be pushed in')} face plate pushed in from the front with the display in its channel: overlap on the way {v:.2f} mm3")
    # jumper plugs on the camera board's two pin rows (16.5 mm behind the board) and on the display's 4 pins
    x0 = H.CAM_X1 - H.CAM_T
    # (a pin's plug is 2.6 mm wide: on a pin h mm above the board's lower edge it reaches down to h - 1.3)
    low = []
    for s in (1, -1):
        zone = box(x0 - 16.5, x0 - 2.4, H.CAM_Y + s * 11.43 - 1.3, H.CAM_Y + s * 11.43 + 1.3, H.CAM_SEAT + 0.05, H.CAM_SEAT + 46.5)
        hit = (Hh + envs["comp_oled13"]) ^ zone
        low.append(0.0 if hit.is_empty() else float(np.array(hit.bounding_box())[5] - H.CAM_SEAT))
    # the rows are 8 pins at 2.54 mm: whatever the lowest pin's height, the second-lowest is 5 mm or more up
    ok = max(low) + 1.3 <= 5.0 - 0.5
    print(f"   {check(ok, 'no room for plugs behind the camera board')} plugs on the camera board's pins (16.5 mm behind it, any riser): behind the outer row the head's floor "
          f"rises {low[0]:.1f} mm above the seat, behind the inner row a head-plate screw boss stands {low[1]:.1f} mm above it: a straight plug fits every pin "
          f"{max(low) + 1.3:.1f} mm or more above the board's lower edge, which is every pin except possibly the lowest one of a row (5 V and GND are at the lens end)")
    # deck and battery
    zt = P.DECK_Z + P.DECK["t"]
    solid_ = T_ + parts["neck"] if "neck" in parts else T_
    # free height over the deck where plugs stand: over the ESP32 at the back, over the servo pins in front
    spots = [(x, y) for x in (-102, -90, -78) for y in (-27, 0, 27)] + [(x, y) for x in (-43, -35) for y in (-31, 0, 31)]
    head_room = min(4.0 + ray(solid_, (x, y, zt + 4.0), (0, 0, 1)) for x, y in spots)
    batt = envs["comp_battery_2x18650"]
    rest = M.batch_boolean([p for n, p in zip(("u", "l", "deck", "mt", "mb", "front"), trunk[:6])] + trunk[9:], mf.OpType.Add)
    bb_ = np.array(batt.bounding_box())
    lift = P.BATT_SILL + 0.05                      # raised over the sill, then straight back
    way = vol(rest, box(bb_[0] - 95.0, bb_[3], bb_[1], bb_[4], bb_[2] + lift, bb_[5] + lift))
    sill = vol(parts["trunk_frame_upper"], box(bb_[0] - 5.0, bb_[0], bb_[1] + 2, bb_[4] - 2, bb_[2] + 0.05, bb_[2] + 30)) > 20.0
    ok = head_room >= 24.2 and way < 0.5 and sill and P.DECK_Z - bb_[5] >= P.BATT_SILL + 0.25
    print(f"   {check(ok, 'deck headroom / battery way')} deck: {head_room:.1f} mm free above it (jumper plugs on an ESP32 need 24.2, servo plugs on a PCA9685 24.0); "
          f"battery holder: {P.DECK_Z - bb_[5]:.1f} mm under the deck, a {P.BATT_SILL} mm sill behind it; lifted over the sill it slides out to the back "
          f"with back plate and inner lid off (overlap {way:.2f} mm3)")

    print("\nAUDIT:", "all fits, fasteners and assembly paths pass" if not fails else f"{len(fails)} FAILURES")
    for f in fails:
        print("  FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
