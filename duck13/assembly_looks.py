"""How the bought parts look in the 3D assembly page and the films: servos, horns, boards.

Own simple drawings, each inside the envelope that the clearance checks use (parts/comp_*.stl, servokit.CAD).
Every function returns [(material, solid), ...].
"""
import numpy as np
import manifold3d as mf

import elec13
import head13 as H
import parts13 as P
import servokit as K
from servokit import box, cyl_y, cyl_z, M


def add(ms):
    return M.batch_boolean(list(ms), mf.OpType.Add)


def cyl_x(r, x0, x1, y=0.0, z=0.0):
    return M.cylinder(x1 - x0, r, r, 48).rotate((0, 90, 0)).translate((x0, y, z))


def rbox(x0, x1, y0, y1, z0, z1, r=1.0):
    return M.batch_hull([cyl_z(r, z0, z1, x=x, y=y) for x in (x0 + r, x1 - r) for y in (y0 + r, y1 - r)])


def servo_look(kind):
    """a servo in its own frame"""
    s = K.CAD[kind]
    W, L, Hb, off = s["W"], s["L"], s["Hb"], s["off"]
    big = kind == "MG996R"
    zc = L / 2 - off
    top = -1.6 if big else -4.2
    y_tab = -(Hb - s["tab_u"])
    case = box(-W / 2, W / 2, -Hb, top, -off, L - off)
    for y in (-Hb + (9 if big else 5), top - (8 if big else 5)):                   # the seams of a real case
        case -= box(-W, W, y - .15, y + .15, -off - 1, L - off + 1) - box(-W / 2 + .3, W / 2 - .3, y - 1, y + 1, -off + .3, L - off - .3)
    span = s["holes"][0] / 2 + 3.5
    tab = box(-W / 2, W / 2, y_tab, y_tab + 2.5, zc - span, zc + span)
    for x, z, _ in K.tab_holes(kind):
        tab -= cyl_y(2.2 if big else 1.0, y_tab - 1, y_tab + 4, x=x, z=z)
    if big:
        tower = M.batch_hull([cyl_y(6.5, top, 0), cyl_y(5, top, 0, z=11)])
    else:
        tower = cyl_y(W / 2 - .05, top, 0) + cyl_y(2.6, top, 0, z=W / 2 + 1.4)
    y0, y1 = -Hb + (12 if big else 7), top - (11 if big else 7)
    label = box(-W / 2 - .02, -W / 2 + .1, y0, y1, -off + 4, L - off - 4) + box(W / 2 - .1, W / 2 + .02, y0, y1, -off + 4, L - off - 4)
    return [("servo" if big else "servoblue", case + tab + tower), ("gold" if big else "white", cyl_y(2.9 if big else 2.3, -.5, s["h0"] - .2)), ("label", label)]


def horn_look(kind, turn):
    s, h = K.CAD[kind], K.HORN[kind]
    if h["kind"] == "disc":
        d = cyl_y(10, s["h0"] - 2.6, s["h0"] - .02) + cyl_y(4.6, s["h0"] - 5.5, s["h0"] - 2)
        for a in np.pi / 4 + np.arange(4) * np.pi / 2:
            d -= cyl_y(1.3, s["h0"] - 4, s["h0"] + 1, x=7 * np.cos(a), z=7 * np.sin(a))
        return [("silver", d - cyl_y(1.5, s["h0"] - 7, s["h0"] + 1))]
    y0, y1 = s["h0"] - .4, s["ht"] - .02
    d = M.batch_hull([cyl_y(3.6, y0, y1), cyl_y(2.1, y0, y1, x=15), cyl_y(2.1, y0, y1, x=-15)])
    for x in (-13, -10.7, -8.5, 8.5, 10.7, 13):
        d -= cyl_y(.6, y0 - 1, y1 + 1, x=x)
    if not turn:
        return [("white", d)]
    d = d.rotate((0, 90, 0))                    # neck and head pitch: upright, and its lower arm cut off
    return [("white", d - box(-9, 9, y0 - 1, y1 + 1, 5.5, 30))]


def pins(x0, x1, y0, y1, z0, z1, pitch=2.54):
    nx, ny = max(1, int(round((x1 - x0) / pitch))), max(1, int(round((y1 - y0) / pitch)))
    xs = [x0 + (i + .5) * (x1 - x0) / nx for i in range(nx)]
    ys = [y0 + (j + .5) * (y1 - y0) / ny for j in range(ny)]
    return add(box(x - .32, x + .32, y - .32, y + .32, z0, z1) for x in xs for y in ys)


def board_look(env, screen):
    """name -> look, for every bought board; env: name -> envelope solid"""
    zt = P.DECK_Z + P.DECK["t"]
    b = {n: np.array(m.bounding_box()) for n, m in env.items()}
    o = {}

    x0, y0, _, x1, y1, _ = b["comp_esp32_devkit"]                                    # pins up
    z = zt + 3.2
    o["comp_esp32_devkit"] = [
        ("pcbdark", rbox(x0, x1, y0, y1, z, z + 1.6)),
        ("silver", box(x0 + 5, x1 - 5, y0 + 1, y0 + 19, zt + .1, z) + box(x0 + 10.5, x1 - 10.5, y1 - 6, y1, zt + .4, z)),
        ("black", box(x0 + .3, x0 + 2.8, y0 + 4, y1 - 4, z + 1.6, z + 4.1) + box(x1 - 2.8, x1 - .3, y0 + 4, y1 - 4, z + 1.6, z + 4.1)),
        ("gold", pins(x0 + .3, x0 + 2.8, y0 + 4, y1 - 4, z + 4.1, z + 10) + pins(x1 - 2.8, x1 - .3, y0 + 4, y1 - 4, z + 4.1, z + 10))]

    x0, y0, _, x1, y1, _ = b["comp_pca9685"]
    z = zt + 1.8
    rows = [(x0 + 1 + i * 2.7, x0 + 3.4 + i * 2.7) for i in range(3)]
    grp = [(y0 + 7 + g * 12.6, y0 + 17.2 + g * 12.6) for g in range(4)]
    o["comp_pca9685"] = [("pcbblue", rbox(x0, x1, y0, y1, z, z + 1.6))]
    for (a, c), mt in zip(rows, ("black", "red", "yellow")):
        o["comp_pca9685"].append((mt, add(box(a, c, p, q, z + 1.6, z + 4.1) for p, q in grp)))
    o["comp_pca9685"] += [("gold", add(pins(a, c, p, q, z + 4.1, z + 10) for a, c in rows for p, q in grp)),
                          ("terminal", box(x1 - 8.2, x1 - .4, -5, 5, z + 1.6, z + 11)),
                          ("black", box(x1 - 14.5, x1 - 10, -3.6, 3.6, z + 1.6, z + 2.8))]

    x0, y0, z0, x1, y1, z1 = b["comp_imu_mpu6050"]
    o["comp_imu_mpu6050"] = [("pcbblue", rbox(x0, x1, y0, y1, z0, z0 + 1.4, .6)),
                             ("black", box((x0 + x1) / 2 - 2, (x0 + x1) / 2 + 2, -2, 2, z0 + 1.4, z0 + 2.3))]

    x0, y0, z0, x1, y1, z1 = b["comp_battery_2x18650"]
    tray = box(x0, x1, y0, y1, z0, z0 + 14) - box(x0 + 2, x1 - 2, y0 + 1.5, y1 - 1.5, z0 + 1.5, z1)
    o["comp_battery_2x18650"] = [
        ("black", tray), ("cell", cyl_x(9.1, x0 + 5, x1 - 5, y=-9.7, z=z0 + 11) + cyl_x(9.1, x0 + 5, x1 - 5, y=9.7, z=z0 + 11)),
        ("silver", cyl_x(3.2, x1 - 5, x1 - 2.5, y=-9.7, z=z0 + 11) + cyl_x(3.2, x0 + 2.5, x0 + 5, y=9.7, z=z0 + 11))]

    x0, y0, z0, x1, y1, z1 = b["comp_belly_bay"]                                     # buck converter and voice board
    z = z1 - 4
    o["comp_belly_bay"] = [
        ("foam", box(x0 + 8, x1 - 6, y0 + 4, -4, z1 - 3, z1) + box(x0 + 8, x1 - 6, 3, y1 - 4, z1 - 3, z1)),
        ("pcbblue", box(x0 + 3, x1 - 1, y0 + 1, -1, z - .6, z + 1)), ("pcbdark", box(x0 + 5, x1 - 3, 1, y1 - 1, z - .6, z + 1)),
        ("silver", cyl_z(4.6, z - 14, z - .6, x=x0 + 11, y=y0 + 9) + cyl_z(4.6, z - 14, z - .6, x=x1 - 9, y=y0 + 9)),
        ("black", box(x0 + 21, x1 - 18, y0 + 8, y0 + 23, z - 12, z - .6) + box(x0 + 18, x0 + 28, 10, 20, z - 2.4, z - .6)),
        ("terminal", box(x0 + 5, x0 + 13, -14, -3, z - 10, z - .6))]

    x0, y0, z0, x1, y1, z1 = b["comp_pir_hcsr501"]
    c, xb = elec13.PIR["z"], x0 + 17.6
    dome = M.sphere(11.5, 64).translate((x1 - 11.55, 0, c)) ^ box(x1 - 11.55, x1, -20, 20, c - 20, c + 20)
    o["comp_pir_hcsr501"] = [
        ("pcbgreen", box(xb - 1.6, xb - .05, y0, y1, z0, z1)), ("white", dome + cyl_x(11.5, xb - .05, x1 - 11.5, z=c)),
        ("orange2", cyl_x(3.2, xb - 7, xb - 1.6, y=8, z=c - 5) + cyl_x(3.2, xb - 7, xb - 1.6, y=8, z=c + 5)),
        ("black", box(xb - 11, xb - 1.6, -12, -4, c - 8, c + 8))]

    x0, y0, z0, x1, y1, z1 = b["comp_speaker_40"]
    sx, sy = (x0 + x1) / 2, (y0 + y1) / 2
    o["comp_speaker_40"] = [
        ("steel", cyl_z(20.2, z0, z0 + 3, x=sx, y=sy) + M.batch_hull([cyl_z(19, z0 + 3, z0 + 3.1, x=sx, y=sy), cyl_z(12.9, z0 + 6, z0 + 9, x=sx, y=sy)])),
        ("black", cyl_z(12.6, z0 + 9, z0 + 18, x=sx, y=sy))]

    x0, y0, z0, x1, y1, z1 = b["comp_switch_kcd1"]
    sx, sz = (x0 + x1) / 2, (z0 + z1) / 2
    o["comp_switch_kcd1"] = [
        ("black", env["comp_switch_kcd1"]),
        ("red", M.batch_hull([box(sx - 7, sx + 7, y1 - .5, y1, sz - 4.5, sz + 4.5), box(sx - 7, sx - 6, y1, y1 + 1.6, sz - 4.5, sz + 4.5)]))]

    x0, y0, z0, x1, y1, z1 = b["comp_oled13"]
    xf = H.FACE_X - H.FACE_T
    o["comp_oled13"] = [
        ("pcbblue", box(xf - 3.9, xf - 2.3, y0, y1, z0, z0 + 33.8)), ("glass", box(xf - 2.3, xf - .75, y0 + .6, y1 - .6, z0 + 5, z0 + 30)),
        ("screen", screen.translate((-.1, 0, 0))), ("gold", add(cyl_x(.35, xf - 13, xf - 3.9, y=-3.81 + 2.54 * i, z=z0 + 32) for i in range(4)))]

    e, cs = H.CAM_HALF, H.CAM_SEAT
    a1, a0, y, cz = H.CAM_X1 - .2, H.CAM_X1 - H.CAM_T + .2, H.CAM_Y, H.CAM_Z
    o["comp_esp32cam"] = [
        ("pcbdark", box(a0, a1, y - e, y + e, cs + .05, cs + 40.5)),
        ("silver", box(a0 - 3.3, a0, y - 9, y + 9, cs + 2, cs + 26) + box(a1, a1 + 2, y - 7.4, y + 7.4, cs + 19, cs + 34)),
        ("black", box(a0 - 2.6, a0, y - 12.6, y - 10.2, cs + 9, cs + 30) + box(a0 - 2.6, a0, y + 10.2, y + 12.6, cs + 9, cs + 30)
         + box(a1, a1 + 5, y - 4.2, y + 4.2, cz - 4.2, cz + 4.2) + cyl_x(3.6, a1 + 5, a1 + 8, y=y, z=cz)),
        ("glass", cyl_x(2.2, a1 + 7.9, a1 + 8.15, y=y, z=cz))]
    return o
