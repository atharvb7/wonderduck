"""Duck13 electronics mounts, run after mounts13.py.

Cuts the body shells and adds the printed parts that hold the real components, and writes each component's
envelope into parts.json (kind "component", trunk link), so fit13 checks the swinging legs and the neck against
it and qa13 checks no printed part overlaps it. Component envelopes are never printed.

  PIR   HC-SR501: board 32.2 x 24.3 mm, M2 holes 28 mm apart, Fresnel dome 23 mm dia, about 13 mm tall.
        Board screws to two bosses behind the front plate, the dome looks out through a 23.8 mm hole.
  speaker  40 mm (VC-02 kit): sits face down in a ring cradle in the belly shell, grille holes under it.
  switch   KCD1-101 rocker, panel cutout 19.4 x 13.2 (spec 19.0-19.2 x 12.8-13.0), left side of the body.
  battery  2 x 18650 holder (up to 79 x 42 x 22 mm) in the floor bay (rails in parts13.py).
  IMU   MPU6050 (GY-521) in the keyed deck tray (parts13.part_deck).
  hatch    a screwed cover for the roof opening behind the neck: lift it for the ESP32's USB port and boards.
  boards   ESP32 DevKit and PCA9685 on the deck with their plugs standing on them, the room in the belly kept for
           the buck converter and the voice board, and in the head the display module and the ESP32-CAM: all
           written as envelopes too, so the same two checks cover them.
"""
import json
import os

import manifold3d as mf
import numpy as np
import trimesh

import parts13 as P
from servokit import box, cyl_z, save, bb, M2_PILOT, M2_CLEAR, M

HERE = os.path.dirname(os.path.abspath(__file__))
PD = P.OUT
SEG = 64


def load(name):
    t = trimesh.load(os.path.join(PD, f"{name}.stl"))
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32),
                               tri_verts=np.asarray(t.faces, np.uint32))), t


def ray(t, o, d):
    loc, _, _ = t.ray.intersects_location([o], [d])
    return sorted(np.linalg.norm(loc - np.array(o, float), axis=1)) if len(loc) else []


def cyl_x(r, x0, x1, y=0.0, z=0.0):
    return M.cylinder(x1 - x0, r, r, SEG).rotate((0, 90, 0)).translate((x0, y, z))


def ring(r0, r1, z0, z1, x, y):
    return cyl_z(r1, z0, z1, x=x, y=y) - cyl_z(r0, z0 - 1, z1 + 1, x=x, y=y)


# ---------------------------------------------------------------- PIR on the front plate
PIR = dict(y=0.0, z=418.0, hole_r=11.9, relief=25.6, holes=28.0, board=(32.6, 24.6))


def pir(front, front_t):
    h = ray(front_t, [60.0, PIR["y"], PIR["z"]], [-1, 0, 0])
    x_out, x_in = 60.0 - h[0], 60.0 - h[1]             # outer / inner face of the front plate
    y, z = PIR["y"], PIR["z"]
    xb = x_in - 1.5                                    # board front face, on 1.5 mm bosses
    for sy in (1, -1):
        front += cyl_x(3.2, xb, x_in + 0.5, y=y + sy * PIR["holes"] / 2, z=z)
    rl = PIR["relief"] / 2
    front -= box(xb - 0.1, x_in + 5.0, y - rl, y + rl, z - rl, z + rl)               # lens base / flange relief
    front -= cyl_x(PIR["hole_r"], xb, x_out + 1, y=y, z=z)                          # dome window
    for sy in (1, -1):                                 # M2 pilots, slotted +-0.6 for 27.4-28.6 mm hole spacing
        yc = y + sy * PIR["holes"] / 2
        front -= M.batch_hull([cyl_x(M2_PILOT / 2, xb - 1, x_in + 6, y=yc + e, z=z) for e in (-0.6, 0.6)])
    bw, bh = PIR["board"]
    env = (box(xb - 1.6, xb - 0.05, y - bw / 2, y + bw / 2, z - bh / 2, z + bh / 2)             # PCB
           + box(xb - 1.6 - 16.0, xb - 1.6, y - 15.0, y + 15.0, z - 11.0, z + 11.0)           # parts + pins behind
           + cyl_x(11.6, xb, xb + 13.5, y=y, z=z))                                            # Fresnel dome
    return front, env, [dict(join="HC-SR501 PIR -> odm_body_front", screw="2 x M2 x 6 self-tapping (or M2 x 8 + nut)",
                             at_mm=[round(xb, 1), y, z])]


# ---------------------------------------------------------------- speaker in the belly
SPK = dict(x=-86.0, y=0.0, r_in=20.75, wall=1.8, grille_r=15.5, hole_r=1.25)


def speaker(bottom, bottom_t):
    x, y = SPK["x"], SPK["y"]
    zs = []
    for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        for rr in (0.0, 10.0, SPK["r_in"] + SPK["wall"]):
            h = ray(bottom_t, [x + rr * np.cos(a), y + rr * np.sin(a), 440.0], [0, 0, -1])
            zs.append(440.0 - h[0])
    z_led = max(zs) + 1.0                                  # flat ledge just above the highest inside point
    hull = M.batch_hull([bottom])
    r_in, r_out = SPK["r_in"], SPK["r_in"] + SPK["wall"]
    cradle = ring(r_in, r_out, 360.0, z_led + 10.0, x, y) + ring(17.0, r_in + 0.1, 360.0, z_led, x, y)
    bottom += cradle ^ hull
    holes = []
    for i in range(-8, 9):
        for j in range(-8, 9):
            px, py = x + 3.2 * (i + 0.5 * (j % 2)), y + 3.2 * 0.866 * j
            if (px - x) ** 2 + (py - y) ** 2 <= SPK["grille_r"] ** 2:
                holes.append(cyl_z(SPK["hole_r"], 360.0, z_led - 0.6, x=px, y=py))
    bottom -= M.batch_boolean(holes, mf.OpType.Add)
    env = cyl_z(20.3, z_led + 0.05, z_led + 6.0, x=x, y=y) + cyl_z(13.0, z_led + 6.0, z_led + 20.0, x=x, y=y)
    return bottom, env, z_led


# ---------------------------------------------------------------- rocker switch, left side wall
SW = dict(x=-75.0, z=468.0, cut=(19.4, 13.2))


def switch(top, top_t):
    yo = 60.0 - ray(top_t, [SW["x"], 60.0, SW["z"]], [0, -1, 0])[0]       # outer face
    yi = 60.0 - ray(top_t, [SW["x"], 60.0, SW["z"]], [0, -1, 0])[1]       # inner face
    cx, cz = SW["cut"]
    top -= box(SW["x"] - cx / 2, SW["x"] + cx / 2, yi - 1, yo + 1, SW["z"] - cz / 2, SW["z"] + cz / 2)
    if yo - yi > 2.0:                                   # snap clips grip a 1-2.5 mm panel: thin the wall to 2 mm
        top -= box(SW["x"] - 12.5, SW["x"] + 12.5, yi - 1, yo - 2.0, SW["z"] - 9.0, SW["z"] + 9.0)
    env = (box(SW["x"] - 9.4, SW["x"] + 9.4, yo - 2.0 - 19.0, yo - 2.05, SW["z"] - 6.4, SW["z"] + 6.4)
           + box(SW["x"] - 10.5, SW["x"] + 10.5, yo + 0.05, yo + 2.0, SW["z"] - 7.5, SW["z"] + 7.5))
    return top, env


# ---------------------------------------------------------------- roof hatch behind the neck
HATCH = dict(x_cut=-24.0, gap=0.3, lip=4.5, t=1.6)


def hatch(top, top_t):
    zr = 520.0 - ray(top_t, [-90.0, 0.0, 520.0], [0, 0, -1])[0]           # roof top surface
    zb = 520.0 - ray(top_t, [-90.0, 0.0, 520.0], [0, 0, -1])[1]           # roof underside
    zm = (zr + zb) / 2
    sec = M.batch_hull([top]).slice(zm) - top.slice(zm)                   # holes in the roof at mid thickness
    polys = sorted(sec.decompose(), key=lambda c: -c.area())
    opening = polys[0] ^ mf.CrossSection.square((200.0, 200.0)).translate((HATCH["x_cut"] - 200.0, -100.0))
    plug = opening.offset(-HATCH["gap"], mf.JoinType.Round)
    flange = opening.offset(HATCH["lip"], mf.JoinType.Round) ^ mf.CrossSection.square((200.0, 200.0)).translate(
        (HATCH["x_cut"] - 200.0, -100.0))
    lid = plug.extrude(zr - zb).translate((0, 0, zb)) + flange.extrude(HATCH["t"]).translate((0, 0, zr))
    b = bb(lid)
    pts = []
    xo0, yo0, xo1, yo1 = opening.bounds()
    for (px, py) in ((xo0 - HATCH["lip"] / 2 - 0.2, 12.0), (xo0 - HATCH["lip"] / 2 - 0.2, -12.0),
                     ((xo0 + xo1) / 2, yo1 + HATCH["lip"] / 2 + 0.2), ((xo0 + xo1) / 2, yo0 - HATCH["lip"] / 2 - 0.2)):
        if ray(top_t, [px, py, 530.0], [0, 0, -1]):                         # roof under this screw
            pts.append((px, py))
            lid -= cyl_z(M2_CLEAR / 2, zr - 1, zr + HATCH["t"] + 1, x=px, y=py)
            top -= cyl_z(M2_PILOT / 2, zb - 1, zr + 1, x=px, y=py)
    # finger notch at the front edge to lift it off
    lid -= cyl_z(5.0, zr + 0.8, zr + HATCH["t"] + 1, x=b[3] - 1.0, y=0.0)
    return top, lid, pts, (xo0, xo1, yo0, yo1)


# ---------------------------------------------------------------- the way the top shell comes down over the neck
# The neck link is a U that opens downwards.  A 6 mm bar of the roof (y -31..-25) used to run between its cheeks, so
# with the neck on the shell could not come down, and with the shell on first the neck's M3 x 14 pivot bolt could not
# go in (the side wall stands 6 mm from its head): no order of assembly worked.  The roof opening now also takes the
# idler side, so the shell drops over the finished neck: links, bolts, both sleeve halves, head mount and its servo.
NECK_WAY = dict(x=(-13.0, 26.0), y=(-45.2, -24.0), z=(480.0, 520.0))


def neck_way(top):
    (x0, x1), (y0, y1), (z0, z1) = NECK_WAY["x"], NECK_WAY["y"], NECK_WAY["z"]
    r = 3.0                                            # rounded outer corners: no crack starts there
    return top - M.batch_hull([cyl_z(r, z0, z1, x=x0 + r, y=y0 + r), cyl_z(r, z0, z1, x=x1 - r, y=y0 + r),
                               box(x0, x1, y1 - 1, y1, z0, z1)])


def board_envs():
    """envelopes of the bought boards, name -> (solid in the zero-pose world, link).  Sizes are the largest on sale,
    with the plugs that stand on them."""
    import head13 as H
    out = {}
    zt = P.DECK_Z + P.DECK["t"]
    # ESP32 DevKit (30 or 38 pin, up to 55.5 x 28.5 mm) lying on its back across the back of the deck, a jumper
    # plug on every pin: can 3.1 + board 1.6 + header 2.5 + plug 14 + 3 mm for the wire to bend = 24.2 mm
    out["comp_esp32_devkit"] = (box(-103.5, -75.0, -27.75, 27.75, zt + 0.05, zt + 24.2), "trunk")
    # PCA9685 (62.5 x 25.4 mm) across the front of the deck, its three rows of servo pins towards the back:
    # solder tails 1.8 + board 1.6 + header 2.5 + servo plug 14 + 4 mm for the lead to bend = 24 mm over the rows
    # and over the 6 control pins at each end; 16 mm over the rest (terminal block, capacitor)
    out["comp_pca9685"] = (box(-43.9, -18.5, -31.25, 31.25, zt + 0.05, zt + 16.0)
                           + box(-43.9, -33.9, -31.25, 31.25, zt + 0.05, zt + 24.0)
                           + box(-40.0, -22.4, -31.25, -27.5, zt + 0.05, zt + 24.0)
                           + box(-40.0, -22.4, 27.5, 31.25, zt + 0.05, zt + 24.0), "trunk")
    # belly, above the speaker and clear of every leg pose: room kept for the buck converter and the voice board
    # (the battery's zip tie runs under the floor above it)
    out["comp_belly_bay"] = (box(-111.0, -57.0, -35.0, 35.0, 409.0, 446.5)
                             - box(-120.0, -112.5 + 2.0, -27.5, 27.5, 400.0, 460.0), "trunk")
    # display module in the face plate's channel (front 1.2 mm left to the render's stand-in), up to a 1.5 mm
    # riser under it, and its 4 pins with plugs on behind the top edge
    xb = H.FACE_X - H.FACE_T
    bw, bh = H.DSP["board"]
    z0 = H.SCREEN_Z - H.DSP_DROP - bh / 2
    out["comp_oled13"] = (box(xb - H.DSP_GAP + 0.05, xb - 1.2, -bw / 2, bw / 2, z0 + 0.05, z0 + bh + 1.5)
                          + box(xb - H.DSP_GAP - 17.0, xb - H.DSP_GAP + 0.06, -5.3, 5.3, z0 + bh - 3.6, z0 + bh + 1.0), "head_yaw")
    # ESP32-CAM in its rails with 0 to 6 mm of risers under it; the camera itself stays at the port
    cs, e = H.CAM_SEAT, H.CAM_HALF
    x1, x0 = H.CAM_X1 - 0.2, H.CAM_X1 - H.CAM_T + 0.2
    ct = cs + 40.5 + 6.0
    out["comp_esp32cam"] = (box(x0, x1, H.CAM_Y - e, H.CAM_Y + e, cs + 0.05, ct)                        # board
                            + box(x0 - 3.4, x0, H.CAM_Y - 9.2, H.CAM_Y + 9.2, cs + 0.6, ct)             # ESP32 module
                            + box(x0 - 8.5, x0, H.CAM_Y - 12.7, H.CAM_Y - 10.1, cs + 8.0, ct - 2.0)     # pin headers
                            + box(x0 - 8.5, x0, H.CAM_Y + 10.1, H.CAM_Y + 12.7, cs + 8.0, ct - 2.0)
                            + box(x1, x1 + 2.2, H.CAM_Y - 7.6, H.CAM_Y + 7.6, cs + 18.0, ct)            # card slot, connector
                            + box(x1, x1 + 8.2, H.CAM_Y - 4.3, H.CAM_Y + 4.3, H.CAM_Z - 4.3, H.CAM_Z + 4.3), "head_yaw")   # camera
    return out


def main():
    info = json.load(open(os.path.join(HERE, "parts.json")))
    screws = json.load(open(os.path.join(HERE, "mounts.json")))
    for k in [k for k, v in info.items() if v.get("kind") == "component"]:
        del info[k]
    front, front_t = load("odm_body_front")
    bottom, bottom_t = load("odm_body_middle_bottom")
    top, top_t = load("odm_body_middle_top")

    front, pir_env, s = pir(front, front_t)
    screws += s
    bottom, spk_env, z_led = speaker(bottom, bottom_t)
    top, sw_env = switch(top, top_t)
    top, lid, pts, ob = hatch(top, top_t)
    top = neck_way(top)
    screws += [dict(join="top_hatch -> odm_body_middle_top", screw="M2 x 6 self-tapping, pan head", at_mm=[round(p[0], 1), round(p[1], 1)])
               for p in pts]

    bx = P.BATT["x"]
    bat_env = box(bx[0] + 1.0, bx[0] + 80.0, -21.0, 21.0, P.FLOOR_TOP + 0.05, P.FLOOR_TOP + 22.0)
    ix, iy = P.IMU["x"], P.IMU["y"]
    bw, bh = P.IMU["board"]
    zt = P.DECK_Z + P.DECK["t"]
    imu_env = box(ix - bw / 2 + 0.3, ix + bw / 2 - 0.3, iy - bh / 2 + 0.3, iy + bh / 2 - 0.3, zt + 1.45, zt + 4.0)

    for name, m in (("odm_body_front", front), ("odm_body_middle_bottom", bottom), ("odm_body_middle_top", top)):
        save(m, os.path.join(PD, f"{name}.stl"))
        info[name]["grams"] = round(m.volume() / 1000 * 1.24 * 0.45, 1)
    save(lid, os.path.join(PD, "top_hatch.stl"))
    b = bb(lid)
    info["top_hatch"] = dict(kind="shell", link="trunk", colour="graphite", grams=round(lid.volume() / 1000 * 1.24 * 0.6, 1),
                             size_mm=[round(float(v), 1) for v in b[3:] - b[:3]], watertight=True,
                             note="roof hatch behind the neck: lift for USB / boards")
    envs = [(n, e, "trunk") for n, e in (("comp_pir_hcsr501", pir_env), ("comp_speaker_40", spk_env), ("comp_switch_kcd1", sw_env),
                                         ("comp_battery_2x18650", bat_env), ("comp_imu_mpu6050", imu_env))]
    envs += [(n, e, link) for n, (e, link) in board_envs().items()]
    for name, env, link in envs:
        save(env, os.path.join(PD, f"{name}.stl"))
        info[name] = dict(kind="component", link=link, colour="black", grams=0.01,
                          note="envelope of a bought component, for clearance checks only: NOT printed")
    json.dump(info, open(os.path.join(HERE, "parts.json"), "w"), indent=1)
    json.dump(screws, open(os.path.join(HERE, "mounts.json"), "w"), indent=1)
    print(f"PIR window, speaker ledge at z {z_led:.1f}, switch cutout, hatch over x {ob[0]:.0f}..{ob[1]:.0f} "
          f"y {ob[2]:.0f}..{ob[3]:.0f} with {len(pts)} screws; {len(screws)} screws in mounts.json")


if __name__ == "__main__":
    main()
