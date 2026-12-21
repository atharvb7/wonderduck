"""Duck16 shells: an ORIGINAL duck look (our own design, not derived from any WonderDuck file).

Smooth forms are signed-distance fields (blended ellipsoids) turned into meshes with
marching cubes, hollowed to a WALL mm skin, then cut/merged with manifold3d.

Parts (world frame of the zero pose, same as parts16.py):
  body_shell      egg-shaped dome over the trunk frame: chest, upturned tail, wing bumps,
                  neck opening, hip arches, speaker grille, 6 bosses screwed from below
  head_bottom     bowl with a flat floor screwed to the head plate's 4 posts; ESP32-CAM
                  cradle, beak socket, mic hole, wire hole, locating lip for the top
  head_top        dome with eye sockets, camera "third eye" and a 3-feather tuft
  beak            short rounded bill with a tongue that pushes into the beak socket
  eye_left/right  eye caps (print in black) that press into the eye sockets

    python shells16.py      -> parts/<name>.stl, parts.json masses
"""
import json
import os

import numpy as np
import manifold3d as mf
import trimesh
from skimage.measure import marching_cubes

import parts16 as P

M = mf.Manifold
HERE = P.HERE
OUT = P.OUT
WALL = 1.4           # mm skin
H = 0.7              # marching-cubes grid step, mm
PLA = 1.24           # g/cm3, shells print as solid perimeters

FLOOR_TOP = P.J["hip_yaw"][2] + P.CAD["SG90"]["ht"]          # 184.7: trunk frame floor top
TRUNK_POSTS = [(-87, -46), (-87, 46), (-50, -46), (-50, 46), (30, -33), (30, 33)]
POST_TOP = FLOOR_TOP + 10
HEAD_POST_TOP = 393.5                                          # head_plate posts
HEAD_POSTS = [(P.J["head_yaw"][0] + sx * 22, sy * 26) for sx in (-1, 1) for sy in (-1, 1)]

# head layout
HC = np.array([36.0, 0.0, 420.0])        # head centre
HR = np.array([54.0, 52.0, 45.0])        # head radii
Z_SPLIT = 398.0                          # head_bottom is little more than the floor + lip
VISOR_Z, VISOR_RY, VISOR_RZ = HC[2] + 12, 34.0, 19.0     # dark face visor (elliptic window)
EYE_Y, EYE_HALF = 16.0, 4.0              # pill-shaped LED eye windows at y = +-EYE_Y
WALL_BODY = 1.0


# ------------------------------------------------------------------ SDF toolkit (numpy)
def ellipsoid(X, Y, Z, c, r, R=None):
    px, py, pz = X - c[0], Y - c[1], Z - c[2]
    if R is not None:                      # rotate the query point into the ellipsoid frame
        px, py, pz = (R[0, 0] * px + R[1, 0] * py + R[2, 0] * pz,
                      R[0, 1] * px + R[1, 1] * py + R[2, 1] * pz,
                      R[0, 2] * px + R[1, 2] * py + R[2, 2] * pz)
    k0 = np.sqrt((px / r[0]) ** 2 + (py / r[1]) ** 2 + (pz / r[2]) ** 2)
    k1 = np.sqrt((px / r[0] ** 2) ** 2 + (py / r[1] ** 2) ** 2 + (pz / r[2] ** 2) ** 2)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


_h = [H]


def grid(lo, hi, h=H):
    _h[0] = h
    xs = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    X, Y, Z = np.meshgrid(*xs, indexing="ij")
    return X, Y, Z, np.array([x[0] for x in xs])


def solid(sdf, origin, level=0.0):
    """closed manifold of {sdf <= level}."""
    sdf = sdf.copy()
    big = level + 1.0                       # close the surface where it leaves the sampled box
    sdf[[0, -1], :, :] = big; sdf[:, [0, -1], :] = big; sdf[:, :, [0, -1]] = big
    h = _h[0]
    v, f, _, _ = marching_cubes(sdf, level=level, spacing=(h, h, h))
    v = v + origin
    t = trimesh.Trimesh(v, f, process=True)
    if t.volume < 0:
        t.invert()
    mesh = mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32))
    mesh.merge()
    m = M(mesh)
    return m.simplify(0.02)


def slab(z0, z1, xy=400):
    return P.box(-xy, xy, -xy, xy, z0, z1)


def along(r, p0, p1):
    """cylinder of radius r from p0 to p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    z = d / L
    x = np.cross([0, 1, 0], z) if abs(z[1]) < 0.9 else np.cross([1, 0, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)[:3]
    T = np.column_stack([x, y, z, p0])
    return M.cylinder(L, r, r, 48).transform(T)


def surface_point(c, r, d):
    d = np.asarray(d, float) / np.linalg.norm(d)
    t = 1.0 / np.sqrt(np.sum((d / r) ** 2))
    return np.asarray(c) + t * d


# ------------------------------------------------------------------ body
def body_sdf(X, Y, Z):
    """wide, round duckling body: a dome that spans the hips so the legs tuck underneath."""
    egg = ellipsoid(X, Y, Z, (-24, 0, 212), (116, 102, 80))
    chest = ellipsoid(X, Y, Z, (34, 0, 206), (52, 76, 56))
    tail = ellipsoid(X, Y, Z, (-132, 0, 244), (30, 22, 11), rot_y(-28))
    d = smin(egg, chest, 16)
    d = smin(d, tail, 10)
    for s in (-1, 1):                                    # folded wing: a shallow raised panel on each flank
        wing = ellipsoid(X, Y, Z, (-50, s * 70, 236), (66, 32, 26), rot_y(-16))
        d = smin(d, wing, 4)
    return d


LEG_RIM_Z = 224.0      # legs reach z 221 (WALK_CAP sweep, |y| > 40): flanks open below this


def make_body_base():
    """body skin with smooth leg arches; covers16.py only carves the neck opening."""
    X, Y, Z, o = grid((-172, -122, 150), (100, 122, 300), h=1.0)
    d = body_sdf(X, Y, Z)
    outer, inner = solid(d, o), solid(d, o, -WALL_BODY)
    shell = (outer ^ slab(FLOOR_TOP - 3.5, 400)) - inner
    r = 22.0
    for sgn in (-1, 1):
        y0, y1 = (42.0, 200.0) if sgn > 0 else (-200.0, -42.0)
        arch = M.batch_hull([P.cyl_y(r, y0, y1, x=x, z=LEG_RIM_Z - r) for x in (-92 + r, 66 - r)]
                            + [P.box(-92, 66, y0, y1, 100, 150)])
        shell -= arch
    sx0, sx1 = P.SPEAKER["x"]; sy0, sy1 = P.SPEAKER["y"]
    for i in range(7):                                  # speaker grille over the deck's speaker pocket
        x = sx0 + 4 + i * 5.0
        shell -= P.box(x, x + 2.2, sy0 + 2, sy1 - 2, 215, 300)
    inner_fill = solid(d, o, -WALL_BODY + 0.3)
    for x, y in TRUNK_POSTS:                            # bosses on the frame posts, screwed from below
        boss = P.cyl_z(3.2, POST_TOP, 300, x=x, y=y) ^ inner_fill
        boss -= P.cyl_z(0.8, POST_TOP - 1, POST_TOP + 12, x=x, y=y)       # M2 pilot
        boss -= P.cyl_z(1.8, POST_TOP + 16, 300, x=x, y=y)               # hollow core above
        shell += boss
    _h[0] = H
    return shell


def biggest(m):
    parts = sorted(m.decompose(), key=lambda q: -q.volume())
    for extra in parts[1:]:
        if extra.volume() > 5:
            print(f"  dropped loose fragment {extra.volume():.0f} mm3 at {np.round(extra.bounding_box(), 0)}")
    return parts[0]


# ------------------------------------------------------------------ head
def head_sdf(X, Y, Z):
    d = ellipsoid(X, Y, Z, HC, HR)
    d = smin(d, ellipsoid(X, Y, Z, HC + (14, 0, -22), (36, 40, 22)), 10)     # soft chin under the beak
    return d


MIC_DIR = (0.45, -1.0, -0.2)            # right cheek
BEAK_ROOT = HC + (40, 0, -17)


def x_cyl(y, z, ry, rz, x0=0.0, x1=200.0):
    """elliptic cylinder along +x."""
    c = M.cylinder(x1 - x0, 1, 1, 96).transform(np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], float))
    return c.scale((1, ry, rz)).translate((x0, y, z))


def pill(y, z, r, half):
    return M.batch_hull([x_cyl(y, z - half, r, r), x_cyl(y, z + half, r, r)])


def visor_region(grow=0.0):
    return x_cyl(0, VISOR_Z, VISOR_RY + grow, VISOR_RZ + grow, x0=HC[0] + 15)


def make_head():
    X, Y, Z, o = grid(HC - HR - (10, 12, 26), HC + HR + (12, 12, 10))
    d = head_sdf(X, Y, Z)
    outer, inner = solid(d, o), solid(d, o, -WALL)
    shell = outer - inner
    mic = surface_point(HC, HR, MIC_DIR)
    shell -= along(1.3, HC + 0.7 * (mic - HC), mic + 0.15 * (mic - HC))
    mic_in = HC + 0.86 * (mic - HC)
    pocket = (along(4.6, mic_in - 0.06 * (mic - HC), mic)
              - along(3.15, mic_in - 0.2 * (mic - HC), mic + 0.1 * (mic - HC)))
    shell += pocket ^ solid(d, o, -0.3)                  # 6 mm electret mic pocket
    socket = P.box(BEAK_ROOT[0] - 3, BEAK_ROOT[0] + 30, -15.2, 15.2, BEAK_ROOT[2] - 5.2, BEAK_ROOT[2] + 5.2)
    shell -= socket

    # visor: dark face panel, glued in from inside on a flange
    skin = outer - inner
    flange_band = solid(d, o, -WALL - 0.15) - solid(d, o, -WALL - 1.35)
    visor = (skin ^ visor_region()) + (flange_band ^ visor_region(4.0))
    eyes = [pill(s * EYE_Y, VISOR_Z + 1, EYE_HALF, 5.0) for s in (1, -1)]
    cam_z = VISOR_Z + 2
    visor -= eyes[0] + eyes[1] + x_cyl(0, cam_z, 6.0, 6.0, x0=HC[0])
    lenses = []
    for e, s in zip(eyes, (1, -1)):                    # white diffusers: LED eyes later
        plug = pill(s * EYE_Y, VISOR_Z + 1, EYE_HALF - 0.15, 4.85) ^ (outer - solid(d, o, -WALL - 1.35))
        back = pill(s * EYE_Y, VISOR_Z + 1, EYE_HALF + 1.2, 6.2) ^ (solid(d, o, -WALL - 1.35) - solid(d, o, -WALL - 2.15))
        lenses.append(plug + back)
    shell -= visor_region()

    top = biggest(shell ^ slab(Z_SPLIT, 600))
    bottom = shell ^ slab(HEAD_POST_TOP, Z_SPLIT)
    floor = outer ^ slab(HEAD_POST_TOP, HEAD_POST_TOP + 2.2)
    for x, y in HEAD_POSTS:
        floor -= P.cyl_z(1.7, HEAD_POST_TOP - 1, HEAD_POST_TOP + 4, x=x, y=y)        # M3 self-tapper into the post
    floor -= P.cyl_z(6.0, HEAD_POST_TOP - 1, HEAD_POST_TOP + 4, x=P.J["head_yaw"][0] - 12, y=0)  # wires
    bottom += floor
    lip_lo = (solid(d, o, -WALL + 0.3) - solid(d, o, -WALL - 1.4)) ^ slab(HEAD_POST_TOP + 2, Z_SPLIT)
    lip_hi = (solid(d, o, -WALL - 0.2) - solid(d, o, -WALL - 1.4)) ^ slab(Z_SPLIT, Z_SPLIT + 5)
    bottom += lip_lo + lip_hi - socket
    # ESP32-CAM cradle: board upright, lens behind the visor's centre hole (dark visor hides it)
    cam_x = surface_point(HC, HR, (1, 0, (cam_z - HC[2]) / 50))[0]
    bx = cam_x - 18.0
    base_z = cam_z - 31.0
    inner_room = solid(d, o, -0.2)
    if base_z > HEAD_POST_TOP + 2.2:
        bottom += P.box(bx - 6, bx + 3, -16, 16, HEAD_POST_TOP + 2.2, base_z) ^ inner_room
    for s in (-1, 1):
        rail = P.box(bx - 5, bx + 3, s * 13.0, s * 17.5, HEAD_POST_TOP + 2.2, base_z + 14)
        rail -= P.box(bx - 1.8, bx + 0.2, s * 12.0, s * 14.6, base_z, base_z + 20)    # 2 mm board slot
        rail -= P.box(bx - 1.8, bx + 3.1, -12.0, 12.0, base_z, base_z + 20)
        bottom += rail ^ inner_room
    return top, biggest(bottom), visor, lenses


# ------------------------------------------------------------------ beak
def make_beak():
    X, Y, Z, o = grid(BEAK_ROOT - (16, 32, 16), BEAK_ROOT + (70, 32, 14))
    c = BEAK_ROOT + (30, 0, -3)
    d = ellipsoid(X, Y, Z, c, (30, 25, 8.0), rot_y(8))
    d = smin(d, ellipsoid(X, Y, Z, c + (14, 0, 4.0), (14, 19, 4.5), rot_y(-6)), 6)    # slight upturned tip
    beak = solid(d, o)
    beak -= solid(head_sdf(X, Y, Z), o, 0.0)                                        # flush on the face
    tongue = P.box(BEAK_ROOT[0] - 2, BEAK_ROOT[0] + 14, -14.9, 14.9, BEAK_ROOT[2] - 4.9, BEAK_ROOT[2] + 4.9)
    return beak + tongue


# name -> body it rides on.  Every file is stored in the zero-pose world frame.
SHELL_LINK = {"body_shell": "trunk_base", "head_top": "head_roll", "head_bottom": "head_roll",
              "visor": "head_roll", "eye_lens_left": "head_roll", "eye_lens_right": "head_roll",
              "beak": "mouth", "neck_cover": "head_pitch", "head_mount_cover": "neck_pitch",
              "left_thigh_cover": "left_hip_pitch", "right_thigh_cover": "right_hip_pitch",
              "left_shin_cover": "left_knee", "right_shin_cover": "right_knee",
              "left_hip_cover": "left_hip_roll", "right_hip_cover": "right_hip_roll"}
COLOUR = {"visor": "graphite", "beak": "orange", "eye_lens_left": "white", "eye_lens_right": "white"}


def load(name):
    return load_file(os.path.join(OUT, f"{name}.stl"))


def load_file(path):
    t = trimesh.load(path)
    return M(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def placed_shells():
    """shell/cover manifolds in the zero-pose world frame, with the body they ride on."""
    return {n: (load(n), link) for n, link in SHELL_LINK.items() if os.path.exists(os.path.join(OUT, f"{n}.stl"))}


def save(name, m, info, density=PLA, note=""):
    t = P.save(m, os.path.join(OUT, f"{name}.stl"))
    b = np.array(m.bounding_box())
    info[name] = dict(kind="shell", grams=round(m.volume() / 1000 * density, 1),
                      size_mm=[round(float(v), 1) for v in b[3:] - b[:3]], watertight=bool(t.is_watertight),
                      design="own", colour=COLOUR.get(name, "cream"), note=note)
    print(name, info[name], flush=True)


def write_info(info):
    path = os.path.join(HERE, "parts.json")
    old = json.load(open(path))
    old.update(info)
    json.dump(old, open(path, "w"), indent=1)


if __name__ == "__main__":
    info = {}
    P.save(make_body_base(), os.path.join(HERE, "body_base.stl"))      # carved into body_shell by covers16.py
    print("body_base written (run covers16.py to carve it)")
    top, bottom, visor, lenses = make_head()
    save("head_top", top, info, note="print upside down (split face on the bed)")
    save("head_bottom", bottom, info, note="print floor down")
    save("visor", visor, info, note="graphite/black, outside face down on a curved support or print as is with tree supports")
    for side, lens in zip(("left", "right"), lenses):
        save(f"eye_lens_{side}", lens, info, note="white, 100% infill; LED diffuser")
    save("beak", make_beak(), info, density=PLA * 0.35, note="orange, 2 walls 10% infill")
    for old in ("eye_left", "eye_right"):
        f = os.path.join(OUT, f"{old}.stl")
        if os.path.exists(f):
            os.remove(f)
    j = json.load(open(os.path.join(HERE, "parts.json")))
    for k in ("eye_left", "eye_right"):
        j.pop(k, None)
    json.dump(j, open(os.path.join(HERE, "parts.json"), "w"), indent=1)
    write_info(info)
