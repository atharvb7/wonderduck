"""10 s: the finished robot, all the way round, moving its real joints. blender -b -P film/look.py -- <out folder> [frame ...]"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import *

a = argv()
out, only = a[0], [int(v) for v in a[1:]]
parts, info, screws, _, _ = load()
s = setup((.80, .85, .90), .5)
N = 300
s.frame_start, s.frame_end = 1, N
zmin = min((info[c]["cen"] - info[c]["size"] / 2)[2] for c in parts) * U
home = {j["joint"]: j["home"] for j in D["joints"].values()}
base = {c: Matrix.Translation(parts[c].location) for c in parts}
foot0 = pose({})["left_ankle"]


def bump(t, a, b, c, d):                                     # 0 -> 1 between a and b, back between c and d
    return ease((t - a) / (b - a)) * (1 - ease((t - c) / (d - c)))


def q_at(t):
    q = dict(home)
    k = bump(t, 3.0, 3.8, 4.1, 4.9)                          # a small squat; the soles stay flat
    q["hip_pitch"] -= .24 * k
    q["knee"] += .48 * k
    q["ankle"] -= .24 * k
    q["head_yaw"] = .55 * bump(t, .5, 1.1, 1.5, 2.1) - .55 * bump(t, 1.6, 2.2, 2.6, 3.2) + .4 * bump(t, 5.6, 6.2, 6.8, 7.5)
    q["neck_pitch"] = .18 * bump(t, 5.2, 5.9, 7.2, 8.0)
    q["head_pitch"] = -.18 * bump(t, 5.2, 5.9, 7.2, 8.0) + .2 * bump(t, 8.2, 8.5, 8.6, 8.9)
    return q


def body(t):
    """link matrices with the feet standing still on the floor"""
    m = pose(q_at(t))
    f = m["left_ankle"]
    sole = Vector((info["left_foot"]["cen"][0] * U, info["left_foot"]["cen"][1] * U, zmin))
    ref = sole
    up = Matrix.Translation(ref - f @ sole)
    up[1][3] = 0.0
    return {l: up @ v for l, v in m.items()}


m0 = body(0)
# a round studio: flat floor that sweeps up into the wall, so there is no horizon as the camera goes round
prof = [(0.0, 0.0), (8.0, 0.0), (22.0, 0.0)] + [(22 + 16 * math.sin(a), 16 - 16 * math.cos(a)) for a in np.linspace(0, math.pi / 2, 25)[1:]] + [(38.0, 60.0)]
n = 160
vs = [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), zmin + z) for r, z in prof[1:] for k in range(n)] + [(0, 0, zmin)]
fs = [[q * n + k, q * n + (k + 1) % n, (q - 1) * n + (k + 1) % n, (q - 1) * n + k] for q in range(1, len(prof) - 1) for k in range(n)] + [[len(vs) - 1, k, (k + 1) % n] for k in range(n)]
me = bpy.data.meshes.new("studio")
me.from_pydata(vs, [], fs)
me.shade_smooth()
fl = bpy.data.objects.new("studio", me)
s.collection.objects.link(fl)
fl.visible_shadow = False
fm = bpy.data.materials.new("floor")
fm.use_nodes = True
b = next(n for n in fm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
b.inputs["Base Color"].default_value = (*lin("aebcc7"), 1)
b.inputs["Roughness"].default_value = .55
fl.data.materials.append(fm)
mid = Vector((-.2, 0, zmin + 2.3))
light(1500, (6.5, 5.5, zmin + 9), 4.5, mid, (1, .96, .9))
light(700, (4, -8, zmin + 5), 5, mid, (.9, .95, 1))
light(1300, (-8, 1, zmin + 7), 4, mid)
cam = camera(60)


def frame(s_, *_):
    t = (s_.frame_current - 1) / 30
    m = body(t)
    for c, e in parts.items():
        e.matrix_world = m[info[c]["link"]] @ base[c]
    u = t / 10
    ang = math.radians(38) + 2 * math.pi * ease(min(1, u / .93))
    r = 18.6 - 1.2 * ease(u)
    aim(cam, (mid.x + r * math.cos(ang), r * math.sin(ang), mid.z + 2.8 - .8 * math.sin(math.pi * u)), mid)


os.makedirs(out, exist_ok=True)
for f in only or range(1, N + 1):
    s.frame_set(f)
    frame(s)
    s.render.filepath = os.path.join(out, f"{f:04d}.png")
    bpy.ops.render.render(write_still=True)
