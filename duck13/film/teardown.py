"""20 s: the robot comes apart, the bought parts leave, every printed part is laid out for its label.
blender -b -P film/teardown.py -- <out folder> [frame ...]   (labels.json is written there for film/labels.py)"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpy_extras.object_utils import world_to_camera_view
from scene import *

a = argv()
out, only = a[0], [int(v) for v in a[1:]]
os.makedirs(out, exist_ok=True)
parts, info, screws, step_of, chain = load()
s = setup((.80, .86, .93), .55, seen="8397a6")
N = 600
s.frame_start, s.frame_end = 1, N
join = {g["join"]: i for i, g in enumerate(D["steps"]) if g["join"]}
mid = Vector((-.2, 0, float(np.mean([info["left_foot"]["cen"][2], info["head_top"]["cen"][2]])) * U))

# ---- phase 1: apart, along the way each part went in.  (seconds) when each stage starts
STAGE = [("Covers", 1.0), ("Head", 2.4), ("Neck and body", 3.8), ("Legs", 5.4)]


def stage(c):
    if c.startswith("odm_") or c in ("top_hatch", "comp_switch_kcd1", "comp_speaker_40", "comp_pir_hcsr501"):
        return 0
    if info[c]["link"] == "head_yaw" or c == "sv_head_yaw":
        return 1
    if info[c]["link"] in ("trunk", "neck_pitch", "head_pitch") :
        return 2
    return 3


def unit(p):
    v = Vector(p)
    return v.normalized() if v.length else v


HEADISH = lambda c: info[c]["link"] == "head_yaw"
away = {}
for c in parts:
    st = D["steps"][step_of[c]]
    small = info[c]["kind"] in ("small", "horn")
    o = unit(st["path"][0]) * (.36 if small else .62)
    for g in chain(c):
        o += unit(D["steps"][join[g]]["path"][0]) * (1.55 if g.endswith("_leg") else .9 if g in ("top_group", "bottom_group") else .7)
    if stage(c) == 1 or info[c]["link"] == "head_pitch" or c in ("sv_head_pitch", "bush_head_pitch"):
        o += Vector((0, 0, .75))
    if HEADISH(c):
        o += Vector((0, 0, .4))
    if c in ("odm_body_middle_top",):
        o += Vector((0, 0, .2)) + Vector((-1.5, 0, 0))
    away[c] = o
order = {}
for k in range(4):
    cs = sorted((c for c in parts if stage(c) == k), key=lambda c: -step_of[c])
    for i, c in enumerate(cs):
        order[c] = STAGE[k][1] + .75 * i / max(1, len(cs) - 1)

# ---- phase 2: every printed part on the wall, 8 x 4, same scale
WALL = [("odm_body_front", "odm_body_back", "odm_body_middle_top", "odm_body_middle_bottom", "odm_battery_pack_lid", "top_hatch", "odm_left_cache", "odm_right_cache"),
        ("head_top", "head_base", "face_plate", "ear_l", "ear_r", "head_plate", "head_mount", "neck"),
        ("neck_sleeve_a", "neck_sleeve_b", "trunk_frame_upper", "trunk_frame_lower", "deck", "left_hip_yaw", "right_hip_yaw", "HARD"),
        ("left_pelvis", "right_pelvis", "left_thigh", "right_thigh", "left_shin", "right_shin", "left_foot", "right_foot")]
printed = [c for c in parts if info[c]["kind"] == "printed"]
flat = [c for r in WALL for c in r]
assert sorted(printed) == sorted(c for c in flat if c != "HARD"), set(printed) ^ set(flat)
CW, CH = 2.02, 2.12
view = Vector((1, .0, 0))                                   # the wall faces +x
cell, t_fly = {}, {}
for r, row in enumerate(WALL):
    for k, c in enumerate(row):
        cell[c] = Vector((0, (k - 3.5) * CW, mid.z + (1.5 - r) * CH + .18))
        t_fly[c] = 8.0 + .19 * (r * 8 + k)
small = [c for c in parts if info[c]["kind"] == "small"]
hc = cell.pop("HARD")
t_hw = t_fly.pop("HARD")
for i, c in enumerate(small):
    k, n = i % 4, i // 4
    cell[c] = hc + Vector((0, (k - 1.5) * .3, (1.5 - n) * .3 - .02))
    t_fly[c] = t_hw + .02 * i


def facing(c):
    """a three-quarter view that shows the part's broad side to the camera (which looks along -x)"""
    x, y, z = info[c]["size"]
    yaw, tilt = 30, 24
    if z < .4 * min(x, y):
        yaw, tilt = 24, 56
    elif y < .4 * min(x, z):
        yaw, tilt = (-62 if info[c]["cen"][1] > 0 else 62), 14
    return Quaternion((0, 1, 0), math.radians(tilt)) @ Quaternion((0, 0, 1), math.radians(yaw))


show = {c: facing(c) for c in cell}
# not to one scale: small parts are drawn larger, and each label gives the real size
scale = {c: min(1.75, max(.8, 1.78 / (float(np.linalg.norm(info[c]["size"])) * U))) for c in printed}
GONE = 6.9

light(2600, (13, 7, mid.z + 11), 8, mid, (1, .97, .92))
light(1000, (12, -11, mid.z + 2), 8, mid, (.92, .96, 1))
light(1400, (-8, 3, mid.z + 8), 6, mid)
cam = camera(50)


def view_at(t):
    k = ease((t - 6.8) / 3.4)
    ang = math.radians(40 - 12 * min(t, 8) / 8 * 1.0) * (1 - k)
    r = 18.2 + 6.4 * ease((t - .8) / 5.2)
    p0 = Vector((mid.x + r * math.cos(ang), r * math.sin(ang), mid.z + 2.4 * (1 - k)))
    p1 = Vector((24.6, 0, mid.z))
    up = Vector((0, 0, .75 * ease((t - 2.2) / 2.0)))
    aim(cam, p0.lerp(p1, k), (mid + up).lerp(Vector((0, 0, mid.z)), k))


def frame(f):
    t = (f - 1) / 30
    for c, e in parts.items():
        cen = Vector(info[c]["cen"] * U)
        p = cen + away[c] * ease((t - order[c]) / 1.0)
        rot, sc = Quaternion(), 1.0
        if c in cell:
            k = ease((t - t_fly[c]) / 1.25)
            p = p.lerp(cell[c], k)
            p.x += 1.6 * math.sin(math.pi * k)                # comes towards us, clear of the rest
            sp = Quaternion((0, 0, 1), math.radians(16) * math.sin((t - t_fly[c] - 1.2) * .9)) if t > t_fly[c] + 1.2 else Quaternion()
            rot = Quaternion().slerp(show[c], k) @ sp
            sc = 1 + ((scale[c] if c in scale else 1.25) - 1) * k
        else:                                                 # bought: shrinks away
            sc = 1 - ease((t - GONE - .35 * (step_of[c] / len(D["steps"]))) / .8)
        e.rotation_mode = "QUATERNION"
        e.location, e.rotation_quaternion, e.scale = p, rot, (max(sc, 1e-4),) * 3
        for o in e.children:
            o.hide_render = sc < .01
    for q in screws:
        k = ease((t - order[q["car"]] + .35) / .6)
        g = 1 - ease((t - GONE) / .7)
        q["o"].location = q["at"] - q["d"] * .42 * k
        q["o"].scale = (max(g, 1e-4),) * 3
        q["o"].hide_render = g < .01
    view_at(t)
    bpy.context.view_layer.update()


lab = {}
for f in range(1, N + 1):
    frame(f)
    row = {}
    for c in [c for c in flat if c != "HARD"] + ["HARD"]:
        base = hc if c == "HARD" else cell[c]
        q = world_to_camera_view(s, cam, base + Vector((0, 0, -CH / 2 + .16)))
        t0 = t_hw if c == "HARD" else t_fly[c]
        al = ease(((f - 1) / 30 - t0 - .8) / .5)
        if al > 0:
            row[c] = [round(q.x * 1920, 1), round((1 - q.y) * 1080, 1), round(al, 3)]
    lab[f] = row
names = {c: info[c]["name"] for c in printed}
names["HARD"] = "Hardware set"
sizes = {c: " × ".join(str(int(round(v))) for v in info[c]["size"]) + " mm" for c in printed}
sizes["HARD"] = "bushings, washers, shims"
json.dump(dict(frames=lab, names=names, sizes=sizes, stages=STAGE), open(os.path.join(out, "labels.json"), "w"))
for f in only or range(1, N + 1):
    frame(f)
    s.render.filepath = os.path.join(out, f"{f:04d}.png")
    bpy.ops.render.render(write_still=True)
