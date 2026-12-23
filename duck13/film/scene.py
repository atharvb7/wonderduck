"""Shared by both films (run inside Blender): reads assembly/data.json into objects, 1 unit = 100 mm."""
import base64
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "..", "assembly", "data.json"), encoding="utf-8"))
U = .01
MATS = {  # sRGB, roughness, metallic
    "cream": ("f0e4cb", .55, 0), "graphite": ("33383f", .5, 0), "orange": ("f07a1c", .5, 0), "bush": ("c4ccd3", .5, 0),
    "servo": ("17191c", .42, 0), "servoblue": ("1f57c4", .3, 0), "label": ("c79c3c", .5, .1), "silver": ("c9ced3", .28, .9), "steel": ("8f969d", .32, .9),
    "gold": ("d9ac40", .28, .9), "white": ("f1f1ee", .45, 0), "black": ("121315", .5, 0), "red": ("c5312a", .45, 0), "yellow": ("e0b428", .45, 0),
    "orange2": ("dd8323", .45, 0), "pcbblue": ("174a97", .4, 0), "pcbdark": ("191f26", .4, 0), "pcbgreen": ("176a3f", .4, 0), "cell": ("2f8f80", .35, 0),
    "foam": ("7d8287", .95, 0), "terminal": ("248050", .45, 0), "glass": ("05080b", .08, 0), "screen": ("59e3ee", .4, 0)}


def lin(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in c]


def material(n):
    m = bpy.data.materials.get(n)
    if m:
        return m
    m = bpy.data.materials.new(n)
    m.use_nodes = True
    b = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
    c, r, k = MATS[n]
    b.inputs["Base Color"].default_value = (*lin(c), 1)
    b.inputs["Roughness"].default_value = r
    b.inputs["Metallic"].default_value = k
    if n == "screen":
        b.inputs["Emission Color"].default_value = (*lin(c), 1)
        b.inputs["Emission Strength"].default_value = 2.2
    return m


def mesh(name, v, f, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f.tolist())
    me.materials.append(material(mat))
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(35))
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def cylinder(r, z0, z1, n=20):
    a = np.arange(n) * 2 * np.pi / n
    ring = np.c_[r * np.cos(a), r * np.sin(a)]
    v = np.r_[np.c_[ring, np.full(n, z0)], np.c_[ring, np.full(n, z1)]]
    return v, [list(range(n))[::-1], list(range(n, 2 * n))] + [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]


def poly(parts, name, mats):
    me = bpy.data.meshes.new(name)
    vs, fs, ms, k = [], [], [], 0
    for i, (v, f) in enumerate(parts):
        vs += (v * U).tolist()
        fs += [[q + k for q in g] for g in f]
        ms += [i] * len(f)
        k += len(v)
    me.from_pydata(vs, [], fs)
    for m in mats:
        me.materials.append(material(m))
    me.polygons.foreach_set("material_index", ms)
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(35))
    return me


_fast = {}


def fastener(k):
    if k not in _fast:
        if k == "nut":
            p = [cylinder(3.17, 0, 2.4, 6)]
        elif k == "washer":
            p = [cylinder(3.5, 0, .5, 28)]
        else:
            big, L = k.startswith("M3"), float(k.split("x")[1])
            r, h = (2.85, 1.65) if big else (1.9, 1.5)
            p = [cylinder(r, -h, 0), cylinder(1.45 if big else .95, 0, L), cylinder(1.15 if big else .8, -h - .05, -h, 6 if big else 4)]
        _fast[k] = poly(p, k, ["steel", "steel", "black"][:len(p)])
    return _fast[k]


def load():
    """parts: id -> empty holding its meshes (at the centre of the part); screws of step i: on their carrier"""
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    parts, info = {}, {}
    for c, k in D["comps"].items():
        lo = np.min([m["lo"] for m in k["meshes"]], 0)
        hi = np.max([m["hi"] for m in k["meshes"]], 0)
        cen = (lo + hi) / 2
        e = bpy.data.objects.new(c, None)
        sc.collection.objects.link(e)
        e.location = Vector(cen * U)
        for i, m in enumerate(k["meshes"]):
            v = np.frombuffer(base64.b64decode(m["v"]), np.uint16).reshape(-1, 3) / 65535 * (np.array(m["hi"]) - m["lo"]) + m["lo"] - cen
            f = np.frombuffer(base64.b64decode(m["f"]), np.uint32 if m["w"] else np.uint16).reshape(-1, 3)
            o = mesh(f"{c}.{i}", v * U, f, m["m"])
            o.parent = e
        parts[c] = e
        info[c] = dict(cen=cen, size=hi - lo, **{q: k[q] for q in ("name", "kind", "sub", "link")})
    step_of = {c: i for i, s in enumerate(D["steps"]) for c in s["ids"]}
    chain = lambda c: [g for g in _up(D["comps"][c]["sub"])]
    screws = []
    for i, s in enumerate(D["steps"]):
        if s["ids"]:
            car = s["ids"][0]
        elif s["screws"]:                              # the nearest printed part of the group
            p = np.array(s["screws"][0]["p"])
            gap = lambda c: float(np.linalg.norm(np.maximum(np.abs(p - info[c]["cen"]) - info[c]["size"] / 2, 0)))
            car = min((c for c in parts if s["join"] in chain(c) and info[c]["kind"] == "printed"), key=gap)
        for q in s["screws"]:
            o = bpy.data.objects.new("screw", fastener(q["k"]))
            sc.collection.objects.link(o)
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(q["d"]))
            o.location = Vector((np.array(q["p"]) - info[car]["cen"]) * U)
            o.parent = parts[car]
            screws.append(dict(o=o, step=i, car=car, d=Vector(q["d"]), at=o.location.copy()))
    return parts, info, screws, step_of, chain


def _up(g):
    while g:
        yield g
        g = D["groups"][g]["parent"]


def pose(q):
    """joint angles -> matrix per link (trunk fixed), in scene units"""
    J, out = D["joints"], {"trunk": Matrix()}
    for l, j in J.items():                            # parents come first
        side = l.split("_")[0] + "_" if l.startswith(("left_", "right_")) else ""
        a = q.get(l, q.get(l[len(side):], 0.0))
        at = Vector(j["at"]) * U
        out[l] = out[j["parent"]] @ Matrix.Translation(at) @ Matrix.Rotation(a, 4, Vector(j["axis"])) @ Matrix.Translation(-at)
    return out


def ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * t * (t * (6 * t - 15) + 10)


def light(energy, loc, size, aim, colour=(1, 1, 1)):
    l = bpy.data.lights.new("area", "AREA")
    l.energy, l.size, l.color = energy, size, colour
    o = bpy.data.objects.new("area", l)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(aim) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return o


def camera(lens):
    c = bpy.data.cameras.new("cam")
    c.lens = lens
    c.clip_end = 500
    o = bpy.data.objects.new("cam", c)
    bpy.context.scene.collection.objects.link(o)
    bpy.context.scene.camera = o
    return o


def aim(cam, pos, target):
    cam.location = pos
    cam.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()


def setup(world=(.86, .89, .92), strength=.55, samples=48, seen=None):
    s = bpy.context.scene
    s.render.engine = next(e for e in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT") if e in [i.identifier for i in s.render.bl_rna.properties["engine"].enum_items])
    s.eevee.taa_render_samples = samples
    for k, v in (("use_raytracing", True), ("use_shadows", True)):
        if hasattr(s.eevee, k):
            setattr(s.eevee, k, v)
    s.render.resolution_x, s.render.resolution_y, s.render.fps = 1920, 1080, 30
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.compression = 15
    w = bpy.data.worlds.new("w")
    s.world = w
    w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value = (*world, 1)
    bg.inputs[1].default_value = strength
    if seen:                                           # what the camera sees is not what lights the scene
        t = w.node_tree
        b2, mix, lp = t.nodes.new("ShaderNodeBackground"), t.nodes.new("ShaderNodeMixShader"), t.nodes.new("ShaderNodeLightPath")
        b2.inputs[0].default_value = (*lin(seen), 1)
        t.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
        t.links.new(bg.outputs[0], mix.inputs[1])
        t.links.new(b2.outputs[0], mix.inputs[2])
        t.links.new(mix.outputs[0], next(n for n in t.nodes if n.type == "OUTPUT_WORLD").inputs[0])
    return s


def argv():
    return sys.argv[sys.argv.index("--") + 1:]
