"""Duck13 MuJoCo model: Open Duck Mini v2 joint layout, our brackets, hobby servos.

    python build13.py   -> duck13.xml, scene13.xml, sim_meshes/

Kinematics: odm_source (Apache-2.0) joint axes, 1:1, without head roll and antennas.
Every link's visual is the union of the parts that ride on it (parts13 brackets, servo
bodies, Open Duck Mini covers, our head).  Masses = printed parts + servos + electronics.
"""
import re
import json
import os
import numpy as np
import mujoco
import manifold3d as mf
import trimesh

import parts13 as P

HERE = P.HERE
SIM = os.path.join(HERE, "sim_meshes")

BODIES = {  # name: (parent, joint key or None)
    "trunk": (None, None),
    "neck_pitch": ("trunk", "neck_pitch"), "head_pitch": ("neck_pitch", "head_pitch"), "head_yaw": ("head_pitch", "head_yaw"),
}
for s in ("left", "right"):
    prev = "trunk"
    for j in P.LEG:
        BODIES[f"{s}_{j}"] = (prev, j)
        prev = f"{s}_{j}"
TRUNK_ORIGIN = np.array([0.0, 0.0, 400.0])

SERVO = {  # usable hold torque N·m, stall N·m, free speed rad/s, reflected rotor inertia
    "MG996R": dict(hold=0.65, stall=1.08, speed=7.5, arm=0.0010, g=55.0),
    "MG90S": dict(hold=0.13, stall=0.21, speed=10.5, arm=0.0003, g=13.4),
    "SG90": dict(hold=0.10, stall=0.17, speed=10.5, arm=0.0002, g=9.0),
}
JOINT_SERVO = {j: k for j, (k, _) in P.SV.items()}
RANGE = {"hip_yaw": (-0.3, 0.3), "hip_roll": (-0.3, 0.3), "hip_pitch": (-0.8, 0.5), "knee": (-0.2, 1.4),
         "ankle": (-1.2, 0.8), "neck_pitch": (-0.35, 0.6), "head_pitch": (-0.79, 0.79), "head_yaw": (-1.4, 1.4)}
HOME = {"hip_yaw": 0.0, "hip_roll": 0.0, "hip_pitch": -0.5, "knee": 1.0, "ankle": -0.5,
        "neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0}
ACT_ORDER = [f"left_{j}" for j in P.LEG] + ["neck_pitch", "head_pitch", "head_yaw"] + [f"right_{j}" for j in P.LEG]
# electronics / extras (g) per link, on top of printed parts and servo bodies
EXTRA_G = {"trunk": 100 + 10 + 10 + 20 + 3 + 25 + 25,   # 2S LiPo, ESP32, PCA9685, buck, IMU, VC-02 + speaker, wiring
           "head_yaw": 10 + 8 + 5,                        # ESP32-CAM, 1.3" display, wiring
           }
for s in ("left", "right"):
    EXTRA_G[f"{s}_ankle"] = 5                             # rubber pad
SPRING_JOINTS = ("neck_pitch", "head_pitch")
COLOURS = {"cream": [.96, .94, .88, 1], "graphite": [.22, .23, .26, 1], "orange": [1, .52, .1, 1],
           "white": [1, 1, 1, 1], "black": [.06, .06, .07, 1], "pink": [1, .62, .66, 1], "screen": [.55, .9, 1, 1], "yellow": [1, .8, .1, 1]}


def key_of(name):
    for p in ("left_", "right_"):
        if name.startswith(p):
            return name[len(p):]
    return name


def body_origin(b):
    if b == "trunk":
        return TRUNK_ORIGIN
    j = key_of(b)
    p = P.J[j].copy()
    if b.startswith("right_"):
        p[1] = -p[1]
    return p


def load(path):
    t = trimesh.load(path)
    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32)))


def items():
    """every solid on the robot: name -> (manifold in zero-pose world mm, link, colour, grams)."""
    info = json.load(open(os.path.join(HERE, "parts.json")))
    out = {}
    for name, d in info.items():
        f = os.path.join(P.OUT, f"{name}.stl")
        if not os.path.exists(f):
            continue
        colour = d.get("colour", "yellow" if d["kind"] == "structure" else "cream")
        if d["kind"] == "structure":
            colour = "orange" if name.endswith("foot") else "graphite"
        out[name] = (load(f), d["link"], colour, d["grams"])
    for name, (man, link, kind) in P.servo_bodies().items():
        out["servo:" + name] = (man, link, "black", SERVO[kind]["g"])
    return out


def build():
    its = items()
    spec = mujoco.MjSpec()
    spec.modelname = "duck13"
    spec.compiler.degree = False
    spec.meshdir = SIM
    spec.option.timestep = 0.002
    os.makedirs(SIM, exist_ok=True)
    bodies = {}
    for b, (parent, jk) in BODIES.items():
        pb = spec.worldbody if parent is None else bodies[parent]
        po = np.zeros(3) if parent is None else body_origin(parent)
        body = pb.add_body()
        body.name = b
        body.pos = (body_origin(b) - po) / 1000
        if parent is None:
            body.add_freejoint().name = "root"
        else:
            j = body.add_joint()
            j.name = b
            j.type = mujoco.mjtJoint.mjJNT_HINGE
            j.axis = P.AXIS[jk]
            lo, hi = RANGE[jk]
            if b.startswith("right_") and jk in ("hip_yaw", "hip_roll"):
                lo, hi = -hi, -lo
            j.range = [lo, hi]
            j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            sv = SERVO[JOINT_SERVO[jk]]
            j.armature = sv["arm"]
            j.damping = [0.05, 0, 0]
            j.frictionloss = 0.02
        bodies[b] = body

    # visuals (one mesh per link and colour) + mass per link
    groups, mass, solids = {}, {}, {}
    for name, (man, link, colour, g) in its.items():
        groups.setdefault((link, colour), []).append(man)
        mass[link] = mass.get(link, 0.0) + g
        solids.setdefault(link, []).append(man)
    for (link, colour), mans in groups.items():
        u = mf.Manifold.batch_boolean(mans, mf.OpType.Add) if len(mans) > 1 else mans[0]
        u = u.translate(tuple(-body_origin(link)))
        fn = f"{link}_{colour}.stl"
        P.save(u, os.path.join(SIM, fn))
        me = spec.add_mesh(); me.name = f"{link}_{colour}"; me.file = fn; me.scale = [1e-3] * 3
        geom = bodies[link].add_geom()
        geom.type = mujoco.mjtGeom.mjGEOM_MESH; geom.meshname = me.name
        geom.contype = geom.conaffinity = 0; geom.group = 2; geom.mass = 0
        geom.rgba = COLOURS[colour]
    boxes = {}
    for link, mans in solids.items():
        u = mf.Manifold.batch_boolean(mans, mf.OpType.Add)
        bxx = np.array(u.bounding_box())
        boxes[link] = (bxx[:3] - body_origin(link)) / 1000, (bxx[3:] - body_origin(link)) / 1000
        total = (mass[link] + EXTRA_G.get(link, 0.0)) / 1000
        # inertia: a solid box over the link's extent, shrunk 0.7 (hollow parts, mass near the servos)
        lo, hi = boxes[link]
        g = bodies[link].add_geom()
        g.name = f"{link}_mass"; g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = (lo + hi) / 2; g.size = (hi - lo) / 2 * 0.7
        g.mass = total; g.contype = g.conaffinity = 0; g.group = 4; g.rgba = [0, 0, 0, 0]

    def coll(body, name, lo, hi, foot=False, shrink=0.0):
        g = bodies[body].add_geom()
        g.name = name; g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = (lo + hi) / 2; g.size = np.maximum((hi - lo) / 2 - shrink, 1e-3)
        g.mass = 0
        g.contype, g.conaffinity, g.group = (1 if foot else 0), 1, 3
        g.rgba = [0.8, 0.2, 0.2, 0]
        g.friction = [1.0, 0.005, 0.0001]
        return g

    for s in ("left", "right"):
        an = f"{s}_ankle"
        lo, hi = boxes[an]
        sole_hi = lo.copy(); sole_hi[:2] = hi[:2]; sole_hi[2] = lo[2] + 0.004
        coll(an, f"{s}_foot_collision", lo, sole_hi, foot=True)
        site = bodies[an].add_site(); site.name = f"{s}_foot"
        site.pos = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
        for lk in (f"{s}_knee", f"{s}_hip_pitch", f"{s}_hip_roll"):
            coll(lk, f"{lk}_collision", *boxes[lk], shrink=0.003)
    coll("trunk", "trunk_collision", *boxes["trunk"], shrink=0.004)
    g = bodies["head_yaw"].add_geom()
    g.name = "head_collision"; g.type = mujoco.mjtGeom.mjGEOM_ELLIPSOID
    import head13 as Hd
    g.pos = (Hd.HC - body_origin("head_yaw")) / 1000; g.size = Hd.HR / 1000
    g.contype, g.conaffinity, g.group, g.mass = 0, 1, 3, 0
    imu = bodies["trunk"].add_site(); imu.name = "imu"; imu.pos = [-0.06, 0, 0.077]

    for name in ACT_ORDER:
        sv = SERVO[JOINT_SERVO[key_of(name)]]
        a = spec.add_actuator()
        a.name = name; a.target = name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.set_to_position(kp=sv["hold"] / 0.17, kv=sv["stall"] / sv["speed"])
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.forcerange = [-sv["hold"], sv["hold"]]
        a.ctrlrange = [-2.4, 2.4]
    add_springs(spec)
    return spec


def home_q(m):
    q = {}
    for i in range(m.njnt):
        n = m.joint(i).name
        if n == "root":
            continue
        q[n] = HOME[key_of(n)]
    return q


def add_springs(spec):
    m = spec.compile()
    d = mujoco.MjData(m)
    H = home_q(m)

    def bias(over):
        mujoco.mj_resetData(m, d)
        for n, v in {**H, **over}.items():
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        mujoco.mj_forward(m, d)
        return {n: d.qfrc_bias[m.jnt_dofadr[m.joint(n).id]] for n in SPRING_JOINTS}

    b0 = bias({})
    for n in SPRING_JOINTS:
        h = 0.15
        slope = (bias({n: H[n] + h})[n] - bias({n: H[n] - h})[n]) / (2 * h)
        k = max(-slope, 0.02)
        j = spec.joint(n)
        j.stiffness = [k, 0, 0]
        j.springref = H[n] + b0[n] / k
        print(f"  spring on {n}: {k:.3f} N·m/rad, cancels {b0[n]:+.3f} N·m at home")


SCENE = """<mujoco model="duck13_scene">
  <include file="duck13.xml"/>
  <visual><global offwidth="1400" offheight="1400"/>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0.05 0.05 0.05"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.93 0.95 0.97" rgb2="0.78 0.83 0.88" width="512" height="3072"/>
    <texture name="floor_tex" type="2d" builtin="checker" mark="edge" rgb1="0.86 0.88 0.9" rgb2="0.8 0.82 0.85" markrgb="0.7 0.72 0.75" width="512" height="512"/>
    <material name="floor" texture="floor_tex" texuniform="true" texrepeat="8 8" reflectance="0.05"/>
  </asset>
  <worldbody>
    <geom name="ground" type="plane" size="0 0 0.1" friction="1 0.005 0.0001" material="floor"/>
    <light name="key" pos="1 -1 2" dir="-0.4 0.4 -1" directional="true" diffuse="0.6 0.6 0.6"/>
    <light name="fill" pos="-1 1 1.5" dir="0.5 -0.5 -0.6" directional="true" diffuse="0.35 0.33 0.3" specular="0 0 0"/>
  </worldbody>
</mujoco>
"""

if __name__ == "__main__":
    spec = build()
    m = spec.compile()
    # meshdir relative to the xml, so the committed model opens on any computer (MuJoCo resolves it from the file)
    xml = re.sub(r'meshdir="[^"]*"', 'meshdir="sim_meshes"', spec.to_xml(), count=1)
    open(os.path.join(HERE, "duck13.xml"), "w").write(xml)
    open(os.path.join(HERE, "scene13.xml"), "w").write(SCENE)
    mujoco.MjModel.from_xml_path(os.path.join(HERE, "scene13.xml"))
    for b in range(1, m.nbody):
        print(f"  {m.body(b).name:18s} {m.body_mass[b]*1000:6.0f} g")
    print(f"duck13: nu={m.nu} mass={sum(m.body_mass)*1000:.0f} g")
