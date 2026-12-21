"""WonderDuck look-alike at 1.6x, driven by MG996R / MG90S / SG90 servos.

Takes Hiwonder's WonderDuck MJCF kinematics (robot.xml, Apache-2.0, copied in wd_source/),
scales every position and mesh by SCALE, replaces the masses with our real
build's masses, and replaces the actuators with hobby-servo models.

    python build_model.py   -> duck16.xml (+ scene16.xml with floor/lights)

Joints we keep: 10 leg joints, neck_pitch, head_pitch (MG996R), head_yaw (SG90).
head_roll is locked (we have no servo there).  The beak SG90 is not simulated.
"""
import os
import numpy as np
import mujoco

SCALE = 1.6
HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE_XML = os.path.join(HERE, "wd_source", "robot.xml")   # Apache-2.0 kinematics only
WD = os.path.expanduser("~/wonderduck/wonderduck_rl/src/mjlab_microduck/wonderduck/robot/wonderduck")

# our masses per body (g): servos + scaled thin-wall prints + electronics
MASS_G = {
    "trunk_base": 400,      # frame 71, deck 15, body shell 81, 2x SG90 18, 2x18650 95, ESP32 10, 12A buck 60,
                            # mux 3, MPU6050 2, VC-02 kit 10, speaker 15, wiring 20
    "imu": 1, "rear_module": 1,
    "hip_yaw": 70,          # hip-roll MG996R + bracket
    "hip_roll": 22,         # cross bracket
    "hip_pitch": 140,       # thigh: hip-pitch + knee MG996R, leg guard, brackets
    "knee": 78,             # shin: ankle MG996R + brackets
    "ankle": 35,            # foot plate + pad
    "foot": 1,
    "head_pitch": 45,       # neck: neck-pitch + head-pitch MG90S + brackets
    "neck_pitch": 20,
    "head_yaw": 20,         # head-yaw SG90 + bracket
    "head_roll": 88,        # head_top 32 + head_bottom 35 + eyes 4 + ESP32-CAM 10 + mic/wiring 7
    "mouth": 14, "camera": 1, "tof": 1,     # beak (fixed, no servo)
}

SERVO = {  # usable hold torque N·m, stall N·m, free speed rad/s, reflected rotor inertia
    "MG996R": dict(hold=0.65, stall=1.08, speed=7.5, arm=0.0010),
    "MG90S": dict(hold=0.13, stall=0.21, speed=10.5, arm=0.0003),
    "SG90": dict(hold=0.10, stall=0.17, speed=10.5, arm=0.0002),
}
# 13 servos: 8 MG996R in the legs, 2 MG90S in the neck, 3 SG90 (hip yaw x2, head yaw)
JOINT_SERVO = {"hip_yaw": "SG90", "hip_roll": "MG996R", "hip_pitch": "MG996R", "knee": "MG996R",
               "ankle": "MG996R", "neck_pitch": "MG90S", "head_pitch": "MG90S", "head_yaw": "SG90"}
WALK_CAP = {"hip_yaw": 0.35, "hip_roll": 0.4, "hip_pitch": 1.2, "knee": 1.3, "ankle": 1.0}   # rad, |limit|
HEAD_RAISE = 31.0         # mm: head yaw sits higher than WonderDuck's so its SG90 clears the head-pitch servo
HEAD_SCALE = 1.3          # the head is drawn smaller than the body so the small neck servos can carry it
HEAD_BODIES = {"head_roll", "mouth", "camera", "tof"}
HEAD_MESH_PREFIX = ("p_head_roll", "c_head_roll", "p_mouth", "c_mouth", "v_mouth")
SPRING_JOINTS = ("neck_pitch", "head_pitch")   # rubber-band / spring counterbalance on the neck
ACT_ORDER = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
             "neck_pitch", "head_pitch", "head_yaw",
             "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]


def key_of(name):
    for p in ("left_", "right_"):
        if name.startswith(p):
            return name[len(p):]
    return name


def build():
    spec = mujoco.MjSpec.from_file(SOURCE_XML)
    spec.meshdir = os.path.join(WD, "meshes")
    s = SCALE
    for mesh in spec.meshes:
        mesh.scale = np.asarray(mesh.scale) * (HEAD_SCALE if mesh.name.startswith(HEAD_MESH_PREFIX) else s)
    old_total = 0.0
    for b in spec.worldbody.find_all(mujoco.mjtObj.mjOBJ_BODY):
        bs = HEAD_SCALE if b.name in HEAD_BODIES else s
        b.pos = np.asarray(b.pos) * bs
        if b.name == "head_yaw":
            b.pos = np.asarray(b.pos) + [0, 0, HEAD_RAISE / 1000]   # room for the head-yaw SG90 (see parts16.py)
        old = b.mass
        old_total += old
        new = MASS_G[key_of(b.name)] / 1000.0
        b.ipos = np.asarray(b.ipos) * bs
        k = (new / old if old > 0 else 0.0) * bs * bs
        b.fullinertia = np.asarray(b.fullinertia) * k
        b.inertia = np.asarray(b.inertia) * k
        b.mass = new if old > 0 else 0.0
        if old == 0 and new > 0:
            b.mass = new
            b.inertia = [1e-5, 1e-5, 1e-5]
    def sc(el):
        return HEAD_SCALE if el.parent.name in HEAD_BODIES else s
    for g in spec.worldbody.find_all(mujoco.mjtObj.mjOBJ_GEOM):
        g.pos = np.asarray(g.pos) * sc(g)
        if g.type != mujoco.mjtGeom.mjGEOM_MESH:
            g.size = np.asarray(g.size) * sc(g)
    for st in spec.worldbody.find_all(mujoco.mjtObj.mjOBJ_SITE):
        st.pos = np.asarray(st.pos) * sc(st)
        st.size = np.asarray(st.size) * sc(st)
    for c in spec.worldbody.find_all(mujoco.mjtObj.mjOBJ_CAMERA):
        c.pos = np.asarray(c.pos) * sc(c)

    # joints: our servos' armature/damping/friction; lock head roll
    for j in spec.worldbody.find_all(mujoco.mjtObj.mjOBJ_JOINT):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        k = key_of(j.name)
        if k == "head_roll":
            j.range = [-0.001, 0.001]
            j.damping = [5.0, 0, 0]
            continue
        if k in WALK_CAP:
            # walking ranges: the covers are carved to clear exactly these
            lo, hi = j.range
            j.range = [max(lo, -WALK_CAP[k]), min(hi, WALK_CAP[k])]
        sv = SERVO[JOINT_SERVO[k]]
        j.armature = sv["arm"]
        j.damping = [0.05, 0, 0]
        j.frictionloss = 0.02

    # actuators: replace with hobby-servo position control
    for a in list(spec.actuators):
        spec.delete(a)
    for name in ACT_ORDER:
        sv = SERVO[JOINT_SERVO[key_of(name)]]
        a = spec.add_actuator()
        a.name = name
        a.target = name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        kp = sv["hold"] / 0.17               # full holding torque at ~10 deg error
        kv = sv["stall"] / sv["speed"]       # torque/speed line -> free speed
        a.set_to_position(kp=kp, kv=kv)
        a.forcelimited = True
        a.forcerange = [-sv["hold"], sv["hold"]]
        a.ctrlrange = [-2.4, 2.4]
    spec.option.timestep = 0.002
    print(f"WonderDuck original mass {old_total*1000:.0f} g")
    if CLEAN:
        clean_geometry(spec)
    add_springs(spec)
    return spec


# ------------------------------------------------------------------ clean geometry
# Replace every Hiwonder mesh (CC BY-NC-SA) with our own geometry:
#   visuals   = our printed brackets + servo bodies (parts16.py) + an original simple duck look
#   collision = boxes/ellipsoids sized from our parts, keeping WonderDuck's collision geom names
# so the sim model and anything trained on it contain no non-commercial assets.
CLEAN = True
SIM_MESH_DIR = os.path.join(HERE, "sim_meshes")
YELLOW, DARK, WHITE, ORANGE = [1, .8, .1, 1], [.08, .08, .09, 1], [.96, .95, .9, 1], [1, .5, .1, 1]


def clean_geometry(spec):
    import parts16 as P
    for g in list(spec.geoms):
        spec.delete(g)
    for me in list(spec.meshes):
        spec.delete(me)
    m0 = spec.compile()
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    origin = {m0.body(b).name: d0.xpos[b] * 1000 for b in range(1, m0.nbody)}
    spec.meshdir = SIM_MESH_DIR
    os.makedirs(SIM_MESH_DIR, exist_ok=True)

    # visual meshes: one per (body, colour)
    parts = P.build_structure()
    per_body = {}
    for name, man in parts.items():
        side = name.split("_")[0] if name.startswith(("left_", "right_")) else ""
        base = name[len(side) + 1:] if side else name
        link = P.LINK_OF[base]
        body = f"{side}_{link}" if side and link != "trunk_base" else link
        per_body.setdefault((body, "print"), []).append(man)
    for name, (man, link) in P.servo_bodies().items():
        per_body.setdefault((link, "servo"), []).append(man)
    boxes = {}
    for (body, kind), mans in per_body.items():
        u = P.M.batch_boolean(mans, P.mf.OpType.Add) if len(mans) > 1 else mans[0]
        u = u.translate(tuple(-origin[body]))
        fn = f"{body}_{kind}.stl"
        P.save(u, os.path.join(SIM_MESH_DIR, fn))
        me = spec.add_mesh(); me.name = f"{body}_{kind}"; me.file = fn; me.scale = [1e-3] * 3
        g = spec.body(body).add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_MESH; g.meshname = me.name
        g.contype = g.conaffinity = 0; g.group = 2; g.mass = 0
        g.rgba = YELLOW if kind == "print" else DARK
        if kind == "print":
            boxes[body] = np.array(u.bounding_box()) / 1000

    def add(body, name, typ, pos, size, rgba=None, collide=True, quat=None):
        g = spec.body(body).add_geom()
        g.name = name
        g.type = typ
        g.pos = pos
        sz = list(np.ravel(size)) + [0.0] * (3 - len(np.ravel(size)))
        g.size = sz
        if quat is not None:
            g.quat = quat
        g.mass = 0
        if collide:
            # same rule as the training task: feet hit ground + each other, everything else only ground/feet
            foot = name.endswith("_foot_collision")
            g.contype, g.conaffinity, g.group = (1 if foot else 0), 1, 3
            g.rgba = [0.8, 0.2, 0.2, 0.0]
        else:
            g.contype = g.conaffinity = 0; g.group = 2
            g.rgba = rgba
        return g

    BOX, ELL, SPH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_SPHERE

    def box_of(body, name, z_lo=None, z_hi=None, pad=0.0):
        lo, hi = boxes[body][:3].copy(), boxes[body][3:].copy()
        if z_lo is not None: lo[2] = max(lo[2], z_lo)
        if z_hi is not None: hi[2] = min(hi[2], z_hi)
        add(body, name, BOX, (lo + hi) / 2, (hi - lo) / 2 + pad)

    for side in ("left", "right"):
        an = f"{side}_ankle"
        lo, hi = boxes[an][:3], boxes[an][3:]
        # sole: 4 mm plate (geom lives on the foot body, which sits at the same origin rotated ~0.08 rad)
        fb = f"{side}_foot"
        off = (origin[an] - origin[fb]) / 1000
        sole = add(fb, f"{side}_foot_collision", BOX,
                   off + [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + 0.002], [(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, 0.002])
        box_of(an, f"{side}_foot_upper_collision", z_lo=lo[2] + 0.004)
        box_of(f"{side}_hip_roll", f"{side}_hip_roll_ground_collision")
        box_of(f"{side}_knee", f"{side}_knee_self_collision_0")
        box_of(f"{side}_hip_pitch", f"{side}_hip_pitch_full_4_collision")

    # trunk: frame collision box + the body dome as an ellipsoid (for falls)
    box_of("trunk_base", "trunk_base_frame_collision")
    to = origin["trunk_base"]
    add("trunk_base", "trunk_base_ground_collision", ELL, (np.array([-28, 0, 196]) - to) / 1000, [0.104, 0.063, 0.058], WHITE)
    # head + beak collision from our shell design (shells16.py)
    import shells16 as SH
    ho = origin["head_roll"]
    add("head_roll", "head_roll_ground_collision", ELL, (SH.HC - ho) / 1000, SH.HR / 1000, WHITE)
    add("head_roll", "head_bottom_ground_collision", BOX, (np.array([SH.HC[0], 0, SH.HEAD_POST_TOP + 6]) - ho) / 1000,
        [0.04, 0.035, 0.006])
    mo = origin["mouth"]
    add("mouth", "mouth_ground_collision", ELL, (SH.BEAK_ROOT + (32, 0, -3) - mo) / 1000, [0.03, 0.026, 0.008], ORANGE)
    # visuals: the printed shells, in each body's frame
    colours = {"beak": ORANGE, "eye_left": DARK, "eye_right": DARK}
    for n, (man, link) in SH.placed_shells().items():
        fn = f"shell_{n}.stl"
        P.save(man.translate(tuple(-origin[link])), os.path.join(SIM_MESH_DIR, fn))
        me = spec.add_mesh(); me.name = f"shell_{n}"; me.file = fn; me.scale = [1e-3] * 3
        g = spec.body(link).add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_MESH; g.meshname = me.name
        g.contype = g.conaffinity = 0; g.group = 2; g.mass = 0
        g.rgba = colours.get(n, WHITE)
    for nm in ("head_roll_ground_collision", "head_bottom_ground_collision", "mouth_ground_collision"):
        g = spec.geom(nm); g.contype, g.conaffinity, g.group = 0, 1, 3; g.rgba = [0.8, 0.2, 0.2, 0.0]
    # internal parts their walk task treats as self-collision: battery / boards inside the trunk
    for nm, pos, size in (("battery_cell_self_collision", [-0.055, 0, 0.012], [0.035, 0.02, 0.01]),
                          ("power_board_self_collision", [0.0, -0.03, 0.01], [0.03, 0.015, 0.006]),
                          ("board_mount_self_collision", [0.0, 0.03, 0.01], [0.03, 0.015, 0.006])):
        g = add("trunk_base", nm, BOX, pos, size)
        g.contype = g.conaffinity = 2


HOME = {"left_hip_yaw": -0.0107, "left_hip_roll": -0.0736, "left_hip_pitch": -0.3866, "left_knee": 0.0,
        "left_ankle": 0.3866, "neck_pitch": 0.4111, "head_pitch": 0.3497, "head_yaw": 0.0,
        "right_hip_yaw": 0.0107, "right_hip_roll": 0.0736, "right_hip_pitch": 0.3866, "right_knee": 0.0,
        "right_ankle": -0.3866}


def add_springs(spec):
    """Counterbalance the neck: a linear spring per neck joint that cancels the head's
    weight at the home pose and matches how fast that weight torque changes around it.
    Built as rubber bands / extension springs across each neck joint."""
    m = spec.compile()
    d = mujoco.MjData(m)

    def bias(q_over):
        mujoco.mj_resetData(m, d)
        for n, v in {**HOME, **q_over}.items():
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        mujoco.mj_forward(m, d)
        return {n: d.qfrc_bias[m.jnt_dofadr[m.joint(n).id]] for n in SPRING_JOINTS}

    b0 = bias({})
    for n in SPRING_JOINTS:
        h = 0.15
        slope = (bias({n: HOME[n] + h})[n] - bias({n: HOME[n] - h})[n]) / (2 * h)
        # gravity torque is -bias; if it grows away from home (head over the pivot) a spring of the
        # same stiffness cancels it; if it already pulls back, keep the spring soft
        k = max(-slope, 0.02)
        # spring force = -k (q - ref) must equal the gravity bias at home
        ref = HOME[n] + b0[n] / k
        j = spec.joint(n)
        # a linear spring only matches the head's weight near home: keep the neck within +-0.6 rad of it
        j.range = [HOME[n] - 0.6, HOME[n] + 0.6]
        j.stiffness = [k, 0, 0] if np.ndim(j.stiffness) else k
        j.springref = ref
        print(f"  spring on {n}: {k:.3f} N·m/rad, cancels {b0[n]:+.3f} N·m at home")


SCENE = """<mujoco model="duck16_scene">
  <include file="duck16.xml"/>
  <visual><global offwidth="1280" offheight="1280"/>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.25 0.25 0.25" specular="0.05 0.05 0.05"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.11 0.35 0.54" rgb2="0.02 0.05 0.13" width="512" height="3072"/>
    <texture name="floor_tex" type="2d" builtin="checker" mark="edge" rgb1="0.04 0.18 0.27" rgb2="0.015 0.06 0.11" markrgb="0.14 0.82 0.82" width="512" height="512"/>
    <material name="floor" texture="floor_tex" texuniform="true" texrepeat="6 6" reflectance="0.12"/>
  </asset>
  <worldbody>
    <geom name="ground" type="plane" size="0 0 0.1" friction="1 0.005 0.0001" material="floor"/>
    <light name="key" pos="0 -1 2" directional="true"/>
    <light name="fill" pos="-1 1 1.5" directional="true" diffuse="0.48 0.31 0.16" specular="0 0 0"/>
  </worldbody>
</mujoco>
"""

if __name__ == "__main__":
    spec = build()
    m = spec.compile()
    xml = spec.to_xml()
    open(os.path.join(HERE, "duck16.xml"), "w").write(xml)
    open(os.path.join(HERE, "scene16.xml"), "w").write(SCENE)
    ms = mujoco.MjModel.from_xml_path(os.path.join(HERE, "scene16.xml"))
    print(f"duck16: nu={m.nu} mass={sum(m.body_mass)*1000:.0f} g  scale {SCALE}")
