"""From lying on the front: 1) legs into the prop pose, 2) the found push-up, 3) the learned policy catches it.
    python chain_test.py policy.pt move.npz [trials] [picture.png]"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
PROP = dict(hip_pitch=-.73, knee=-.65, ankle=-.10); NECK, KT, POWER = .55, .12, 1.4

def setup(pt, seed, rough=True):
    import torch; torch.set_num_threads(1)
    import mujoco, duck_sim as D
    r = np.random.default_rng(seed); s = D.DuckSim(files={"getup": pt}, seed=seed, extra_mass=r.uniform(.05, .12) if rough else .08, friction=r.uniform(.7, 1.0) if rough else .8, noise=False)
    for a in (s.m.actuator_forcerange,): a[:] *= POWER
    s.m.actuator_gainprm[:, 0] *= POWER; s.m.actuator_biasprm[:, 1] *= POWER
    q = s.home.copy(); ix = s.jn.index
    for x in ("left_", "right_"):
        for j, v in PROP.items(): q[ix(x + j)] = v
    q[ix("neck_pitch")] = NECK
    legs = ("hip_pitch", "knee", "ankle", "hip_roll", "hip_yaw"); B = []
    for j in legs: v = np.zeros(13); v[ix("left_" + j)] = 1; v[ix("right_" + j)] = 1 if j not in ("hip_roll", "hip_yaw") else -1; B.append(v)
    for j in ("neck_pitch", "head_pitch"): v = np.zeros(13); v[ix(j)] = 1; B.append(v)
    return D, mujoco, s, r, q, np.array(B)

def hold(s, mujoco, target): s.drive(target)

def run(a, film=None):
    pt, mv, seed, catch = a; D, mj, s, r, prop, B = setup(pt, seed); z = np.load(mv); K = z["x"].reshape(len(B), -1); tk = np.arange(K.shape[1]) * KT
    lim = np.array([s.m.joint(f"robot/{j}").range for j in s.jn]); q0 = s.home + (r.uniform(lim[:, 0], lim[:, 1]) - s.home) * r.uniform(0, .6)
    s.reset(rpy=(r.uniform(-.2, .2), np.pi / 2 + r.uniform(-.2, .2), 0), z=.12, q=q0)
    snap = (lambda: film(s)) if film else (lambda: None)
    for i in range(50): hold(s, mj, q0); snap()
    for i in range(70): f = min(1, i / 50); hold(s, mj, q0 + (prop - q0) * f); snap()
    pr = (s.d.xpos[[s.m.body(f"robot/{x}_hip_pitch").id for x in ("left", "right")]][:, 2].mean(), np.degrees(np.arctan2(s.R[0, 2], s.R[2, 2])))
    for i in range(int(catch * 50)):
        off = np.array([np.interp(i * .02, tk, k) for k in K]) @ B; hold(s, mj, np.clip(prop + off, lim[:, 0] - .15, lim[:, 1] + .15)); snap()
    top = s.up; ok = 0
    for i in range(200): s.step("getup"); ok = ok + 1 if s.is_standing() else 0; snap()
    return ok >= 25, pr, top

if __name__ == "__main__":
    pt, mv, n = os.path.abspath(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16
    with ProcessPoolExecutor(4) as ex:
        for c in (.7, .9, 1.1, 1.3):
            R = list(ex.map(run, [(pt, mv, i, c) for i in range(n)]))
            print(f"catch at {c:.1f} s: stood up {sum(x[0] for x in R)}/{n}   prop pose: hips at {np.mean([x[1][0] for x in R]):.3f} m, lean {np.mean([x[1][1] for x in R]):.0f} deg; upness at hand-over {np.mean([x[2] for x in R]):.2f}", flush=True)
    if len(sys.argv) > 4:
        from PIL import Image
        fr = []; setupfilm = lambda s: fr.append(shot(s))
        def shot(s):
            if not hasattr(s, "_r"): s.renderer(480, 270)
            s._look = np.array([*s.pos[:2], .15]); return s.frame(az=90, el=-6, dist=.95) if len(fr) % 10 == 0 else None
        run((pt, mv, 0, .9), setupfilm); fr = [f for f in fr if f is not None][:24]; g = Image.new("RGB", (8 * 300, 3 * 270))
        for i, f in enumerate(fr): g.paste(Image.fromarray(f).crop((90, 0, 390, 270)), ((i % 8) * 300, (i // 8) * 270))
        g.save(sys.argv[4])
