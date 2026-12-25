"""Start states for the guided push-up -> push_bank.npz: lying on the front with the legs home (t = 0), and moments
from push-ups that worked, with their time in the movement.  Columns as in fall_bank.py plus the time (s)."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))

def one(a):
    seed, n = a; sys.path.insert(0, HERE)
    import torch; torch.set_num_threads(1)
    import mujoco, duck_sim as D
    lying, way = [], []
    for j in range(n):
        r = np.random.default_rng(1000 * seed + j)
        if j % 10 == 0: s = D.DuckSim(seed=seed, extra_mass=r.uniform(.05, .16), friction=r.uniform(.6, 1.1)); mv = s._moves()["push"]; s.power(r.uniform(1.25, 1.45)); s.lag = int(r.integers(0, 3))
        lim = np.array([s.m.joint(f"robot/{k}").range for k in s.jn]); q0 = s.home + (r.uniform(lim[:, 0], lim[:, 1]) - s.home) * r.uniform(0, .9)
        s.reset(rpy=(r.uniform(-.3, .3), np.pi / 2 + r.uniform(-.3, .3), 0), z=.14, q=q0)
        def row(t):
            v = s.d.qvel[s.root_v:s.root_v + 6]
            return np.r_[s.d.qpos[s.root_q + 2:s.root_q + 7], s.d.qpos[s.qa], v[:3], s.R @ v[3:], s.d.qvel[s.va], t]
        for i in range(70): s.drive(q0 + (s.home - q0) * min(1, i / 25))
        if -s.R[2, 0] < .75: continue
        lying.append(row(0)); rec = []
        for i, t in enumerate(mv):
            s.drive(t)
            if i % 3 == 0: rec.append(row((i + 1) * .02))
        ok = 0
        for i in range(120): s.step("getup"); ok = ok + 1 if s.is_standing() else 0; rec += [row(2.4 + i * .02)] if i % 6 == 0 else []
        if ok >= 20: way += rec
    return lying, way

if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, [(i, 90) for i in range(12)]))
    L = np.array([x for a in R for x in a[0]], np.float32); W = np.array([x for a in R for x in a[1]], np.float32)
    np.savez_compressed(os.path.join(HERE, "push_bank.npz"), lying=L, way=W); print("lying", L.shape, "on the way", W.shape)
