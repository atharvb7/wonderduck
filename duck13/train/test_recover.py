"""Fall test: random falls on every side, random weight, grip, servo strength, lag and noise.
    python test_recover.py [trials per side] [getup policy]"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
KIND = ("front", "back", "left side", "right side")
def one(a):
    k, seed, pt = a
    import torch; torch.set_num_threads(1)
    import duck_sim as D
    r = np.random.default_rng(seed); s = D.DuckSim(files={"pushup": pt} if pt else None, seed=seed, extra_mass=r.uniform(.05, .16), friction=r.uniform(.6, 1.1))
    s.BURST = float(os.environ["BURST"]) if "BURST" in os.environ else r.uniform(1.25, 1.45); s.lag = int(r.integers(0, 3)); lim = np.array([s.m.joint(f"robot/{j}").range for j in s.jn])
    s.reset(rpy=tuple(np.array(D.S.POSES[k]) + r.uniform(-.35, .35, 2)) + (r.uniform(-3, 3),), z=D.S.POSE_Z[k] + .04, q=s.home + (r.uniform(lim[:, 0], lim[:, 1]) - s.home) * r.uniform(0, .9))
    for i in range(1500):
        if s.recover_step() == "up": return k, s.t, s.tries
    return k, None, 99
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12; pt = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else None
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, [(k, 100 * k + i, pt) for k in range(4) for i in range(n)]))
    for k in range(4):
        x = [a for a in R if a[0] == k]; t = [a[1] for a in x if a[1]]
        print(f"fell on its {KIND[k]:10s} got up {len(t)}/{n} within 30 s; first try {sum(a[2]<=1+(k>0) for a in x)}/{n}; median {np.median(t) if t else 0:.1f} s")
