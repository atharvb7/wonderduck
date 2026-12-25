"""Fall test in plain MuJoCo: drop the duck on its front / back / left / right and time how long it takes to stand.
    python test_getup.py <policy.pt> [falls per side] [video.mp4]"""
import math, os, sys
from concurrent.futures import ProcessPoolExecutor
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # processor only: each worker would otherwise claim graphics memory
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
KIND = ("front", "back", "left", "right")

def make(pt, seed):
    import torch; torch.set_num_threads(1)
    import duck_sim as D
    r = np.random.default_rng(seed)
    return D, D.DuckSim(files={"getup": pt}, seed=seed, friction=r.uniform(.6, 1.1), extra_mass=r.uniform(0, .16)), r

def drop(D, s, r, k):
    S = D.S
    rp = np.array(S.POSES[k]) + r.uniform(-.3, .3, 2)
    lim = np.array([s.m.joint(f"robot/{j}").range for j in s.jn])
    q = s.home + (r.uniform(lim[:, 0], lim[:, 1]) - s.home) * r.uniform(0, 1)
    s.reset(rpy=(rp[0], rp[1], r.uniform(-3, 3)), z=S.POSE_Z[k] + .03, q=q)

def one(a):
    pt, k, seed = a
    D, s, r = make(pt, seed); out = []
    for _ in range(5):
        drop(D, s, r, k); ok = 0; t = None
        for i in range(400):                        # 8 s
            s.step("getup"); ok = ok + 1 if s.is_standing() else 0
            if ok == 25: t = s.t - .5
        out.append((t if ok >= 25 else None, s.up, s.pos[2]))
    return k, out

if __name__ == "__main__":
    pt, n = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 20
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(one, [(pt, k, 1000 * k + i) for k in range(4) for i in range(n // 5)]))
    for k in range(4):
        o = [x for kk, l in res for x in l if kk == k]; t = [x[0] for x in o if x[0] is not None]
        print(f"{KIND[k]:6s} stood up {len(t)}/{len(o)}  median time {np.median(t) if t else float('nan'):.1f} s   mean upness {np.mean([x[1] for x in o]):.2f}")
    if len(sys.argv) > 3:
        import imageio
        D, s, r = make(pt, 7); s.renderer(960, 540); w = imageio.get_writer(sys.argv[3], fps=25, quality=7)
        for k in range(4):
            drop(D, s, r, k)
            for i in range(250):
                s.step("getup")
                if i % 2 == 0: w.append_data(s.frame(dist=0.9))
        w.close()
