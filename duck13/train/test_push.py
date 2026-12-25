"""Hard test of a tuned stand-up: random weight, grip, servo strength, lag, leg pose and sensor noise.
    python test_push.py policy.pt move.npz [trials] [strength lo hi] [picture.png]"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import chain_test as C

def one(a, film=None):
    pt, mv, seed, lo, hi, lag = a; D, mj, s, r, prop, B = C.setup(pt, seed); m, d = s.m, s.d; s.noise = True
    k = r.uniform(lo, hi) / C.POWER; m.actuator_forcerange[:] *= k; m.actuator_gainprm[:, 0] *= k; m.actuator_biasprm[:, 1] *= k
    z = np.load(mv); K = z["x"].reshape(len(B), -1); tk = np.arange(K.shape[1]) * float(z["KT"]); T = tk[-1]
    lim = np.array([m.joint(f"robot/{j}").range for j in s.jn]); q0 = s.home + (r.uniform(lim[:, 0], lim[:, 1]) - s.home) * r.uniform(0, .7)
    s.reset(rpy=(r.uniform(-.25, .25), np.pi / 2 + r.uniform(-.25, .25), r.uniform(-3, 3)), z=.13, q=q0)
    s.lag, mj2 = lag, mj
    for _ in range(40): C.hold(s, mj, q0); film and film(s)
    for i in range(50): C.hold(s, mj, q0 + (s.home - q0) * min(1, i / 25)); film and film(s)
    for i in range(int(T * 50)): C.hold(s, mj2, np.clip(s.home + np.array([np.interp(i * .02, tk, x) for x in K]) @ B, lim[:, 0] - .15, lim[:, 1] + .15)); film and film(s)
    ok = 0
    for _ in range(200): s.step("getup"); ok = ok + 1 if s.is_standing() else 0; film and film(s)
    return ok >= 25

if __name__ == "__main__":
    pt, mv, n = os.path.abspath(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24
    with ProcessPoolExecutor(4) as ex:
        for nm, lo, hi, lag in (("servo burst 0.85-0.95 Nm", 1.3, 1.46, 0), ("  same, 20 ms lag", 1.3, 1.46, 1), ("  same, 40 ms lag", 1.3, 1.46, 2), ("servo burst 0.65-0.78 Nm", 1.0, 1.2, 0)):
            R = list(ex.map(one, [(pt, mv, i, lo, hi, lag) for i in range(n)])); print(f"{nm:26s} stood up {sum(R)}/{n}", flush=True)
    if len(sys.argv) > 4:
        from PIL import Image
        fr = []; k = [0]
        def film(s):
            if k[0] % 8 == 0 and 40 <= k[0]:
                if not hasattr(s, "_r"): s.renderer(480, 270)
                s._look = np.array([*s.pos[:2], .15]); fr.append(s.frame(az=np.degrees(s.yaw) + 90, el=-6, dist=.95))
            k[0] += 1
        one((pt, mv, 1, 1.4, 1.4, 0), film); fr = fr[4:36]; g = Image.new("RGB", (8 * 300, 4 * 270))
        for i, f in enumerate(fr): g.paste(Image.fromarray(f).crop((90, 0, 390, 270)), ((i % 8) * 300, (i // 8) * 270))
        g.save(sys.argv[4])
