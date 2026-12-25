"""Find a roll onto the front from the back or from the left side (the right side is its mirror image).
    python tune_roll.py back|left out.npz [generations]"""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
import chain_test as C
KT, SEC = .15, 2.4
COND = [(.05, .75, 1.40), (.10, .95, 1.25), (.08, .85, 1.45)]
W = {}

def channels(s):
    ix = s.jn.index; B = []
    for j in ("hip_pitch", "knee", "ankle", "hip_roll", "hip_yaw"):
        for x in ("left_", "right_"): v = np.zeros(13); v[ix(x + j)] = 1; B.append(v)
    for j in ("neck_pitch", "head_pitch", "head_yaw"): v = np.zeros(13); v[ix(j)] = 1; B.append(v)
    return np.array(B)

def init(where):
    sims = []
    for mass, mu, pw in COND:
        D, mj, s, r, prop, B = C.setup("none.pt", 0, rough=False); m = s.m; m.body_mass[m.body("robot/trunk").id] += mass - .08
        for x in ("left", "right"): m.geom(f"robot/{x}_foot_collision").friction[0] = mu
        k = pw / C.POWER; m.actuator_forcerange[:] *= k; m.actuator_gainprm[:, 0] *= k; m.actuator_biasprm[:, 1] *= k
        i = dict(back=1, left=2)[where]; s.reset(rpy=D.S.POSES[i] + (0,), z=D.S.POSE_Z[i] + .02)
        for _ in range(80): C.hold(s, mj, s.home)
        sims.append((s, s.d.qpos.copy(), s.d.qvel.copy()))
    W.update(sims=sims, mj=mj, B=channels(s), lim=np.array([s.m.joint(f"robot/{j}").range for j in s.jn]))

def score(x):
    K = x.reshape(len(W["B"]), -1); tk = np.arange(K.shape[1]) * KT; F, ok = [], 0
    for s, q0, v0 in W["sims"]:
        mj, d, m = W["mj"], s.d, s.m; mj.mj_resetData(m, d); d.qpos[:] = q0; d.qvel[:] = v0; mj.mj_forward(m, d); f = []; g = []
        for i in range(int(SEC * 50) + 30):
            off = np.array([np.interp(i * .02, tk, k) for k in K]) @ W["B"] if i < SEC * 50 else 0 * s.home
            C.hold(s, mj, np.clip(s.home + off, W["lim"][:, 0] - .15, W["lim"][:, 1] + .15)); g.append(-s.R[2, 0])      # +1 = face down
        F.append(np.mean(g[-20:]) + .3 * max(g) + .2 * np.mean(g)); ok += np.mean(g[-10:]) > .85
    F = np.array(F); return F.mean() + .5 * F.min() - .0015 * np.abs(np.diff(K, axis=1)).sum(), ok

if __name__ == "__main__":
    where, out, gen = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 30
    n = int(SEC / KT) + 1; mu = np.zeros(13 * n); sd = np.full(13 * n, .6); rng = np.random.default_rng(int(os.environ.get("SEED", "0"))); best = (-9, None, 0); t0 = time.time()
    with Pool(4, init, (where,)) as P:
        for g in range(gen):
            X = mu + sd * rng.standard_normal((200, mu.size)); X[0] = mu
            if best[1] is not None: X[1] = best[1]
            R = P.map(score, X, chunksize=8); F = np.array([a[0] for a in R]); o = np.argsort(-F)[:22]
            if F[o[0]] > best[0]: best = (F[o[0]], X[o[0]].copy(), R[o[0]][1])
            mu = .25 * mu + .75 * X[o].mean(0); sd = np.maximum(.3 * sd + .7 * X[o].std(0), .06); np.savez(out, x=best[1], KT=KT, ok=best[2], where=where)
            if g % 5 == 4: print(f"{where} gen {g+1} best {best[0]:.2f}, on its front in {best[2]}/{len(COND)}, {time.time()-t0:.0f}s", flush=True)
