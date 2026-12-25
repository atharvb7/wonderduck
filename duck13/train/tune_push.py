"""Tune the whole stand-up from lying on the front, with the learned policy catching it at the top, over several
weights / floors / servo strengths at once.     python tune_push.py policy.pt out.npz [generations] [start.npz]"""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
import chain_test as C
KT, SEC, CATCH = .12, 2.4, 2.4                                 # knots, length of the scripted part (s)
COND = [(.05, .75, 1.40, 1), (.08, .9, 1.20, 0), (.12, 1.0, 1.45, 2), (.08, .65, 1.30, 1), (.15, .8, 1.35, 0), (.06, 1.1, 1.25, 2)]   # extra kg, grip, servo strength (x 0.65 Nm), lag (20 ms)
W = {}

def init(pt):
    import mujoco
    sims = []
    for mass, mu, pw, lag in COND:
        D, mj, s, r, prop, B = C.setup(pt, 0, rough=False); m = s.m
        t = m.body("robot/trunk").id; m.body_mass[t] += mass - .08
        for x in ("left", "right"): m.geom(f"robot/{x}_foot_collision").friction[0] = mu
        k = pw / C.POWER; m.actuator_forcerange[:] *= k; m.actuator_gainprm[:, 0] *= k; m.actuator_biasprm[:, 1] *= k
        s.lag = lag; s.reset(rpy=(0, np.pi / 2, 0), z=.1)
        for _ in range(60): C.hold(s, mj, s.home)
        hull = [(g, m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]]) for g in range(m.ngeom) if m.geom_type[g] == 7 and "collision" in m.geom(g).name]
        sims.append((s, s.d.qpos.copy(), s.d.qvel.copy(), hull))
    W.update(sims=sims, mj=mj, B=B, prop=prop, lim=np.array([s.m.joint(f"robot/{j}").range for j in s.jn]))

def one(x, c, rec=False):
    s, q0, v0, hull = W["sims"][c]; mj, d, m = W["mj"], s.d, s.m; mj.mj_resetData(m, d); d.qpos[:] = q0; d.qvel[:] = v0; mj.mj_forward(m, d)
    K = x.reshape(len(W["B"]), -1); tk = np.arange(K.shape[1]) * KT; hist = []; J = 0; s.mode = None; s._buf = []; peak = 0
    foot = [m.site(f"robot/{k}_foot").id for k in ("left", "right")]
    for i in range(int(CATCH * 50) + 75):
        if i < CATCH * 50: C.hold(s, mj, np.clip(s.home + np.array([np.interp(i * .02, tk, k) for k in K]) @ W["B"], W["lim"][:, 0] - .15, W["lim"][:, 1] + .15))
        else: s.step("getup")
        if rec: hist.append(np.r_[d.qpos, d.qvel])
        if i % 4 == 0 and i > 40:
            up = max(0, s.R[2, 2]); ft = d.site_xpos[foot].mean(0); dx = np.hypot(*(d.subtree_com[s.trunk][:2] - ft[:2]))
            low = min((v @ d.geom_xmat[g].reshape(3, 3)[2]).min() + d.geom_xpos[g][2] for g, v in hull)
            f = np.exp(-(dx / .08) ** 2) * up + 2 * np.clip(low / .05, 0, 1) * up * (ft[2] < .04) + .3 * up; peak = max(peak, f)
            if i > CATCH * 50 + 35: J += f / 10
    return (J + .4 * peak, s.is_standing(), np.array(hist)) if rec else (J + .4 * peak, s.is_standing())

def score(x):
    r = [one(x, c) for c in range(len(COND))]; f = np.array([a[0] for a in r]); return f.mean() + .5 * f.min() - .001 * np.abs(np.diff(x.reshape(len(W["B"]), -1), axis=1)).sum(), sum(a[1] for a in r)

if __name__ == "__main__":
    pt, out, gen = os.path.abspath(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 30
    n = int(SEC / KT) + 1; t0 = time.time(); rng = np.random.default_rng(int(os.environ.get("SEED", "0")))
    with Pool(4, init, (pt,)) as P:
        if len(sys.argv) > 4: mu = np.load(sys.argv[4])["x"].reshape(-1); sd = np.full(mu.size, .15)
        else:                                                    # first guess: 0.7 s into the prop pose, then the found push-up
            init(pt); z = np.load("moves/up_b.npz")["x"].reshape(7, -1); off = W["prop"] - W["sims"][0][0].home; b = np.array([off @ v / (v @ v) for v in W["B"]])
            mu = np.array([[np.interp(i * KT, [0, .6, .8], [0, b[k], b[k]]) + (np.interp(i * KT - .8, np.arange(z.shape[1]) * .12, z[k]) if i * KT > .8 else 0) for i in range(n)] for k in range(7)]).reshape(-1); sd = np.full(mu.size, .28)
        best = (-9, None, 0)
        for g in range(gen):
            X = mu + sd * rng.standard_normal((128, mu.size)); X[0] = mu
            if best[1] is not None: X[1] = best[1]
            R = P.map(score, X, chunksize=6); F = np.array([a[0] for a in R]); o = np.argsort(-F)[:16]
            if F[o[0]] > best[0]: best = (F[o[0]], X[o[0]].copy(), R[o[0]][1])
            mu = .25 * mu + .75 * X[o].mean(0); sd = np.maximum(.3 * sd + .7 * X[o].std(0), .04)
            np.savez(out, x=best[1], score=best[0], stand=best[2], KT=KT)
            if g % 4 == 3: print(f"gen {g+1} best {best[0]:.2f}, stands in {best[2]}/{len(COND)} conditions, {time.time()-t0:.0f}s", flush=True)
