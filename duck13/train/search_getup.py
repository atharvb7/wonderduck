"""Is standing up physically possible?  Searches servo movements directly (cross-entropy method) from one lying pose.
    python search_getup.py front|back|side [torque scale] [seconds] [generations] [out.npz]"""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
KT, NP = float(os.environ.get("KT", ".25")), 4                                              # knot spacing (s), processes
W = {}

def init(where, power, sec):
    import torch; torch.set_num_threads(1)
    import mujoco, duck_sim as D
    s = D.DuckSim(files={}, noise=False, extra_mass=.08); m = s.m
    m.actuator_forcerange[:] *= power; m.actuator_gainprm[:, 0] *= power; m.actuator_biasprm[:, 1] *= power
    for w, lims in (("wide", dict(hip_pitch=(-.8, .9), knee=(-.7, 1.4), ankle=(-1.6, 1.3))), ("notch", dict(hip_pitch=(-.8, .9), knee=(-.7, 1.9), ankle=(-1.5, 1.3)))):
        if os.environ.get("DUCK_RANGE") == w:
            for j, r in lims.items():
                for x in ("left_", "right_"): m.jnt_range[m.joint("robot/" + x + j).id] = r
    k = dict(front=0, back=1, side=2, dog=0)[where]
    s.reset(rpy=D.S.POSES[k] + (0,), z=D.S.POSE_Z[k] + .02)
    for _ in range(400): mujoco.mj_step(m, s.d)              # settle with the standing pose commanded
    if where == "dog":                                         # head on the floor as a prop, legs nearly straight, soles flat
        hp, kn, an, nk, hd = eval(os.environ.get("POSE", "(-.73, -.65, -.10, .55, 0)")); q = s.home.copy()
        for x in ("left", "right"):
            for j, v in (("hip_pitch", hp), ("knee", kn), ("ankle", an)): q[s.jn.index(f"{x}_{j}")] = v
        q[s.jn.index("neck_pitch")], q[s.jn.index("head_pitch")] = nk, hd; p = -(hp + kn + an)
        s.reset(q=q); s.d.qpos[s.root_q + 2:s.root_q + 7] = [.28, np.cos(p / 2), 0, np.sin(p / 2), 0]; W["base"] = q
        s.d.ctrl[s.ctrl_of] = q[s.act_j]
        for _ in range(160): mujoco.mj_step(m, s.d)
        ft = s.d.site_xpos[[m.site(f"robot/{x}_foot").id for x in ("left", "right")]].mean(0); s.d.qvel[:] = 0
        W["pick"] = (s.d.subtree_com[s.trunk][0] - ft[0], np.degrees(np.arctan2(s.R[0, 2], s.R[2, 2])), s.d.xpos[s.head][2])
    ji = {j: i for i, j in enumerate(s.jn)}; lim = np.array([m.joint(f"robot/{j}").range for j in s.jn])
    legs = ("hip_pitch", "knee", "ankle", "hip_roll", "hip_yaw")
    B = []                                                     # movement channels: both legs together, legs opposed, neck, head
    for j in legs: v = np.zeros(13); v[ji["left_" + j]] = 1; v[ji["right_" + j]] = 1 if j not in ("hip_roll", "hip_yaw") else -1; B.append(v)
    if where == "side":
        for j in legs: v = np.zeros(13); v[ji["left_" + j]] = 1; v[ji["right_" + j]] = -1 if j not in ("hip_roll", "hip_yaw") else 1; B.append(v)
    for j in ("neck_pitch", "head_pitch") + (("head_yaw",) if where == "side" else ()): v = np.zeros(13); v[ji[j]] = 1; B.append(v)
    hull = [(g, m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]]) for g in range(m.ngeom)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and "collision" in m.geom(g).name]
    W.update(hull=hull, D=D, s=s, mj=mujoco, q0=s.d.qpos.copy(), lim=lim, B=np.array(B), sec=sec, hip=[m.body(f"robot/{x}_hip_pitch").id for x in ("left", "right")],
             foot=[m.site(f"robot/{x}_foot").id for x in ("left", "right")])

def roll(x, rec=False):
    s, mj, d, m = W["s"], W["mj"], W["s"].d, W["s"].m
    mj.mj_resetData(m, d); d.qpos[:] = W["q0"]; mj.mj_forward(m, d)
    K = x.reshape(len(W["B"]), -1); n = int(W["sec"] / .02); tk = np.arange(K.shape[1]) * KT; J = []; q = []; vel = []
    for i in range(n):
        off = np.array([np.interp(i * .02, tk, k) for k in K]) @ W["B"]
        d.ctrl[s.ctrl_of] = np.clip(W.get("base", s.home) + off, W["lim"][:, 0] - .15, W["lim"][:, 1] + .15)[s.act_j]
        mj.mj_step(m, d, 4)
        up = max(0.0, s.R[2, 2]); leg = np.clip((d.xpos[W["hip"], 2].mean() - d.site_xpos[W["foot"], 2].mean()) / .177, 0, 1)
        ft = d.site_xpos[W["foot"]].mean(0); dx = np.hypot(*(d.subtree_com[s.trunk][:2] - ft[:2]))
        clear = min((v @ d.geom_xmat[g].reshape(3, 3)[2]).min() + d.geom_xpos[g][2] for g, v in W["hull"]) if i % 3 == 0 or rec else J[-1][4]
        J.append((up * leg, up, d.xpos[s.head, 2], np.exp(-(dx / .07) ** 2) * up, np.clip(clear / .06, 0, 1) * up * (ft[2] < .03))); q.append(d.qpos.copy()); vel.append(d.qvel.copy())
    if rec == "vel": return np.array(q), np.array(vel)
    J = np.array(J); e = J[-40:]
    f = e[:, 0].mean() + 2 * e[:, 3].mean() + 4 * e[:, 4].mean() + J[:, 3].max() + 2 * J[:, 4].max() + .3 * e[:, 1].mean() - .002 * np.abs(np.diff(K, axis=1)).sum()
    return (f, J, np.array(q)) if rec else f

def pick():
    return W.get("pick", (0, 0))

if __name__ == "__main__":
    where, power, sec, gen = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    dim = (12 if where == "side" else 7); dim += where == "side"
    n = dim * (int(sec / KT) + 1); rng = np.random.default_rng(0); mu, sd = np.zeros(n), np.full(n, .55); t0 = time.time(); best = (-9, None)
    with Pool(NP, init, (where, power, sec)) as P:
        for g in range(gen):
            X = mu + sd * rng.standard_normal((320, n)); X[0] = mu
            if best[1] is not None: X[1] = best[1]
            F = np.array(P.map(roll, X, chunksize=16)); o = np.argsort(-F)[:30]
            if F[o[0]] > best[0]: best = (F[o[0]], X[o[0]].copy())
            mu = .3 * mu + .7 * X[o].mean(0); sd = np.maximum(.3 * sd + .7 * X[o].std(0), .06)
            if g % 8 == 7: print(f"{where} x{power} gen {g+1} best {best[0]:.2f}  {time.time()-t0:.0f}s", flush=True)
        f, J, q = P.apply(roll, (best[1], True)); P_pick = P.apply(pick)
    if where == "dog": print("start: weight %+.0f mm from mid-foot, lean %.0f deg, head at %.2f m" % (1000 * P_pick[0], P_pick[1], P_pick[2]))
    print(f"RESULT {where} {os.environ.get('DUCK_RANGE','old limits')} torque x{power}: end hips-over-feet {J[-40:,0].mean():.2f} upright {J[-40:,1].mean():.2f} head height {J[-40:,2].mean():.2f} m (standing 0.39), weight over feet {J[-40:,3].mean():.2f}, body off floor {J[-40:,4].mean():.2f} (peak {J[:,4].max():.2f})")
    if len(sys.argv) > 5: np.savez(sys.argv[5], x=best[1], q=q, J=J, where=where, power=power, KT=KT)
