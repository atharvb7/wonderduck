"""From how far down can it stand up?  success against starting lean.   python edge_getup.py policy.pt [n] [torque scale]"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
def one(a):
    pt, k, seed, n, pw = a
    import torch; torch.set_num_threads(1)
    import mujoco, duck_sim as D
    s = D.DuckSim(files={"getup": pt}, seed=seed, extra_mass=.08, noise=False); r = np.random.default_rng(seed)
    s.m.actuator_forcerange[:] *= pw; s.m.actuator_gainprm[:, 0] *= pw; s.m.actuator_biasprm[:, 1] *= pw
    b = np.load(os.path.join(D.HERE, "fall_bank.npz"))[k]; out = []
    for i in r.choice(len(b), n, replace=False):
        s.reset(q=b[i][5:18]); s.d.qpos[s.root_q + 2:s.root_q + 7] = b[i][:5]; mujoco.mj_forward(s.m, s.d)
        R = s.R; lean = np.degrees(np.arctan2(R[0, 2], R[2, 2])); hz0 = s.d.xpos[s.head][2]; ok = 0
        for _ in range(250): s.step("getup"); ok = ok + 1 if s.is_standing() else 0
        out.append((lean, ok >= 25, hz0))
    return k, out
if __name__ == "__main__":
    pt, n = os.path.abspath(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 60; pw = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, [(pt, k, i, n // 2, pw) for k in ("k0", "k2", "k3") for i in range(2)]))
    for k, nm in (("k0", "lying"), ("k2", "forward"), ("k3", "backward")):
        x = np.array([y[:2] for kk, o in R for y in o if kk == k], float); L = np.abs(x[:, 0])
        print(nm, "  ".join(f"{a}-{a+15}deg {int(x[(L>=a)&(L<a+15),1].sum())}/{int(((L>=a)&(L<a+15)).sum())}" for a in range(0, 90, 15)))
