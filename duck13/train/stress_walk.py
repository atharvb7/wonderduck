"""Real-world stress test of a walking policy in plain MuJoCo: one trouble at a time, then all of them together.
    python stress_walk.py [policy.pt] [runs per condition]"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # processor only: each worker would otherwise claim graphics memory
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
PT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None

CASES = {  # friction, delay (20 ms ticks), servo strength, sensor tilt deg, slope deg, bumps mm, joint noise rad, speed sensor
    "as trained": {}, "slippery floor (tile, 0.35)": dict(mu=.35), "20 ms servo lag": dict(delay=1), "40 ms servo lag": dict(delay=2),
    "60 ms servo lag": dict(delay=3), "servos 30% weaker": dict(power=.7), "tilt sensor 4 deg off": dict(imu=4),
    "3 deg slope": dict(slope=3), "bumpy floor 4 mm": dict(bump=4), "bumpy floor 8 mm": dict(bump=8), "noisy angle readings": dict(jn=.05),
    "no body-speed reading": dict(speed=False),
    "all, moderate": dict(mu=.5, delay=1, power=.85, imu=2, slope=1.5, bump=3, jn=.03),
    "all, moderate, no speed": dict(mu=.5, delay=1, power=.85, imu=2, slope=1.5, bump=3, jn=.03, speed=False)}

def one(a):
    name, seed = a; c = dict(mu=.8, delay=0, power=1, imu=0, slope=0, bump=0, jn=.01, speed=True); c.update(CASES[name])
    import torch; torch.set_num_threads(1)
    import mujoco, duck_sim as D
    r = np.random.default_rng(seed)
    class Rough(D.DuckSim):
        @staticmethod
        def _light(spec):
            if c["bump"]:
                for x in range(-7, 15):
                    for y in range(-6, 9):
                        if abs(x) + abs(y) < 3: continue
                        h = r.uniform(0, c["bump"] / 1000)
                        g = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.05, .05, .01], pos=[x * .1, y * .1, h - .01], friction=[c["mu"], .005, .0001])
                        g.contype = g.conaffinity = 1
    s = Rough(files={"walk": PT} if PT else None, seed=seed, friction=c["mu"], extra_mass=.13); m, d = s.m, s.d
    m.actuator_gainprm[:, 0] *= c["power"]; m.actuator_biasprm[:, 1] *= c["power"]; m.actuator_forcerange[:] *= c["power"]
    az, sl = r.uniform(-3.14, 3.14), np.radians(c["slope"]); m.opt.gravity[:] = 9.81 * np.array([np.sin(sl) * np.cos(az), np.sin(sl) * np.sin(az), -np.cos(sl)])
    ax = r.uniform(-3.14, 3.14); t = np.radians(c["imu"]); k = np.array([np.cos(ax), np.sin(ax), 0]); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    Q = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    n = lambda a, e: a + r.uniform(-e, e, a.shape); hold = [np.zeros(13)] * (c["delay"] + 1); jb = r.uniform(-.02, .02, 13)
    vs, hs, L2, L3 = [], [], np.zeros(13), np.zeros(13); pol = s.pol["walk"]; dim = len(pol.mean)
    for i in range(700):
        T = i / 50; cmd = np.array([0, 0, 0] if T < 1 else [.2, 0, 0] if T < 6 else [.1, 0, .6] if T < 10 else [-.12, 0, 0])
        q, qd = d.qpos[s.qa], d.qvel[s.va]; v = s.sensor("imu_lin_vel")
        o = [n(v, .1) if c["speed"] else np.zeros(3)] if dim == 51 else []
        o += [n(Q @ s.sensor("imu_ang_vel"), .2), n(Q @ -s.R[2], .05), n(q - s.home + jb, c["jn"]), n(qd, 1.0), s.last, cmd]
        if dim == 74: o += [L2, L3]
        a = pol(np.concatenate(o)); L3, L2, s.last = L2, s.last, a; hold = hold[1:] + [a]; d.ctrl[s.ctrl_of] = s.home[s.act_j] + .25 * hold[0]
        for _ in range(4): mujoco.mj_step(m, d)
        if s.up < .72: return name, True, T, np.nan, np.nan
        if 2 < T < 6: vs.append(v[0])
        hs.append(s.up)
    return name, False, 14, np.mean(vs), np.degrees(np.arccos(2 * min(hs) - 1))

if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    with ProcessPoolExecutor(3) as ex: R = list(ex.map(one, [(k, i) for k in CASES for i in range(n)]))
    print(f"{'condition':30s} falls   speed (asked 0.20)   worst tilt")
    for k in CASES:
        x = [r for r in R if r[0] == k]; ok = [r for r in x if not r[1]]
        print(f"{k:30s} {sum(r[1] for r in x):2d}/{n}   " + (f"{np.mean([r[3] for r in ok]):+.2f} m/s             {max(r[4] for r in ok):3.0f} deg" if ok else "-"))
