"""Kick and dance tests in plain MuJoCo, with random floor grip, extra weight, ball weight and ball placement.
    python test_kick_dance.py kick|dance <policy.pt> [trials]"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # processor only: each worker would otherwise claim graphics memory
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

LAG, POW = int(os.environ.get('LAG', '0')), float(os.environ.get('POW', '1'))

def one(a):
    what, pt, seed = a
    import torch; torch.set_num_threads(1)
    import duck_sim as D
    r = np.random.default_rng(seed)
    s = D.DuckSim(files={what: pt}, seed=seed, friction=r.uniform(.6, 1.1), extra_mass=r.uniform(0, .16), ball_mass=r.uniform(.015, .06))
    q = s.home + r.uniform(-.04, .04, 13); low = 1; s.lag = LAG; s.power(POW)
    if what == "kick":
        b = np.array(D.S.BALL_XY) + r.uniform(-.015, .015, 2)
        s.reset(q=q, ball=tuple(b)); vmax = 0
        for i in range(250):
            s.step("kick"); vmax = max(vmax, s.ball_vel[0]); low = min(low, s.up)
        m = s.ball[:2] - b
        return dict(up=s.is_standing(), dist=m[0], side=np.degrees(np.arctan2(m[1], m[0])) if m[0] > .05 else 90, v=vmax, low=low)
    s.reset(q=q); T = D.S.DANCE; err = []; lift = [[], []]; f = [s.m.site(f"robot/{k}_foot").id for k in ("left", "right")]
    base = min(s.d.site_xpos[x][2] for x in f)
    for i in range(2 * T.n):
        if i in (170, 640): s.shove(*r.uniform(-.1, .1, 2))
        s.step("dance"); low = min(low, s.up); k = i % T.n
        err.append(np.abs(s.d.qpos[s.qa] - s.dance_q[k]).mean())
        ft = T.at(k * T.dt)[1]
        for n in (0, 1):
            if ft[n] == 0: lift[n].append(s.d.site_xpos[f[n]][2])
    return dict(up=low > .75, err=np.degrees(np.mean(err)), low=low, lift=np.mean([np.percentile(x, 90) for x in lift]) * 1000, drift=np.linalg.norm(s.pos[:2]), yaw=np.degrees(s.yaw))

if __name__ == "__main__":
    what, pt, n = sys.argv[1], os.path.abspath(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 48
    with ProcessPoolExecutor(3) as ex: R = list(ex.map(one, [(what, pt, i) for i in range(n)]))
    g = lambda k: np.array([x[k] for x in R], float); tilt = np.degrees(np.arccos(np.clip(2 * g("low") - 1, -1, 1)))
    if what == "kick":
        hit = g("dist") > .1
        print(f"kick: ball sent forward {int(hit.sum())}/{n}, still standing after {int(g('up').sum())}/{n}; distance median {np.median(g('dist')):.2f} m, "
              f"top ball speed {np.median(g('v')):.2f} m/s, direction off by {np.median(np.abs(g('side'))):.0f} deg median / {np.percentile(np.abs(g('side')),90):.0f} deg p90, worst tilt {tilt.max():.0f} deg")
    else:
        print(f"dance: 2 rounds without falling {int(g('up').sum())}/{n}; joints follow within {g('err').mean():.1f} deg, raised foot {g('lift').mean():.0f} mm, "
              f"drift {g('drift').mean()*100:.0f} cm, turn {np.abs(g('yaw')).mean():.0f} deg, worst tilt {tilt.max():.0f} deg")
