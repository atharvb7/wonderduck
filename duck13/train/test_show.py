"""The whole show without a camera, many times: random weight, grip, servo lag, ball place.   python test_show.py [runs]"""
import math, os, sys
from concurrent.futures import ProcessPoolExecutor
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
def one(seed):
    import torch; torch.set_num_threads(1)
    import duck_sim as D, demo
    r = np.random.default_rng(seed)
    class Quiet(demo.Show):
        def __init__(self): self.s = D.DuckSim(seed=seed, extra_mass=r.uniform(.05, .16), friction=r.uniform(.6, 1.1), ball_mass=r.uniform(.02, .05)); self.i = 0; self.goal = None
        def film(self, text): pass
    a = Quiet(); s = a.s; b = (r.uniform(.6, 1.3), r.uniform(-.4, .25)); s.reset(ball=b); s.lag = int(r.integers(0, 3)); out = {}
    ok, _ = a.go(b[0] - D.S.BALL_XY[0], b[1] - D.S.BALL_XY[1], 0, ""); a.run("walk", .8); a.run("kick", 3.4)
    m = s.ball[:2] - b; out["kick"] = ok and m[0] > 1 and s.up > .95; out["aim"] = math.degrees(math.atan2(m[1], m[0]))
    a.run("walk", .6); a.run("dance", D.S.DANCE.T); out["dance"] = s.up > .95; a.run("walk", 1.0)
    for n, p in (("up from front", 2.2), ("up from back", -2.7)):
        c, k = math.cos(s.yaw), math.sin(s.yaw); s.shove(vx=.6 * p * c, vy=.6 * p * k, wy=2.2 * p)
        for _ in range(60): a.step("walk")
        out[n + " fell"] = s.up < .7; out[n] = a.getup("")[0]; a.run("walk", .8)
    p0 = s.pos; a.run("walk", 4, (.2, 0, 0)); out["walks off"] = np.linalg.norm(s.pos[:2] - p0[:2]) > .4 and s.up > .95; out["lag"] = s.lag * 20
    return out
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, range(n)))
    for k in ("kick", "dance", "up from front fell", "up from front", "up from back fell", "up from back", "walks off"): print(f"{k:20s} {sum(bool(x[k]) for x in R)}/{n}")
    print("aim off by (deg):", [round(x["aim"]) for x in R]); print("complete shows without a mistake:", sum(all(x[k] for k in ("kick", "dance", "up from front", "up from back", "walks off")) for x in R), "of", n, " lags", [x["lag"] for x in R])
