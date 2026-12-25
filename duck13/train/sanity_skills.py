"""Quick look at a task: shapes, reward sizes with zero and random actions, speed."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, duck13_skills as S
from mjlab.envs import ManagerBasedRlEnv
f = {"GetUp": S.getup_cfg, "Kick": S.kick_cfg, "Dance": S.dance_cfg, "WalkReal": S.walk_cfg, "PushUp": S.push_cfg}[sys.argv[1]]
cfg = f(); cfg.scene.num_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 512
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); obs, _ = env.reset()
print(sys.argv[1], {k: tuple(v.shape) for k, v in obs.items()}, "HOME_H", round(S.V.HOME_HEIGHT, 3), "HEAD_Z", round(S.HEAD_Z, 3))
for tag, a in (("zero", 0.0), ("random", 0.6)):
    env.reset(); tot = 0; done = 0; t = time.time(); terms = torch.zeros(len(env.reward_manager.active_terms), device="cuda:0")
    N = 150
    for i in range(N):
        obs, r, te, tr, _ = env.step(a * torch.randn(env.num_envs, 13, device="cuda:0"))
        tot += r.mean().item(); done += te.sum().item(); terms += env.reward_manager._step_reward.mean(0)
    print(tag, f"reward/step {tot/N:.3f}  terminations {done}  {N*env.num_envs/(time.time()-t):.0f} steps/s  nan {bool(torch.isnan(obs['actor']).any())}")
    print("   ", {n: round(float(v) / N, 3) for n, v in zip(env.reward_manager.active_terms, terms)})
