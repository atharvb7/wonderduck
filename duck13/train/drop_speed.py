"""Turn the first walking policy (51 inputs) into a start point without the body-speed inputs (48).
Dropping an input that reads 0 is the same as folding its normalised value into the bias, so the policy behaves exactly
as if its speed sensor always read zero.   python drop_speed.py in.pt out.pt [number of new inputs]"""
import sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False); a = c["actor_state_dict"]; K = 3
z = -a["obs_normalizer._mean"][0, :K] / (a["obs_normalizer._std"][0, :K] + 0.01)
a["mlp.0.bias"] = a["mlp.0.bias"] + a["mlp.0.weight"][:, :K] @ z
a["mlp.0.weight"] = a["mlp.0.weight"][:, K:].clone()
for k in ("_mean", "_var", "_std"): a[f"obs_normalizer.{k}"] = a[f"obs_normalizer.{k}"][:, K:].clone()
if len(sys.argv) > 3:                                                               # room for new inputs that start without any effect
    n = int(sys.argv[3]); a["mlp.0.weight"] = torch.cat([a["mlp.0.weight"], torch.zeros(a["mlp.0.weight"].shape[0], n)], 1)
    for k, v in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)): a[f"obs_normalizer.{k}"] = torch.cat([a[f"obs_normalizer.{k}"], torch.full((1, n), v)], 1)
a["distribution.std_param"] = a["distribution.std_param"].clamp(min=0.35)          # room to explore again
c["optimizer_state_dict"]["state"] = {}                                             # fresh optimiser
c["iter"] = 0; torch.save(c, sys.argv[2]); print("saved", sys.argv[2], a["mlp.0.weight"].shape, "noise", a["distribution.std_param"].min().item())
