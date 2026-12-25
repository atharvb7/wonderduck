"""Set the exploration noise of a checkpoint and give it a fresh optimiser.   python reset_noise.py in.pt out.pt 0.5"""
import sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False); p = c["actor_state_dict"]["distribution.std_param"]
print("noise was", p.min().item(), "-", p.max().item()); p.fill_(float(sys.argv[3])); c["optimizer_state_dict"]["state"] = {}; c["iter"] = 0; torch.save(c, sys.argv[2])
