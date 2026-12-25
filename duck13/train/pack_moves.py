import numpy as np, sys
o = {}
for k, f in (("push", sys.argv[1]), ("back", "moves/roll_back.npz"), ("left", "moves/roll_left.npz")): z = np.load(f); o[k] = z["x"]; o[k + "_dt"] = z["KT"]
np.savez(sys.argv[2], **o); print({k: v.shape for k, v in o.items()})
