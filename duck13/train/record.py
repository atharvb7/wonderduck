"""Headless video of a Duck13 checkpoint: mjlab's play with the live viewer swapped for a fixed-length loop.
    MUJOCO_GL=egl python train/record.py Duck13-Velocity-Flat --agent trained --checkpoint-file <pt> \
        --num-envs 1 --video True --video-length 400 --viewer native
The mp4 lands in <run>/videos/play/."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import duck13_velocity  # noqa: F401
import mjlab.scripts.play as P


class Loop:
    def __init__(self, env, policy, **_):
        self.env, self.policy = env, policy

    def run(self, *a, **k):
        obs = self.env.get_observations()
        n = int(os.environ.get("REC_STEPS", "420"))
        with torch.no_grad():
            for _ in range(n):
                obs, *_ = self.env.step(self.policy(obs))


P.NativeMujocoViewer = Loop
if __name__ == "__main__":
    P.main()
