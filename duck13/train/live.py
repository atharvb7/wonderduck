"""Live window on the desktop: what the duck can do so far (about a minute, real time).
    python live.py     drag = turn the view, right-drag = move, wheel = zoom"""
import os, sys, time
os.environ["MUJOCO_GL"] = "glfw"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import mujoco, mujoco.viewer, numpy as np
import duck_sim as D

s = D.DuckSim(extra_mass=0.13)
F, G = mujoco.mjtFontScale.mjFONTSCALE_200, mujoco.mjtGridPos.mjGRID_TOPLEFT

with mujoco.viewer.launch_passive(s.m, s.d, show_left_ui=False, show_right_ui=False) as v:
    v.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; v.cam.trackbodyid = s.trunk
    v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.2, 140, -14
    print("window open", flush=True)

    def play(skill, sec, text, sub="", cmd=(0, 0, 0)):
        v.set_texts((F, G, text, sub)); t0 = time.time(); n = int(sec * 50)
        for i in range(n):
            if not v.is_running(): return False
            with v.lock(): s.step(skill, cmd)
            v.sync(); time.sleep(max(0, t0 + (i + 1) * .02 - time.time()))
        return True

    def fall(k, name):
        with v.lock(): s.reset(rpy=D.S.POSES[k] + (0.4,), z=D.S.POSE_Z[k] + .03)
        t0, i, w = time.time(), 0, ""
        while w != "up" and i < 1200:
            if not v.is_running(): return False
            with v.lock(): w = s.recover_step()
            v.set_texts((F, G, f"Fell on its {name}", w)); v.sync(); i += 1; time.sleep(max(0, t0 + i * .02 - time.time()))
        return play("walkreal", 1, f"Fell on its {name}", "standing again")

    with v.lock(): s.reset(ball=(D.S.BALL_XY[0], D.S.BALL_XY[1]))
    ok = play("walkreal", 1.5, "Kick") and play("kick", 4, "Kick") and play("walkreal", 6, "Walking", "", (.22, 0, 0)) and play("walkreal", 5, "Turning", "", (.12, 0, .7)) \
        and play("walkreal", 1, "Dance") and play("dance", D.S.DANCE.T, "Dance")
    for k, n in ((0, "front"), (1, "back"), (3, "side")): ok = ok and fall(k, n)
    if ok: play("walkreal", 4, "Done", "window closes by itself")
print("finished" if ok else "closed by user", flush=True)
os._exit(0)                                          # the window library can hang on exit
