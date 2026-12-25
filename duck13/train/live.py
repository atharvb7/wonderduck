"""Live window on the desktop: what the duck can do so far (about 75 s, real time).
    python live.py [getup policy]     drag = turn the view, right-drag = move, wheel = zoom"""
import os, sys, time
os.environ["MUJOCO_GL"] = "glfw"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import mujoco, mujoco.viewer, numpy as np
import duck_sim as D

files = {"getup": os.path.abspath(sys.argv[1])} if len(sys.argv) > 1 else {}
s = D.DuckSim(files=files, extra_mass=0.13)
if "dance" not in s.pol: s.pol["dance"] = lambda o: np.zeros(13)
raw = "dance" not in D.FILES or not os.path.exists(os.path.join(D.POL, D.FILES["dance"]))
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

    def drop(k):
        with v.lock(): s.reset(rpy=D.S.POSES[k] + (0.4,), z=D.S.POSE_Z[k] + .03)

    ok = play("walk", 3, "Standing") and play("walk", 8, "Walking forward", "", (.25, 0, 0)) and play("walk", 7, "Turning left", "", (.12, 0, .7)) \
        and play("walk", 7, "Turning right", "", (.12, 0, -.7)) and play("walk", 5, "Walking backward", "", (-.15, 0, 0))
    if ok and "getup" in s.pol:
        for k, n in ((0, "front"), (1, "back"), (2, "side")):
            drop(k); ok = ok and play("getup", 7, f"Learning to stand up: fell on its {n}", "still training")
    if ok:
        with v.lock(): s.reset()
        ok = play("walk", 1.5, "Dance") and play("dance", D.S.DANCE.T * 1.5, "Dance", "choreography only, not trained yet" if raw else "")
    if ok: play("walk", 4, "Done", "window closes by itself")
print("finished" if ok else "closed by user", flush=True)
os._exit(0)                                          # the window library can hang on exit
