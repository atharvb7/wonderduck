"""One round of the dance as a video.   python dance_clip.py policy.pt out.mp4"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import imageio, numpy as np, duck_sim as D
s = D.DuckSim(files={"dance": os.path.abspath(sys.argv[1])}, extra_mass=.13, seed=3); s.renderer(1280, 720); s._look = np.array([0, 0, .21])
w = imageio.get_writer(sys.argv[2], fps=50, quality=8); low = 1; f = [s.m.site(f"robot/{k}_foot").id for k in ("left", "right")]; z = []
for i in range(500):
    s.step("dance"); low = min(low, s.up); z.append([s.d.site_xpos[k][2] * 1000 for k in f])
    a = i / 500; w.append_data(s.frame(az=180 - 28 * np.cos(2 * np.pi * a), el=-7, dist=.80, look=[*s.pos[:2], .21]))
w.close(); z = np.array(z); b = z[:20].min(0); T = D.S.DANCE
print("worst tilt %.0f deg, drift %.1f cm, highest foot lift left %.0f mm right %.0f mm during the taps" % (np.degrees(np.arccos(2 * low - 1)), 100 * np.linalg.norm(s.pos[:2]), *(z[240:360] - b).max(0)))
