"""Walk test on the new body, in plain MuJoCo: forward, turn, sideways, back, shoves. Video + numbers."""
import sys
import imageio, numpy as np
from PIL import Image, ImageDraw, ImageFont
import duck_sim as D
plan = [("Stand", (0, 0, 0), 1.5), ("Walk forward", (0.25, 0, 0), 4), ("Turn left", (0.12, 0, 0.7), 4), ("Turn right", (0.12, 0, -0.7), 4),
        ("Sidestep", (0, 0.1, 0), 3), ("Walk backward", (-0.15, 0, 0), 3), ("Shoved while walking", (0.2, 0, 0), 4), ("Stop", (0, 0, 0), 1.5)]
s = D.DuckSim(extra_mass=0.13); s.renderer(); f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
w = imageio.get_writer(sys.argv[1], fps=25, quality=8)
for name, c, T in plan:
    n = int(T * 50); p0, y0 = s.pos, s.yaw; vel = []; dyaw = 0; yp = y0; low = 1
    for i in range(n):
        if name.startswith("Shoved") and i in (60, 130): s.shove(vy=0.25 if i == 60 else -0.25)
        s.step("walk", c); low = min(low, s.up)
        if i > n // 4: vel.append(s.sensor("imu_lin_vel")[:2])
        dyaw += (s.yaw - yp + np.pi) % (2 * np.pi) - np.pi; yp = s.yaw
        if i % 2 == 0:
            im = Image.fromarray(s.frame(az=130)); ImageDraw.Draw(im).text((36, 30), name, font=f, fill=(30, 40, 60)); w.append_data(np.asarray(im))
    v = np.mean(vel, 0); print(f"{name:22s} asked vx {c[0]:+.2f} vy {c[1]:+.2f} turn {c[2]:+.2f} | got vx {v[0]:+.2f} vy {v[1]:+.2f} turn {dyaw/T:+.2f} | worst tilt {np.degrees(np.arccos(2*low-1)):.0f} deg")
w.close()
