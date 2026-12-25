"""contact sheet of a video: strip.py in.mp4 out.png [n] [t0 t1]"""
import sys, imageio.v2 as I, numpy as np
from PIL import Image
f = [x for x in I.get_reader(sys.argv[1])]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
a, b = (float(sys.argv[4]) * 25, float(sys.argv[5]) * 25) if len(sys.argv) > 5 else (0, len(f) - 1)
s = [Image.fromarray(f[min(len(f) - 1, int(k))]).resize((480, 270)) for k in np.linspace(a, b, n)]
g = Image.new("RGB", (4 * 480, -(-n // 4) * 270)); [g.paste(m, ((i % 4) * 480, (i // 4) * 270)) for i, m in enumerate(s)]; g.save(sys.argv[2])
