"""Writes the captions onto the teardown frames and encodes a film.
python film/labels.py teardown <frames folder> <out.mp4>     python film/labels.py look <frames folder> <out.mp4>"""
import json
import os
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont

kind, d, out = sys.argv[1:4]
F = "C:/Windows/Fonts/"
f = {k: ImageFont.truetype(F + n, s) for k, n, s in (("name", "seguisb.ttf", 21), ("size", "segoeui.ttf", 18), ("big", "seguisb.ttf", 46), ("sub", "segoeui.ttf", 28))}
L = json.load(open(os.path.join(d, "labels.json"))) if kind == "teardown" else None
n = 600 if L else 300
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "17",
                       "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
INK = (20, 27, 33)


def text(dr, xy, s, font, a, anchor="la"):
    if a > 0:
        dr.text(xy, s, font=font, fill=(*INK, int(255 * min(1, a))), anchor=anchor)


def on(t, a, b, fade=.35):
    return max(0, min(1, (t - a) / fade)) * max(0, min(1, (b - t) / fade))


for i in range(1, n + 1):
    im = Image.open(os.path.join(d, f"{i:04d}.png")).convert("RGB")
    ov = Image.new("RGBA", im.size)
    dr = ImageDraw.Draw(ov)
    t = (i - 1) / 30
    if L:
        st = L["stages"] + [["Printed parts only", 6.9], ["", 8.0]]
        text(dr, (80, 70), "Duck13, assembled", f["big"], on(t, -1, st[0][1]))
        for (name, a), (_, b) in zip(st, st[1:]):
            text(dr, (80, 70), name, f["big"], on(t, a, b))
        text(dr, (960, 26), "31 printed parts and the hardware set", f["sub"], on(t, 15.2, 99), "ma")
        for c, (x, y, a) in L["frames"][str(i)].items():
            text(dr, (x, y), L["names"][c], f["name"], a, "ma")
            text(dr, (x, y + 25), L["sizes"][c], f["size"], a, "ma")
    else:
        text(dr, (80, 70), "Duck13", f["big"], on(t, 8.2, 99))
        text(dr, (80, 130), "45.5 cm standing, 13 servos", f["sub"], on(t, 8.5, 99))
    ff.stdin.write(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB").tobytes())
ff.stdin.close()
sys.exit(ff.wait())
