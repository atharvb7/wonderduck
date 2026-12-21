"""contact sheet of every print file as it sits on the bed -> renders/print_layout.png"""
import mujoco, numpy as np, glob, os, imageio.v3 as iio, trimesh
from PIL import Image, ImageDraw
files = sorted(glob.glob('print/stl/*.stl')) + sorted(glob.glob('print/fit_test/*.stl'))
tiles = []
for f in files:
    t = trimesh.load(f); ext = t.extents; s = max(ext)
    xml = f'''<mujoco><asset><mesh name="m" file="{os.path.abspath(f)}" scale="0.001 0.001 0.001"/>
    <texture name="g" type="2d" builtin="checker" rgb1=".86 .88 .9" rgb2=".8 .82 .85" width="64" height="64"/>
    <material name="g" texture="g" texrepeat="22 22"/></asset>
    <visual><global offwidth="400" offheight="320"/><headlight ambient=".45 .45 .45" diffuse=".6 .6 .6"/><rgba haze="1 1 1 1"/></visual>
    <worldbody><geom type="plane" size=".11 .11 .01" material="g"/>
    <geom type="mesh" mesh="m" rgba=".95 .74 .4 1"/></worldbody></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 320, 400); cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, ext[2] / 2000]; cam.distance = max(0.12, s / 1000 * 2.2); cam.azimuth = 135; cam.elevation = -30
    r.update_scene(d, cam); img = r.render().copy(); r.close()
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    label = f"{os.path.basename(f)[:-4]}  h={ext[2]:.0f}mm"
    dr.rectangle((0, 0, 400, 16), fill=(255, 255, 255)); dr.text((5, 3), label, fill=(0, 0, 0))
    tiles.append(np.array(im))
cols = 6; rows = (len(tiles) + cols - 1) // cols
tiles += [np.full_like(tiles[0], 255)] * (rows * cols - len(tiles))
sheet = np.concatenate([np.concatenate(tiles[r * cols:(r + 1) * cols], 1) for r in range(rows)], 0)
iio.imwrite('renders/print_layout.png', sheet)
print(len(files), 'parts')
