"""SDF shape toolkit (from Duck16's shells16.py): blended ellipsoids -> marching cubes -> manifold."""
import numpy as np
import manifold3d as mf
import trimesh
from skimage.measure import marching_cubes
from servokit import box

M = mf.Manifold
H = 0.7


# ------------------------------------------------------------------ SDF toolkit (numpy)
def ellipsoid(X, Y, Z, c, r, R=None):
    px, py, pz = X - c[0], Y - c[1], Z - c[2]
    if R is not None:                      # rotate the query point into the ellipsoid frame
        px, py, pz = (R[0, 0] * px + R[1, 0] * py + R[2, 0] * pz,
                      R[0, 1] * px + R[1, 1] * py + R[2, 1] * pz,
                      R[0, 2] * px + R[1, 2] * py + R[2, 2] * pz)
    k0 = np.sqrt((px / r[0]) ** 2 + (py / r[1]) ** 2 + (pz / r[2]) ** 2)
    k1 = np.sqrt((px / r[0] ** 2) ** 2 + (py / r[1] ** 2) ** 2 + (pz / r[2] ** 2) ** 2)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


_h = [H]


def grid(lo, hi, h=H):
    _h[0] = h
    xs = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    X, Y, Z = np.meshgrid(*xs, indexing="ij")
    return X, Y, Z, np.array([x[0] for x in xs])


def solid(sdf, origin, level=0.0):
    """closed manifold of {sdf <= level}."""
    sdf = sdf.copy()
    big = level + 1.0                       # close the surface where it leaves the sampled box
    sdf[[0, -1], :, :] = big; sdf[:, [0, -1], :] = big; sdf[:, :, [0, -1]] = big
    h = _h[0]
    v, f, _, _ = marching_cubes(sdf, level=level, spacing=(h, h, h))
    v = v + origin
    t = trimesh.Trimesh(v, f, process=True)
    if t.volume < 0:
        t.invert()
    mesh = mf.Mesh(vert_properties=np.asarray(t.vertices, np.float32), tri_verts=np.asarray(t.faces, np.uint32))
    mesh.merge()
    m = M(mesh)
    return m.simplify(0.02)


def slab(z0, z1, xy=400):
    return box(-xy, xy, -xy, xy, z0, z1)


def along(r, p0, p1):
    """cylinder of radius r from p0 to p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    z = d / L
    x = np.cross([0, 1, 0], z) if abs(z[1]) < 0.9 else np.cross([1, 0, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)[:3]
    T = np.column_stack([x, y, z, p0])
    return M.cylinder(L, r, r, 48).transform(T)


def surface_point(c, r, d):
    d = np.asarray(d, float) / np.linalg.norm(d)
    t = 1.0 / np.sqrt(np.sum((d / r) ** 2))
    return np.asarray(c) + t * d
