"""Duck13 print set: every printable part laid flat in its best print orientation, checked, and
packed as STL files (one per part) plus one 3MF with everything, and a fit-test kit.

    python print13.py   -> print/stl/*.stl, print/duck13_all_parts.3mf, print/fit_test/*.stl,
                           print/parts_list.csv, print/print_report.json
"""
import csv
import json
import os
import numpy as np
import trimesh
import manifold3d as mf
from servokit import CAD, cage, horn_plate, horn_cut, box, cyl_y, cyl_z, save, M, M2_PILOT, M3_PILOT, M3_CLEAR, M3_NUT_R, M3_NUT_H
import servokit as K

HERE = os.path.dirname(os.path.abspath(__file__))
PD = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "print")
BED = (220.0, 220.0, 250.0)          # Ender-3 class; most print services are larger
PLA = 1.24                            # g/cm3

# part -> (material, colour, walls, infill %, note)
STRUCT = ("PETG or PLA+", "any (hidden)", 4, 40)
COVER = ("PLA", "cream", 3, 15)
SPEC = {
    "trunk_frame_upper": STRUCT, "trunk_frame_lower": STRUCT, "deck": STRUCT, "neck": STRUCT, "head_mount": STRUCT, "head_plate": STRUCT,
    "left_hip_yaw": STRUCT, "right_hip_yaw": STRUCT, "left_pelvis": STRUCT, "right_pelvis": STRUCT,
    "left_thigh": STRUCT, "right_thigh": STRUCT, "left_shin": STRUCT, "right_shin": STRUCT,
    "left_foot": STRUCT, "right_foot": STRUCT,
    "odm_body_front": COVER, "odm_body_back": COVER, "odm_body_middle_top": COVER, "odm_body_middle_bottom": COVER,
    "odm_left_cache": COVER, "odm_right_cache": COVER, "odm_battery_pack_lid": ("PLA", "graphite", 3, 15),
    "head_top": COVER, "head_base": COVER, "neck_sleeve_a": COVER, "neck_sleeve_b": COVER,
    "top_hatch": ("PLA", "graphite", 3, 20),
    "face_plate": ("PLA", "graphite / black", 3, 15), "ear_l": ("PLA", "graphite", 3, 15), "ear_r": ("PLA", "graphite", 3, 15),
}
# hand-picked "down" direction (model frame) where the automatic choice isn't the sensible one
PREF = {"head_base": (0, 0, -1), "head_top": (0, 0, -1), "trunk_frame_upper": (0, 0, -1), "trunk_frame_lower": (0, 0, -1)}
SRC = {"neck_sleeve_a": "print/neck_sleeve_a.stl", "neck_sleeve_b": "print/neck_sleeve_b.stl"}


def rotations():
    """24 axis-aligned orientations."""
    out = []
    axes = np.eye(3)
    for down in (axes[0], -axes[0], axes[1], -axes[1], axes[2], -axes[2]):
        R = trimesh.geometry.align_vectors(down, [0, 0, -1])
        for k in range(4):
            out.append(trimesh.transformations.rotation_matrix(k * np.pi / 2, [0, 0, 1]) @ R)
    return out


def score(t):
    """support burden: area of faces overhanging more than 45 deg that are not on the bed, plus a little height."""
    zmin = t.bounds[0, 2]
    n = t.face_normals
    c = t.triangles_center
    over = (n[:, 2] < -0.707) & (c[:, 2] > zmin + 0.3)
    on_bed = (n[:, 2] < -0.99) & (c[:, 2] <= zmin + 0.3)
    o, b = t.area_faces[over].sum(), t.area_faces[on_bed].sum()
    # biggest flat face down first (stable, strong layers along cheeks/plates), then fewer supports, then lower
    return -b + 0.3 * o + 3.0 * t.extents[2], o, b


def orient(t, down=None):
    if down is not None:
        tt = t.copy()
        tt.apply_transform(trimesh.geometry.align_vectors(np.array(down, float), [0, 0, -1]))
        _, over, bed = score(tt)
        tt.apply_translation([-tt.bounds[0, 0] - tt.extents[0] / 2, -tt.bounds[0, 1] - tt.extents[1] / 2, -tt.bounds[0, 2]])
        return tt, over, bed
    best = None
    seen = set()
    for R in rotations():
        key = tuple(np.round(R[:3, :3], 3).ravel())
        if key in seen:
            continue
        seen.add(key)
        tt = t.copy(); tt.apply_transform(R)
        s = score(tt)
        if tt.extents[0] > BED[0] or tt.extents[1] > BED[1] or tt.extents[2] > BED[2]:
            s = (s[0] + 1e6,) + s[1:]
        if best is None or s[0] < best[0][0]:
            best = (s, tt)
    (_, over, bed), tt = best
    tt.apply_translation([-tt.bounds[0, 0] - tt.extents[0] / 2, -tt.bounds[0, 1] - tt.extents[1] / 2, -tt.bounds[0, 2]])
    return tt, over, bed


def thickness(t, n=600, seed=0):
    """local wall thickness: from surface points, distance along the inward normal to the next surface."""
    rng = np.random.default_rng(seed)
    pts, fid = trimesh.sample.sample_surface(t, n, seed=seed)
    nrm = -t.face_normals[fid]
    v0, v1, v2 = (t.vertices[t.faces[:, i]] for i in range(3))
    e1, e2 = v1 - v0, v2 - v0
    out = []
    for o, d in zip(pts + nrm * 1e-3, nrm):
        p = np.cross(d, e2); det = (e1 * p).sum(1)
        ok = np.abs(det) > 1e-9
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = o - v0
        u = (s * p).sum(1) * inv
        q = np.cross(s, e1)
        v = (q * d).sum(1) * inv
        w = (e2 * q).sum(1) * inv
        h = w[ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (w > 1e-4)]
        out.append(h.min() if len(h) else np.inf)
    out = np.array(out)
    keep = np.isfinite(out)
    return out[keep], pts[keep]


# ---------------------------------------------------------------- frame split
FRAME_BOLTS = [(-30.0, 0.0), (-15.0, 0.0)]          # M3 x 16 button head, down through the floor into the keel


def split_frame():
    """trunk frame -> upper (floor and everything above, printed floor-down) + lower (keel and hip pivot
    plate, printed plate-down).  A 2 mm tenon on the keel locates the halves; 2 x M3 bolts clamp them."""
    import parts13 as P
    t = trimesh.load(os.path.join(PD, "trunk_frame.stl"))
    f = M(mf.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))
    zs = P.FLOOR_TOP - P.FLOOR["t"]
    big = 1000.0
    up = f ^ box(-big, big, -big, big, zs, big)
    lo = f ^ box(-big, big, -big, big, -big, zs)
    kx0, kx1 = P.LOWER["x"][0], P.LOWER["x"][1] + 8
    lo += box(kx0 + 1.5, kx1 - 1.5, -3.5, 3.5, zs - 0.01, zs + 2.0)                  # tenon
    up -= box(kx0 + 1.35, kx1 - 1.35, -3.65, 3.65, zs - 0.01, zs + 2.2)               # its socket (0.15 mm)
    for x, y in FRAME_BOLTS:
        up -= cyl_z(M3_CLEAR / 2, zs - 1, P.FLOOR_TOP + 1, x=x, y=y)
        lo -= cyl_z(M3_PILOT / 2, zs - 14, zs + 2.5, x=x, y=y)
    out = {}
    for n, m in (("trunk_frame_upper", up), ("trunk_frame_lower", lo)):
        mesh = m.to_mesh()
        out[n] = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)
    return out


# ---------------------------------------------------------------- fit-test kit
def fit_kit():
    """small coupons to print FIRST: they prove the servo pockets, horns and screw holes on YOUR printer."""
    kit = {}
    for k in ("SG90", "MG90S", "MG996R"):
        kit[f"fit_{k}_pocket"] = cage(k)                                   # servo drops in, tabs screw down
        s = CAD[k]
        if k == "MG996R":
            plate = box(-14, 14, s["ht"], s["ht"] + 4, -14, 14)          # aluminium disc horn bolts to this
            kit[f"fit_{k}_horn_cheek"] = plate - horn_cut(k, (0, -1))
        else:
            kit[f"fit_{k}_horn_plate"] = horn_plate(k, (40, 14))        # stock double-arm horn nests in this
    # screw strip: M2 pilot, M2 clearance, M3 pilot, M3 clearance, M3 nut trap (left -> right), 5 mm thick
    strip = box(0, 62, 0, 12, 0, 5)
    xs = [6, 18, 30, 42, 54]
    strip -= cyl_z(M2_PILOT / 2, -1, 6, x=xs[0], y=6)
    strip -= cyl_z(2.4 / 2, -1, 6, x=xs[1], y=6)
    strip -= cyl_z(M3_PILOT / 2, -1, 6, x=xs[2], y=6)
    strip -= cyl_z(M3_CLEAR / 2, -1, 6, x=xs[3], y=6)
    strip -= cyl_z(M3_CLEAR / 2, -1, 6, x=xs[4], y=6)
    strip -= M.cylinder(M3_NUT_H + 1, M3_NUT_R, M3_NUT_R, 6).translate((xs[4], 6, -1))
    for i in range(5):                                                      # 1..5 notches on the edge to tell them apart
        for j in range(i + 1):
            strip -= box(xs[i] - 3 + j * 1.6, xs[i] - 2.2 + j * 1.6, -0.1, 1.0, 4.0, 5.1)
    kit["fit_screw_strip"] = strip
    return kit


def shim_set():
    """one print bed of shims that take up real-world size spread (no re-print needed):
    MG996R horn shims (between the aluminium disc horn and the bracket, bolts pass through the slots):
    0.5 / 1.0 / 2.0 mm x 10 each; M3 washers (idler side of every U bracket) 0.6 / 1.2 mm x 24 each."""
    out = []
    t_h = [0.5] * 10 + [1.0] * 10 + [2.0] * 10
    for i, t in enumerate(t_h):
        x, y = (i % 6) * 24.0, (i // 6) * 24.0
        d = cyl_z(10.5, 0, t, x=x, y=y) - cyl_z(4.6, -1, t + 1, x=x, y=y)
        for k in range(4):
            a = np.pi / 4 + k * np.pi / 2
            d -= M.batch_hull([cyl_z(M3_CLEAR / 2, -1, t + 1, x=x + r * np.cos(a), y=y + r * np.sin(a)) for r in (6.5, 9.0)])
        for j in range(int(round(t / 0.5))):                      # notches = thickness in 0.5 mm steps
            d -= box(x + 9.0 + 0.0, x + 11.0, y - 4.0 + j * 2.0, y - 3.0 + j * 2.0, -1, t + 1)
        out.append(d)
    for i in range(48):
        t = 0.6 if i < 24 else 1.2
        x, y = 150.0 + (i % 6) * 10.0, (i // 6) * 10.0
        out.append(cyl_z(3.5, 0, t, x=x, y=y) - cyl_z(M3_CLEAR / 2, -1, t + 1, x=x, y=y))
    return M.batch_boolean(out, mf.OpType.Add)


def main():
    os.makedirs(os.path.join(OUT, "stl"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "fit_test"), exist_ok=True)
    info = json.load(open(os.path.join(HERE, "parts.json")))
    rows, report, scene = [], {}, trimesh.Scene()
    halves = split_frame()
    for name, (mat, colour, walls, infill) in SPEC.items():
        t = halves[name] if name in halves else trimesh.load(os.path.join(PD, SRC.get(name, f"{name}.stl")))
        bodies = len(t.split(only_watertight=False))
        tt, over, bed = orient(t, PREF.get(name))
        th, tp = thickness(t)
        thin = tp[th < 0.8]
        fits = bool(np.all(tt.extents <= np.array(BED)))
        grams = t.volume / 1000 * PLA
        supports = "none" if over < 60 else ("light (touching bed only)" if over < 600 else "yes")
        tt.export(os.path.join(OUT, "stl", f"{name}.stl"))
        scene.add_geometry(tt, node_name=name, geom_name=name)
        r = dict(material=mat, colour=colour, walls=walls, infill_pct=infill,
                 size_mm=[round(float(v), 1) for v in tt.extents], fits_220_bed=fits,
                 solid_grams_pla=round(grams, 1), bodies=bodies, watertight=bool(t.is_watertight),
                 overhang_cm2=round(over / 100, 1), bed_contact_cm2=round(bed / 100, 1), supports=supports,
                 wall_min_mm=round(float(np.percentile(th, 1)), 2) if len(th) else None,
                 wall_p5_mm=round(float(np.percentile(th, 5)), 2) if len(th) else None)
        report[name] = r
        rows.append([name, 1, mat, colour, walls, infill, supports, "x".join(f"{v:.0f}" for v in tt.extents), r["solid_grams_pla"]])
        print(f"{name:24s} {r['size_mm']}  bodies={bodies} wt={r['watertight']} sup={supports:26s} wall p1={r['wall_min_mm']} p5={r['wall_p5_mm']}")
        if len(thin):
            print(f"    thin (<0.8 mm) at {len(thin)}/{len(th)} samples, e.g. " + "; ".join(str(np.round(q, 0).tolist()) for q in thin[:4]))
    scene.export(os.path.join(OUT, "duck13_all_parts.3mf"))
    t = save(shim_set(), os.path.join(OUT, "stl", "shim_set.stl"))
    print(f"shim_set                 {np.round(t.extents, 1).tolist()}  {t.volume / 1000 * PLA:.1f} g  (PETG/PLA+, 100% infill, 0.1-0.2 mm layers)")
    rows.append(["shim_set", 1, "PETG or PLA+", "any", "solid", 100, "none", "x".join(f"{v:.0f}" for v in t.extents), round(t.volume / 1000 * PLA, 1)])
    for name, m in fit_kit().items():
        t = save(m, os.path.join(OUT, "fit_test", f"{name}.stl"))
        tt, over, _ = orient(t)
        tt.export(os.path.join(OUT, "fit_test", f"{name}.stl"))
        print(f"{name:24s} {np.round(tt.extents, 1).tolist()}  {t.volume / 1000 * PLA:.1f} g")
    with open(os.path.join(OUT, "parts_list.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "qty", "material", "colour", "walls", "infill_%", "supports", "size_mm", "solid_g_PLA"])
        w.writerows(rows)
    json.dump(report, open(os.path.join(OUT, "print_report.json"), "w"), indent=1)
    print("total solid PLA %.0f g" % sum(r["solid_grams_pla"] for r in report.values()))


if __name__ == "__main__":
    main()
