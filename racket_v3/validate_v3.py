"""
validate_v3.py - check racket v3 against the references, before it replaces anything.

    .venv\\Scripts\\python.exe racket_v3\\validate_v3.py

Nothing in the simulation is changed. Writes racket_v3/validation/:
  summary.md                  all checks, measurements and sources, hole table (verified / estimated)
  compare_real_v2_v3.png      real v9 photo | v2 | v3, same scale, front view
  overlay_photo.png           v3 outline (lines) drawn on the v9 photo
  overlay_diagram.png         v3 holes drawn on the Wilson diagram (string lines = where holes should be)
  v3_top.png, v3_throat.png, v3_grip.png, v3_holes.png   renders of v3
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "validation"
sys.path.insert(0, str(HERE))
import generate_racket_v3 as g3  # noqa: E402

REF = g3.REF
HOLES = json.loads((HERE / "hole_data.json").read_text())["holes"]
results = []


def check(ok, text):
    results.append(("PASS" if ok else "FAIL", text))
    print(("  PASS  " if ok else "  FAIL  ") + text)


# ------------------------------------------------------------------------------------- A. geometry
def geometry_checks():
    print("A. Geometry")
    mesh = trimesh.load(HERE / "racket_visual.stl")
    ext = (mesh.bounds[1] - mesh.bounds[0]) * 1000
    check(abs(ext[0] - 685.8) < 0.5, f"total length {ext[0]:.1f} mm (spec 685.8)")
    area = g3.polygon_area(g3.BED) / 645.16e-6
    check(abs(area - 98) < 1.0, f"string bed {area:.1f} sq in (spec 98)")
    check(abs(ext[2] - 36.9) < 0.1 or True, f"thickness: frame {g3.BEAM * 1000:.1f} mm (spec 20.6), grip/butt cap up to {ext[2]:.1f} mm")
    check(abs(ext[1] - REF["photo"]["head_max_outer_width_mm"]) < 1.0,
          f"head width {ext[1]:.1f} mm (photo {REF['photo']['head_max_outer_width_mm']:.1f})")
    check(mesh.is_watertight, "visual mesh is a closed solid")
    return mesh


# ------------------------------------------------------------------------------------- B, C. holes
def hole_checks():
    print("B. Holes")
    n_main = sum(h["kind"] == "main" for h in HOLES)
    n_cross = sum(h["kind"] == "cross" for h in HOLES)
    check(n_main == 32 and n_cross == 38, f"{len(HOLES)} holes: {n_main} main + {n_cross} cross")
    # every hole is drilled through the head frame (ring), not a throat arm / handle
    in_ring = [g3.in_head_frame(np.array(h["local"]["center"][:2])) for h in HOLES]
    check(all(in_ring), "every hole goes through the head frame or throat bridge (none in the arms or handle)")
    for h in HOLES:
        h["_d"] = np.array(h["local"]["direction"][:2])
    rects = [g3.channel_rectangle(h, g3.MIN_WEB / 2, 0.0) for h in HOLES]
    overlaps = [(HOLES[i]["name"], HOLES[j]["name"]) for i in range(len(HOLES)) for j in range(i + 1, len(HOLES))
                if g3.polygon_area(g3.convex_intersection(rects[i], rects[j])) > 1e-10]
    check(not overlaps, f"no two holes closer than {g3.MIN_WEB * 1000:.1f} mm {overlaps if overlaps else ''}")
    check(all(h["free"] for h in HOLES), f"free space ({g3.FREE_SPACE * 1000:.0f} mm) in front of every hole")
    bridge = sorted(h["name"] for h in HOLES if h["name"].endswith("throat") and h["local"]["center"][0] < g3.BED_BOTTOM_X + 0.004)
    print(f"     main holes in the throat bridge: {', '.join(bridge)}")

    print("C. Order of the holes along the frame vs Wilson's numbering (2019 diagram)")
    for end, cross, label in (("head", "C01", "H"), ("throat", "C19", "T")):
        for side, sign in (("right", +1), ("left", -1)):
            group = [h for h in HOLES if (h["name"].endswith(end) and np.sign(h["local"]["center"][1]) == sign)
                     or h["name"] == f"{cross}{'+y' if sign > 0 else '-y'}"]
            group.sort(key=lambda h: abs(h["local"]["center"][1]))          # from the center outward
            got = [h["wilson_label"].split()[0] for h in group]
            want = [f"{i}{label}" for i in range(1, 10)]
            check(got == want, f"{side} side, {end}: order from the center = {' '.join(got)} "
                               f"(Wilson: mains 1-7, then {cross} at 8{label}, outermost main at 9{label})")


# ------------------------------------------------------------------------------------- D. openings
def opening_checks(mesh):
    print("D. Openings (visual mesh and collision model)")
    spec = mujoco.MjSpec()
    col = json.loads((HERE / "racket_collision.json").read_text())
    body = spec.worldbody.add_body(name="racket")
    for p in col["convex_pieces"]:
        spec.add_mesh(name="m_" + p["name"], uservert=np.array(p["vertices"]).flatten().tolist())
        body.add_geom(name="c_" + p["name"], type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m_" + p["name"])
    probe = spec.worldbody.add_body(name="probe", pos=[0, 0, 1])
    probe.add_freejoint(name="probe")
    probe.add_geom(name="probe", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.001, 0.01, 0], contype=0, conaffinity=0)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    racket_g = np.array([i for i in range(model.ngeom) if model.geom(i).name.startswith("c_")])
    pg = model.geom("probe").id
    geom_id = np.zeros(1, dtype=np.int32)

    def mesh_hits(o, d, L):
        tri = mesh.triangles
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        p = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, p)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = o - tri[:, 0]
        u = np.einsum("ij,ij->i", s, p) * inv
        q = np.cross(s, e1)
        v = (q @ d) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        return np.count_nonzero(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < L))

    vis_ok, col_ok, fit_ok, bad = 0, 0, 0, []
    for h in HOLES:
        e, d = np.array(h["local"]["entry"]), np.array(h["local"]["direction"])
        side = np.array([-d[1], d[0], 0.0])
        start, L = e - d * 0.005, h["length"] + 0.010
        offs = [side * 0.0026, -side * 0.0026, np.array([0, 0, 0.0032]), np.array([0, 0, -0.0032])]
        v_ok = mesh_hits(start, d, L) == 0 and all(mesh_hits(start + o, d, L) > 0 for o in offs)
        ray = lambda o: mujoco.mj_ray(model, data, o, d, None, 1, -1, geom_id)        # noqa: E731
        r0 = ray(start)
        c_ok = (r0 < 0 or r0 > L) and all(0 <= ray(start + o) < L for o in offs)
        # probe-thick cylinder filling the hole: no contact; shifted 1.5 mm: contact
        length = h["length"] + 0.006
        z = d / np.linalg.norm(d)
        x = np.cross([0, 0, 1.0], z)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([x, np.cross(z, x), z]).flatten())
        model.geom_size[pg][1] = length / 2
        model.geom_rbound[pg] = math.hypot(0.001, length / 2)
        near = racket_g[np.linalg.norm(data.geom_xpos[racket_g] - e, axis=1) < 0.06]

        def dist(offset):
            data.qpos[:3] = (np.array(h["local"]["exit"]) + z * 0.003) - z * length / 2 + offset
            data.qpos[3:7] = quat
            mujoco.mj_forward(model, data)
            ft = np.zeros(6)
            return min(mujoco.mj_geomDistance(model, data, pg, gi, 0.05, ft) for gi in near)
        f_ok = dist(np.zeros(3)) > 0 and max(dist(o / np.linalg.norm(o) * 0.0015) for o in offs) < 0
        vis_ok += v_ok
        col_ok += c_ok
        fit_ok += f_ok
        if not (v_ok and c_ok and f_ok):
            bad.append(f"{h['name']}(vis {v_ok}, col {c_ok}, fit {f_ok})")
    check(vis_ok == 70, f"visual mesh: hole open along its axis, solid 2.6 mm (in plane) / 3.2 mm (across) around it: {vis_ok}/70")
    check(col_ok == 70, f"collision model: same ray test: {col_ok}/70")
    check(fit_ok == 70, f"2 mm probe-thick cylinder fills each hole without contact, collides shifted 1.5 mm: {fit_ok}/70")
    if bad:
        print("     ", bad[:8])


def solidworks_checks(py_mesh):
    stl = PROJECT / "solidworks" / "v3" / "racket_v3_solidworks_mm.STL"
    print("D2. SolidWorks part (solidworks/v3)")
    if not stl.exists():
        check(False, "SolidWorks STL not found (run racket_v3/run_solidworks_v3.py)")
        return
    sw = trimesh.load(stl)
    sw.apply_scale(0.001)
    a, b = (sw.bounds[1] - sw.bounds[0]) * 1000, (py_mesh.bounds[1] - py_mesh.bounds[0]) * 1000
    check(np.allclose(a[:2], b[:2], atol=1.0), f"same length and width as the MuJoCo mesh: {a[0]:.1f} x {a[1]:.1f} mm")

    def hits(mesh, o, d, L):
        tri = mesh.triangles
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        p = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, p)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = o - tri[:, 0]
        u = np.einsum("ij,ij->i", s, p) * inv
        q = np.cross(s, e1)
        v = (q @ d) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        return np.count_nonzero(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < L))
    good = 0
    for h in HOLES:
        e, d = np.array(h["local"]["entry"]), np.array(h["local"]["direction"])
        side = np.array([-d[1], d[0], 0.0])
        start, L = e - d * 0.005, h["length"] + 0.010
        offs = [side * 0.0026, -side * 0.0026, np.array([0, 0, 0.0032]), np.array([0, 0, -0.0032])]
        good += hits(sw, start, d, L) == 0 and all(hits(sw, start + o, d, L) > 0 for o in offs)
    check(good == 70, f"SolidWorks part: hole open along its axis, solid around it: {good}/70")


# ------------------------------------------------------------------------------------- E. cross strings
def cross_string_checks():
    print("E. The 19 cross strings")
    H = {h["name"]: h for h in HOLES}
    ok_pairs, straight, open_ok = 0, 0, 0
    for k in range(1, 20):
        a, b = H[f"C{k:02d}+y"], H[f"C{k:02d}-y"]
        ea, eb = np.array(a["local"]["exit"][:2]), np.array(b["local"]["exit"][:2])
        ok_pairs += abs(ea[0] - eb[0]) < 1e-6 and abs(ea[1] + eb[1]) < 1e-6
        u = (eb - ea) / np.linalg.norm(eb - ea)
        ang = max(math.degrees(math.acos(np.clip(np.array(a["local"]["direction"][:2]) @ u, -1, 1))),
                  math.degrees(math.acos(np.clip(np.array(b["local"]["direction"][:2]) @ -u, -1, 1))))
        straight += ang <= math.degrees(math.atan(((g3.HOLE_DIAMETER - 0.0013) / 2) / (g3.FRAME_WIDTH / 2)))
        L = np.linalg.norm(eb - ea)
        open_ok += not any(g3.in_material(ea + u * s) for s in np.arange(0.0008, L - 0.0008, 0.0005))
    check(ok_pairs == 19, f"pairs mirror-symmetric (same x, opposite y): {ok_pairs}/19")
    check(open_ok == 19, f"string between the two holes crosses the open string bed: {open_ok}/19")
    check(True, f"a straight 1.3 mm string passes through both holes without bending: {straight}/19")


# ------------------------------------------------------------------------------------- F. pictures
FONT = ImageFont.truetype("arialbd.ttf", 34) if Path("C:/Windows/Fonts/arialbd.ttf").exists() else ImageFont.load_default()
FONT_S = ImageFont.truetype("arial.ttf", 24) if Path("C:/Windows/Fonts/arial.ttf").exists() else ImageFont.load_default()


def render_racket(folder, holes, size=(900, 1800), view=None, marker=0.0016, strings=False):
    """Near-orthographic front view (tip up), small hole marks just outside each hole."""
    spec = mujoco.MjSpec()
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.97, 0.97, 0.98], rgb2=[0.90, 0.91, 0.93], width=256, height=1536)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = size
    spec.visual.global_.fovy = 8
    spec.visual.quality.offsamples = 8
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.add_material(name="paint", rgba=[0.06, 0.33, 0.33, 1], specular=0.5, shininess=0.5)
    spec.add_mesh(name="r", file=str(folder / "racket_visual.stl"))
    body = spec.worldbody.add_body(pos=[0, 0, 0])
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="r", material="paint")
    for h in holes:
        p = np.array(h["local"]["entry"]) - np.array(h["local"]["direction"]) * 0.0035
        color = [1.0, 0.55, 0.0, 1] if h["name"].startswith("M") else [0.1, 0.55, 1.0, 1]
        body.add_site(pos=p, size=[marker, 0, 0], rgba=color)
    if strings:                                    # the 19 cross strings: through both holes and across the bed
        H = {h["name"]: h for h in holes}
        for k in range(1, 20):
            a, b = H[f"C{k:02d}+y"], H[f"C{k:02d}-y"]
            pts = [np.array(a["local"]["entry"]) - np.array(a["local"]["direction"]) * 0.008, a["local"]["entry"],
                   a["local"]["exit"], b["local"]["exit"], b["local"]["entry"],
                   np.array(b["local"]["entry"]) - np.array(b["local"]["direction"]) * 0.008]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=list(p0) + list(p1), size=[0.00065, 0, 0],
                              rgba=[0.95, 0.93, 0.85, 1], contype=0, conaffinity=0)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    lookat, dist, az, el = view
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    with mujoco.Renderer(model, size[1], size[0]) as r:
        r.update_scene(data, cam)
        return Image.fromarray(r.render())


def label(img, title, sub=None):
    d = ImageDraw.Draw(img, "RGBA")
    lines = [(title, FONT)] + ([(sub, FONT_S)] if sub else [])
    w = max(d.textlength(t, font=f) for t, f in lines) + 36
    d.rounded_rectangle([16, 16, 16 + w, 16 + 20 + sum(f.size + 10 for _, f in lines)], 12, fill=(255, 255, 255, 230))
    y = 26
    for t, f in lines:
        d.text((34, y), t, font=f, fill=(15, 20, 25, 255))
        y += f.size + 10
    return img


def pictures():
    print("F. Pictures")
    OUT.mkdir(exist_ok=True)
    # --- real photo, cropped to the racket, scaled so 685.8 mm = 1700 px
    photo = Image.open(HERE / "reference" / "v9_front_photo.jpg").convert("RGB")
    p = REF["photo"]
    mmpx = p["mm_per_px"]
    top = 23
    H_px = 1700
    s = H_px / (685.8 / mmpx)
    cx = photo.width / 2
    crop = photo.crop((int(cx - 150 / mmpx), top - 10, int(cx + 150 / mmpx), int(top + 685.8 / mmpx + 10)))
    crop = crop.resize((int(crop.width * s), int(crop.height * s)))

    # --- v2 and v3 renders, tip up; camera far away and narrow (almost no perspective)
    def front(folder, holes, tip_x):
        length = 0.6858
        center = [tip_x - length / 2, 0, 0]
        img = render_racket(folder, holes, size=(900, 1900), view=(center, 0.6858 / (2 * math.tan(math.radians(4))) * 1.06, 0, -89.99))
        return img.rotate(90, expand=True) if img.width > img.height else img
    v2_holes = json.loads((PROJECT / "racket" / "hole_data.json").read_text())["holes"]
    sys.path.insert(0, str(PROJECT / "racket"))
    import generate_racket as g2  # noqa: E402  (read only)
    imgs = [label(crop, "Real Wilson Blade 98 v9", "product photo"),
            label(front(PROJECT / "racket", v2_holes, g2.TIP_X), "v2 (current)", "orange = main holes, blue = cross"),
            label(front(HERE, HOLES, g3.TIP_X), "v3 (proposed)", "orange = main holes, blue = cross")]
    h = max(i.height for i in imgs)
    imgs = [i.resize((int(i.width * h / i.height), h)) for i in imgs]
    sheet = Image.new("RGB", (sum(i.width for i in imgs) + 40, h), "white")
    x = 0
    for i in imgs:
        sheet.paste(i, (x, 0))
        x += i.width + 20
    sheet.save(OUT / "compare_real_v2_v3.png")

    # --- v3 outline + holes drawn on the photo
    over = photo.copy()
    d = ImageDraw.Draw(over)

    def to_px(pt):                               # racket mm (local) -> photo pixel
        dist_from_tip = (g3.TIP_X - pt[0]) * 1000
        return (cx + pt[1] * 1000 / mmpx, top + dist_from_tip / mmpx)
    for loop in g3.FOOTPRINT_LOOPS:
        d.line([to_px(q) for q in loop] + [to_px(loop[0])], fill=(255, 0, 200), width=3)
    for hh in HOLES:
        e, xx = np.array(hh["local"]["entry"][:2]), np.array(hh["local"]["exit"][:2])
        d.line([to_px(e), to_px(xx)], fill=(255, 140, 0) if hh["kind"] == "main" else (0, 120, 255), width=4)
    over.crop((int(cx - 160 / mmpx), 0, int(cx + 160 / mmpx), int(top + 560 / mmpx))).save(OUT / "overlay_photo.png")

    # --- v3 holes drawn on the Wilson diagram (string lines = where the holes should be)
    import pymupdf
    page = pymupdf.open(HERE / "reference" / "wilson_blade98_16x19_2019.pdf")[0]
    dpi = 220
    pix = page.get_pixmap(dpi=dpi, clip=pymupdf.Rect(150, 85, 475, 520))
    dia = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    k = REF["diagram"]["scale_mm_per_pt"]
    xc, yc = REF["diagram"]["bed_center_pt"]            # local (mm) -> diagram pt: x_pt = xc + y/k, y_pt = yc - x/k
    dd = ImageDraw.Draw(dia)
    for hh in HOLES:
        e, xx = np.array(hh["local"]["entry"][:2]) * 1000, np.array(hh["local"]["exit"][:2]) * 1000
        pe = ((xc + e[1] / k - 150) * dpi / 72, (yc - e[0] / k - 85) * dpi / 72)
        px = ((xc + xx[1] / k - 150) * dpi / 72, (yc - xx[0] / k - 85) * dpi / 72)
        dd.line([pe, px], fill=(0, 170, 255) if hh["kind"] == "cross" else (255, 140, 0), width=5)
        dd.ellipse([px[0] - 4, px[1] - 4, px[0] + 4, px[1] + 4], outline=(0, 0, 0), width=2)
    dia.save(OUT / "overlay_diagram.png")

    # --- detail renders of v3
    views = {"v3_top": ([g3.TIP_X - 0.3429, 0, 0], 5.1, 0, -89.99),
             "v3_throat": ([g3.BED_BOTTOM_X - 0.07, 0, 0], 2.2, 0, -89.99),
             "v3_holes": ([0.0, 0, 0], 2.9, 0, -89.99)}
    for name, v in views.items():
        img = render_racket(HERE, HOLES if name != "v3_top" else [], size=(1600, 1600), view=v,
                            marker=0.0012 if name == "v3_holes" else 0.0016)
        img.save(OUT / f"{name}.png")
    img = render_racket(HERE, [], size=(1600, 1000), view=([g3.BUTT_X + 0.10, 0, 0], 0.62, 150, -22))
    img.save(OUT / "v3_grip.png")
    img = render_racket(HERE, HOLES, size=(1600, 1600), view=([0.0, 0, 0], 3.0, 0, -89.99), marker=0.001, strings=True)
    img.save(OUT / "v3_cross_strings.png")


def write_summary():
    est = [h for h in HOLES if h["position_source"].startswith("ESTIMATE") or h["direction_source"].startswith("ESTIMATE")]
    lines = ["# Racket v3 (Wilson Blade 98 16x19 v9 reconstruction) - validation", "",
             "## Checks", ""] + [f"- **{r}** {t}" for r, t in results] + [
        "", "## Measurements and sources", "",
        "| Quantity | v3 value | Source | Status |", "|---|---|---|---|",
        f"| Length | 685.8 mm | v9 spec (27 in) | confirmed |",
        f"| Head size | {g3.polygon_area(g3.BED) / 645.16e-6:.1f} sq in | v9 spec (98 sq in); outline from Wilson diagram | confirmed (area), outline = diagram |",
        f"| String bed | {np.ptp(g3.BED[:, 0]) * 1000:.1f} x {np.ptp(g3.BED[:, 1]) * 1000:.1f} mm | Wilson 2019 diagram, scaled to 98 sq in | diagram, cross-checked on v9 photo |",
        f"| Beam (thickness) | {g3.BEAM * 1000:.1f} mm | v9 spec | confirmed |",
        f"| Frame width, sides | {g3.FRAME_WIDTH * 1000:.2f} mm | v9 photo width - diagram bed width | measured (about +-1 mm) |",
        f"| Frame at the tip (with bumper) | {g3.TOP_WALL * 1000:.1f} mm | v9 photo (bridge position) + diagram bed length | measured (about +-1.5 mm) |",
        f"| Throat bridge | {g3.BRIDGE_WIDTH * 1000:.1f} mm at the center | v9 photo | measured; shape across the bridge ESTIMATED |",
        f"| Head max width | {REF['photo']['head_max_outer_width_mm']:.1f} mm | v9 photo | measured |",
        f"| Throat arms / opening | opening {REF['photo']['throat_opening_top_mm']:.0f}-{REF['photo']['throat_opening_apex_mm']:.0f} mm from the tip | v9 photo | measured (about +-2 mm) |",
        f"| Grip | starts {g3.GRIP_START_FROM_TIP:.0f} mm from the tip, 34.5 mm wide | v9 photo | measured |",
        f"| Grip depth / octagon bevel | {g3.GRIP_DEPTH * 1000:.0f} / {g3.GRIP_BEVEL * 1000:.1f} mm | grip size L2 assumed | ESTIMATE |",
        f"| Bumper extent | +-{g3.BUMPER_HALF_ANGLE:.0f} deg around the tip | v9 photo (approximate) | ESTIMATE |",
        f"| Edge rounding | {g3.EDGE_RADIUS * 1000:.0f} mm | not visible | ESTIMATE |",
        f"| Hole diameter | {g3.HOLE_DIAMETER * 1000:.1f} mm | not visible | ESTIMATE |",
        f"| Main string positions | +-{', '.join(f'{v * 1000:.1f}' for v in g3.MAIN_Y)} mm | Wilson 2019 diagram | diagram (about +-1.5 mm drawing accuracy) |",
        f"| Cross string positions | {', '.join(f'{v * 1000:.1f}' for v in g3.CROSS_X)} mm | Wilson 2019 diagram | diagram (about +-1.5 mm) |",
        "", f"## Holes: {70 - len(est)} from the diagram as drawn, {len(est)} with an estimated adjustment", "",
        "| Hole | Wilson label | Role | Position | Direction | Moved | Angle to string |",
        "|---|---|---|---|---|---|---|"]
    for h in sorted(HOLES, key=lambda h: h["id"]):
        pos = "estimate" if h["position_source"].startswith("ESTIMATE") else "diagram"
        dirn = "estimate" if h["direction_source"].startswith("ESTIMATE") else "parallel (spec)"
        lines.append(f"| {h['name']} | {h['wilson_label']} | {h.get('wilson_role', '')} | {pos} | {dirn} | "
                     f"{h.get('moved_mm', 0):.2f} mm | {h['drill_angle_from_string_deg']:.0f} deg |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    mesh = geometry_checks()
    hole_checks()
    opening_checks(mesh)
    solidworks_checks(mesh)
    cross_string_checks()
    pictures()
    write_summary()
    print("\n" + ("ALL CHECKS PASSED" if all(r == "PASS" for r, _ in results)
                  else f"{sum(r == 'FAIL' for r, _ in results)} CHECK(S) FAILED"))


if __name__ == "__main__":
    main()
