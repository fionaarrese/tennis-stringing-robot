"""
cross_strings.py - geometry of the 19 cross (horizontal) strings, checks and pictures.

    .venv\\Scripts\\python.exe strings\\cross_strings.py

Only geometry and visualization: no string physics, no robot motion.
Reads racket/hole_data.json (nothing is changed) and writes:
  strings/results/cross_strings.json     every number below, per string
  strings/results/summary.md             table of the checks
  strings/results/cross_strings_map.png  top view + bend angle per string
  strings/results/shot_*.png             MuJoCo screenshots (1920x1080)
  strings/scene_cross_strings.xml        racket (flat, turntable at 0 deg) + robot + 19 strings,
                                         open with: python -m mujoco.viewer --mjcf=strings\\scene_cross_strings.xml

How a string is modeled: a real string goes into a hole along the hole's
axis, bends at the inner edge of the hole, crosses the open head in a straight
line, bends again and leaves the opposite hole along that hole's axis. Each
string is therefore drawn as: tail outside -> through hole +y -> straight
across -> through hole -y -> tail outside.

Checks per string (C01 = closest to the tip of the head ... C19 = closest to the throat):
  1. pairing      both holes exist, same x, mirror-image y, same height (z)
  2. directions   both holes point into the head, toward their partner
  3. open area    the straight part between the two inner hole exits stays
                  inside the head, at least one string radius from the frame
  4. bend angle   angle between the hole axis and the straight part (how much
                  the string bends at each hole)
  5. straight-through: could ONE straight line pass through both holes without
                  touching the hole walls? (true when tan(angle) <= clearance / half hole length)
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "racket"))
sys.path.insert(0, str(PROJECT / "turntable"))
sys.path.insert(0, str(PROJECT / "reachability"))
import generate_racket as g  # noqa: E402
from build_scene import PROBE_RADIUS  # noqa: E402

RESULTS = HERE / "results"
STRING_DIAMETER = 0.0013      # a common tennis string gauge (16 gauge, 1.30 mm)
TAIL = 0.010                  # string drawn 10 mm beyond each hole entry
N = 19


def load():
    data = json.loads((PROJECT / "racket" / "hole_data.json").read_text())
    return data, {h["name"]: h for h in data["holes"]}


def max_straight_angle(diameter, hole_d, hole_len):
    """Largest tilt (deg) at which a straight rod of this diameter passes through the hole without touching."""
    return math.degrees(math.atan(((hole_d - diameter) / 2) / (hole_len / 2)))


def crosses_open_area(p0, p1, step=0.0005):
    """True if the straight part p0 -> p1 (from one inner hole exit to the other)
    stays in the open head. The two ends lie ON the frame's inner surface (that is
    where the string leaves the hole), so the first and last 0.5 mm are skipped;
    from 3 mm away from the exits the string's own thickness must also be clear."""
    length = np.linalg.norm(p1 - p0)
    u = (p1 - p0) / length
    side = np.array([-u[1], u[0]]) * STRING_DIAMETER / 2
    for s in np.arange(step, length - step / 2, step):
        p = p0 + u * s
        points = [p] if min(s, length - s) < 0.003 else [p, p + side, p - side]
        if any(g.in_material(q) for q in points):
            return False
    return True


def analyze():
    data, H = load()
    wall, hole_d = data["frame_wall"], data["hole_diameter"]
    limit_string = max_straight_angle(STRING_DIAMETER, hole_d, wall)
    limit_probe = max_straight_angle(2 * PROBE_RADIUS, hole_d, wall)
    strings = []
    for k in range(1, N + 1):
        name = f"C{k:02d}"
        a, b = H.get(f"{name}+y"), H.get(f"{name}-y")
        if a is None or b is None:
            strings.append({"name": name, "ok": False, "problem": "missing hole"})
            continue
        A = {key: np.array(v) for key, v in a["local"].items()}
        B = {key: np.array(v) for key, v in b["local"].items()}
        # 1. pairing
        pair_err = max(abs(A["center"][0] - B["center"][0]), abs(A["center"][1] + B["center"][1]),
                       abs(A["center"][2] - B["center"][2]))
        # straight part: between the two inner exits
        span = B["exit"][:2] - A["exit"][:2]
        u = np.append(span / np.linalg.norm(span), 0.0)
        # 2. directions: each hole points inward and toward its partner
        toward_a, toward_b = float(A["direction"] @ u), float(B["direction"] @ -u)
        # 3. open area
        in_open_area = crosses_open_area(A["exit"][:2], B["exit"][:2])
        # 4. bend angle at each hole
        bend_a = math.degrees(math.acos(np.clip(toward_a, -1, 1)))
        bend_b = math.degrees(math.acos(np.clip(toward_b, -1, 1)))
        # 5. straight line through both hole centers: angle to each hole axis
        c_line = (B["center"] - A["center"]) / np.linalg.norm(B["center"] - A["center"])
        tilt = max(math.degrees(math.acos(np.clip(A["direction"] @ c_line, -1, 1))),
                   math.degrees(math.acos(np.clip(B["direction"] @ -c_line, -1, 1))))
        path = [A["entry"] - A["direction"] * TAIL, A["entry"], A["exit"], B["exit"], B["entry"],
                B["entry"] - B["direction"] * TAIL]
        ok = pair_err < 1e-6 and toward_a > 0 and toward_b > 0 and in_open_area
        strings.append({
            "name": name, "holes": [a["name"], b["name"]], "x_mm": round(A["center"][0] * 1000, 2),
            "pair_error_mm": round(pair_err * 1000, 4),
            "holes_point_toward_partner": bool(toward_a > 0 and toward_b > 0),
            "crosses_open_area": bool(in_open_area),
            "free_length_mm": round(np.linalg.norm(span) * 1000, 1),
            "length_entry_to_entry_mm": round((np.linalg.norm(span) + a["length"] + b["length"]) * 1000, 1),
            "bend_deg": [round(bend_a, 1), round(bend_b, 1)],
            "straight_line_tilt_deg": round(tilt, 1),
            "straight_through_string": bool(tilt <= limit_string),
            "straight_through_probe": bool(tilt <= limit_probe),
            "ok": bool(ok),
            "path_local": [p.round(6).tolist() for p in path],
        })
    spacing = np.diff(sorted(s["x_mm"] for s in strings if "x_mm" in s))
    return {"string_diameter_mm": STRING_DIAMETER * 1000, "hole_diameter_mm": hole_d * 1000,
            "hole_length_mm": wall * 1000, "max_straight_tilt_string_deg": round(limit_string, 1),
            "max_straight_tilt_probe_deg": round(limit_probe, 1),
            "spacing_mm": [round(float(s), 1) for s in spacing], "strings": strings}


def write_summary(res):
    S = res["strings"]
    L = ["# The 19 cross strings: geometry checks", "",
         f"String {res['string_diameter_mm']:.2f} mm, holes {res['hole_diameter_mm']:.0f} mm wide and "
         f"{res['hole_length_mm']:.0f} mm long. A straight {res['string_diameter_mm']:.2f} mm string fits through a "
         f"hole without touching it up to {res['max_straight_tilt_string_deg']}° of tilt "
         f"(the 2 mm probe: {res['max_straight_tilt_probe_deg']}°).", "",
         f"- Pairs found and mirror-symmetric: **{sum(s['pair_error_mm'] < 1e-3 for s in S)}/19**",
         f"- Both holes point into the head, toward the partner hole: **{sum(s['holes_point_toward_partner'] for s in S)}/19**",
         f"- Straight part crosses the open head without touching the frame: **{sum(s['crosses_open_area'] for s in S)}/19**",
         f"- All checks passed (pairing, directions, open area): **{sum(s['ok'] for s in S)}/19**",
         f"- One straight line can pass through both holes (string): **{sum(s['straight_through_string'] for s in S)}/19**; "
         f"(2 mm probe): **{sum(s['straight_through_probe'] for s in S)}/19**",
         f"- Distance between neighboring cross strings: {min(res['spacing_mm'])}–{max(res['spacing_mm'])} mm", "",
         "| String | Holes | x (mm) | Free length (mm) | Crosses open head | Bend at each hole | Straight line through both holes? |",
         "|---|---|---|---|---|---|---|"]
    for s in S:
        straight = "yes" if s["straight_through_string"] else "no, the string bends at the holes"
        L.append(f"| {s['name']} | {s['holes'][0]} – {s['holes'][1]} | {s['x_mm']:.1f} | {s['free_length_mm']:.1f} | "
                 f"{'yes' if s['crosses_open_area'] else '**no**'} | {s['bend_deg'][0]:.1f}° / {s['bend_deg'][1]:.1f}° | {straight} |")
    (RESULTS / "summary.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------- pictures
def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import make_figures as mf          # same colors and racket drawing as the reachability study
    from matplotlib.lines import Line2D

    S = res["strings"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
    mf.draw_racket(ax)
    for s in S:
        p = np.array(s["path_local"])[:, :2]
        col = mf.GOOD if s["straight_through_string"] else mf.WARNING
        ax.plot(p[:, 0], p[:, 1], color=col, lw=1.6, solid_capstyle="round", zorder=4)
    ax.text(0.0, 0.0, "open string bed", ha="center", va="center", fontsize=8.5, color=mf.MUTED)
    for s in (S[0], S[9], S[-1]):
        p = np.array(s["path_local"])
        ax.text(p[0][0], p[0][1] + 0.012, s["name"], ha="center", fontsize=8, color=mf.INK_2)
    ax.set_xlim(-0.2, 0.2)
    ax.set_ylim(-0.15, 0.15)
    ax.set_aspect("equal")
    ax.set_xlabel("racket x (m) → toward the tip of the head")
    ax.set_ylabel("racket y (m)")
    ax.set_title("The 19 cross strings, top view", loc="left", fontsize=10.5)
    ax.grid(color=mf.HAIRLINE, lw=0.5)
    ax.set_axisbelow(True)

    names = [s["name"] for s in S]
    tilt = [s["bend_deg"][0] for s in S]
    colors = [mf.GOOD if s["straight_through_string"] else mf.WARNING for s in S]
    bx.bar(range(N), tilt, color=colors, width=0.72, zorder=3)
    for limit, label in [(res["max_straight_tilt_string_deg"], f"{res['string_diameter_mm']:.1f} mm string fits straight up to here"),
                         (res["max_straight_tilt_probe_deg"], "2 mm probe fits straight up to here")]:
        bx.axhline(limit, color=mf.INK_2, lw=0.9, ls=(0, (4, 3)), zorder=4)
        bx.text(N - 0.5, limit + 0.6, label, ha="right", fontsize=8, color=mf.INK_2)
    bx.set_xticks(range(N), names, rotation=90, fontsize=8)
    bx.set_ylabel("bend of the string at each hole (degrees)")
    bx.set_title("How much each cross string bends at its holes (same at both ends)", loc="left", fontsize=10.5)
    bx.grid(axis="y", color=mf.HAIRLINE, lw=0.5)
    bx.set_axisbelow(True)
    for spine in ("top", "right"):
        bx.spines[spine].set_visible(False)
    legend = [Line2D([], [], color=mf.GOOD, lw=3, label="straight through both holes (no bend needed)"),
              Line2D([], [], color=mf.WARNING, lw=3, label="string must bend at the holes (like at a grommet)")]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(RESULTS / "cross_strings_map.png", dpi=140)
    plt.close(fig)


def scene(res):
    """The turntable scene at 0 deg (racket flat) with the 19 strings added as thin capsules (looks only)."""
    from turntable_setup import build_turntable_spec
    spec = build_turntable_spec(0)
    spec.geom("turntable_disc").size = [0.05, 0.005, 0]
    for name in ("turntable_disc", "turntable_post"):
        spec.geom(name).rgba = [0.22, 0.23, 0.26, 1]
    racket = spec.body("racket")
    spec.add_material(name="string_mat", rgba=[0.93, 0.90, 0.80, 1], specular=0.3)
    for s in res["strings"]:
        p = s["path_local"]
        for i in range(len(p) - 1):
            racket.add_geom(name=f"string_{s['name']}_{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                            fromto=p[i] + p[i + 1], size=[STRING_DIAMETER / 2, 0, 0],
                            material="string_mat", contype=0, conaffinity=0, group=1)
    (HERE / "scene_cross_strings.xml").write_text(spec.to_xml())
    return spec


def screenshots(spec):
    from PIL import Image
    from turntable_setup import RACKET_HEIGHT
    model = spec.compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = 1920, 1080
    model.vis.quality.offsamples = 8
    model.vis.quality.shadowsize = 8192
    # These pictures are about the strings: the robot is moved out of view in this
    # screenshot model only (the saved scene file keeps it at its real position).
    model.body_pos[model.body("link0").id] = [0.0, 0.0, -5.0]
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    h = RACKET_HEIGHT
    views = {
        "top": ([0.0, 0.0, h], 0.62, 90, -89.9),
        "perspective": ([0.0, 0.0, h - 0.02], 0.80, 30, -35),
        "end_bend_C01": ([0.121, 0.080, h], 0.075, 90, -89.9),   # top-down: string bends 38 deg at the hole
        "middle_C10": ([0.0, 0.119, h], 0.075, 90, -89.9),       # top-down: string goes straight through
    }
    with mujoco.Renderer(model, 1080, 1920) as r:
        for name, (lookat, dist, az, el) in views.items():
            cam = mujoco.MjvCamera()
            cam.lookat[:] = lookat
            cam.distance, cam.azimuth, cam.elevation = dist, az, el
            r.update_scene(data, cam)
            Image.fromarray(r.render()).save(RESULTS / f"shot_{name}.png")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    res = analyze()
    (RESULTS / "cross_strings.json").write_text(json.dumps(res, indent=1))
    write_summary(res)
    figure(res)
    screenshots(scene(res))
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
