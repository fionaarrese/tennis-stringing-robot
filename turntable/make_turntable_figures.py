"""
make_turntable_figures.py - picture + MuJoCo screenshots for the turntable study
(run after cross_rotation_study.py).

    .venv\\Scripts\\python.exe turntable\\make_turntable_figures.py

Writes turntable/results/cross_rotation_map.png, shot_*.png and the scenes
turntable/scene_turntable_0deg.xml and turntable/scene_turntable_180deg.xml.
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reachability"))
import make_figures as mf  # noqa: E402  (same colors and racket drawing as the reachability study)
from horizontal_setup import horizontal_holes  # noqa: E402
from turntable_setup import ROBOT_BASE, APPROACH_DIST, ARM, TurntableEvaluator, build_turntable_spec  # noqa: E402

RESULTS = HERE / "results"
ANGLE_COLORS = {"0": mf.ARM_COLORS[0], "180": mf.ARM_COLORS[1], "both": mf.ARM_COLORS[2]}


def robot_in_racket_frame(angle):
    """Turning the racket by +angle is the same as the robot moving by -angle around the head center."""
    a = math.radians(-angle)
    x, y = ROBOT_BASE
    return (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a))


def panel(ax, title, levels, colors, robots):
    mf.draw_racket(ax)
    pos = {h["name"]: h["local"]["center"][:2] for h in horizontal_holes()}
    for name, (x, y) in pos.items():
        if name.startswith("M"):
            ax.scatter(x, y, s=10, color=mf.HAIRLINE, zorder=3)        # main holes: not part of this test
    for name, level in levels.items():
        mf.hole_marker(ax, *pos[name], level, colors.get(name))
    for (bx, by), col, label in robots:
        dx, dy = -bx, -by
        n = math.hypot(dx, dy)
        ax.add_patch(plt.Rectangle((bx - 0.025, by - 0.025), 0.05, 0.05, color=col, zorder=4))
        ax.annotate("", xy=(bx + 0.08 * dx / n, by + 0.08 * dy / n), xytext=(bx, by),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2), zorder=4)
        ax.text(bx, by - 0.05, label, ha="center", va="top", fontsize=8.5, color=mf.INK_2)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(-0.56, 0.42)
    ax.set_ylim(-0.24, 0.24)
    ax.set_xlabel("racket x (m) → toward the tip of the head")
    ax.grid(color=mf.HAIRLINE, lw=0.5)
    ax.set_axisbelow(True)


def figure(data):
    rep = {a: {r["name"]: r["level"] for r in data["reports"][a]} for a in ("0", "180")}
    c = data["counts"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 11.5))
    robot0, robot180 = robot_in_racket_frame(0), robot_in_racket_frame(180)
    panel(axes[0], f"Racket at 0°: {c['0deg']['verified']}/38 cross holes verified", rep["0"], {},
          [(robot0, mf.INK_2, "robot")])
    panel(axes[1], f"Racket turned 180°: {c['180deg']['verified']}/38 verified "
                   "(drawn in the racket's frame, so the robot appears on the other side)",
          rep["180"], {}, [(robot180, mf.INK_2, "robot")])
    combined = {r["name"]: r["level"] for r in data["combined"]}
    colors = {}
    for r in data["combined"]:
        at = r["verified_at"]
        if at:
            colors[r["name"]] = ANGLE_COLORS["both"] if len(at) == 2 else ANGLE_COLORS[str(at[0])]
    panel(axes[2], f"Combined (0° or 180°): {c['combined']['verified']}/38 accessible", combined, colors,
          [(robot0, ANGLE_COLORS["0"], "robot, racket at 0°"), (robot180, ANGLE_COLORS["180"], "robot, racket at 180°")])
    axes[0].set_ylabel("racket y (m)")
    legend = [Line2D([], [], marker="o", ls="", color=mf.GOOD, markersize=7, label="verified in physics"),
              Line2D([], [], marker="^", ls="", color=mf.WARNING, markeredgecolor=mf.INK_2, markersize=7,
                     label="IK-reachable, but collides (approach or push)"),
              Line2D([], [], marker="x", ls="", color=mf.CRITICAL, mew=1.6, markersize=7, label="unreachable"),
              Line2D([], [], marker="o", ls="", color=ANGLE_COLORS["0"], markersize=7, label="combined: only at 0°"),
              Line2D([], [], marker="o", ls="", color=ANGLE_COLORS["180"], markersize=7, label="combined: only at 180°"),
              Line2D([], [], marker="o", ls="", color=ANGLE_COLORS["both"], markersize=7, label="combined: at both angles"),
              Line2D([], [], marker="o", ls="", color=mf.HAIRLINE, markersize=5, label="main-string hole (not tested)")]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Cross-string holes with one fixed Panda and a turntable (top view of the racket)",
                 x=0.04, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(RESULTS / "cross_rotation_map.png", dpi=130)
    plt.close(fig)


def screenshots(data):
    W, H = 1280, 900
    for angle, prefer in [(0, "C03-y"), (180, "C18+y")]:
        spec = build_turntable_spec(angle)
        (HERE / f"scene_turntable_{angle}deg.xml").write_text(spec.to_xml())
        model = spec.compile()
        model.vis.global_.offwidth, model.vis.global_.offheight = W, H
        ev = TurntableEvaluator(angle)
        verified = [r["name"] for r in data["reports"][str(angle)] if r["level"] == 3]
        name = prefer if prefer in verified else verified[len(verified) // 2]
        h = next(h for h in ev.holes if h["name"] == name)
        r = ev.evaluate_hole(h)
        qs = r["path"]
        q = qs[min(int(round((APPROACH_DIST + h["length"] / 2) * 1000)), len(qs) - 1)]
        data_ = mujoco.MjData(model)
        data_.qpos[ARM] = q
        data_.qpos[7:9] = 0.001
        mujoco.mj_forward(model, data_)
        center = np.array(h["world"]["center"])
        views = {"overview": ([0.15, -0.05, 0.45], 1.7, 145, -28),
                 f"probe_in_{name}": (center, 0.17, math.degrees(math.atan2(h["world"]["direction"][1],
                                                                            h["world"]["direction"][0])) + 90, -25)}
        with mujoco.Renderer(model, H, W) as rend:
            for view, (lookat, dist, az, el) in views.items():
                cam = mujoco.MjvCamera()
                cam.lookat[:] = lookat
                cam.distance, cam.azimuth, cam.elevation = dist, az, el
                rend.update_scene(data_, cam)
                Image.fromarray(rend.render()).save(RESULTS / f"shot_{angle}deg_{view}.png")
        print(f"{angle} deg: rendered with the probe in hole {name}")


if __name__ == "__main__":
    data = json.loads((RESULTS / "results.json").read_text())
    figure(data)
    screenshots(data)
    print("Wrote results/cross_rotation_map.png, screenshots and scene_turntable_*.xml")
