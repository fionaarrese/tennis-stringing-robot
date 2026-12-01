"""
make_figures.py - pictures of the reachability results (run after reachability_study.py).

    .venv\\Scripts\\python.exe reachability\\make_figures.py

Writes to reachability/results/:
  coverage_maps.png   top view of the racket, every hole marked by result, for the
                      4 setups (current, best single position, two arms, movable base)
  base_heatmap.png    how many holes the quick screening found reachable for every
                      robot base position around the racket, for each racket height
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "racket"))
sys.path.insert(0, str(HERE))
import generate_racket as g  # noqa: E402
from horizontal_setup import horizontal_holes  # noqa: E402
from reachability_core import PANDA_REACH, SHOULDER_HEIGHT  # noqa: E402

RESULTS = HERE / "results"

# Colors (status palette + categorical slots + ink, light mode)
GOOD, WARNING, CRITICAL = "#0ca30c", "#fab219", "#d03b3b"
ARM_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]          # arm A, arm B, both
INK, INK_2, MUTED, HAIRLINE, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
FRAME_FILL = "#c3c2b7"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.edgecolor": HAIRLINE, "axes.labelcolor": INK_2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE})


def draw_racket(ax):
    if hasattr(g, "outline_loops"):            # racket v3: real outline (outside, string bed, throat opening)
        loops = sorted(g.outline_loops(), key=lambda p: -g.polygon_area(p))
        ax.fill(loops[0][:, 0], loops[0][:, 1], color=FRAME_FILL, lw=0, zorder=1)
        for p in loops[1:]:
            ax.fill(p[:, 0], p[:, 1], color=SURFACE, lw=0, zorder=1)
        ax.add_patch(plt.Rectangle((g.BUTT_X, -g.HANDLE_WIDTH / 2), g.HANDLE_LENGTH, g.HANDLE_WIDTH,
                                   color=FRAME_FILL, lw=0, zorder=1))
        return
    outer, inner = g.oval_outline(g.FRAME_WALL / 2), g.oval_outline(-g.FRAME_WALL / 2)
    ax.fill(outer[:, 0], outer[:, 1], color=FRAME_FILL, lw=0, zorder=1)
    ax.fill(inner[:, 0], inner[:, 1], color=SURFACE, lw=0, zorder=1)
    for side in (+1, -1):
        c = g.throat_arm_corners(side)
        ax.fill(c[:, 0], c[:, 1], color=FRAME_FILL, lw=0, zorder=1)
    ax.add_patch(plt.Rectangle((g.BUTT_X, -g.HANDLE_WIDTH / 2), g.HANDLE_LENGTH, g.HANDLE_WIDTH,
                               color=FRAME_FILL, lw=0, zorder=1))


def draw_bases(ax, bases, height, colors):
    r = math.sqrt(max(PANDA_REACH**2 - (height - SHOULDER_HEIGHT) ** 2, 0))
    for i, (b, col) in enumerate(zip(bases, colors)):
        ax.add_patch(plt.Circle(b, r, fill=False, ls=(0, (3, 3)), lw=0.8, color=col, alpha=0.6, zorder=0))
        ax.add_patch(plt.Rectangle((b[0] - 0.035, b[1] - 0.035), 0.07, 0.07, color=col, zorder=4))
        yaw = math.atan2(-b[1], -b[0])
        ax.annotate("", xy=(b[0] + 0.11 * math.cos(yaw), b[1] + 0.11 * math.sin(yaw)), xytext=b,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2), zorder=4)
        if len(bases) > 1:
            ax.text(b[0], b[1] - 0.075, chr(65 + i) if len(bases) == 2 else str(i + 1), ha="center",
                    va="top", fontsize=9, color=INK, fontweight="bold")


def hole_marker(ax, x, y, level, color=None, blocked=False):
    if blocked and level < 3:
        ax.scatter(x, y, s=40, marker="D", facecolors="none", edgecolors=INK_2, linewidths=1.3, zorder=5)
    elif level == 3:
        ax.scatter(x, y, s=34, color=color or GOOD, edgecolors=SURFACE, linewidths=0.8, zorder=5)
    elif level >= 1:
        ax.scatter(x, y, s=40, marker="^", color=WARNING, edgecolors=INK_2, linewidths=0.5, zorder=5)
    else:
        ax.scatter(x, y, s=34, marker="x", color=CRITICAL, linewidths=1.6, zorder=5)


def coverage_panel(ax, key, setup, holes, title):
    draw_racket(ax)
    n_bases = len(setup["bases"])
    base_colors = ARM_COLORS[:2] if key == "two_arms" else [INK_2] * n_bases
    draw_bases(ax, setup["bases"], setup["height"], base_colors)
    # Zoomed view of the head (top-left corner of the panel), where the holes are big enough to see.
    zoom = ax.inset_axes([0.01, 0.55, 0.44, 0.44])
    draw_racket(zoom)
    for target in (ax, zoom):
        for h, r in zip(holes, setup["report"]):
            x, y = h["local"]["center"][:2]
            color = None
            if key == "two_arms" and r["level"] == 3:
                color = ARM_COLORS[2] if len(r["by"]) == 2 else ARM_COLORS[r["by"][0]]
            hole_marker(target, x, y, r["level"], color, blocked=h["name"] in BLOCKED)
    zoom.set_xlim(-0.22, 0.22)
    zoom.set_ylim(-0.17, 0.17)
    zoom.set_aspect("equal")
    zoom.set_xticks([])
    zoom.set_yticks([])
    for spine in zoom.spines.values():
        spine.set_edgecolor(MUTED)
    zoom.text(0.03, 0.04, "zoom: racket head", transform=zoom.transAxes, fontsize=7.5, color=INK_2)
    c = setup["counts"]
    ax.set_title(f"{title}\n{c['verified']}/70 verified · {c['ik_reachable'] - c['verified']} reachable but "
                 f"not verified · {c['unreachable']} unreachable", fontsize=9.5, loc="left", color=INK)
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-0.95, 0.95)
    ax.set_xlabel("x (m) → toward the tip of the head")
    ax.set_ylabel("y (m)")
    ax.grid(color=HAIRLINE, lw=0.5)
    ax.set_axisbelow(True)


def coverage_maps(data):
    setups = data["setups"]
    holes = horizontal_holes()
    titles = {"current": "Current position (1 arm)", "best_single": "Best single fixed position (1 arm)",
              "two_arms": "Two fixed arms (A + B)", "movable_base": "One arm, movable base (numbered stops)"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
    for ax, key in zip(axes.flat, titles):
        coverage_panel(ax, key, setups[key], holes, titles[key])
    legend = [Line2D([], [], marker="o", ls="", color=GOOD, markersize=7, label="verified in physics (passes, 0 contacts)"),
              Line2D([], [], marker="o", ls="", color=ARM_COLORS[0], markersize=7, label="two arms: verified by arm A"),
              Line2D([], [], marker="o", ls="", color=ARM_COLORS[1], markersize=7, label="two arms: verified by arm B"),
              Line2D([], [], marker="o", ls="", color=ARM_COLORS[2], markersize=7, label="two arms: verified by both"),
              Line2D([], [], marker="^", ls="", color=WARNING, markeredgecolor=INK_2, markersize=7,
                     label="IK-reachable, but collides / not verified"),
              Line2D([], [], marker="x", ls="", color=CRITICAL, markersize=7, mew=1.6, label="unreachable (IK)"),
              Line2D([], [], marker="D", ls="", markerfacecolor="none", markeredgecolor=INK_2, mew=1.3,
                     markersize=6, label="blocked by the racket itself (no robot can)"),
              Line2D([], [], marker="s", ls="", color=INK_2, markersize=7, label="robot base (arrow = facing)"),
              Line2D([], [], ls=(0, (3, 3)), color=INK_2, label="Panda reach (0.855 m) at the racket's height")]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Which of the 70 holes can one Franka Panda pass the probe through? (racket lying flat, top view)",
                 x=0.06, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(RESULTS / "coverage_maps.png", dpi=130)
    plt.close(fig)


def base_heatmap(data):
    quick = data["quick_screening"]
    heights = sorted({float(k.split(",")[2]) for k in quick})
    xs = sorted({float(k.split(",")[0]) for k in quick})
    step = 0.1
    grid = np.round(np.arange(-1.0, 1.0001, step), 2)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, axes = plt.subplots(1, len(heights), figsize=(4.2 * len(heights), 4.6))
    best = data["setups"]["best_single"]
    for ax, hgt in zip(axes, heights):
        img = np.full((len(grid), len(grid)), np.nan)
        for k, v in quick.items():
            x, y, h = map(float, k.split(","))
            if abs(h - hgt) < 1e-6:
                img[int(round((y + 1.0) / step)), int(round((x + 1.0) / step))] = v
        im = ax.imshow(img, origin="lower", extent=(-1.05, 1.05, -1.05, 1.05), cmap=cmap, vmin=0, vmax=70)
        draw_racket(ax)
        if abs(best["height"] - hgt) < 1e-6:
            bx, by = best["bases"][0]
            ax.scatter(bx, by, marker="*", s=160, color=SURFACE, edgecolors=INK, linewidths=0.8, zorder=6)
        top = np.nanmax(img)
        ax.set_title(f"racket {hgt:.2f} m above robot base\nbest position: {int(top)} holes look reachable",
                     fontsize=9.5, loc="left")
        ax.set_aspect("equal")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel("robot base x (m)")
    axes[0].set_ylabel("robot base y (m)")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("holes that look reachable (quick IK screening, of 70)")
    cb.outline.set_edgecolor(HAIRLINE)
    fig.suptitle("Where should the robot stand? Quick screening of every base position (white = robot "
                 "would stand under the racket; ★ = best verified single position)", x=0.02, ha="left",
                 fontsize=11)
    fig.savefig(RESULTS / "base_heatmap.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    _ = xs


BLOCKED = set()

if __name__ == "__main__":
    data = json.loads((RESULTS / "results.json").read_text())
    BLOCKED = set(data.get("blocked_by_racket", []))
    coverage_maps(data)
    base_heatmap(data)
    print("Wrote results/coverage_maps.png and results/base_heatmap.png")
