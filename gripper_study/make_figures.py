"""
make_figures.py - figures for the gripper feasibility study (run after c10_sequence.py and
verify_physics.py).

    .venv\\Scripts\\python.exe gripper_study\\make_figures.py

  results/fingertip_footprints.png  to-scale top view: fingertips vs the gaps between strings at C10
  results/gap_widths.png            clear gap of every cell along C10 vs the space each gripper needs
  results/results_matrix.png        which setup completes the C10 sequence in which racket state
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from study_setup import (C10_X, GRIPPERS, HUMAN_FINGERTIP_WIDTH, PAD_CLEAR, STATES, STRING_R, c10_cells,  # noqa: E402
                         cross_polyline, main_y_at)

RESULTS = HERE / "results"
GOOD, WARNING, CRITICAL = "#0ca30c", "#fab219", "#d03b3b"
SERIES = {"panda": "#2a78d6", "slim": "#eb6834", "human": "#898781"}
INK, INK_2, MUTED, HAIRLINE, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
STRING_C = "#c9b26b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": HAIRLINE,
                     "axes.labelcolor": INK_2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})

# Human pinch (thumb + index), ESTIMATE: fingertip width = published index DIP-joint width (13.8-15.4 mm),
# fingertip thickness ~12 mm (assumed, not measured).
HUMAN = {"along": sum(HUMAN_FINGERTIP_WIDTH) / 2, "across": 2 * (STRING_R + 0.012)}


def footprints():
    mm = 1000
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ys = [y * mm for y in main_y_at(C10_X)]
    for y in ys:
        ax.add_patch(Rectangle((y - STRING_R * mm, -20), 2 * STRING_R * mm, 60, color=STRING_C, lw=0))
    c9 = cross_polyline(9)
    ax.plot([p[1] * mm for p in c9], [p[0] * mm - C10_X * mm for p in c9], color=STRING_C, lw=1.25 * 2.2,
            solid_capstyle="butt")
    ax.plot([-30, 30], [0, 0], color="#e04a8a", lw=1.2, ls=(0, (4, 3)))
    ax.text(29, 1.0, "C10 (being strung)", ha="right", va="bottom", fontsize=8.5, color="#b0306a")
    ax.text(29, c9[0][0] * mm - C10_X * mm + 1.0, "C09 (installed)", ha="right", va="bottom", fontsize=8.5, color=INK_2)
    # three footprints, each centered in a different gap, drawn to scale (the part at string level)
    g = GRIPPERS
    items = [("panda", "standard Panda fingertips\n(17 x 20 mm)", g["panda"]["pad_hw"] * 2 * mm,
              2 * (STRING_R + 0.008 + 0.0015) * mm, (ys[7] + ys[8]) / 2),
             ("slim", "slim tweezer tips\n(4 x 4.3 mm)", g["slim"]["pad_hw"] * 2 * mm,
              2 * (STRING_R + g["slim"]["finger_thickness"]) * mm, (ys[8] + ys[9]) / 2),
             ("human", "human pinch, estimate\n(~15 x 25 mm)", HUMAN["along"] * mm, HUMAN["across"] * mm,
              (ys[5] + ys[6]) / 2)]
    for key, label, along, across, yc in items:
        ax.add_patch(Rectangle((yc - along / 2, -across / 2), along, across, facecolor=SERIES[key], alpha=0.35,
                               edgecolor=SERIES[key], lw=1.5, zorder=3))
        ax.text(yc, -across / 2 - 1.2, label, ha="center", va="top", fontsize=8.5, color=INK)
    ax.set_xlim(-30, 30)
    ax.set_ylim(-20, 17)
    ax.set_aspect("equal")
    ax.set_xlabel("position along cross C10 (mm, 0 = racket center)")
    ax.set_ylabel("along the mains (mm, 0 = C10 line)")
    ax.set_title("Seen from above, to scale: what has to fit between the strings when the fingers pinch C10\n"
                 "vertical bars = mains (1.25 mm), wavy line = cross C09, pink dashed = C10", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / "fingertip_footprints.png", dpi=130)
    plt.close(fig)


def gap_widths():
    cells = c10_cells()
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    xs = [c["index"] for c in cells]
    ax.bar(xs, [c["clear_width"] * 1000 for c in cells], width=0.72, color="#9ec5f4", edgecolor=SURFACE, lw=2,
           zorder=2)
    for c in cells:
        ax.text(c["index"], c["clear_width"] * 1000 + 0.4, f"{c['clear_width']*1000:.1f}", ha="center",
                fontsize=7.5, color=INK_2)
    needs = [("panda", 2 * (PAD_CLEAR + GRIPPERS["panda"]["pad_hw"]) * 1000, "standard Panda needs 19 mm"),
             ("slim", 2 * (PAD_CLEAR + GRIPPERS["slim"]["pad_hw"]) * 1000, "slim tips need 6 mm"),
             ("human", HUMAN["along"] * 1000 + 2, "human fingertip ~17 mm (estimate)")]
    for key, v, label in needs:
        ax.axhline(v, color=SERIES[key], lw=2, ls="-" if key != "human" else (0, (4, 3)), zorder=3)
        ax.text(16.45, v + 0.35, label, ha="right", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels(["edge\n(frame)"] + [str(i) for i in xs[1:-1]] + ["edge\n(frame)"])
    ax.set_xlabel("cell along C10 (gap between two mains), from the C10-y side to the C10+y side")
    ax.set_ylabel("clear gap (mm)")
    ax.set_ylim(0, 31)
    ax.grid(axis="y", color=HAIRLINE, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Clear space between the strings along C10 (bars) vs the space a gripper's fingertips need (lines)",
                 loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / "gap_widths.png", dpi=130)
    plt.close(fig)


ROWS = [("1_one_panda_standard", "1. One Panda, standard fingers"),
        ("2_one_panda_slim", "2. One Panda, slim tweezer fingers"),
        ("3a_two_pandas_standard", "3a. Two Pandas, standard fingers"),
        ("3b_two_pandas_slim", "3b. Two Pandas, slim fingers"),
        ("4_one_panda_shed_comb", "4. One Panda + shed comb + needle"),
        ("4x_needle_without_comb", "   control: needle, no comb")]


def results_matrix():
    seq = json.loads((RESULTS / "sequence_results.json").read_text())["setups"]
    pfile = RESULTS / "physics_results.json"
    phys = json.loads(pfile.read_text()) if pfile.exists() else {}
    rows = [r for r in ROWS if r[0] in seq]
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(rows) + 1.4))
    ax.set_xlim(0, 3)
    ax.set_ylim(len(rows), 0)
    ax.axis("off")
    for j, state in enumerate(STATES):
        ax.text(j + 0.5, -0.15, STATES[state], ha="center", va="bottom", fontsize=9.5, color=INK, fontweight="bold")
    for i, (key, label) in enumerate(rows):
        ax.text(-0.04, i + 0.5, label, ha="right", va="center", fontsize=9.5, color=INK)
        for j, state in enumerate(STATES):
            r = seq[key].get(state)
            if r is None:
                ax.text(j + 0.5, i + 0.5, "not needed", ha="center", va="center", color=MUTED, fontsize=8.5)
                continue
            p = phys.get(key, {}).get(state)
            if r["ok"] and p and p["verified"]:
                color, text = GOOD, "✓ completes C10\nverified in physics"
            elif r["ok"]:
                color, text = WARNING, "✓ plan OK (IK + collisions)\n" + ("physics: contact" if p else "physics not run")
            else:
                bad = [s for s in r["steps"] if not s["ok"]]
                n_cells = sum(1 for c in r.get("cells", []) if not c["ok"])
                first = bad[0]["detail"].split(": ", 1)[-1] if bad else ""
                short = (f"✗ {n_cells} of {len(r['cells'])} cells blocked" if n_cells else f"✗ {first[:38]}")
                color, text = CRITICAL, short
            ax.add_patch(Rectangle((j + 0.03, i + 0.06), 0.94, 0.88, facecolor=color, alpha=0.18, edgecolor=color, lw=1.2))
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_title("Can the setup complete the full C10 sequence (grasp, insert, release, regrasp inside, weave across, "
                 "insert, pull)?", loc="left", fontsize=10.5, x=-0.35)
    fig.subplots_adjust(left=0.27, right=0.99, top=0.84, bottom=0.03)
    fig.savefig(RESULTS / "results_matrix.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    footprints()
    gap_widths()
    if (RESULTS / "sequence_results.json").exists():
        results_matrix()
    print("figures written to gripper_study/results/")
