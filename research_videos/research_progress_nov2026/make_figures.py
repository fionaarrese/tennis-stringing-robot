r"""
make_figures.py - paper figures for the research-progress report (2026-11), from recorded data only:
  fig1_contact_comparison.png   original fingertip contact (B0) vs Setting A: groove vibration in the 3 s hold, normal
                                force, and the full L4 stroke slip (isolated diagnostics + validation runs)
  fig2_loop_growth.png          string fed through M08 and loop length after each validated stroke; loop shapes
  fig3_L6_sideways_release.png  L6 attempt 3: candidate pull lines vs the loop, and the release recoil in the finger slot
  chart_L4_slip.png             small chart used in the video
    .venv\Scripts\python.exe research_videos\research_progress_nov2026\make_figures.py
"""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import progress_lib as PL  # noqa: E402

OUT = PL.HERE
DIAG = PL.ROOT / "six_mains" / "diagnostics"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300})
C_B0, C_A = "#d9534f", "#2a9d8f"


def sig(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def fig1():
    cmp_ = json.loads((DIAG / "contact_compare" / "comparison.json").read_text())
    B0, A = sig(DIAG / "contact_compare" / "B0" / "signals.npz"), sig(DIAG / "contact_compare" / "A" / "signals.npz")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4))
    # (a) groove-depth position, 40 ms of the hold
    for s, c, lab in ((B0, C_B0, "original contact (B0): dampratio 1.0"), (A, C_A, "Setting A: dampratio 2.0")):
        ph = s["phase"].astype(str)
        t0 = s["t"][np.argmax(ph == "hold")] + 1.0
        w = (s["t"] >= t0) & (s["t"] <= t0 + 0.04)
        ax[0, 0].plot((s["t"][w] - t0) * 1000, (s["str_z"][w] - np.median(s["str_z"][w])) * 1000, c, lw=1.2, label=lab)
    ax[0, 0].set(xlabel="time in the hold (ms)", ylabel="string position in groove depth (mm)", title="(a) grip vibration, hand still")
    ax[0, 0].legend(fontsize=7, frameon=True, framealpha=0.9, loc="lower right")
    ax[0, 0].set_ylim(-0.2, 0.2)
    # (b) normal force per finger, same window
    for s, c in ((B0, C_B0), (A, C_A)):
        ph = s["phase"].astype(str)
        t0 = s["t"][np.argmax(ph == "hold")] + 1.0
        w = (s["t"] >= t0) & (s["t"] <= t0 + 0.04)
        ax[0, 1].plot((s["t"][w] - t0) * 1000, (s["fn_l"][w] + s["fn_r"][w]) / 2, c, lw=1.2)
    ax[0, 1].set(xlabel="time in the hold (ms)", ylabel="normal force per finger (N)", title="(b) contact force")
    # (c) L4 full stroke: slip of the string in the grip vs time in the pull
    for name, c, lab in (("stroke_B0", C_B0, "original: STOP at 55 mm fed, slip 1.37 mm"), ("stroke_A", C_A, "Setting A: 152.9 mm fed, slip 0.01 mm")):
        s = sig(DIAG / "settingA" / name / "signals.npz")
        ph = s["phase"].astype(str)
        w = ph == "pull"
        g = s["grip_from_A_mm"][w]
        ax[1, 0].plot(s["t"][w] - s["t"][w][0], np.abs(g - g[0]), c, lw=1.2, label=lab)
    ax[1, 0].axhline(1.0, color="0.4", ls="--", lw=0.8)
    ax[1, 0].text(0.3, 1.04, "slip limit 1 mm", fontsize=7, color="0.3")
    ax[1, 0].set(xlabel="time since the pull started (s)", ylabel="string moved in the grip (mm)", title="(c) L4, full 150 mm stroke")
    ax[1, 0].legend(fontsize=7, frameon=False, loc="center right")
    # (d) hold metrics
    keys = [("in_groove_pp_mm_median", "vibration p-p (mm)"), ("material_through_grip_mm", "slip in 3 s hold (mm)"),
            ("solver_iterations_mean", "solver iterations (mean)")]
    xb = np.arange(len(keys))
    vb0 = [abs(cmp_["B0"]["hold"][k]) for k, _ in keys]
    va = [abs(cmp_["A"]["hold"][k]) for k, _ in keys]
    ax2 = ax[1, 1]
    norm = [max(a, b) or 1 for a, b in zip(vb0, va)]
    ax2.bar(xb - 0.18, np.array(vb0) / norm, 0.34, color=C_B0, label="original (B0)")
    ax2.bar(xb + 0.18, np.array(va) / norm, 0.34, color=C_A, label="Setting A")
    for i in range(len(keys)):
        ax2.text(xb[i] - 0.18, vb0[i] / norm[i] + 0.03, f"{vb0[i]:.3g}", ha="center", fontsize=7)
        ax2.text(xb[i] + 0.18, va[i] / norm[i] + 0.03, f"{va[i]:.3g}", ha="center", fontsize=7)
    ax2.set_xticks(xb, [lab.replace(" (", chr(10) + "(") for _, lab in keys], fontsize=7)
    ax2.set_yticks([])
    ax2.set(title="(d) same start state, 3 s hold (normalised)")
    ax2.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_contact_comparison.png")
    plt.close(fig)
    # small chart for the video (dark)
    with plt.style.context("dark_background"):
        f2, a2 = plt.subplots(figsize=(6.4, 3.6))
        for name, c, lab in (("stroke_B0", "#ff6b5e", "original contact: STOP, 1.37 mm"), ("stroke_A", "#4fe0c8", "Setting A: 0.01 mm")):
            s = sig(DIAG / "settingA" / name / "signals.npz")
            w = s["phase"].astype(str) == "pull"
            g = s["grip_from_A_mm"][w]
            a2.plot(s["t"][w] - s["t"][w][0], np.abs(g - g[0]), c, lw=2.2, label=lab)
        a2.axhline(1.0, color="0.6", ls="--", lw=1)
        a2.text(0.3, 1.05, "slip limit 1 mm", fontsize=10, color="0.75")
        a2.set(xlabel="time since the L4 pull started (s)", ylabel="slip in the grip (mm)")
        a2.set_title("L4 from after_L3: string slip in the grip", fontsize=12)
        a2.legend(frameon=False, fontsize=11)
        a2.spines[["top", "right"]].set_visible(False)
        f2.tight_layout()
        f2.savefig(OUT / "chart_L4_slip.png", dpi=100, facecolor="#191d27")
        plt.close(f2)


LOOP_TIMES = [("before stroke 1", "SL", 275.0), ("after stroke 1", "SL", 304.2), ("after stroke 2", "SL", 337.7),
              ("after stroke 3", "SL", 370.2), ("after stroke 4", "SL", 406.3), ("after stroke 5", "SL", 438.8)]


def loop_pts():
    out = []
    for lab, key, t in LOOP_TIMES:
        PL.at(key, t)
        v = PL.state()
        pts, arcB, L = v["pts"], v["arcB"], v["L"]
        aA = L - arcB
        sel = (aA >= v["a7t"] - 0.002) & (aA <= v["a8t"] + 0.002)
        P = pts[sel] - PL.E8
        out.append((lab, np.c_[P @ PL.UU, P @ PL.WW, P[:, 2]] * 1000, v["loop"], v["fed"]))
    return out


def fig2():
    fed = [0, 154.0, 308.7, 461.9, 614.8, 765.8]
    loop = [276.5, 432.0, 585.6, 738.5, 891.3, 1041.0]
    fig = plt.figure(figsize=(7.2, 5.2))
    ax = fig.add_subplot(2, 2, (1, 2))
    x = np.arange(6)
    ax.bar(x - 0.2, fed, 0.38, color="#3a86ff", label="fed through M08 (cumulative)")
    ax.bar(x + 0.2, loop, 0.38, color="#06b6d4", label="external loop length")
    ax.bar(6 - 0.2, 765.8 + 152.4, 0.38, color="none", edgecolor="#3a86ff", hatch="//", label="L6 attempt 3: stroke only (release not validated)")
    ax.bar(6 + 0.2, 1192.1, 0.38, color="none", edgecolor="#06b6d4", hatch="//")
    ax.axhline(965, color="#2a9d8f", ls="--", lw=1)
    ax.text(2.6, 985, "required feed: 965 mm (division point 1,635 mm from end A at M08-head)", fontsize=7, color="#2a9d8f")
    ax.set_ylim(0, 1380)
    for i in range(6):
        ax.text(x[i] - 0.2, fed[i] + 15, f"{fed[i]:.0f}", ha="center", fontsize=7)
        ax.text(x[i] + 0.2, loop[i] + 15, f"{loop[i]:.0f}", ha="center", fontsize=7)
    ax.set_xticks(list(x) + [6], ["start", "stroke 1", "stroke 2", "stroke 3", "stroke 4", "stroke 5", "L6 (att. 3)"])
    ax.set(ylabel="mm", title="(a) feeding progress per validated stroke (~150 mm pulls)")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    shapes = loop_pts()
    cm = plt.cm.viridis(np.linspace(0, 0.95, len(shapes)))
    b1, b2 = fig.add_subplot(2, 2, 3), fig.add_subplot(2, 2, 4)
    for (lab, P, lp, fd), c in zip(shapes, cm):
        b1.plot(P[:, 0], P[:, 2], ".", ms=2.2, color=c, label=f"{lab} ({lp:.0f} mm)")
        b2.plot(P[:, 0], P[:, 1], ".", ms=2.2, color=c)
    b1.set(xlabel="out from M08-throat along the hole axis (mm)", ylabel="height above M08-throat (mm)", title="(b) loop, side view")
    b2.set(xlabel="out from M08-throat along the hole axis (mm)", ylabel="toward M07 (mm)", title="(c) loop, top view")
    b1.legend(fontsize=6, frameon=False, markerscale=3, loc="upper left")
    for b in (b1, b2):
        b.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_loop_growth.png")
    plt.close(fig)


def fig3():
    L = json.loads((PL.RES / "six_log_stepL_A3.json").read_text())
    st = [s for s in L["steps"] if s["step"] == "L6"][-1]
    row = [r for r in st["option1_per_grip"][-1]["settle_rows"] if r["ok"]][-1]
    g = np.array(row["grasp_point_mm"]) / 1000
    PL.at("L6", row["t"])
    v = PL.state()
    pts, arcB, L_ = v["pts"], v["arcB"], v["L"]
    aA = L_ - arcB
    loopsel = (aA >= v["a7t"] - 0.002) & (aA <= v["a8t"] + 0.002)
    P = pts[loopsel] - PL.E8
    U, Wd, Z = P @ PL.UU * 1000, P @ PL.WW * 1000, P[:, 2] * 1000
    gl = g - PL.E8
    gu, gw, gz = gl @ PL.UU * 1000, gl @ PL.WW * 1000, gl[2] * 1000
    so = -PL.H8["M08-throat"]["dir"]
    so_h = np.array([so[0], so[1], 0.0]) / np.linalg.norm(so[:2])
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.0))
    for a_ in (ax[0, 0], ax[0, 1]):
        pass
    ax[0, 0].plot(U, Wd, ".", ms=2, color="#06b6d4", label="loop (t %.1f s)" % row["t"])
    ax[0, 1].plot(U, Z, ".", ms=2, color="#06b6d4")
    tried = row["pull_line_candidates_tried"]
    seen = set()
    for c in tried:
        lab = c["line"]
        if "sideways" in lab:
            a = float(lab.split("heading ")[1].split(" deg")[0])
        else:
            a = 0.0
        rise = float(lab.split("rise ")[1].split(" deg")[0])
        key = (a, rise)
        if key in seen:
            continue
        seen.add(key)
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        hz = np.array([ca * so_h[0] - sa * so_h[1], sa * so_h[0] + ca * so_h[1], 0.0])
        dvec = SL_line(hz, rise) * 150
        du, dw, dz = dvec @ PL.UU, dvec @ PL.WW, dvec[2]
        gap = c.get("stroke_gap_to_moving_range_mm")
        ok = gap is not None and gap >= 10
        chosen = lab == row.get("pull_line_chosen")
        col = "#2a9d8f" if chosen else "#999999"          # every line tried before the chosen one was rejected
        lw = 2.2 if chosen else 1.0
        ax[0, 0].plot([gu, gu + du], [gw, gw + dw], color=col, lw=lw)
        ax[0, 1].plot([gu, gu + du], [gz, gz + dz], color=col, lw=lw)
        if a != 0.0:
            txt = f"{a:+.0f}°/{rise:.0f}°: {gap:+.1f}" + ("  CHOSEN" if chosen else "")
            ax[0, 0].text(gu + du + 3, gw + dw + {(20.0, 30.0): 10, (20.0, 20.0): -9, (-20.0, 30.0): 9, (-20.0, 20.0): -6}.get((a, rise), 0), txt, fontsize=6, color=col)
    g0 = [c.get("stroke_gap_to_moving_range_mm") for c in tried if "sideways" not in c["line"]]
    ax[0, 0].text(gu + 150 * 0.94 + 3, gw - 2, f"0° (10 lines, rise 10-40°): {min(g0):+.1f} .. {max(g0):+.1f}", fontsize=6, color="#999999")
    ax[0, 0].plot(gu, gw, "ko", ms=4)
    ax[0, 1].plot(gu, gz, "ko", ms=4)
    ax[0, 0].set(xlabel="out along the hole axis (mm)", ylabel="toward M07 (mm)",
                 title="(a) L6 candidate pull lines (heading/rise: clearance mm)")
    ax[0, 1].set(xlabel="out along the hole axis (mm)", ylabel="height (mm)", title="(b) side view; green = chosen +20°/30°")
    ax[0, 0].text(0.02, 0.02, "grey: under 10 mm clearance from the moving loop (rejected, tried in this order)", transform=ax[0, 0].transAxes, fontsize=6, color="0.4")
    for a_ in (ax[0, 0], ax[0, 1]):
        a_.set_aspect("equal", adjustable="datalim")
    R = json.loads((DIAG / "release_L6" / "release_analysis.json").read_text())["frames"]
    t = np.array([r["t"] for r in R])
    y = np.array([r["piece460_hand_xyz_mm"][1] for r in R])
    zz = np.array([r["piece460_hand_xyz_mm"][2] for r in R])
    gr = np.array([max(r["right_finger_gap_mm"], 0) for r in R])
    op = np.array([np.mean(r["finger_opening_mm"]) for r in R])
    w = t >= 478.15
    ax[1, 0].plot(-y[w], -zz[w], "-", color="#e9c46a", lw=1.6, label="released grip point (piece 460)")
    ax[1, 0].plot(-y[w][-1], -zz[w][-1], "o", color="#d9534f", ms=6, label="contact, 5.09 N (limit 1 N)")
    for sgn in (-1, 1):
        ax[1, 0].plot([sgn * 5.63] * 2, [-3, 57], color="0.25", lw=2.5)
        ax[1, 0].plot([sgn * 15] * 2, [-3, 57], color="0.55", lw=1.2, ls="--")
    ax[1, 0].text(5.9, 50, "right finger face\n(as run, 5.6 mm)", fontsize=6)
    ax[1, 0].text(15.3, 40, "proposed 15 mm\n(NOT YET\nSIMULATED)", fontsize=6, color="0.4")
    ax[1, 0].set(xlabel="across the finger gap (mm, + = right finger)", ylabel="into the slot from the fingertips (mm)",
                 title="(c) release: string path in the open fingers", xlim=(-17, 22), ylim=(-3, 58))
    ax[1, 0].legend(fontsize=6, frameon=True, framealpha=0.9, loc="upper left")
    ax[1, 1].plot(t[w] - 477.979, gr[w], color="#d9534f", lw=1.6, label="string to right finger")
    ax[1, 1].plot(t[w] - 477.979, op[w], color="0.4", lw=1.2, label="finger opening (each)")
    ax[1, 1].axvline(479.034 - 477.979, color="#d9534f", ls=":", lw=1)
    ax[1, 1].set(xlabel="time since the release command (s)", ylabel="mm", title="(d) gap closes 1.05 s after release")
    ax[1, 1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_L6_sideways_release.png")
    plt.close(fig)


def SL_line(hz, rise):
    r = math.radians(rise)
    return hz * math.cos(r) + np.array([0, 0, math.sin(r)])


if __name__ == "__main__":
    fig1()
    print("fig1 done", flush=True)
    fig2()
    print("fig2 done", flush=True)
    fig3()
    print("fig3 done", flush=True)
