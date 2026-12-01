r"""
analyse_settingA.py - summary of settingA_validation.py's runs (diagnostics/settingA/): the grasp-position hold tests
(hold_<start>_<config>: close, 3 s hold, 5 mm move, 1 s hold) and the complete 150 mm strokes (stroke_<config>), B0
(current contact) vs A (finger solref 0.002 / dampratio 2). Uses compare_contacts.py's per-phase statistics.

    .venv\Scripts\python.exe six_mains\diagnostics\analyse_settingA.py
"""
import json
from pathlib import Path

import numpy as np

import compare_contacts as CC

D = Path(__file__).resolve().parent / "settingA"


def load(p):
    z = np.load(p / "signals.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def hold_rows():
    rows = {}
    for p in sorted(D.glob("hold_*")):
        if not (p / "run.json").exists():
            continue
        r = json.loads((p / "run.json").read_text())
        s = load(p)
        rows[p.name] = {"result": r["result"], "grasp": r.get("grasp"), "close": CC.close_stats(s),
                        **{ph: CC.phase_stats(s, ph) for ph in ("hold", "pull", "after")},
                        "pull_force_before_after_move_N": [r.get("pull_force_before_move_N"), r.get("pull_force_after_move_N")]}
    return rows


def stroke_rows():
    rows = {}
    for p in sorted(D.glob("stroke_*")):
        if not (p / "run.json").exists() or not (p / "signals.npz").exists():
            continue
        r = json.loads((p / "run.json").read_text())
        s = load(p)
        t = s["t"]
        ph = s["phase"].astype(str)
        pull = ph == "pull"
        fn = (s["fn_l"] + s["fn_r"]) / 2
        st = CC.phase_stats(s, "pull")
        g = (r.get("grips") or [{}])[0]
        stroke = r.get("stroke") or {}
        # moving-window chatter onset inside the pull
        ws = CC.windows(t, pull)
        onset = None
        run_ = 0
        for w in ws:
            pp = max(np.ptp(s["str_z"][w]), np.ptp(s["str_y"][w]))
            run_ = run_ + 1 if pp >= 0.08e-3 else 0
            if run_ >= 3 and onset is None:
                onset = round(float(t[w][0]) - 0.04, 3)
        rows[p.name] = {
            "ok": r.get("ok"), "detail": r.get("detail"),
            "fed_through_M08_mm": stroke.get("fed_through_M08_mm"), "hand_travel_mm": g.get("pulled_mm"),
            "slip_in_grip_mm (guard)": g.get("slip_in_grip_mm"), "max_pull_force_N (guard)": g.get("max_pull_force_N"),
            "grip_force_at_grasp_N": g.get("grip_force_N"), "pull_line": stroke.get("pull_line"),
            "guard": r.get("safety_monitor"), "grip_track": r.get("grip_during_pull"),
            "pull_phase": st, "first_bounce_in_pull_t": onset,
            "pull_seconds": round(float(t[pull][-1] - t[pull][0]), 2) if pull.any() else None,
            "close": CC.close_stats(s), "end_A_to_M08_head_after_mm": stroke.get("end_A_to_M08_head_after_mm"),
            "tip_moved_in_clamp_A_mm": stroke.get("tip_moved_in_clamp_A_since_L2_start_mm"),
            "frame_gap_and_alignment": stroke.get("alignment_and_frame_gap"), "wall_s": r.get("wall_s")}
    return rows


def main():
    out = {"hold_tests": hold_rows(), "strokes": stroke_rows()}
    (D / "settingA_summary.json").write_text(json.dumps(out, indent=1, default=float))
    H = out["hold_tests"]
    keys = [("result", lambda r: "ok" if r["result"]["ok"] else "STOP " + r["result"]["stopped"][:30]),
            ("chatter onset after contact s", lambda r: r["close"]["onset_after_first_contact_s"]),
            ("hold vibration p-p mm", lambda r: r["hold"]["in_groove_pp_mm_median"]),
            ("hold force p-p/20ms N", lambda r: r["hold"]["normal_force_pp_per_20ms_N_median"]),
            ("hold force/finger N", lambda r: r["hold"]["normal_force_per_finger_N_mean"]),
            ("hold opening mm", lambda r: r["hold"]["opening_mm_mean"]),
            ("hold contacts/finger", lambda r: r["hold"]["contacts_per_finger_mean"]),
            ("hold slip mm", lambda r: r["hold"]["material_through_grip_mm"]),
            ("overlap max mm", lambda r: max(x["finger_string_overlap_mm_max"] for x in (r["hold"], r["pull"], r["after"]) if x)),
            ("move+after slip mm", lambda r: round(r["pull"]["material_through_grip_mm"] + r["after"]["material_through_grip_mm"], 4)),
            ("move pull min/max N", lambda r: r["pull"]["pull_along_N_min_max"]),
            ("hold solver mean/max", lambda r: f"{r['hold']['solver_iterations_mean']}/{r['hold']['solver_iterations_max']}")]
    names = list(H)
    print(f"{'':30s}" + "".join(f"{n[5:]:>14s}" for n in names))
    for lab, fn in keys:
        vals = []
        for n in names:
            try:
                vals.append(str(fn(H[n])))
            except Exception:
                vals.append("-")
        print(f"{lab:30s}" + "".join(f"{v[:13]:>14s}" for v in vals))
    for n, r in out["strokes"].items():
        print("\n" + n, json.dumps({k: v for k, v in r.items() if k not in ("guard", "frame_gap_and_alignment")}, default=float)[:2500])


if __name__ == "__main__":
    main()
