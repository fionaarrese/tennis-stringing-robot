r"""
compare_contacts.py - summary table of contact_compare.py's runs (diagnostics/contact_compare/<config>/).

Per configuration and phase (hold = 3 s stationary, pull = the 5 mm move, after = 1 s hold), from the per-step signals:
  vibration: in-groove peak-to-peak per 20 ms window (median / max), chatter windows (analyse_chatter.py's rule)
  forces: per-finger normal force mean, std and peak-to-peak per 20 ms window (median)
  finger opening mean, finger-string overlap max (limit 0.625 mm), contacts per finger
  slip: string material moving through the grip during the hold (no pull), and during move + after-hold
  solver iterations mean / max
  holding capacity: friction capacity 2 * mu * N_mean (mu 0.25) vs the 4 N pull limit

    .venv\Scripts\python.exe six_mains\diagnostics\compare_contacts.py
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "contact_compare"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
WIN = 0.020
MU = 0.25


def windows(t, mask):
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return []
    out, a = [], t[idx[0]]
    while a < t[idx[-1]]:
        sel = mask & (t >= a) & (t < a + WIN)
        if sel.sum() >= 10:
            out.append(sel)
        a += WIN
    return out


def phase_stats(s, p):
    t = s["t"]
    ph = s["phase"].astype(str)
    mask = ph == p
    if not mask.any():
        return None
    ws = windows(t, mask)
    fn = (s["fn_l"] + s["fn_r"]) / 2
    pp_z = [np.ptp(s["str_z"][w]) * 1000 for w in ws]
    pp_y = [np.ptp(s["str_y"][w]) * 1000 for w in ws]
    pp_f = [np.ptp(fn[w]) for w in ws]
    tog = [int(np.sum(np.abs(np.diff(s["n_con_l"][w])) > 0) + np.sum(np.abs(np.diff(s["n_con_r"][w])) > 0)) for w in ws]
    chat = [max(a, b) >= 0.08 or c >= 3 for a, b, c in zip(pp_z, pp_y, tog)]
    g = s["grip_from_A_mm"][mask]
    op = (s["open_l"] + s["open_r"])[mask] / 2 * 1000
    return {"seconds": round(float(t[mask][-1] - t[mask][0]), 3),
            "in_groove_pp_mm_median": round(float(np.median(np.maximum(pp_z, pp_y))), 4),
            "in_groove_pp_mm_max": round(float(np.max(np.maximum(pp_z, pp_y))), 4),
            "chatter_windows_pct": round(100 * float(np.mean(chat)), 1),
            "normal_force_per_finger_N_mean": round(float(fn[mask].mean()), 2),
            "normal_force_std_N": round(float(fn[mask].std()), 2),
            "normal_force_pp_per_20ms_N_median": round(float(np.median(pp_f)), 2),
            "contacts_per_finger_mean": round(float(((s["n_con_l"] + s["n_con_r"]) / 2)[mask].mean()), 1),
            "contact_toggles_per_20ms_median": float(np.median(tog)),
            "opening_mm_mean": round(float(op.mean()), 4), "opening_mm_min_max": [round(float(op.min()), 4), round(float(op.max()), 4)],
            "finger_string_overlap_mm_max": round(float(s["pen_max"][mask].max()) * 1000, 4),
            "material_through_grip_mm": round(float(g[-1] - g[0]), 4),
            "solver_iterations_mean": round(float(s["niter"][mask].mean()), 1), "solver_iterations_max": int(s["niter"][mask].max()),
            "pull_along_N_mean": round(float(np.nanmean(s["pull_along"][mask])), 3),
            "pull_along_N_min_max": [round(float(np.nanmin(s["pull_along"][mask])), 2), round(float(np.nanmax(s["pull_along"][mask])), 2)],
            "friction_capacity_N": round(float(2 * MU * fn[mask].mean()), 1)}


def close_stats(s):
    t = s["t"]
    ph = s["phase"].astype(str)
    mask = ph == "approach+close"
    c = (s["n_con_l"] + s["n_con_r"]) > 0
    first = float(t[np.argmax(c)]) if c.any() else None
    zz = s["str_z"]
    pp = np.array([np.ptp(zz[i:i + 8]) for i in range(len(zz) - 8)])
    onset = None
    for i in range(int(np.argmax(c)) if c.any() else 0, len(pp) - 40):
        if (pp[i:i + 40] > 0.1e-3).all():
            onset = float(t[i])
            break
    return {"first_contact_t": first, "chatter_onset_t": onset,
            "onset_after_first_contact_s": round(onset - first, 4) if onset and first else None,
            "close_overlap_mm_max": round(float(s["pen_max"][mask].max()) * 1000, 4)}


def main():
    rows = {}
    for cdir in sorted(p for p in D.iterdir() if p.is_dir() and (p / "run.json").exists()):
        r = json.loads((cdir / "run.json").read_text())
        z = np.load(cdir / "signals.npz", allow_pickle=True)
        s = {k: z[k] for k in z.files}
        rows[cdir.name] = {"settings": r.get("settings"), "contact_parameters": r.get("contact_parameters", {}).get("after"),
                           "result": r.get("result"), "grasp": r.get("grasp"),
                           "pull_force_before_after_move_N": [r.get("pull_force_before_move_N"), r.get("pull_force_after_move_N")],
                           "string_frame_overlap_max_mm": r.get("string_frame_overlap_max_mm"),
                           "close": close_stats(s),
                           **{p: phase_stats(s, p) for p in ("hold", "pull", "after")},
                           "wall_s": r.get("wall_s")}
    # baseline reproduction check against the chatter diagnostic
    ref = D.parent / "chatter_after_L3" / "signals.npz"
    if "B0" in rows and ref.exists():
        a = np.load(ref, allow_pickle=True)
        b = np.load(D / "B0" / "signals.npz", allow_pickle=True)
        ta, tb = a["t"], b["t"]
        k0 = int(np.searchsorted(ta, tb[0] - 1e-6))
        n = min(len(tb), len(ta) - k0, 2000)
        dz = np.abs(a["str_z"][k0:k0 + n] - b["str_z"][:n]).max() * 1000
        rows["B0"]["same_as_chatter_diagnostic_first_1s_max_dz_mm"] = round(float(dz), 6)
    (D / "comparison.json").write_text(json.dumps(rows, indent=1, default=float))
    keys = [("result", lambda r: "ok" if r["result"]["ok"] else "STOP: " + r["result"]["stopped"][:40]),
            ("chatter onset after contact s", lambda r: r["close"]["onset_after_first_contact_s"]),
            ("hold: in-groove p-p mm (median)", lambda r: r["hold"]["in_groove_pp_mm_median"] if r["hold"] else None),
            ("hold: chatter windows %", lambda r: r["hold"]["chatter_windows_pct"] if r["hold"] else None),
            ("hold: normal force/finger N", lambda r: r["hold"]["normal_force_per_finger_N_mean"] if r["hold"] else None),
            ("hold: force p-p per 20 ms N", lambda r: r["hold"]["normal_force_pp_per_20ms_N_median"] if r["hold"] else None),
            ("hold: opening mm", lambda r: r["hold"]["opening_mm_mean"] if r["hold"] else None),
            ("hold: contacts/finger", lambda r: r["hold"]["contacts_per_finger_mean"] if r["hold"] else None),
            ("hold: slip mm (no pull)", lambda r: r["hold"]["material_through_grip_mm"] if r["hold"] else None),
            ("hold: solver iter mean/max", lambda r: f"{r['hold']['solver_iterations_mean']}/{r['hold']['solver_iterations_max']}" if r["hold"] else None),
            ("finger-string overlap max mm", lambda r: max(x["finger_string_overlap_mm_max"] for x in (r["hold"], r["pull"], r["after"]) if x) if r["hold"] else r["close"]["close_overlap_mm_max"]),
            ("pull: in-groove p-p mm", lambda r: r["pull"]["in_groove_pp_mm_median"] if r["pull"] else None),
            ("pull+after: slip mm", lambda r: round(r["pull"]["material_through_grip_mm"] + (r["after"]["material_through_grip_mm"] if r["after"] else 0), 4) if r["pull"] else None),
            ("pull: force min/max N", lambda r: r["pull"]["pull_along_N_min_max"] if r["pull"] else None),
            ("friction capacity N", lambda r: r["hold"]["friction_capacity_N"] if r["hold"] else None)]
    names = list(rows)
    print(f"{'':34s}" + "".join(f"{n:>16s}" for n in names))
    for lab, fn in keys:
        vals = []
        for n in names:
            try:
                vals.append(str(fn(rows[n])))
            except Exception:
                vals.append("-")
        print(f"{lab:34s}" + "".join(f"{v[:15]:>16s}" for v in vals))
    if "B0" in rows:
        print("B0 reproduces the chatter diagnostic (max |dz| first 1 s, mm):", rows["B0"].get("same_as_chatter_diagnostic_first_1s_max_dz_mm"))


if __name__ == "__main__":
    main()
