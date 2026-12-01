r"""
analyse_chatter.py - reads diagnostics/chatter_after_L3/signals.npz (chatter_diagnostic.py) and finds when / whether
the grip goes from the firm state to the chatter state, and what changes just before.

Firm vs chatter (from the L2/L3/L4 recordings, 2026-11-14): in the firm state the fingers rest at a fixed opening
(~0.48 mm) and the string sits still in the V-grooves; in the chatter state the fingers sit ~0.1 mm closer and the
string moves ~+-0.13 mm in the grooves while the finger-string contacts break and re-form.
Per 20 ms window: in-groove motion (peak-to-peak of the string's position across / into the grooves, hand frame),
finger opening, contact make/break events, solver iterations, loop speed / kinetic energy, grip slip rate.

    .venv\Scripts\python.exe six_mains\diagnostics\analyse_chatter.py
"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "chatter_after_L3"
WIN = 0.020
PP_CHATTER = 0.08e-3          # in-groove peak-to-peak (m) in a 20 ms window counted as chatter
TOGGLES_CHATTER = 3           # contact make/break events in a 20 ms window counted as chatter
SUSTAIN = 3                   # consecutive windows


def main():
    z = np.load(D / "signals.npz", allow_pickle=True)
    s = {k: z[k] for k in z.files}
    t = s["t"]
    ph = s["phase"].astype(str)
    opening = (s["open_l"] + s["open_r"]) / 2
    ncon = s["n_con_l"] + s["n_con_r"]
    closed = (s["fn_l"] > 1) & (s["fn_r"] > 1)
    t_cl = float(t[np.argmax(closed)]) if closed.any() else None
    wins = []
    k0 = int(np.argmax(closed))
    edges = np.arange(t[k0], t[-1], WIN)
    for a in edges:
        sel = (t >= a) & (t < a + WIN)
        if sel.sum() < 10:
            continue
        y, zz, x = s["str_y"][sel], s["str_z"][sel], s["grip_from_A_mm"][sel]
        tog = int(np.sum(np.abs(np.diff(s["n_con_l"][sel])) > 0) + np.sum(np.abs(np.diff(s["n_con_r"][sel])) > 0))
        wins.append({
            "t": round(float(a), 3), "phase": str(ph[sel][len(ph[sel]) // 2]),
            "opening_mm": round(float(opening[sel].mean()) * 1000, 3),
            "groove_pp_y_mm": round(float(np.ptp(y)) * 1000, 3), "groove_pp_z_mm": round(float(np.ptp(zz)) * 1000, 3),
            "contacts_mean": round(float(ncon[sel].mean()), 2), "contact_toggles": tog,
            "fn_N": round(float((s["fn_l"][sel] + s["fn_r"][sel]).mean() / 2), 1),
            "ft_N_max": round(float(np.max(s["ft_l"][sel] + s["ft_r"][sel])), 2),
            "pull_N": round(float(np.nanmean(s["pull_along"][sel])), 3),
            "niter_mean": round(float(s["niter"][sel].mean()), 1), "niter_max": int(s["niter"][sel].max()),
            "ncon": int(s["ncon"][sel].mean()),
            "v_loop_mean_mm_s": round(float(np.nanmean(s["v_loop_mean"][sel])) * 1000, 2),
            "v_loop_max_mm_s": round(float(np.nanmax(s["v_loop_max"][sel])) * 1000, 1),
            "ke_loop_uJ": round(float(np.nanmean(s["ke_loop"][sel])) * 1e6, 3),
            "v_leg_mm_s": round(float(np.nanmean(s["v_leg_mean"][sel])) * 1000, 2),
            "string_vs_hand_mm_s": round(float(np.nanmean(s["v_grip_rel"][sel])) * 1000, 2),
            "material_at_grip_change_mm": round(float(x[-1] - x[0]), 4)})
    for w in wins:
        w["chatter"] = bool(max(w["groove_pp_y_mm"], w["groove_pp_z_mm"]) * 1e-3 >= PP_CHATTER
                            or w["contact_toggles"] >= TOGGLES_CHATTER)
    onset = None
    for i in range(len(wins) - SUSTAIN + 1):
        if all(w["chatter"] for w in wins[i:i + SUSTAIN]):
            onset = wins[i]
            break

    def phase_stats(p):
        ws = [w for w in wins if w["phase"] == p]
        if not ws:
            return None
        f = lambda k, fn: round(float(fn([w[k] for w in ws])), 3)  # noqa: E731
        return {"windows": len(ws), "chatter_windows": sum(w["chatter"] for w in ws),
                "t": [ws[0]["t"], round(ws[-1]["t"] + WIN, 3)],
                "opening_mm_min_mean_max": [f("opening_mm", min), f("opening_mm", np.mean), f("opening_mm", max)],
                "groove_pp_y_mm_max": f("groove_pp_y_mm", max), "groove_pp_z_mm_max": f("groove_pp_z_mm", max),
                "contact_toggles_total": int(sum(w["contact_toggles"] for w in ws)),
                "niter_mean": f("niter_mean", np.mean), "niter_max": int(max(w["niter_max"] for w in ws)),
                "v_loop_mean_mm_s_mean": f("v_loop_mean_mm_s", np.mean),
                "v_loop_max_mm_s_max": f("v_loop_max_mm_s", max),
                "ke_loop_uJ_mean": f("ke_loop_uJ", np.mean),
                "material_slid_at_grip_mm": round(float(sum(w["material_at_grip_change_mm"] for w in ws)), 3),
                "pull_N_min_max": [f("pull_N", min), f("pull_N", max)]}

    # dominant in-groove frequency while holding
    hs = (ph == "hold")
    freq = None
    if hs.sum() > 200:
        y = s["str_y"][hs] - s["str_y"][hs].mean()
        sp = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        fr = np.fft.rfftfreq(len(y), np.median(np.diff(t[hs])))
        k = int(np.argmax(sp[1:]) + 1)
        freq = round(float(fr[k]), 1)
    out = {"closed_at_t": t_cl, "chatter_onset": onset,
           "per_phase": {p: phase_stats(p) for p in ("approach+close", "hold", "pull", "after")},
           "dominant_in_groove_frequency_while_holding_Hz": freq,
           "rule": {"window_s": WIN, "in_groove_pp_mm": PP_CHATTER * 1000, "contact_toggles": TOGGLES_CHATTER,
                    "sustained_windows": SUSTAIN},
           "windows_every_100ms": wins[::5]}
    (D / "chatter_analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "windows_every_100ms"}, indent=1))
    # windows around the onset / the move
    for w in wins:
        if onset and abs(w["t"] - onset["t"]) < 0.15 or w["phase"] in ("pull",):
            print(w)


if __name__ == "__main__":
    main()
