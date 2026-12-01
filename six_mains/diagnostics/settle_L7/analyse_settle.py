"""L7 settle stop (run _stepL_A4): which part of the string moved, when, and why. Recording only, no physics."""
import sys, json, numpy as np
sys.path.insert(0, r"C:\Users\farre\tennis-stringing-robot\research_videos\research_progress_nov2026")
import progress_lib as L
L.RECS["A4"] = ("six_recording_stepL_A4.npz", "run _stepL_A4")
z = np.load(L.RES / "six_recording_stepL_A4.npz")
for tt, tx in zip(z["marks_t"], z["marks_text"]):
    if tt > 476: print(f"mark {tt:8.3f} {tx}")
Q, T = L.rec("A4")
prev = None; out = []
for t in np.arange(478.0, 504.8, 0.25):
    tr = L.at("A4", t); v = L.state(); p = v["pts"]; arcA = (v["L"] - v["arcB"]) * 1000
    if prev is not None:
        sp = np.linalg.norm(p - prev[0], axis=1) / (tr - prev[1]) * 1000
        k = int(np.argmax(sp)); fast = sp > 20
        seg = (int(arcA[fast].max()), int(arcA[fast].min())) if fast.any() else None
        gi = int(np.argmin(np.linalg.norm(p - v["pad"], axis=1)))
        row = dict(t=round(tr, 2), max_mm_s=round(float(sp[k]), 1), at_arcA_mm=int(arcA[k]), at_pos_mm=[int(x) for x in p[k] * 1000],
                   n_fast_gt20=int(fast.sum()), fast_arcA_range=seg, a8t_mm=round(v["a8t"] * 1000, 1), a7t_mm=round(v["a7t"] * 1000, 1),
                   pad_mm=[int(x) for x in v["pad"] * 1000], lowest_pt_z_mm=int(p[:, 2].min() * 1000), lowest_arcA=int(arcA[int(np.argmin(p[:, 2]))]))
        out.append(row); print(json.dumps(row))
    prev = (p.copy(), tr)
json.dump(out, open(__file__.replace(".py", ".json"), "w"), indent=1)
