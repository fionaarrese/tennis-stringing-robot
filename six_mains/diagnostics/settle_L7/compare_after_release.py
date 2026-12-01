"""Loop motion after the L5 release (validated chain, 5.6 mm opening) vs after the L6 release (run _stepL_A4, 15 mm opening).
RMS and max piece speed within the loop (M07-throat..M08-throat), per second after the release. Recordings only."""
import sys, json, numpy as np
sys.path.insert(0, r"C:\Users\farre\tennis-stringing-robot\research_videos\research_progress_nov2026")
import progress_lib as L
L.RECS["A4"] = ("six_recording_stepL_A4.npz", "run _stepL_A4")
def series(key, t_rel, t_end):
    out = []; prev = None
    for t in np.arange(t_rel, t_end, 0.25):
        tr = L.at(key, t); v = L.state(); p = v["pts"]; arcA = v["L"] - v["arcB"]
        loop = (arcA > v["a7t"] + 0.02) & (arcA < v["a8t"] - 0.02)
        if prev is not None:
            sp = np.linalg.norm(p - prev[0], axis=1) / (tr - prev[1]) * 1000
            out.append((tr - t_rel, float(np.sqrt((sp[loop] ** 2).mean())), float(sp[loop].max())))
        prev = (p.copy(), tr)
    return out
res = {}
for name, key, t0, t1 in (("after L5 release (5.6 mm)", "SL", 433.15, 438.85), ("after L6 release (15 mm), run A4", "A4", 478.38, 504.7)):
    s = series(key, t0, t1); res[name] = s
    print(name)
    for sec in range(0, int(s[-1][0]) + 1):
        w = [x for x in s if sec <= x[0] < sec + 1]
        if w: print(f"  {sec:2d}-{sec+1:2d} s  loop rms {np.mean([x[1] for x in w]):5.1f} mm/s  max {max(x[2] for x in w):5.1f}")
json.dump(res, open(__file__.replace(".py", ".json"), "w"))
