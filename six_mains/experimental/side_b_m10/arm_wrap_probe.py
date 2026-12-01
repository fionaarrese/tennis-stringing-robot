r"""arm_wrap_probe.py - PLANNER ONLY. Racket throat-arm geometry around y = 200..300 mm and how the M09-M10 throat
loop runs around it (does the loop wrap an arm?). Arg: checkpoint name in side_b_m10 (default after_T10L)."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first", HERE, SIX / "experimental" / "side_b_manual"):
    sys.path.insert(0, str(p))
import m07_feasibility as F
import m10_tilt_run as R
from loop_access import load
mj = F.mujoco
ck = sys.argv[1] if len(sys.argv) > 1 else "after_T10L"
run = R.M10Tilt(str(R.LOAD), HERE / "never_written", "_dry")
load(run, SIX / "checkpoints" / "side_b_m10" / f"{ck}.pkl")
S = run.S; m, d = S.model, S.data
mj.mj_forward(m, d)
# racket collision geoms sampled into slices of y
rows = {}
for g in range(m.ngeom):
    nm = m.geom(g).name or ""
    if not nm.startswith("racket_col") or not (m.geom_contype[g] | m.geom_conaffinity[g]):
        continue
    p = d.geom_xpos[g]
    if 0.19 <= p[1] <= 0.33:
        y = round(p[1] * 100) / 100
        rows.setdefault(y, []).append((round(p[0] * 1000, 1), round(p[2] * 1000, 1), nm[11:]))
for y in sorted(rows):
    xs = sorted(rows[y])
    print(f"y {y * 1000:5.0f}: x {[x[0] for x in xs][:12]}  z {[x[1] for x in xs][:6]}")
pts = S.string_points("A")
a9, _ = S.arc_from_A(np.asarray(run.h["M09-throat"]["entry"])); a10, _ = S.arc_from_A(np.asarray(run.h["M10-throat"]["entry"]))
n = len(pts); i9, i10 = int(round(n - 1 - a9 / 0.005)), int(round(n - 1 - a10 / 0.005))
lo, hi = sorted((i9, i10))
print("loop", lo, hi)
for i in range(lo - 4, hi + 5, 2):
    print(i, np.round(pts[i] * 1000, 1).tolist())
