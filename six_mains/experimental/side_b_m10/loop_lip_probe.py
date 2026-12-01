r"""loop_lip_probe.py - PLANNER ONLY. At side_b_m10/after_T10F: the M09-throat -> M10-throat loop outside the frame:
its shape and its clearance to every solid (lip, racket); which pieces rest on what."""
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
run = R.M10Tilt(str(R.LOAD), HERE / "never_written", "_dry")
load(run, SIX / "checkpoints" / "side_b_m10" / sys.argv[1] if len(sys.argv) > 1 else SIX / "checkpoints" / "side_b_m10" / "after_T10F.pkl")
S = run.S; m, d = S.model, S.data
mj.mj_forward(m, d); run.set_side("B")
pts = S.string_points("A")
a9, _ = S.arc_from_A(np.asarray(run.h["M09-throat"]["entry"])); a10, _ = S.arc_from_A(np.asarray(run.h["M10-throat"]["entry"]))
n = len(pts); seg = 0.005
# string_points("A")[0] = end B; arc_from_A from end A: index from end B = n-1 - a/seg
i9, i10 = int(round(n - 1 - a9 / seg)), int(round(n - 1 - a10 / seg))
lo, hi = sorted((i9, i10))
strg = set(S.string_geoms)
names = {}
for i in range(d.ncon):
    c = d.contact[i]
    g1, g2 = c.geom1, c.geom2
    if (g1 in strg) != (g2 in strg):
        sg, og = (g1, g2) if g1 in strg else (g2, g1)
        names.setdefault(m.geom(og).name, []).append((m.geom(sg).name, round(-c.dist * 1000, 3)))
loop = [{"i": i, "xyz_mm": np.round(pts[i] * 1000, 1).tolist()} for i in range(lo, hi + 1, 3)]
lip = m.geom("tf7000_lip_throat_L").id
print(json.dumps({"loop_index_range": [lo, hi], "loop_len_mm": (hi - lo) * 5, "lowest_z_mm": round(float(pts[lo:hi + 1, 2].min()) * 1000, 1),
                  "loop_pts": loop, "lip_mm": np.round(d.geom_xpos[lip] * 1000, 1).tolist(),
                  "string_contacts_by_solid": {k: v[:4] for k, v in names.items() if not k.startswith("string")}}, indent=0))
