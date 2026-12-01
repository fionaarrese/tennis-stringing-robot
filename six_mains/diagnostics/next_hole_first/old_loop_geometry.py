r"""old_loop_geometry.py - PLANNER / ANALYSIS ONLY (mj_step disabled; reads a checkpoint; writes nothing but the JSON
next to this file). Is a small-slack target for the old (throat) loop M08-throat -> M07-throat geometrically sensible?
  1. hole entries / directions, the chord between the two entries
  2. the old loop's present shape: every point's distance along / off the chord, and frame contacts of its pieces
  3. the frame between the two entries: rays along the chord and offset outward (is the chord itself free, or must
     the string go round the frame?) -> the minimal routing length and the bulge it implies
    .venv\Scripts\python.exe six_mains\diagnostics\next_hole_first\old_loop_geometry.py [--ck nhf_transfer/after_T06]
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
import m07_feasibility as F  # noqa: E402,F401  (disables mj_step)
import nhf_test as N  # noqa: E402
from loop_access import load  # noqa: E402

ck = "nhf_transfer/after_T06"
for i, a in enumerate(sys.argv):
    if a == "--ck":
        ck = sys.argv[i + 1]
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / f"{ck}.pkl")
S = run.S
m, d = S.model, S.data
mujoco.mj_forward(m, d)
out = {"checkpoint": ck, "metrics": run.rl_metrics()}
hf, hn = run._rl_h("M08-throat"), run._rl_h("M07-throat")
ef, en = hf["entry"], hn["entry"]
u = (ef - en) / np.linalg.norm(ef - en)
outw = -(hf["dir"] + hn["dir"]) / 2                 # holes' "dir" points into the frame (entry -> exit)
outw = outw - (outw @ u) * u
outw /= np.linalg.norm(outw)
side = np.cross(u, outw)
out["holes"] = {k: {kk: np.round(np.asarray(v) * (1000 if kk != "dir" else 1), 2).tolist() for kk, v in h.items()
                    if kk in ("entry", "exit", "dir")} for k, h in (("M08-throat", hf), ("M07-throat", hn))}
out["chord_mm"] = round(float(np.linalg.norm(ef - en)) * 1000, 2)
out["frame_out_dir"] = np.round(outw, 3).tolist()

pts, aA = run._rl_arcs()
lo, hi = sorted((run.at_hole_from_A("M08-throat"), run.at_hole_from_A("M07-throat")))
sel = (aA > lo - 0.02) & (aA < hi + 0.02)
prof = []
for p, a in zip(pts[sel], aA[sel]):
    r = p - en
    prof.append({"arc_from_M07thr_mm": round((a - run.at_hole_from_A("M07-throat")) * 1000, 1),
                 "along_mm": round(float(r @ u) * 1000, 1), "out_mm": round(float(r @ outw) * 1000, 1),
                 "side_mm": round(float(r @ side) * 1000, 1)})
out["old_loop_profile"] = prof[::2]

# frame contacts of the old loop's pieces
sg = {m.geom(f"string_g{i}").id: i for i in range(S.n)}
cont = []
for c in d.contact[:d.ncon]:
    for g1, g2 in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
        if g1 in sg:
            i = sg[g1]
            a_i = 3.3 - 0.005 * i
            if lo - 0.02 < a_i < hi + 0.02 and g2 not in sg:
                cont.append({"arc_from_M07thr_mm": round((a_i - run.at_hole_from_A("M07-throat")) * 1000),
                             "with": m.body(m.geom_bodyid[g2]).name + "/" + (m.geom(g2).name or str(g2)),
                             "dist_mm": round(c.dist * 1000, 3)})
out["old_loop_frame_contacts"] = cont

# rays along the chord at increasing outward offsets: where is the frame?
robot = set(S.robot)
rays = []
gid = np.array([-1], dtype=np.int32)
for off in (0.0, 0.001, 0.002, 0.003, 0.004, 0.006, 0.008, 0.010):
    p0 = en + outw * off
    hit = mujoco.mj_ray(m, d, p0 + u * 1e-4, u, None, 1, -1, gid)
    name = m.body(m.geom_bodyid[gid[0]]).name + "/" + (m.geom(gid[0]).name or str(gid[0])) if gid[0] >= 0 else None
    rays.append({"offset_out_mm": off * 1000, "hit_at_mm": round(hit * 1000, 2) if hit >= 0 else None, "geom": name,
                 "chord_blocked": bool(0 <= hit < np.linalg.norm(ef - en) - 1e-4)})
out["rays_along_chord"] = rays
# rays from points on the chord outward / inward (frame surface height above the chord)
surf = []
for t in np.linspace(0.1, 0.9, 9):
    p = en + (ef - en) * t
    row = {"t": round(float(t), 2)}
    for nm, dv in (("toward_frame", -outw), ("outward", outw)):
        h = mujoco.mj_ray(m, d, p, dv, None, 1, -1, gid)
        row[nm + "_hit_mm"] = round(h * 1000, 2) if h >= 0 else None
        row[nm + "_geom"] = m.geom(gid[0]).name if gid[0] >= 0 else None
    surf.append(row)
out["frame_surface_along_chord"] = surf
print(json.dumps(out, indent=1, default=float))
(HERE / "old_loop_geometry.json").write_text(json.dumps(out, indent=1, default=float))
