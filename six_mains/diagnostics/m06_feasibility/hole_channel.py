r"""hole_channel.py - PLANNER ONLY. Throat-hole channels in the PHYSICS model (collision geoms only, rays from the hole axis).
Supersedes the M05_channel block of natural_loop_study.json (that one also hit the visual mesh and mixed units)."""
import sys, json, math
from pathlib import Path
HERE = Path(r"C:\Users\farre\tennis-stringing-robot\six_mains\diagnostics\m06_feasibility")
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent / "m07_feasibility")); sys.path.insert(0, str(HERE.parent / "next_hole_first"))
import m07_feasibility as F
import numpy as np
import nhf_test as N
from loop_access import load
mj = F.mujoco
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / "nhf_takeup/after_M07_partially_seated.pkl")
m, d = run.S.model, run.S.data          # the PHYSICS model: what the string actually collides with
mj.mj_forward(m, d)
col = [g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col") and (m.geom_contype[g] | m.geom_conaffinity[g])]
print("visual geom collides?", [(m.geom(g).name, int(m.geom_contype[g]), int(m.geom_conaffinity[g]), int(m.geom_group[g])) for g in range(m.ngeom) if "visual" in m.geom(g).name][:3])
# string geom radius and margin
sg = [g for g in range(m.ngeom) if m.geom_bodyid[g] > 0 and "seg" in m.body(m.geom_bodyid[g]).name.lower()][:1]
for g in sg: print("string geom", m.geom(g).name, m.geom_size[g], "margin", m.geom_margin[g])
probe = None
for name in ("M05-throat", "M06-throat", "M07-throat"):
    h = run._rl_h(name); e = np.asarray(h["entry"]); dv = np.asarray(h["dir"]); L = float(np.linalg.norm(np.asarray(h["exit"]) - e))
    side = np.cross(dv, [0, 0, 1.0]); side /= np.linalg.norm(side)
    def ray(p, v):
        best = None
        for g in col:
            # distance along v to geom g: bisection on mj_geomDistance would be slow; use mj_ray restricted by group trick
            pass
        return best
    # restrict mj_ray to collision geoms: temporarily put all non-collision geoms in group 5 and exclude it
    grp = m.geom_group.copy()
    for g in range(m.ngeom):
        if not (m.geom_contype[g] | m.geom_conaffinity[g]): m.geom_group[g] = 5
    mask = np.array([1, 1, 1, 1, 1, 0], dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    rows = []
    for s in np.linspace(0.0005, L - 0.0005, 7):
        p = e + dv * s
        r = {"depth_mm": round(s * 1000, 1)}
        for k, v in (("+side", side), ("-side", -side), ("up", np.array([0, 0, 1.0])), ("down", np.array([0, 0, -1.0]))):
            dist = mj.mj_ray(m, d, p, v, mask, 1, -1, gid)
            r[k] = round(dist * 1000, 2) if 0 <= dist < 0.05 else None
            r[k + "_g"] = m.geom(int(gid[0])).name[-14:] if 0 <= dist < 0.05 else None
        rows.append(r)
    m.geom_group[:] = grp
    ws = [r["+side"] + r["-side"] for r in rows if r["+side"] and r["-side"]]
    wz = [r["up"] + r["down"] for r in rows if r["up"] and r["down"]]
    print(name, "L", round(L * 1000, 1), "width in-plane min", min(ws) if ws else None, "height min", min(wz) if wz else None)
    for r in rows: print("  ", r)
