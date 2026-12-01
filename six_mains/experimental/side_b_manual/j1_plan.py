r"""j1_plan.py - PLANNER ONLY: clamp B (open) raised around end B in M09 at side_b_manual/after_I1: for jaw-centre
spots 4..20 mm inside M09-head's inner end: the string's offset from the jaw centre (sideways, height), the centring
shift move_clamp would apply, and the open jaws' clearance to the string / racket / clamp A at lift 0."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first"):
    sys.path.insert(0, str(p))
import m07_feasibility as F
import m06_test as M6
from loop_access import load
mj = F.mujoco
run = M6.M06Run(str(M6.OUT), str(HERE / "never_written"), "_dry")
load(run, SIX / "checkpoints" / "side_b_manual" / (sys.argv[1] if len(sys.argv) > 1 else "after_I1.pkl"))
S = run.S; m = S.model
d = mj.MjData(m); d.qpos[:] = S.data.qpos; mj.mj_kinematics(m, d)
sc = M6.N.scene_fc
qa = {n: m.jnt_qposadr[m.joint(f"tf7000_clampB_{n}").id] for n in ("rail", "cross", "lift", "jaw0", "jaw1")}
GB = [g for g in range(m.ngeom) if "clampB" in m.body(m.geom_bodyid[g]).name and (m.geom_contype[g] | m.geom_conaffinity[g])]
GA = [g for g in range(m.ngeom) if "clampA" in m.body(m.geom_bodyid[g]).name and (m.geom_contype[g] | m.geom_conaffinity[g])]
RAC = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("racket_col") and (m.geom_contype[g] | m.geom_conaffinity[g])]
STR = sorted(S.string_geoms)
ft = np.zeros(6)
def dist(A, B, dmax=0.03):
    best, who = dmax, None
    for a in A:
        for b in B:
            if np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > best: continue
            v = mj.mj_geomDistance(m, d, a, b, best, ft)
            if v < best: best, who = v, (m.geom(a).name, m.geom(b).name)
    return round(best * 1000, 2), who
JB = [m.body(f"tf7000_clampB_jaw{k}").id for k in (0, 1)]
pts = S.string_points("A")
h9 = run._rl_h("M09-head")
E, u = np.asarray(h9["entry"]), np.asarray(h9["dir"])
out = {"depth_mm": round(float((pts[0] - E) @ u) * 1000, 2), "rows": []}
jx = m.joint("tf7000_clampB_cross")
for w in np.arange(0.004, 0.0205, 0.002):
    x, y = sc._clamp_spot("M09-head", w)
    d.qpos[qa["rail"]], d.qpos[qa["cross"]], d.qpos[qa["lift"]] = x, y, 0.0
    d.qpos[qa["jaw0"]] = d.qpos[qa["jaw1"]] = 0.0
    mj.mj_kinematics(m, d)
    jc = (d.xpos[JB[0]] + d.xpos[JB[1]]) / 2
    i = int(np.argmin(np.linalg.norm(pts[:, :2] - jc[:2], axis=1)))
    near = pts[i]
    axis = d.xmat[m.jnt_bodyid[jx.id]].reshape(3, 3) @ m.jnt_axis[jx.id]
    shift = float((near - jc)[:2] @ axis[:2])
    row = {"from_wall_mm": round(w * 1000), "string_piece": i, "string_minus_jaw_centre_mm": np.round((near - jc) * 1000, 2).tolist(),
           "centre_shift_mm": round(shift * 1000, 2), "uncentred": {"B_string": dist(GB, STR)}}
    d.qpos[qa["cross"]] = y + shift; mj.mj_kinematics(m, d)
    row["centred"] = {"B_string": dist(GB, STR), "B_racket": dist(GB, RAC), "B_clampA": dist(GB, GA)}
    out["rows"].append(row)
    print(json.dumps(row, default=str))
(HERE / "j1_plan.json").write_text(json.dumps(out, indent=1, default=str))
