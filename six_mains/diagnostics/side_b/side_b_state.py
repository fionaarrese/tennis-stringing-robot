r"""side_b_state.py - PLANNER ONLY (no mj_step). Side-B start state from a validated checkpoint: which ends are held,
clamp A / B joints and what they squeeze, end B (piece string_0) position, floor contact, reach from the Panda base,
string arc lengths from end B to every hole, and the string available on side B.
    .venv\Scripts\python.exe six_mains\diagnostics\side_b\side_b_state.py m06 after_G3.pkl
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
for p in (SIX, SIX / "diagnostics" / "m07_feasibility", SIX / "diagnostics" / "next_hole_first"):
    sys.path.insert(0, str(p))
import m07_feasibility as F  # noqa  (mj_step disabled)
import m06_test as M6
from loop_access import load
mj = F.mujoco
ckd, ck = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("m06", "after_G3.pkl")
run = M6.M06Run(str(M6.OUT), str(HERE / "never_written"), "_dry")
load(run, SIX / "checkpoints" / ckd / ck)
S = run.S
m, d = S.model, S.data
mj.mj_forward(m, d)
pts = S.string_points("A")                 # from end A ... end B? (check)
tipA, tipB = d.site_xpos[S.tip_site].copy(), d.site_xpos[S.tail_site].copy()
cl = {}
for k in "AB":
    cl[k] = {n: round(float(d.qpos[m.jnt_qposadr[m.joint(f"tf7000_clamp{k}_{n}").id]]), 4)
             for n in ("rail", "cross", "lift", "swivel", "jaw0", "jaw1")}
    cl[k]["closed_flag"] = bool(S.closed[k])
    try:
        cl[k]["hold"] = run.clamp_hold(k)
    except Exception as e:
        cl[k]["hold"] = f"n/a {e}"[:80]
holes = ["M05-throat", "M05-head", "M06-head", "M06-throat", "M07-head", "M07-throat", "M08-throat", "M08-head",
         "M09-head", "M09-throat", "M10-throat", "M10-head", "M11-head", "M11-throat"]
arcA = {}
for h in holes:
    try:
        arcA[h] = round(run.at_hole_from_A(h) * 1000, 1)
    except Exception as e:
        arcA[h] = None
L = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
floor = m.geom("floor").id
f_cont = [(m.geom(c.geom1).name if c.geom1 != floor else m.geom(c.geom2).name) for c in d.contact[:d.ncon]
          if floor in (c.geom1, c.geom2)]
base = np.array([*M6.N.scene_fc.ROBOT_BASE, d.xpos[m.body("link0").id][2]])
hw = {h: np.round(np.asarray(run._rl_h(h)["entry"]), 4).tolist() for h in ("M08-head", "M09-head", "M09-throat", "M10-throat", "M10-head")}
out = {"checkpoint": f"{ckd}/{ck}", "t": round(d.time, 2), "panda_holding": bool(run._holding()), "fingers_N": S.finger_string_contacts(),
       "clamps": cl, "string_length_m": round(L, 3), "end_A_xyz": np.round(tipA, 4).tolist(), "end_B_xyz": np.round(tipB, 4).tolist(),
       "end_B_minus_M08_head_entry_mm": np.round((tipB - np.asarray(run._rl_h("M08-head")["entry"])) * 1000, 1).tolist(),
       "end_B_horizontal_dist_from_robot_base_m": round(float(np.linalg.norm(tipB[:2] - base[:2])), 3),
       "end_B_height_above_robot_base_m": round(float(tipB[2] - base[2]), 3),
       "string_pieces_on_floor": len(f_cont), "string_pieces_on_floor_sample": f_cont[:5],
       "arc_from_end_A_mm": arcA, "hole_entries_world": hw,
       "string_from_M08_head_to_end_B_mm": None if arcA["M08-head"] is None else round(L * 1000 - arcA["M08-head"], 1)}
nb = 40
seg = pts[-nb:] if np.linalg.norm(pts[-1] - tipB) < np.linalg.norm(pts[0] - tipB) else pts[:nb][::-1]
out["end_B_last_200mm_every_25mm"] = [np.round(p, 3).tolist() for p in seg[::-5]]
print(json.dumps(out, indent=1, default=str))
(HERE / f"side_b_state_{ckd}_{Path(ck).stem}.json").write_text(json.dumps(out, indent=1, default=str))
