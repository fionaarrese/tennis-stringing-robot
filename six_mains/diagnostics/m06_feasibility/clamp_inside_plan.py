r"""clamp_inside_plan.py - PLANNER ONLY. Clamp A INSIDE the bed as close to M05-throat as it fits (user, 2026-11-25):
jaw centre d mm inside the channel's inner end on M05's line, swivel turned onto the line, lift 0 (string plane),
jaws open / closed; clearance (real geometry: tower, head, jaws) to the racket, clamp B, the Panda at the stroke-end
pose. Insertion needed for a hold = channel 12.7 + d + jaw half-length 3 (+ the validated >= 9 mm beyond the jaws
for the later regrasp)."""
import json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
for p in (HERE.parents[1], HERE.parent / "m07_feasibility", HERE.parent / "next_hole_first"):
    sys.path.insert(0, str(p))
import m07_feasibility as F
from m07_feasibility import CLOSED_PLAN, OPEN, pdist, p_clamp_geoms, robot_geoms
import m06_test as M6
from loop_access import load
mj = F.mujoco
run = M6.M06Run(str(M6.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / "m06" / "after_G5a.pkl")
S, P = run.S, run.P
m, cd = P.model, P.cdata
h5 = run._rl_h("M05-throat")
X5, din = np.asarray(h5["exit"]), np.asarray(h5["dir"])      # inner end, inward
qa = {n: m.jnt_qposadr[m.joint(f"tf7000_clampA_{n}").id] for n in ("rail", "cross", "lift", "swivel", "jaw0", "jaw1")}
JG = [m.geom(f"tf7000_clampA_jaw{k}").id for k in (0, 1)]
RAC = [g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col") and (m.geom_contype[g] | m.geom_conaffinity[g])]
CA = [g for g in p_clamp_geoms(P, "A") if any(k in (m.geom(g).name or "") for k in ("tower", "head", "jaw"))]
CB, ROB = p_clamp_geoms(P, "B"), robot_geoms(P)
t0 = P.template.copy()
m.geom_pos[P.caps] = [0, 0, -5.0]


def setA(r, c, sw, jaw):
    P.template[:] = t0
    P.template[qa["rail"]], P.template[qa["cross"]], P.template[qa["lift"]], P.template[qa["swivel"]] = r, c, 0.0, sw
    P.template[qa["jaw0"]] = P.template[qa["jaw1"]] = jaw


def fwd():
    cd.qpos[:] = P.template
    cd.qpos[P.arm.qadr] = S.q_cmd
    mj.mj_forward(m, cd)
    return (cd.geom_xpos[JG[0]] + cd.geom_xpos[JG[1]]) / 2, cd.geom_xmat[JG[0]].reshape(3, 3)[:, 0].copy()


r0, c0 = float(t0[qa["rail"]]), float(t0[qa["cross"]])
setA(r0, c0, 0.0, 0.0); J0, ax0 = fwd()
setA(r0 + 0.01, c0, 0.0, 0.0); Jr, _ = fwd()
setA(r0, c0 + 0.01, 0.0, 0.0); Jc, _ = fwd()
setA(r0, c0, math.pi / 2, 0.0); _, ax90 = fwd()
A = np.column_stack([((Jr - J0) / 0.01)[:2], ((Jc - J0) / 0.01)[:2]])
sgn = 1.0 if (ax0[0] * ax90[1] - ax0[1] * ax90[0]) > 0 else -1.0
rows = []
# the Panda at the deepest single-push pose: pad 6-7 mm out of the entry on the G5 line
gl = run.notes["g5_line"]; u, rot = np.asarray(gl["u"]), np.asarray(gl["rot"])
qend, pe, ae = P.arm.solve(S.q_cmd, np.asarray(h5["entry"]) + u * 0.007, rot, iters=300)
for d in (0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.010, 0.011):
    p = X5 + din * d
    for sw_off in (0.0, math.radians(8), math.radians(-8)):
        dd = np.linalg.solve(A, (p - J0)[:2])
        a = math.atan2(ax0[0] * din[1] - ax0[1] * din[0], ax0 @ din)
        sw = ((a * sgn) + math.pi / 2) % math.pi - math.pi / 2 + sw_off
        row = {"jaw_centre_inside_inner_end_mm": round(d * 1000), "swivel_off_line_deg": round(math.degrees(sw_off))}
        for jn, jv in (("open", 0.0), ("closed", 0.0015)):
            setA(r0 + dd[0], c0 + dd[1], sw, jv)
            row[jn] = {"racket_mm": pdist(P, S.q_cmd, CLOSED_PLAN, CA, RAC)[0], "racket_part": pdist(P, S.q_cmd, CLOSED_PLAN, CA, RAC)[1],
                       "clamp_B_mm": pdist(P, S.q_cmd, CLOSED_PLAN, CA, CB)[0],
                       "panda_at_stroke_end_mm": pdist(P, qend, CLOSED_PLAN, ROB, CA)[0]}
        row["insertion_needed_to_fill_jaws_mm"] = round(12.7 + d * 1000 + 3.0, 1)
        row["insertion_needed_with_9mm_beyond_mm"] = round(12.7 + d * 1000 + 3.0 + 9.0, 1)
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
P.template[:] = t0
(HERE / "clamp_inside_plan.json").write_text(json.dumps(rows, indent=1, default=str))
