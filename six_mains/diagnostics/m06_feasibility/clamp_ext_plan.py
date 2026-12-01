r"""clamp_ext_plan.py - PLANNER ONLY (mj_step disabled; reads a checkpoint; writes clamp_ext_plan.json here).
External clamp-A handoff at M05-throat (user, 2026-11-24): can the existing TF7000 clamp A hold the string OUTSIDE
M05-throat (between the frame and the Panda's grip, or just behind the grip) while the Panda releases, slides back
and regrasps, so the end is never free? Checked on the latest state (m06_long/after_G5a: the Panda holds end A 6 mm
before M05-throat on the 8 deg entry line, clamp A closed on M06, clamp B on M08):
  1 reach: rail / cross / swivel inside their ranges for a jaw centre on the entry line s mm outside the entry
  2 jaws open and closed at the string plane: clearance to the racket, TF7000 supports, clamp B, robot (at the poses)
  3 the Panda's poses along the line (pad 5-40 mm out, roll 0, closed and normal-open fingers): clearance to clamp A
  4 the stroke cycle: push with clamp A open, clamp A closes, Panda opens (2.12 mm) and slides back, regrasps, clamp A
    opens - the pad range compatible with each clamp spot gives the insertion per stroke
  5 transit: clamp A from M06 (inside the bed) lowered under the frame, out to the spot, raised (Panda holding at the
    pre-pose); and at the end from the spot to its validated 11 mm spot inside M05 (Panda at the last push pose)
Clearance rule used for the clamp: >= 3 mm to the racket, supports, clamp B and the robot (the rule the NHF clamp
spots were chosen by: CLAMP_A_DEPTH 67.5 mm = shallowest spot >= 3 mm from clamp B); string capsules for reference.
    .venv\Scripts\python.exe six_mains\diagnostics\m06_feasibility\clamp_ext_plan.py
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
sys.path.insert(0, str(HERE.parent / "next_hole_first"))
import m07_feasibility as F  # noqa: E402  (disables mj_step)
from m07_feasibility import CLOSED_PLAN, OPEN, unit, pdist, p_clamp_geoms, robot_geoms  # noqa: E402
import m06_test as M6  # noqa: E402
from loop_access import load  # noqa: E402

mj = F.mujoco
T0 = time.time()
CLR = 0.003
ck = ("m06_long", "after_G5a.pkl")
run = M6.M06Run(str(M6.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / ck[0] / ck[1])
S, P = run.S, run.P
m, cd = P.model, P.cdata
gl = run.notes["g5_line"]
u, rot = np.asarray(gl["u"]), np.asarray(gl["rot"])
h5 = run._rl_h("M05-throat")
E5 = np.asarray(h5["entry"])
q_hold = S.q_cmd.copy()
jn = {n: m.joint(f"tf7000_clampA_{n}").id for n in ("rail", "cross", "lift", "swivel", "jaw0", "jaw1")}
qa = {n: m.jnt_qposadr[j] for n, j in jn.items()}
rng = {n: m.jnt_range[j].copy() for n, j in jn.items()}
tmpl0 = P.template.copy()
cur = {n: float(tmpl0[a]) for n, a in qa.items()}
RAC = [g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col") and (m.geom_contype[g] | m.geom_conaffinity[g])]
SUP = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("tf7000") and "clamp" not in m.body(m.geom_bodyid[g]).name
       and (m.geom_contype[g] | m.geom_conaffinity[g]) and not (m.geom(g).name or "").startswith("tf7000_bar")]
CB = p_clamp_geoms(P, "B")
ROB = robot_geoms(P)
JAWG = [m.geom(f"tf7000_clampA_jaw{k}").id for k in (0, 1)]


def setA(rail, cross, lift, sw, jaw):
    P.template[qa["rail"]], P.template[qa["cross"]], P.template[qa["lift"]] = rail, cross, lift
    P.template[qa["swivel"]] = sw
    P.template[qa["jaw0"]] = P.template[qa["jaw1"]] = jaw


def fwd(q=None, finger=CLOSED_PLAN):
    cd.qpos[:] = P.template
    cd.qpos[P.arm.qadr] = q_hold if q is None else q
    cd.qpos[P.arm.fadr] = finger
    mj.mj_forward(m, cd)


def jaw_centre():
    return (cd.geom_xpos[JAWG[0]] + cd.geom_xpos[JAWG[1]]) / 2


def jaw_axis():
    return cd.geom_xmat[JAWG[0]].reshape(3, 3)[:, 0].copy()   # jaw box x = along the string (a copy: xmat is live)


def dist(group_a, group_b, q=None, finger=CLOSED_PLAN):
    return pdist(P, q_hold if q is None else q, finger, group_a, group_b)[0]   # mm (pdist sets the arm itself)


m.geom_pos[P.caps] = [0, 0, -5.0]                         # string capsules away: solids only here
# linear map rail/cross -> jaw centre (finite differences), swivel -> jaw axis
setA(cur["rail"], cur["cross"], 0.0, 0.0, 0.0)
fwd()
J0 = jaw_centre()
setA(cur["rail"] + 0.01, cur["cross"], 0.0, 0.0, 0.0); fwd(); Jr = (jaw_centre() - J0) / 0.01
setA(cur["rail"], cur["cross"] + 0.01, 0.0, 0.0, 0.0); fwd(); Jc = (jaw_centre() - J0) / 0.01
setA(cur["rail"], cur["cross"], 0.0, 0.0, 0.0); fwd(); ax0 = jaw_axis()
setA(cur["rail"], cur["cross"], 0.0, math.pi / 2, 0.0); fwd(); ax90 = jaw_axis()
A = np.column_stack([Jr[:2], Jc[:2]])
R = {"checkpoint": "/".join(ck), "clamp_A_now": {k: round(v, 4) for k, v in cur.items()},
     "ranges": {k: [round(float(x), 4) for x in v] for k, v in rng.items()},
     "jaw_centre_at_lift0_z_minus_entry_mm": round(float((J0[2] - E5[2]) * 1000), 2), "spots": []}
print("jaw z - entry z (mm):", R["jaw_centre_at_lift0_z_minus_entry_mm"], "rail axis", np.round(Jr, 3), "cross axis", np.round(Jc, 3), flush=True)


def solve_spot(p):
    d = np.linalg.solve(A, (p - J0)[:2])
    rail, cross = cur["rail"] + d[0], cur["cross"] + d[1]
    # swivel: turn the jaw axis (swivel 0: ax0; + turns toward ax90) onto the entry line u (a line: mod 180 deg)
    a = math.atan2(ax0[0] * u[1] - ax0[1] * u[0], ax0 @ u)
    sgn = 1.0 if (ax0[0] * ax90[1] - ax0[1] * ax90[0]) > 0 else -1.0
    sw = ((a * sgn) + math.pi / 2) % math.pi - math.pi / 2
    return rail, cross, sw


# Panda poses along the line (pad s out), chained IK from the hold pose
poses = {}
qq = q_hold
pad0 = float((P.arm.fk(q_hold)[0] - E5) @ u)
for s_pad in sorted(set([round(x, 3) for x in np.arange(0.005, 0.0405, 0.001)]), key=lambda x: abs(x - pad0)):
    pass
order = np.arange(round(pad0, 3), 0.0045, -0.001).tolist() + np.arange(round(pad0, 3) + 0.001, 0.0405, 0.001).tolist()
last = {}
for s_pad in order:
    seed = last.get("down" if s_pad <= pad0 else "up", q_hold)
    q, pe, ae = P.arm.solve(seed, E5 + u * s_pad, rot, iters=300)
    if not P.arm.good(pe, ae) or np.max(np.abs(q - seed)) > 0.3:
        continue
    setA(cur["rail"], cur["cross"], cur["lift"], cur["swivel"], cur["jaw0"])
    hit_c = P.collision(q, CLOSED_PLAN)
    hit_o = P.collision(q, OPEN)
    poses[round(s_pad * 1000)] = {"q": q, "solid_closed": hit_c, "solid_open": hit_o}
    last["down" if s_pad <= pad0 else "up"] = q
R["panda_line_poses_mm"] = {k: ("ok" if v["solid_closed"] is None else v["solid_closed"]) for k, v in sorted(poses.items())}
print("Panda poses along the line (clamp A where it is now):",
      {k: ("ok" if v["solid_closed"] is None and v["solid_open"] is None else "X") for k, v in sorted(poses.items())}, flush=True)

lift_dn = F.scene_fc.LIFT_DOWN
CA_ALL = p_clamp_geoms(P, "A")
CA = [g for g in CA_ALL if any(k in (m.geom(g).name or "") for k in ("tower", "head", "jaw"))]   # the parts that rise
print("clamp A geoms checked:", [m.geom(g).name for g in CA], "supports:", len(SUP), flush=True)
for s_j in (0.003, 0.004, 0.005, 0.006, 0.008, 0.010, 0.012, 0.015, 0.020, 0.025, 0.030):
    p = E5 + u * s_j
    rail, cross, sw = solve_spot(p)
    row = {"jaw_centre_out_mm": round(s_j * 1000), "rail": round(rail, 4), "cross": round(cross, 4), "swivel_deg": round(math.degrees(sw), 1)}
    inr = rng["rail"][0] <= rail <= rng["rail"][1] and rng["cross"][0] <= cross <= rng["cross"][1]
    row["in_range"] = bool(inr)
    if not inr:
        R["spots"].append(row); print(json.dumps(row), flush=True); continue
    res = {}
    for jname, jv in (("open", 0.0), ("closed", 0.0015)):
        setA(rail, cross, 0.0, sw, jv)
        fwd()
        res[jname] = {"jaw_centre_err_mm": round(float(np.linalg.norm(jaw_centre() - p)) * 1000, 2),
                      "racket_mm": dist(CA, RAC), "supports_mm": dist(CA, SUP), "clamp_B_mm": dist(CA, CB)}
    row.update(res)
    # Panda compatibility along the line, with the clamp open and closed
    comp = {}
    for jname, jv in (("open", 0.0), ("closed", 0.0015)):
        setA(rail, cross, 0.0, sw, jv)
        ok_c, ok_o = [], []
        for k, v in sorted(poses.items()):
            if v["solid_closed"] is not None:
                continue
            dc = dist(ROB, CA, v["q"], CLOSED_PLAN)
            do = dist(ROB, CA, v["q"], OPEN) if v["solid_open"] is None else -1.0
            if dc >= CLR * 1000:
                ok_c.append(k)
            if do >= CLR * 1000:
                ok_o.append(k)
        comp[jname] = {"pad_ok_closed_fingers_mm": ok_c, "pad_ok_open_fingers_mm": ok_o}
    row["panda_vs_clamp"] = {k: {kk: (f"{min(vv)}..{max(vv)} ({len(vv)})" if vv else "none") for kk, vv in v.items()}
                             for k, v in comp.items()}
    # stroke cycle: push (clamp open, fingers closed) from pad_a to pad_b; at pad_b clamp closes (fingers closed ok),
    # fingers open ok, slide back open to pad_a (open fingers ok with clamp closed), regrasp (closed ok, clamp closed)
    side = "between hole and pad" if True else ""
    best = None
    pc_open = set(comp["open"]["pad_ok_closed_fingers_mm"])
    pc_cl = set(comp["closed"]["pad_ok_closed_fingers_mm"])
    po_cl = set(comp["closed"]["pad_ok_open_fingers_mm"])
    keys = sorted(poses)
    for a in keys:
        for b in keys:
            if b >= a:
                continue
            seg = [k for k in keys if b <= k <= a]
            if len(seg) != a - b + 1:
                continue
            if all(k in pc_open for k in seg) and b in pc_cl and b in po_cl and all(k in po_cl for k in seg) and a in pc_cl:
                ins = a - b
                gap = (s_j * 1000 < b) or (s_j * 1000 > a)
                if gap and (best is None or ins > best[0]):
                    best = (ins, a, b)
    row["stroke_cycle"] = None if best is None else {"insertion_per_stroke_mm": best[0], "pad_from_to_mm": [best[1], best[2]],
                                                     "clamp_side": "between the hole and the pad" if s_j * 1000 < best[2] else "behind the grip"}
    # transit: lowered under the frame from where clamp A is now to the spot, then raised
    path = ([("lower", cur["rail"], cur["cross"], lift_dn * k / 4, cur["swivel"]) for k in range(5)] +
            [("across", cur["rail"], cur["cross"] + (cross - cur["cross"]) * k / 10, lift_dn, cur["swivel"]) for k in range(1, 11)] +
            [("along", cur["rail"] + (rail - cur["rail"]) * k / 16, cross, lift_dn, cur["swivel"] + (sw - cur["swivel"]) * k / 16) for k in range(1, 17)] +
            [("raise", rail, cross, lift_dn * (1 - k / 6), sw) for k in range(1, 7)])
    tr = []
    for ph, rr, cc, ll, ss in path:
        setA(rr, cc, ll, ss, 0.0)
        tr.append((ph, dist(CA, RAC), dist(CA, SUP), dist(CA, CB), dist(ROB, CA)))
    row["transit_in_min_mm"] = {"racket": min(x[1] for x in tr), "supports": min(x[2] for x in tr),
                                "clamp_B": min(x[3] for x in tr), "robot_at_hold_pose": min(x[4] for x in tr),
                                "worst_racket_phase": min(tr, key=lambda x: x[1])[0]}
    R["spots"].append(row)
    print(json.dumps(row, default=float), f"t={time.time() - T0:.0f}s", flush=True)

# final: from the best spot to the validated inside spot (11 mm inside M05-throat's inner end), Panda at its last pose
P.template[:] = tmpl0
(HERE / "clamp_ext_plan.json").write_text(json.dumps(R, indent=1, default=float))
print("wall", round(time.time() - T0))

# which parts touch (diagnostic): clamp part vs racket piece at the string plane, and the room above / below
diag = {}
for s_j in (0.003, 0.006, 0.010, 0.015, 0.025):
    p = E5 + u * s_j
    rail, cross, sw = solve_spot(p)
    setA(rail, cross, 0.0, sw, 0.0)
    rows = {}
    for g in CA:
        d_, who = pdist(P, q_hold, CLOSED_PLAN, [g], RAC)
        rows[m.geom(g).name.replace("tf7000_clampA_", "")] = [d_, None if who is None else who[1]]
    # where is that racket piece? its z-extent relative to the string plane
    diag[round(s_j * 1000)] = rows
    print("diag", round(s_j * 1000), json.dumps(rows), flush=True)
fwd()
zs = {}
for g in RAC:
    nm = m.geom(g).name
    if any(nm == v[1] for rows in diag.values() for v in rows.values()):
        zs[nm] = round(float((cd.geom_xpos[g][2] - E5[2]) * 1000), 1), np.round((cd.geom_xpos[g] - E5) * 1000, 1).tolist(), \
            np.round(m.geom_size[g] * 1000, 1).tolist(), int(m.geom_type[g])
print("racket pieces touched (centre z rel. string plane mm, centre rel. M05 entry, size, type):", json.dumps(zs))
R["diagnostic_parts"] = diag
P.template[:] = tmpl0
(HERE / "clamp_ext_plan.json").write_text(json.dumps(R, indent=1, default=float))
