r"""natural_loop_study.py - PLANNER ONLY (mj_step disabled; reads a checkpoint; writes natural_loop_study.json here).
Can M06 be done with the residual M08-throat -> M07-throat loop left in its natural (in-plane) position?
Separates the 10 mm planning margin (V.PATH_MARGIN) from real geometry: every number is the distance between the
Panda's real collision geometry (hand, both fingers, links) and the string's planner capsules (radius printed below),
so 0 mm = touching. Solids (racket, TF7000, clamps, floor) must be collision-free as always.
  A  G4: grasp the pushed-out end outside M06-throat. Sweep: distance out of the hole, pad misalignment (yaw / pitch
     of the hand's string axis vs the hole axis), roll about the string, fingertip depth (string nearer the tips).
     For the best poses: the 40 mm approach, the finger closing, and 30 mm pull-away paths.
  B  M05-throat: the real channel in the collision model (ray casts), the straight-pass angle, and the hand poses for
     a 10-15 deg angled entry (in-plane yaw toward the centre, with and without a small pitch).
    .venv\Scripts\python.exe six_mains\diagnostics\m06_feasibility\natural_loop_study.py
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
from m07_feasibility import CLOSED_PLAN, OPEN, place_segments, unit  # noqa: E402
import nhf_test as N  # noqa: E402
import reserve_loop as RL  # noqa: E402
from nhf_test import V  # noqa: E402
from loop_access import load  # noqa: E402

mujoco = F.mujoco
T0 = time.time()
ck = "nhf_takeup/after_M07_partially_seated"
run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / f"{ck}.pkl")
S, P = run.S, run.P
S.active = "A"
m, cd = P.model, P.cdata
pts, aA = run._rl_arcs()
lo, hi = sorted((run.at_hole_from_A("M08-throat"), run.at_hole_from_A("M07-throat")))
q0 = S.q_cmd.copy()
ROB = [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
CAP_R = float(m.geom_size[P.caps[0]][0])
R = {"checkpoint": ck, "planner_capsule_radius_mm": round(CAP_R * 1000, 3), "path_margin_mm": V.PATH_MARGIN * 1000,
     "old_loop_mm": run.rl_metrics()["old_loop_mm"]}
print("capsule radius", CAP_R, "old loop", R["old_loop_mm"], flush=True)

# string capsules: label each by old loop / other
arcs = run._rl_place(lambda s_: False)
CAPS = [int(c) for c in P.caps[:P.strings_on]]
IS_OLD = np.array([lo - 0.003 <= a <= hi + 0.003 for a in arcs])
CAP_POS = m.geom_pos[CAPS].copy()
CAP_QUAT = m.geom_quat[CAPS].copy()


def strings_off():
    m.geom_pos[P.caps] = [0, 0, -5.0]


def strings_on():
    m.geom_pos[CAPS] = CAP_POS
    m.geom_quat[CAPS] = CAP_QUAT


def gaps(q, finger, skip_near=None, skip_r=0.0):
    """(gap to old loop, gap to other string) in m, robot real geometry; capsules within skip_r of skip_near ignored."""
    strings_on()
    cd.qpos[:] = P.template
    cd.qpos[P.arm.qadr] = q
    cd.qpos[P.arm.fadr] = finger
    mujoco.mj_kinematics(m, cd)
    best = [0.05, 0.05]
    who = [None, None]
    ft = np.zeros(6)
    for j, b in enumerate(CAPS):
        if skip_near is not None and np.linalg.norm(CAP_POS[j] - skip_near) < skip_r:
            continue
        k = 0 if IS_OLD[j] else 1
        for a in ROB:
            if np.linalg.norm(cd.geom_xpos[a] - cd.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > best[k]:
                continue
            d = mujoco.mj_geomDistance(m, cd, a, b, best[k], ft)
            if d < best[k]:
                best[k], who[k] = d, m.body(m.geom_bodyid[a]).name
    strings_off()
    return best, who


def solid_hit(q, finger):
    strings_off()
    try:
        return P.collision(q, finger)
    except mujoco.FatalError as e:
        return f"overflow {e}"


def ik(p, rot, seeds):
    for seed in seeds:
        q, pe, ae = P.arm.solve(seed, p, rot, iters=300)
        if P.arm.good(pe, ae):
            return q
    return None


def rot_dir(t, yaw, pitch):
    """t turned yaw deg about world z, then pitch deg up about the horizontal normal."""
    a = math.radians(yaw)
    c, s = math.cos(a), math.sin(a)
    t1 = np.array([c * t[0] - s * t[1], s * t[0] + c * t[1], t[2]])
    side = unit(np.cross(t1, [0, 0, 1.0]))
    b = math.radians(pitch)
    return unit(t1 * math.cos(b) + np.cross(side, t1) * math.sin(b))


def fmt(x):
    return round(float(x) * 1000, 1)


# ================================================================ A: G4
h6 = run._rl_h("M06-throat")
t6 = -np.asarray(h6["dir"])
old_pts = pts[(aA > lo) & (aA < hi)]
R["old_loop_to_M06_axis_mm"] = {s: fmt(np.linalg.norm(old_pts - (h6["entry"] + t6 * s / 1000), axis=1).min())
                                for s in (0, 10, 20, 30, 40)}
print("old loop to M06-throat axis", R["old_loop_to_M06_axis_mm"], flush=True)
seeds0 = [q0] + list(P.arm.seeds)[:6]
rows = []
for s in (10, 15, 20, 25, 30, 35, 40, 45):
    g = h6["entry"] + t6 * s / 1000
    for yaw in (-15, 0, 15):
        for pitch in (-15, 0, 15, 30):
            tt = rot_dir(t6, yaw, pitch)
            for roll in RL.RL_ROLLS:
                rot, n = run._rl_rot(tt, roll)
                for dep in (0.0, 0.003):
                    q = ik(g + n * dep, rot, seeds0)
                    if q is None:
                        continue
                    if solid_hit(q, OPEN):
                        continue
                    (go, gx), who = gaps(q, OPEN)
                    rows.append({"out_mm": s, "yaw": yaw, "pitch": pitch, "roll": roll, "depth_mm": dep * 1000,
                                 "old_mm": fmt(go), "other_mm": fmt(gx), "old_body": who[0], "other_body": who[1],
                                 "q": q.tolist(), "n": n.tolist(), "rot": rot.tolist(), "g": (g + n * dep).tolist()})
    print(f"G4 {s} mm out: {sum(r['out_mm'] == s for r in rows)} collision-free poses, best old-loop gap "
          f"{max([r['old_mm'] for r in rows if r['out_mm'] == s], default=None)} mm  t={time.time() - T0:.0f}s", flush=True)

best = {}
for r in rows:
    k = r["out_mm"]
    sc = min(r["old_mm"], r["other_mm"])
    if k not in best or sc > min(best[k]["old_mm"], best[k]["other_mm"]):
        best[k] = r
R["G4_best_pose_per_distance"] = {k: {kk: v for kk, v in r.items() if kk not in ("q", "n", "rot", "g")} for k, r in best.items()}
R["G4_counts"] = {"collision_free_poses": len(rows),
                  "touching_string(<=0mm)": sum(min(r["old_mm"], r["other_mm"]) <= 0 for r in rows),
                  ">=2mm": sum(min(r["old_mm"], r["other_mm"]) >= 2 for r in rows),
                  ">=3mm": sum(min(r["old_mm"], r["other_mm"]) >= 3 for r in rows),
                  ">=5mm": sum(min(r["old_mm"], r["other_mm"]) >= 5 for r in rows),
                  ">=10mm": sum(min(r["old_mm"], r["other_mm"]) >= 10 for r in rows)}
print("G4 counts", R["G4_counts"], flush=True)

# paths for the top poses: approach (40 mm along n), closing, pull-away (30 mm along the tail and along n)
top = sorted(rows, key=lambda r: -min(r["old_mm"], r["other_mm"]))[:12]
paths = []
for r in top:
    q, g, n, rot = np.array(r["q"]), np.array(r["g"]), np.array(r["n"]), np.array(r["rot"])
    out = {k: r[k] for k in ("out_mm", "yaw", "pitch", "roll", "depth_mm", "old_mm", "other_mm")}
    # approach: from 40 mm back along n to the grasp, IK chained backwards from the grasp
    qq, ap, bad = q, [], None
    for d in np.linspace(0, 0.040, 9)[1:]:
        q2 = ik(g + n * d, rot, [qq])
        if q2 is None or np.max(np.abs(q2 - qq)) > 0.3:
            bad = f"IK at {d * 1000:.0f} mm"
            break
        hit = solid_hit(q2, OPEN)
        if hit:
            bad = f"{hit} at {d * 1000:.0f} mm"
            break
        ap.append(min(gaps(q2, OPEN)[0]))
        qq = q2
    out["approach_min_gap_mm"] = bad or fmt(min(ap))
    out["closed_gap_mm"] = fmt(min(gaps(q, CLOSED_PLAN)[0]))
    # pull-away with closed fingers: the string's own 30 mm next to the grip is the grasped part (skipped)
    for name, dvec in (("along_tail", rot[:, 0]), ("along_n", n), ("up", np.array([0, 0, 1.0]))):
        qq, mn, bad = q, [], None
        for d in np.linspace(0, 0.030, 7)[1:]:
            q2 = ik(g + dvec * d, rot, [qq])
            if q2 is None or np.max(np.abs(q2 - qq)) > 0.3:
                bad = f"IK at {d * 1000:.0f} mm"
                break
            hit = solid_hit(q2, CLOSED_PLAN)
            if hit:
                bad = f"{hit} at {d * 1000:.0f} mm"
                break
            mn.append(gaps(q2, CLOSED_PLAN)[0][0])
            qq = q2
        out[f"pull_{name}"] = bad or {"min_old_gap_mm": fmt(min(mn)), "end_old_gap_mm": fmt(mn[-1])}
    paths.append(out)
    print("G4 path", json.dumps(out), flush=True)
R["G4_paths_top12"] = paths

# ================================================================ B: M05-throat
h5 = run._rl_h("M05-throat")
d5 = np.asarray(h5["dir"])                      # into the bed
L5 = float(np.linalg.norm(np.asarray(h5["exit"]) - np.asarray(h5["entry"]))) if "exit" in h5 else 0.0127
strings_off()
cd.qpos[:] = P.template
mujoco.mj_forward(m, cd)
side5 = unit(np.cross(d5, [0, 0, 1.0]))
gid = np.zeros(1, dtype=np.int32)
chan = []
for s in np.linspace(-0.002, L5 + 0.002, 9):
    p0 = np.asarray(h5["entry"]) + d5 * s
    row = {"depth_mm": fmt(s)}
    for name, v in (("+side", side5), ("-side", -side5), ("up", np.array([0, 0, 1.0])), ("down", np.array([0, 0, -1.0]))):
        dist = mujoco.mj_ray(m, cd, p0, v, None, 1, -1, gid)
        row[name] = fmt(dist) if dist >= 0 else None
        row[name + "_geom"] = m.geom(int(gid[0])).name if dist >= 0 else None
    chan.append(row)
R["M05_channel"] = {"length_mm": fmt(L5), "rays_from_axis": chan}
w_side = min(r["+side"] + r["-side"] for r in chan[1:-1] if r["+side"] and r["-side"])
w_up = min(r["up"] + r["down"] for r in chan[1:-1] if r["up"] and r["down"])
dstr = 2 * 0.000625
R["M05_channel"]["min_width_in_plane_mm"] = fmt(w_side)
R["M05_channel"]["min_height_mm"] = fmt(w_up)
R["M05_channel"]["straight_pass_angle_in_plane_deg"] = round(math.degrees(math.atan((w_side - dstr) / L5)), 1)
R["M05_channel"]["straight_pass_angle_vertical_deg"] = round(math.degrees(math.atan((w_up - dstr) / L5)), 1)
for th in (8, 10, 12, 15):
    R["M05_channel"][f"aim_band_at_{th}deg_mm"] = fmt((w_side - dstr) - L5 * math.tan(math.radians(th)))
print("M05 channel", {k: v for k, v in R["M05_channel"].items() if k != "rays_from_axis"}, flush=True)
print(json.dumps(chan), flush=True)

t5 = -d5
g5 = []
for yaw in (8, 10, 12, 15):
    for sgn in (1, -1):
        for pitch in (0, -8, 8):
            u = rot_dir(t5, sgn * yaw, pitch)                 # direction from the hole out along the held string
            for lead in (0.015, 0.020, 0.025):
                gp = np.asarray(h5["entry"]) + u * (0.006 + lead)  # pad lead behind a tip 6 mm short of the hole
                bestp = None
                for roll in RL.RL_ROLLS:
                    rot, n = run._rl_rot(-u, roll)
                    q = ik(gp, rot, seeds0)
                    if q is None or solid_hit(q, CLOSED_PLAN):
                        continue
                    (go, gx), who = gaps(q, CLOSED_PLAN)
                    if bestp is None or min(go, gx) > min(bestp["old_mm"], bestp["other_mm"]) / 1000:
                        bestp = {"roll": roll, "old_mm": fmt(go), "other_mm": fmt(gx), "old_body": who[0], "q": q.tolist()}
                key = f"yaw{sgn * yaw:+d}_pitch{pitch:+d}_lead{round(lead * 1000)}"
                g5.append({"key": key, "yaw": sgn * yaw, "pitch": pitch, "lead_mm": round(lead * 1000),
                           "total_angle_deg": round(math.degrees(math.acos(np.clip(u @ t5, -1, 1))), 1),
                           **({k: v for k, v in bestp.items() if k != "q"} if bestp else {"result": "no collision-free IK"})})
                print("M05", json.dumps(g5[-1]), flush=True)
R["M05_entry_poses"] = g5
R["wall_s"] = round(time.time() - T0)
(HERE / "natural_loop_study.json").write_text(json.dumps(R, indent=1, default=float))
print("wall", R["wall_s"], "s")
