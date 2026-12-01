r"""
m06_feasibility.py - PLANNER ONLY (mj_step disabled in this process; reads
checkpoints/nhf_takeup/after_M07_partially_seated.pkl; writes only m06_feasibility.json next to this file).
Main M06 (head -> throat) with the same next-hole-first, single-moving-reserve-loop strategy (2026-11-23).

State: end A is in M06, clamp A closed on it 67.5 mm inside M06-head (tip ~12 mm beyond the jaws); clamp B on M08
(division); the head loop M07-head -> M06-head (741.7 mm) is the reserve; the residual M08-M07 throat loop (71.7 mm)
stands in the string plane beside M06-throat.

Sequence checked (validated primitive in brackets):
  G1 grasp end A in the bed beyond clamp A's jaws on M06, clamp A closed                     [A12 = M1]
  G2 clamp A opens (the Panda holds); pull across M06 to 4 mm from M06-throat's inner end    [A13 = M3]
  G3 push the end out of M06-throat (regrasps; clamp A closes on M06 at every release)        [A14 = M4]
  G4 grasp the end OUTSIDE M06-throat and draw the tail out (M5 / Q2 / P4, A8 diagonal pull)  -> m06_exit_grasp.py
  G5 carry the end round to M05-throat and push it in (along the axis or slightly turned)    [A9 / A10 = N2 / N3]
  G6 clamp A moves M06 -> M05 (lowered under the bed), clamp B stays on M08                    [N4 move_clamp]
  G7 reserve-loop strokes at M06-throat on the new loop M06-throat -> M05-throat             [T strokes]
Checks: IK + collisions (racket, TF7000, clamps, robot), the robot's real geometry >= V.PATH_MARGIN (10 mm) from the
string that is not grasped, the 13 mm open-finger rule, free corridors in front of the holes (throat_corridor.py).

    .venv\Scripts\python.exe six_mains\diagnostics\m06_feasibility\m06_feasibility.py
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
from m07_feasibility import (TT, THT, CLOSED_PLAN, OPEN, goto_q, place_segments, poly_segs, clear, pdist,
                             p_clamp_geoms, robot_geoms, unit, WALL_CLEAR, _clamp_spot, JAW)  # noqa: E402
import nhf_test as N  # noqa: E402
import reserve_loop as RL  # noqa: E402
import tip_holder_test as THT0  # noqa: E402
from nhf_test import V  # noqa: E402
from loop_access import load  # noqa: E402
from nhf_feasibility import set_A, adr, seg_dist  # noqa: E402

CK = "nhf_takeup/after_M07_partially_seated"
BEYOND = 0.0055
PAST_JAWS = 0.012


def try_(fn):
    try:
        return fn()
    except (THT.Failure, F.mujoco.FatalError) as e:
        return {"ok": False, "why": str(e)[:200]}


def main():
    t0 = time.time()
    run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_m06plan")
    load(run, HERE.parents[1] / "checkpoints" / f"{CK}.pkl")
    S, P = run.S, run.P
    S.active = "A"
    P.sync(S)
    q0 = S.q_cmd.copy()
    tmpl0 = P.template.copy()
    H = {n: run._rl_h(n) for n in ("M05-throat", "M06-head", "M06-throat", "M07-head", "M07-throat", "M08-head",
                                     "M08-throat")}
    h6, h6t, h5t = H["M06-head"], H["M06-throat"], H["M05-throat"]
    f6 = h6["dir"]                                     # along M06, head -> throat
    pts, arc = F.arcs(S)                               # arc from end A
    a = {n: S.arc_from_A(H[n]["entry"])[0] for n in H if n != "M05-throat" and n != "M06-throat"}
    racket = [g for g in range(P.model.ngeom) if P.model.geom(g).name.startswith("racket_col_")]
    jc = (S.data.xpos[S.jaw_body_ids["A"][0]] + S.data.xpos[S.jaw_body_ids["A"][1]]) / 2
    jaw0 = float(S.data.qpos[S.model.jnt_qposadr[S.model.joint("tf7000_clampA_jaw0").id]])
    railA0, crossA0 = (float(S.data.qpos[S.model.jnt_qposadr[S.model.joint(f"tf7000_clampA_{n}").id]]) for n in ("rail", "cross"))
    beyond = float((pts[0] - jc) @ f6 - JAW[1])
    R = {"start": f"checkpoints/{CK}.pkl (read only; mj_step disabled; nothing saved)", "planner_only": True,
         "metrics": run.rl_metrics(), "clamp_A": {"jaw_centre_mm": (jc * 1000).round(1).tolist(),
                                                  "end_beyond_jaws_mm": round(beyond * 1000, 1)}}
    # string groups (arc from end A): end A .. M06-head = the M06 string; head loop; M07; old loop; M08; side B
    sel_m06 = arc < a["M06-head"] - 0.002
    sel_head = (arc > a["M06-head"] + 0.002) & (arc < a["M07-head"] - 0.002)
    sel_m07 = (arc > a["M07-head"] + 0.013) & (arc < a["M07-throat"] - 0.013)
    sel_old = (arc > a["M07-throat"] + 0.002) & (arc < a["M08-throat"] - 0.002)
    sel_rest = arc > a["M08-throat"] + 0.002
    segs = {k: poly_segs(pts, s) for k, s in (("head_loop", sel_head), ("m07", sel_m07), ("old_loop", sel_old),
                                                ("m08_sideB", sel_rest))}
    fixed = segs["head_loop"] + segs["m07"] + segs["old_loop"] + segs["m08_sideB"]

    def gap_to(qs, finger, groups):
        """robot (planner model, real geometry) to capsules on the given string groups (mm, nearest group)."""
        best = (0.05, None)
        for gname in groups:
            k = place_segments(P, segs[gname])
            caps = [int(c) for c in P.caps[:k]]
            for q in qs:
                d = pdist(P, q, finger, robot_geoms(P), caps)[0] / 1000
                if d < best[0]:
                    best = (d, gname)
        return round(best[0] * 1000, 1), best[1]

    # ---- G1 (A12): grasp beyond clamp A's jaws ----------------------------------------------------------------
    g1 = {"end_beyond_jaws_mm": round(beyond * 1000, 1), "pad_centre_beyond_jaws_mm": BEYOND * 1000,
          "string_ahead_of_pad_edge_mm": round((beyond - BEYOND - 0.0025) * 1000, 1)}
    want = jc + f6 * (JAW[1] + BEYOND)
    i_g = int(np.argmin(np.linalg.norm(pts - want, axis=1)))
    g = pts[i_g]
    rot = TT.TILTED_ROT(f6, 0.0)[0]
    g1["open_finger_rule_nearest_other_string_mm"] = round(float(np.min(np.linalg.norm(
        pts[np.abs(arc - arc[i_g]) > THT0.OWN_ARC] - g, axis=1))) * 1000, 1)
    q_g1 = None

    def do_g1():
        place_segments(P, fixed)
        qs = goto_q(P, q0, g + [0, 0, 0.06], rot, OPEN, "G1 above end A beyond clamp A")
        qs += P.line(qs[-1], g, rot, OPEN, "G1 fingers down beside end A")
        hit = P.collision(qs[-1], CLOSED_PLAN)
        out = {"ok": hit is None, "close": hit or "ok", "clearance": clear(run, qs),
               "robot_to_other_string_mm": gap_to(qs[-6:], OPEN, ("head_loop", "m07", "old_loop", "m08_sideB")),
               "_q": qs[-1]}
        return out
    r = try_(do_g1)
    q_g1 = r.pop("_q", None)
    g1["approach"] = r
    R["G1_grasp_beyond_clamp_A"] = g1

    # ---- G2 (A13): clamp A opens, pull across M06 -------------------------------------------------------------
    xA, yA = railA0, crossA0
    end2 = h6t["exit"] - f6 * WALL_CLEAR
    end2 = np.array([g[0], end2[1], g[2]])
    g2 = {"hand_travel_mm": round(float(np.linalg.norm(end2 - g)) * 1000, 1),
          "string_drawn_from_head_loop_mm": round(float(np.linalg.norm(end2 - g)) * 1000, 1)}
    q_g2 = None
    if q_g1 is not None:
        def do_g2():
            set_A(P, xA, yA, 0.0, 0.0)                     # clamp A open (raised) around M06
            place_segments(P, segs["m07"] + segs["old_loop"] + segs["m08_sideB"])
            qs = P.line(q_g1, end2, rot, CLOSED_PLAN, "G2 pull across M06")
            return {"ok": True, "clearance": clear(run, qs),
                    "closed_hand_to_clamp_B_mm": min(pdist(P, q, CLOSED_PLAN, robot_geoms(P), p_clamp_geoms(P, "B"))[0]
                                                     for q in qs[::4] + [qs[-1]]),
                    "robot_to_M07_and_old_loop_mm": gap_to(qs[::3] + [qs[-1]], CLOSED_PLAN, ("m07", "old_loop")),
                    "_q": qs[-1]}
        r = try_(do_g2)
        q_g2 = r.pop("_q", None)
        g2.update(r)
        P.template[:] = tmpl0
    R["G2_clamp_A_opens_pull_across_M06"] = g2

    # ---- G3 (A14): push the end out of M06-throat; release openings at the push end ---------------------------
    g3 = {"rule": "clamp A closes on M06 before every release, opens after every regrasp",
          "corridor_along_M06_throat_axis_mm": 48.7, "end_out_target_mm": 30}
    rows = []
    if q_g2 is not None:
        for back in (0.010, 0.020, 0.034):
            p = end2 - f6 * back

            def push(p=p, back=back):
                place_segments(P, segs["m07"] + segs["old_loop"] + segs["m08_sideB"])
                qq = goto_q(P, q_g2, p + [0, 0, 0.03], rot, OPEN, "G3 above the regrasp")
                qq += P.line(qq[-1], p, rot, OPEN, "G3 down")
                qq += P.line(qq[-1], end2, rot, CLOSED_PLAN, "G3 push toward M06-throat")
                return {"ok": True, "regrasp_behind_push_end_mm": round(back * 1000),
                        "release_at_push_end": {f"{w * 1000:.2f}": P.collision(qq[-1], w) or "ok"
                                                for w in (OPEN, 0.0035, 0.0056)},
                        "clearance": clear(run, qq),
                        "robot_to_old_loop_mm": gap_to(qq[-4:], CLOSED_PLAN, ("old_loop",))}
            rows.append(try_(push))
    g3["regrasp_push_release"] = rows
    R["G3_push_out_of_M06_throat"] = g3

    # ---- G4: grasp outside M06-throat (detailed sweep: m06_exit_grasp.py) ---------------------------------------
    eg = HERE / "m06_exit_grasp_after_M07_partially_seated.json"
    if eg.exists():
        E = json.loads(eg.read_text())
        R["G4_grasp_outside_M06_throat"] = {
            "old_loop_to_M06_throat_axis_mm": {x["out_mm"]: x["old_loop_nearest_mm"] for x in E["axis"]},
            "per_grasp_point": [{"out_mm": x["out_mm"], "open_finger_rule_nearest_string_mm": x["open_finger_rule"]["nearest_string_mm"],
                                 "best_robot_gap_mm": max([v["gap_mm"] for v in x["rolls"].values() if isinstance(v, dict)] or [None],
                                                          key=lambda v: -1e9 if v is None else v),
                                 "ok_rolls_10mm": x["ok_rolls"]} for x in E["grasps"]],
            "limits": {"robot_to_other_string_mm": V.PATH_MARGIN * 1000, "open_finger_rule_mm": THT0.FINGER_CLEAR * 1000}}

    # ---- G5: entry into M05-throat ------------------------------------------------------------------------------
    t5 = -np.asarray(h5t["dir"])                        # outward at M05-throat (+y)
    side = np.array([1.0, 0, 0])
    g5 = {"corridor_along_M05_throat_axis_mm": 23.3, "rows": []}
    for yaw, elev in ((0, 0), (10, 0), (15, 0), (10, 10), (0, 20), (0, 30)):
        u = unit((t5 * math.cos(math.radians(yaw)) + side * math.sin(math.radians(yaw))) * math.cos(math.radians(elev))
                 + np.array([0, 0, 1.0]) * math.sin(math.radians(elev)))
        for lead in (0.015, 0.025, 0.047):
            tip = h5t["entry"] + u * 0.006
            gp = tip + u * lead
            row = {"entry_yaw_deg": yaw, "entry_elev_deg": elev, "lead_mm": round(lead * 1000)}
            # the held string tip -> grip -> 30 mm beyond: free of solids?
            fr = []
            for s in np.linspace(0.0, lead + 0.030, 12):
                p = tip + u * s
                fr.append(float(min(np.linalg.norm(p - pp) for pp in [p])))
            rot5 = TT.TILTED_ROT(-u, 0.0)[0] if elev == 0 else None
            best = None
            for roll in RL.RL_ROLLS:
                R5, n5 = run._rl_rot(-u, roll)
                for seed in [q0] + list(P.arm.seeds)[:6]:
                    q, pe, ae = P.arm.solve(seed, gp, R5, iters=300)
                    if not P.arm.good(pe, ae):
                        continue
                    place_segments(P, fixed)
                    try:
                        hit = P.collision(q, CLOSED_PLAN)
                    except F.mujoco.FatalError as e:
                        hit = f"planner contact overflow ({str(e)[:40]})"

                    if hit:
                        best = best or {"roll": roll, "hit": hit}
                        continue
                    gg = gap_to([q], CLOSED_PLAN, ("old_loop", "m07", "m08_sideB"))
                    if best is None or "gap_mm" not in best or gg[0] > best["gap_mm"]:
                        best = {"roll": roll, "gap_mm": gg[0], "nearest": gg[1]}
                    break
                if best and best.get("gap_mm", -1) >= V.PATH_MARGIN * 1000:
                    break
            row["hand"] = best or "no IK"
            # is the straight held string itself clear of the frame? (ray from the tip back along -u... toward the grip)
            hit_d = None
            gid = np.array([-1], dtype=np.int32)
            hd = F.mujoco.mj_ray(S.model, S.data, tip, u, None, 1, -1, gid)
            row["string_tip_to_grip_free"] = bool(hd < 0 or hd > lead + 0.010)
            row["first_solid_along_held_string_mm"] = round(hd * 1000, 1) if hd >= 0 else None
            g5["rows"].append(row)
            print("G5", json.dumps(row, default=float), flush=True)
    R["G5_entry_into_M05_throat"] = g5

    # ---- G6: clamp A M06 (head side) -> M05 (throat side); clamp B stays ----------------------------------------
    g6 = {"clamp_A_now": {"rail": round(railA0, 4), "cross": round(crossA0, 4)}, "depths": []}
    m06_pred = [(h6["entry"], h6t["entry"])]
    m05_pred = [(h5t["entry"], h5t["exit"] - h5t["dir"] * -0.060)]
    place_segments(P, fixed + m06_pred + m05_pred)
    caps = [int(c) for c in P.caps[:P.strings_on]]
    L = F.scene_fc.LIFT_DOWN
    for depth in (0.007, 0.011, 0.020, 0.030):
        xt, yt = _clamp_spot("M05-throat", depth)
        path = ([("open+lower", railA0, crossA0, L * k / 4, 0.0) for k in range(5)] +
                [("across", railA0, crossA0 + (yt - crossA0) * k / 8, L, 0.0) for k in range(1, 9)] +
                [("along", railA0 + (xt - railA0) * k / 12, yt, L, 0.0) for k in range(1, 13)] +
                [("raise", xt, yt, L * (1 - k / 4), 0.0) for k in range(1, 5)] + [("close", xt, yt, 0.0, jaw0)])
        rows = []
        for ph, rr, cc, ll, jw in path:
            set_A(P, rr, cc, ll, jw)
            ca = p_clamp_geoms(P, "A")
            rows.append({"phase": ph, "racket_mm": pdist(P, q0, OPEN, ca, racket)[0],
                         "clamp_B_mm": pdist(P, q0, OPEN, ca, p_clamp_geoms(P, "B"))[0],
                         "string_mm": pdist(P, q0, OPEN, ca, caps)[0]})
        g6["depths"].append({"from_M05_throat_inner_end_mm": depth * 1000, "target": [round(xt, 4), round(yt, 4)],
                             "min_racket_mm": min(x["racket_mm"] for x in rows),
                             "min_clamp_B_mm": min(x["clamp_B_mm"] for x in rows),
                             "min_string_mm_lowered": min(x["string_mm"] for x in rows if x["phase"] in ("across", "along")),
                             "raised_closed_string_mm": rows[-1]["string_mm"],
                             "insertion_needed_past_M05_throat_entry_mm": round((float(np.linalg.norm(h5t["exit"] - h5t["entry"]))
                                                                                 + depth + JAW[1] + PAST_JAWS) * 1000, 1)})
    P.template[:] = tmpl0
    R["G6_clamp_A_to_M05"] = g6

    # ---- string budget ---------------------------------------------------------------------------------------------
    bed6 = float(np.linalg.norm(h6["entry"] - h6t["entry"]))
    R["string_budget_mm"] = {"head_loop_now": R["metrics"]["new_loop_mm"],
                             "tip_inside_M06_from_head_entry": R["metrics"]["tip_in_N_from_entry_mm"],
                             "M06_entry_to_entry": round(bed6 * 1000, 1),
                             "to_bring_the_tip_to_M06_throat_entry": round((bed6 * 1000 - R["metrics"]["tip_in_N_from_entry_mm"]), 1)}
    R["wall_s"] = round(time.time() - t0, 1)
    (HERE / "m06_feasibility.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps({k: v for k, v in R.items() if k not in ("G5_entry_into_M05_throat",)}, indent=1, default=float)[:20000])


if __name__ == "__main__":
    main()
