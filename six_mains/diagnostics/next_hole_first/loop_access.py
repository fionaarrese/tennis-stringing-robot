r"""
loop_access.py - PLANNER ONLY (mj_step disabled; reads checkpoints/nhf/after_N5.pkl; writes only loop_access.json next
to this file). How can the Panda grasp and pull the M07 leg of the new loop M07-head -> M06-head while end A stays in
clamp A on M06? (2026-11-22, after N6a tries 5-7: the 10 mm robot-to-string margin failed at the grasp ~48 mm out.)

1. shape of the new loop and of the old (throat) loop at after_N5, in the head's frame
2. grasp map: every 10-20 mm along the loop from M07-head, 12 hand rolls about the string (approach from any side),
   IK + collisions (racket, TF7000, clamps, robot, string obstacles except +-30 mm around the grasp) and the robot's
   real collision geometry to the rest of the string (validator margin V.PATH_MARGIN = 10 mm)
3. for every accepted grasp: pull lines (planner, closed fingers) that draw string out of M07-head, and their
   clearance from the fixed parts (side B, end A's first 120 mm outside M06-head)

    .venv\Scripts\python.exe six_mains\diagnostics\next_hole_first\loop_access.py [--ck after_N5]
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
import m07_feasibility as F  # noqa: E402  (disables mj_step)
import nhf_test as N  # noqa: E402
from nhf_test import M, V, OPEN, CLOSED_PLAN, Failure, place_strings, unit, _hole  # noqa: E402

CK = "after_N5"
for i, a in enumerate(sys.argv):
    if a == "--ck":
        CK = sys.argv[i + 1]
ARCS = (15, 25, 35, 50, 65, 80, 100, 120, 140, 160, 185, 210, 240)        # mm along the loop from M07-head
ROLLS = range(0, 360, 30)                                                   # approach direction about the string
LINES = [(h, r) for r in (-40, -20, 0, 20, 40) for h in (0, -30, 30, -60, 60, -90, 90, 180)]


def load(run, path):
    S = run.S
    extra = S.load(path)
    run.notes, run.flags = extra["notes"], extra["flags"]
    run.clamp_of = extra.get("clamp_of", {"A": "A", "B": "B"})
    run.side = None
    run.set_side(extra["side"])
    run.use(*extra["use"])


def place_map(run, skip):
    """place_strings (step_L_feasibility) that also returns the arc from end A of every capsule placed."""
    import mujoco
    S, P = run.S, run.P
    P.sync(run.S)
    m = P.model
    pts = S.string_points("A")[::-1]
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    a, b = pts[0:-2:2], pts[2::2]
    mid = (arc[0:-2:2] + arc[2::2]) / 2
    k, arcs = 0, []
    for i in range(len(a)):
        if skip(mid[i]) or k >= P.ncap:
            continue
        g = P.caps[k]
        m.geom_pos[g] = (a[i] + b[i]) / 2
        q = np.zeros(4)
        mujoco.mju_quatZ2Vec(q, unit(b[i] - a[i]))
        m.geom_quat[g] = q
        arcs.append(mid[i])
        k += 1
    P.strings_on = k
    return arcs


def gap_detail(run, qs, a_g):
    """Smallest robot-geometry -> string distance along qs (except +-30 mm around the grasp): (m, arc from A, robot geom)."""
    import mujoco
    P = run.P
    m, cd = P.model, P.cdata
    arcs = place_map(run, lambda s_: abs(s_ - a_g) < 0.030)
    caps = [int(c) for c in P.caps[:P.strings_on]]
    rob = [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
    best, who, ft = 0.05, (None, None), np.zeros(6)
    for q in qs:
        cd.qpos[:] = P.template
        cd.qpos[P.arm.qadr] = q
        cd.qpos[P.arm.fadr] = OPEN
        mujoco.mj_kinematics(m, cd)
        for a in rob:
            for j, b in enumerate(caps):
                if np.linalg.norm(cd.geom_xpos[a] - cd.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > best:
                    continue
                dd = mujoco.mj_geomDistance(m, cd, a, b, best, ft)
                if dd < best:
                    best, who = dd, (arcs[j], m.body(m.geom_bodyid[a]).name)
    return best, who


def mm(v):
    return (np.asarray(v) * 1000).round(1).tolist()


def main():
    t0 = time.time()
    run = N.NHFRun(str(N.OUT), str(HERE / "sandbox_never_written"), "_probe")
    load(run, N.OUT / f"{CK}.pkl")
    S, P = run.S, run.P
    S.active = "A"
    run.grasp_log = []
    h7, h6 = _hole(run, M.WORK), _hole(run, N.NEXT)
    out7 = -h7["dir"]
    ex = np.array([1.0, 0, 0])
    ey = unit(np.cross([0, 0, 1.0], ex)) if abs(out7 @ ex) > 0.9 else unit(out7 - ex * (out7 @ ex))
    pts = S.string_points("A")
    aA = run._arcA(pts)
    a7h, a6 = run.at_hole_from_A(M.WORK), run.at_hole_from_A(N.NEXT)
    a7t, a8t = run.at_hole_from_A("M07-throat"), run.at_hole_from_A("M08-throat")

    def frame(p):                            # head frame: x rail, y = M07-head outward (horizontal), z up; mm
        d = p - h7["entry"]
        return [round(float(d @ ex) * 1000, 1), round(float(d @ unit([out7[0], out7[1], 0])) * 1000, 1),
                round(float(d[2]) * 1000, 1)]

    R = {"checkpoint": CK, "time_s": round(S.data.time, 3),
         "holes_head_frame_mm": {n: frame(_hole(run, n)["entry"]) for n in ("M07-head", "M06-head", "M08-head")},
         "lengths_mm": {"new_loop_M07head_M06head": round((a7h - a6) * 1000, 1),
                        "old_loop_M08throat_M07throat": round((a8t - a7t) * 1000, 1),
                        "end_A_inside_from_M06_head_entry": round(a6 * 1000, 1),
                        "M07_throat_entry_to_M08_throat_entry_straight": round(float(np.linalg.norm(
                            _hole(run, "M07-throat")["entry"] - _hole(run, "M08-throat")["entry"])) * 1000, 1)},
         "clamp_A": run.clamp_hold("A")}
    loop = (aA > a6) & (aA < a7h)
    lp, la = pts[loop], a7h - aA[loop]
    o = np.argsort(la)
    R["new_loop_shape"] = [{"from_M07_head_mm": round(float(la[i]) * 1000), "xyz_head_frame_mm": frame(lp[i])}
                           for i in o[::max(1, len(o) // 30)]]
    old = (aA > a7t) & (aA < a8t)
    R["old_loop_lowest_z_below_M07_throat_mm"] = round(float(_hole(run, "M07-throat")["entry"][2] - pts[old][:, 2].min()) * 1000, 1)

    # fixed string while pulling at M07: side B and end A's first 120 mm outside M06-head
    sb, _ = run._side_B()
    fixed = np.concatenate([sb, pts[(aA >= a6) & (aA <= a6 + 0.120)]])
    q0 = S.data.qpos[S.arm.qadr].copy()
    grasps = []
    for s_mm in ARCS:
        s = s_mm / 1000
        if s > a7h - a6 - 0.03:
            continue
        a_g = a7h - s
        g = S.point_at_distance_from_tip(a_g) if S.end == "A" else None
        g = pts[int(np.argmin(np.abs(aA - a_g)))]
        i = int(np.argmin(np.abs(aA - a_g)))
        t = unit(pts[max(i - 3, 0)] - pts[min(i + 3, len(pts) - 1)])          # toward M06 (decreasing arc from A)
        if aA[max(i - 3, 0)] < aA[min(i + 3, len(pts) - 1)]:
            t = -t
        up = np.array([0, 0, 1.0])
        e1 = unit(up - t * (up @ t)) if abs(up @ t) < 0.95 else unit(ex - t * (ex @ t))
        e2 = np.cross(t, e1)
        row = {"from_M07_head_mm": s_mm, "xyz_head_frame_mm": frame(g),
               "string_heading": np.round(t, 2).tolist(),
               "nearest_other_string_mm": round(float(np.min(np.linalg.norm(
                   pts[np.abs(aA - a_g) > 0.030] - g, axis=1))) * 1000, 1), "rolls": []}
        for roll in ROLLS:
            c, sn = math.cos(math.radians(roll)), math.sin(math.radians(roll))
            n = unit(c * e1 + sn * e2)                       # approach axis (hand back), roll 0 = from above
            z = -n
            x = unit(t - z * (t @ z))
            rot = np.column_stack([x, np.cross(z, x), z])
            rr = {"roll_deg": roll, "approach_from": np.round(n, 2).tolist()}
            try:
                place_strings(run, lambda s_: abs(s_ - a_g) < 0.030)
                qs = [q for _, qq in P.goto(q0, g + n * 0.06, rot, OPEN, "probe: approach point") for q in qq]
                place_strings(run, lambda s_: abs(s_ - a_g) < 0.030)
                qs += P.line(qs[-1], g, rot, OPEN, "probe: in beside the string")
                gp, who = gap_detail(run, qs[-10:], a_g)
                rr["robot_to_other_string_mm"] = round(gp * 1000, 1)
                if who[0] is not None:
                    rr["nearest_string_from_M07_head_mm"] = round((a7h - who[0]) * 1000)
                    rr["nearest_robot_body"] = who[1]
                rr["q_grasp"] = qs[-1]
            except Failure as e:
                rr["planner"] = str(e)[:90]
            except Exception as e:                           # mujoco arena overflow in a deep collision pose
                rr["planner"] = "collision check overflow: " + type(e).__name__
            row["rolls"].append(rr)
        ok = [x for x in row["rolls"] if x.get("robot_to_other_string_mm", 0) >= V.PATH_MARGIN * 1000]
        row["best_gap_mm"] = max([x.get("robot_to_other_string_mm", -1) for x in row["rolls"]])
        row["rolls_meeting_10mm"] = [x["roll_deg"] for x in ok]
        # pull lines from the best accepted roll (closed fingers): draw string out of M07-head
        if ok:
            best = max(ok, key=lambda x: x["robot_to_other_string_mm"])
            c, sn = math.cos(math.radians(best["roll_deg"])), math.sin(math.radians(best["roll_deg"]))
            n = unit(c * e1 + sn * e2)
            z = -n
            x = unit(t - z * (t @ z))
            rot = np.column_stack([x, np.cross(z, x), z])
            lines = []
            hyp = unit([g[0] - h7["entry"][0], g[1] - h7["entry"][1], 0]) if np.linalg.norm(
                (g - h7["entry"])[:2]) > 0.01 else unit([out7[0], out7[1], 0])
            for hd, rise in LINES:
                ca = math.radians(hd)
                hz = unit(hyp * math.cos(ca) + np.cross([0, 0, 1.0], hyp) * math.sin(ca))
                d = hz * math.cos(math.radians(rise)) + np.array([0, 0, math.sin(math.radians(rise))])
                # the stroke must lengthen hole -> grip (draw string out of M07) by >= 0.8 of the hand travel
                feed = float(unit(g - h7["entry"]) @ d)
                if feed < 0.8:
                    continue
                L = 0.100
                end = g + d * L
                lr = {"heading_deg": hd, "rise_deg": rise, "feed_ratio": round(feed, 2),
                      "clear_of_fixed_mm": round(float(np.min(np.linalg.norm(
                          (g + np.outer(np.linspace(0, L, 12), d))[:, None] - fixed[None], axis=2))) * 1000, 1),
                      "end_head_frame_mm": frame(end)}
                try:
                    place_strings(run, lambda s_: (a6 + 0.120 < s_ <= a7h + 0.02))
                    P.line(best["q_grasp"], end, rot, CLOSED_PLAN, "probe: stroke")
                    lr["planner"] = "ok"
                except Exception as e:
                    lr["planner"] = str(e)[:90]
                lines.append(lr)
            row["pull_lines"] = lines
            row["pull_lines_ok"] = [f"{x['heading_deg']:+d}/{x['rise_deg']:+d} ({x['clear_of_fixed_mm']} mm)"
                                    for x in lines if x["planner"] == "ok" and x["clear_of_fixed_mm"] >= 10]
        for x in row["rolls"]:
            x.pop("q_grasp", None)
        grasps.append(row)
        print(f"{s_mm:4d} mm  at {row['xyz_head_frame_mm']}  best robot gap {row['best_gap_mm']} mm  "
              f"rolls>=10mm {row['rolls_meeting_10mm']}  lines ok {len(row.get('pull_lines_ok', []))}", flush=True)
        for x in row["rolls"]:
            print("      ", {k: v for k, v in x.items() if k != "approach_from"}, flush=True)
    R["grasp_map"] = grasps
    R["wall_s"] = round(time.time() - t0)
    (HERE / f"loop_access_{CK}.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps({k: v for k, v in R.items() if k not in ("grasp_map", "new_loop_shape")}, indent=1, default=float))


if __name__ == "__main__":
    main()
