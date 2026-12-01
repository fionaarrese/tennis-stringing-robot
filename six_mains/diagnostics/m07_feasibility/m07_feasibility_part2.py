r"""
m07_feasibility_part2.py - PLANNER ONLY follow-up (mj_step disabled, nothing saved but the JSON), 2026-11-20.
  a) A14 push end: which release openings are collision-free (15 / 12 / 10 / 5.6 mm per finger)
  b) M5 grasp outside M07-head with side B KEPT as an obstacle (part 1 wrongly freed all string within 20 mm of the
     grasp point): open approach + close, for grasp distances 12-26 mm and hand rolls 0-90 deg about the string
  c) the same with side B "dressed" to its own side (+x) first - a HYPOTHETICAL shape (needs physics), plus whether
     the Panda can reach and carry side B there (grasp 60-120 mm out of M08-head, move +x, lower, release)
  d) clamp A on M06: smallest depth inside M06-head that keeps clear of clamp B (fixed on M08, 30 mm)
"""
import json
import math
import time

import numpy as np

import m07_feasibility as F                      # (disables mj_step on import)
from m07_feasibility import (TT, THT, CLOSED_PLAN, OPEN, goto_q, place_segments, poly_segs, clear, pdist,
                             p_clamp_geoms, robot_geoms, unit, WALL_CLEAR, _clamp_spot, scene_fc, HERE)


def rolled(rot, deg):
    """Rotate the hand about its x axis (the string / groove line) by deg."""
    a = math.radians(deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return rot @ Rx


def main():
    t0 = time.time()
    run = F.setup()
    S, P = run.S, run.P
    P.sync(S)
    q0 = S.q_cmd.copy()
    H = {n: scene_fc.hole_world(n) for n in ("M07-throat", "M07-head", "M08-throat", "M08-head", "M06-head")}
    h7t, h7h, h8h = H["M07-throat"], H["M07-head"], H["M08-head"]
    fwd, out_h = h7t["dir"], -h7h["dir"]
    pts, arc = F.arcs(S)
    a_m08t, a_m08h = S.arc_from_A(H["M08-throat"]["entry"])[0], S.arc_from_A(h8h["entry"])[0]
    side_B = arc > a_m08h + 0.002
    m08_bed = (arc > a_m08t + 0.013) & (arc < a_m08h - 0.013)
    segs_m08 = poly_segs(pts, m08_bed)
    segs_B = poly_segs(pts, side_B)
    m07_bed = [(h7t["entry"], h7h["exit"])]
    R = {}

    # a) A14 push end: release openings
    rot = TT.TILTED_ROT(fwd, 0.0)[0]
    g = pts[int(np.argmin(np.linalg.norm(pts - (h7h["exit"] - fwd * (WALL_CLEAR + 0.034)), axis=1)))]
    p_reg = np.array([h7t["entry"][0], (h7h["exit"] - fwd * (WALL_CLEAR + 0.034))[1], h7t["entry"][2]])
    end3 = np.array([p_reg[0], (h7h["exit"] - fwd * WALL_CLEAR)[1], p_reg[2]])
    place_segments(P, segs_m08 + segs_B)
    qq = goto_q(P, q0, p_reg + [0, 0, 0.03], rot, OPEN, "a: above")
    qq += P.line(qq[-1], p_reg, rot, OPEN, "a: down")
    qq += P.line(qq[-1], end3, rot, CLOSED_PLAN, "a: push")
    R["a_A14_push_end_release_openings"] = {f"{w * 1000:.1f}_mm": (P.collision(qq[-1], w) or "ok")
                                            for w in (0.015, 0.012, 0.010, 0.0056)}
    try:
        P.line(qq[-1], end3 + [0, 0, 0.03], rot, 0.0056, "a: lift after the 5.6 mm release")
        R["a_A14_push_end_release_openings"]["lift_after_5.6mm"] = "ok"
    except THT.Failure as e:
        R["a_A14_push_end_release_openings"]["lift_after_5.6mm"] = str(e)

    # b/c) grasp outside M07-head with side B as an obstacle
    def grasp_rows(sideB_segs, label):
        rows = []
        for d_out in (0.012, 0.016, 0.020, 0.024):
            gp = h7h["entry"] + out_h * d_out
            near_B = min(float(np.linalg.norm(np.asarray(a) - gp)) for a, _ in sideB_segs) if sideB_segs else None
            for roll in (0, 30, 60, 90, -30, -60, -90):
                rot_o = rolled(TT.TILTED_ROT(out_h, 0.0)[0], roll)
                row = {"grasp_out_mm": round(d_out * 1000), "roll_deg": roll,
                       "side_B_nearest_mm": None if near_B is None else round(near_B * 1000, 1)}
                try:
                    place_segments(P, segs_m08 + sideB_segs + m07_bed)       # only the M07 tail itself is free
                    q = goto_q(P, q0, gp + [0, 0, 0.06] if abs(roll) < 45 else gp + rot_o[:, 2] * -0.06, rot_o, OPEN,
                               f"{label}: approach")
                    q += P.line(q[-1], gp, rot_o, OPEN, f"{label}: fingers onto the end")
                    hit = P.collision(q[-1], CLOSED_PLAN)
                    row["result"] = "ok" if hit is None else f"close: {hit}"
                    if hit is None:
                        row["clearance"] = clear(run, q)
                        wide = {f"{w * 1000:.1f}": P.collision(q[-1], w) or "ok" for w in (0.015, 0.012, 0.010, 0.0056)}
                        row["release_openings_at_grasp"] = wide
                except THT.Failure as e:
                    row["result"] = str(e)[:170]
                except F.mujoco.FatalError as e:
                    row["result"] = "collision (planner contact buffer overflow: hand deep in the string obstacles)"
                rows.append(row)
        return rows

    R["b_grasp_outside_M07_head_side_B_as_is"] = grasp_rows(segs_B, "b")

    # c) hypothetical: side B laid to its own side (+x): from M08-head exit 15 mm straight out, then 45 deg toward +x,
    #    falling 25 deg, 600 mm (the shape physics would actually give is unknown)
    e8 = h8h["entry"]
    p1 = e8 + out_h * 0.015
    dirB = unit(unit(out_h * math.cos(math.radians(45)) + np.array([1.0, 0, 0]) * math.sin(math.radians(45))) *
                math.cos(math.radians(25)) + np.array([0, 0, -math.sin(math.radians(25))]))
    dressed = [(e8, p1)] + [(p1 + dirB * 0.05 * k, p1 + dirB * 0.05 * (k + 1)) for k in range(12)]
    R["c_grasp_outside_M07_head_side_B_dressed_HYPOTHETICAL"] = grasp_rows(dressed, "c")
    # can the Panda carry side B there? grasp side B 60-120 mm (along the string) out of M08-head
    rows = []
    sb_pts, sb_arc = pts[side_B], arc[side_B] - a_m08h
    for s in (0.060, 0.080, 0.100, 0.120):
        i = int(np.argmin(abs(sb_arc - s)))
        p = sb_pts[i]
        t = unit(sb_pts[min(i + 2, len(sb_pts) - 1)] - sb_pts[max(i - 2, 0)])
        slope = math.degrees(math.asin(np.clip(-t[2], -1, 1)))
        rot_b = TT.T2.tilted_rot([t[0], t[1], 0.0], float(np.clip(slope, -40, 40)))[0]
        others = pts[np.abs(arc - (a_m08h + sb_arc[i])) > 0.04]
        row = {"grasp_mm_from_M08_head": round(s * 1000), "string_point_mm": (p * 1000).round(1).tolist(),
               "nearest_other_string_mm": round(float(np.linalg.norm(others - p, axis=1).min()) * 1000, 1)}
        try:
            P.sync(S, [S.pad(), p])
            q = goto_q(P, q0, p + [0, 0, 0.06], rot_b, OPEN, "c: above side B")
            P.sync(S, [S.pad(), p])
            q += P.line(q[-1], p, rot_b, OPEN, "c: down beside side B")
            held = a_m08h + sb_arc[i]
            F.place_strings(run, lambda sA: sA > held - 0.06)          # side B beyond the grip moves with the hand
            target = e8 + out_h * 0.015 + dirB * s
            q += P.line(q[-1], target, rot_b, CLOSED_PLAN, "c: carry side B to +x")
            P.sync(S)
            hit = P.collision(q[-1], 0.015)
            q += P.line(q[-1], target + [0, 0, 0.05], rot_b, OPEN, "c: release and lift")
            row.update({"result": "ok", "release_15mm": hit or "ok", "clearance": clear(run, q),
                        "target_mm": (target * 1000).round(1).tolist()})
        except (THT.Failure, F.mujoco.FatalError) as e:
            row["result"] = str(e)[:170]
        rows.append(row)
    R["c_carry_side_B_to_its_own_side"] = rows

    # d) clamp A on M06: depth sweep vs clamp B
    adr = {n: P.model.jnt_qposadr[P.model.joint(f"tf7000_clampA_{n}").id] for n in ("rail", "cross", "lift", "jaw0", "jaw1")}
    tmpl = P.template.copy()
    racket = [gg for gg in range(P.model.ngeom) if P.model.geom(gg).name.startswith("racket_col_")]
    rows = []
    for depth in (0.011, 0.030, 0.045, 0.050, 0.055, 0.060, 0.070, 0.080, 0.100):
        xt, yt = _clamp_spot("M06-head", depth)
        row = {"depth_mm": round(depth * 1000)}
        for lift in (scene_fc.LIFT_DOWN, 0.0):
            P.template[adr["rail"]], P.template[adr["cross"]], P.template[adr["lift"]] = xt, yt, lift
            P.template[adr["jaw0"]] = P.template[adr["jaw1"]] = 0.0
            ca = p_clamp_geoms(P, "A")
            k = "lowered" if lift < 0 else "raised"
            row[f"{k}_clamp_B_mm"] = pdist(P, q0, OPEN, ca, p_clamp_geoms(P, "B"))[0]
            row[f"{k}_racket_mm"] = pdist(P, q0, OPEN, ca, racket)[0]
        rows.append(row)
    P.template[:] = tmpl
    R["d_clamp_A_on_M06_depth_vs_clamp_B"] = rows
    R["wall_s"] = round(time.time() - t0, 1)
    (HERE / "m07_feasibility_part2.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float)[:40000])


if __name__ == "__main__":
    main()
