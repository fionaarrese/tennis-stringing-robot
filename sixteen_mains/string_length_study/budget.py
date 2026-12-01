r"""budget.py - length budgets, current-string capacity and pull-through counts (planner arithmetic only, 2026-11-20).
Reads string_length_study.json; writes string_budget.json.  .venv\Scripts\python.exe sixteen_mains\string_length_study\budget.py"""
import json, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
G = json.loads((HERE / "string_length_study.json").read_text())
M = {m["main"]: m["total_mm"] for m in G["mains"]}
SIDE_A = [f"M{i:02d}" for i in range(8, 0, -1)]
SIDE_B = [f"M{i:02d}" for i in range(9, 17)]
loopsA = [l["along_frame_mm"] for l in G["loops_side_A"]]
loopsB = [l["along_frame_mm"] for l in G["loops_side_B"]]
HEAD_LINK_GEO = G["head_link"]["along_frame_mm"]
SIM_LOOP = 100.0          # mm per loop in the simulation (untensioned; measured 87 mm snug, 55-70 mm at 1 N) + ~15 %
SIM_LOOP_ARM = 130.0      # 5T -> 6T loop over the throat arm (geometric ESTIMATE 66 mm) + the same untensioned slack
TAIL = 400.0              # each finishing end beyond the last main's exit (9H): run 9H->5H 77 mm + 5H hole 15 mm +
                          # knot/wrap ~100 mm + a robot-graspable free end ~200 mm (also covers the last grasp + pull)
MARGIN_SIDE = 300.0       # safety margin per side (= 2 validated strokes; ~3 loops left 100 mm looser than planned)
STROKE = 150.0


def sim_loop(geo):
    return SIM_LOOP_ARM if geo > 50 else SIM_LOOP


def side_need(mains, loops_geo, sim, head_link=0.0):
    lo = [sim_loop(g) if sim else g for g in loops_geo]
    return sum(M[m] for m in mains) + sum(lo) + head_link, lo


def capacity(start_left_mm, mains, loops_sim, first_loop_index):
    """Mains that fit from the current state; first_loop_index = loop before the next main."""
    left, done = start_left_mm, []
    for k, m in enumerate(mains):
        need = M[m] + loops_sim[first_loop_index + k]
        if need > left:
            break
        left -= need
        done.append({"main": m, "tail_after_mm": round(left, 1)})
    return done


def pulled(total_side, mains, loops, pre_used=0.0):
    used, rows = pre_used, []
    for k, m in enumerate(mains):
        used += M[m] + (loops[k - 1] if k else 0.0)
        rest = max(total_side - used, 0.0)
        rows.append({"main": m, "drawn_through_mm": round(rest), "strokes": math.ceil(rest / STROKE)})
    return rows


out = {}
mains_A, _ = side_need(SIDE_A, loopsA, False)
mains_B, _ = side_need(SIDE_B, loopsB, False)
geo_min = sum(M.values()) + sum(loopsA) + sum(loopsB) + HEAD_LINK_GEO
out["geometric_minimum_mm"] = {"16_mains": sum(M.values()), "14_loops": sum(loopsA) + sum(loopsB),
                               "head_link_1H_1H": HEAD_LINK_GEO, "total": geo_min}
out["wilson_check"] = {"wilson_mains_mm": 6100, "implied_per_end_for_tensioning_and_knot_mm": (6100 - geo_min) / 2}
needA, loA = side_need(SIDE_A, loopsA, True)
needB, loB = side_need(SIDE_B, loopsB, True, head_link=SIM_LOOP)
sideA = needA + TAIL + MARGIN_SIDE
sideB = needB + TAIL + MARGIN_SIDE
out["simulation_budget_mm"] = {
    "side_A": {"8_mains": sum(M[m] for m in SIDE_A), "7_loops_untensioned": sum(loA), "tail": TAIL,
               "margin": MARGIN_SIDE, "total": sideA},
    "side_B": {"head_link_untensioned": SIM_LOOP, "8_mains": sum(M[m] for m in SIDE_B), "7_loops_untensioned": sum(loB),
               "tail": TAIL, "margin": MARGIN_SIDE, "total": sideB},
    "manipulation_extra_over_geometry": (sum(loA) + sum(loB) + SIM_LOOP) - (sum(loopsA) + sum(loopsB) + HEAD_LINK_GEO),
    "knots_both_ends": 2 * TAIL, "margin_both": 2 * MARGIN_SIDE, "total": sideA + sideB}
# current 3.3 m string from after_LC: side A end A -> M08-head 1635.4 (includes M08), side B 1664.6
A_left = 1635.4 - M["M08"]
out["current_string"] = {
    "side_A_left_after_M08_mm": A_left,
    "side_A_capacity_sim_loops": capacity(A_left, SIDE_A[1:], loA, 0),
    "side_A_capacity_geometric_loops": capacity(A_left, SIDE_A[1:], loopsA, 0),
    "side_B_capacity_sim_loops": capacity(1664.6 - SIM_LOOP, SIDE_B, [0.0] + loB, 0),
    "side_B_capacity_geometric_loops": capacity(1664.6 - HEAD_LINK_GEO, SIDE_B, [0.0] + loopsB, 0),
}
# strokes: strategy A (each side from its division), strategy B (one end, everything trails it)
out["pull_through_A"] = {"side_A": pulled(sideA, SIDE_A, loA), "side_B": pulled(sideB - SIM_LOOP, SIDE_B, loB)}
order_B = [f"M{i:02d}" for i in range(1, 17)]
loops_B_strat = loA[::-1] + [SIM_LOOP] + loB                    # M01->M02 ... M08->M09 (head link) ... M15->M16
totB = sideA + sideB
out["pull_through_B"] = pulled(totB - TAIL - MARGIN_SIDE, order_B, loops_B_strat)  # start end's own tail stays put
for k in ("side_A", "side_B"):
    r = out["pull_through_A"][k]
    out["pull_through_A"][k + "_sum"] = {"mm": sum(x["drawn_through_mm"] for x in r), "strokes": sum(x["strokes"] for x in r)}
out["pull_through_B_sum"] = {"mm": sum(x["drawn_through_mm"] for x in out["pull_through_B"]),
                             "strokes": sum(x["strokes"] for x in out["pull_through_B"])}
(HERE / "string_budget.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
