r"""
string_length_study.py - planner/geometry only (NO physics, nothing stepped, no model or checkpoint changed), 2026-11-20.

String length needed for all 16 mains of the simulated Wilson Blade 98 16x19 (racket v3, racket/hole_data.json), for
  * Strategy A - centre-out, two working lengths (Wilson: "start mains at head", the current step L division), and
  * Strategy B - continuous side to side (M01 -> M16).
Inputs: racket/hole_data.json (hole entry/exit/direction, Wilson labels and rules), racket_v3 FOOTPRINT_LOOPS (outer
outline, string bed, throat opening), measured simulation values quoted from earlier results (cited in RESULTS.md).

    .venv\Scripts\python.exe sixteen_mains\string_length_study\string_length_study.py
Writes string_length_study.json next to this file.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "racket_v3"))
import generate_racket_v3 as v3  # noqa: E402  (geometry only)

D = json.loads((PROJECT / "racket" / "hole_data.json").read_text())
H = {h["name"]: h for h in D["holes"]}
LOOPS = [np.asarray(l) for l in v3.FOOTPRINT_LOOPS]          # 0 outside, 1 string bed, 2 throat opening
STRING_D = 0.00125                                            # model string diameter (2 x STRING_R)

# ---- measured simulation values (quoted, not re-simulated) --------------------------------------------------------
SIM_LOOP_SNUG = 0.090        # m per loop, untensioned, as snug as the robot gets it: 87 mm measured (four-main run,
                             # 10.7 mm spacing, PLAN.md s.2); 55-70 mm at a 1 N pull (feasibility/RESULTS.md d)
STROKE = 0.150               # validated pull-through stroke (step L: 151.0-154.7 mm per grip)


def P(name, key):
    return np.asarray(H[name]["local"][key][:2])


def label(name):
    return H[name].get("wilson_label", "")


def main_len(m):
    """Main Mxx: head-hole outer entry -> head inner exit -> throat inner exit -> throat outer entry (polyline)."""
    he, hx, tx, te = P(f"{m}-head", "entry"), P(f"{m}-head", "exit"), P(f"{m}-throat", "exit"), P(f"{m}-throat", "entry")
    holes = np.linalg.norm(hx - he) + np.linalg.norm(te - tx)
    bed = np.linalg.norm(tx - hx)
    return {"bed_mm": bed * 1e3, "holes_mm": holes * 1e3, "total_mm": (bed + holes) * 1e3,
            "head": label(f"{m}-head"), "throat": label(f"{m}-throat")}


def _snap(p):
    best = None
    for li in (0, 2):
        L = LOOPS[li]
        d = np.linalg.norm(L - p, axis=1)
        i = int(d.argmin())
        if best is None or d[i] < best[2]:
            best = (li, i, d[i])
    return best


def outside_path(a, b):
    """Shortest way along the outer frame surface (outline loop) between two hole entries, + the chord, mm."""
    pa, pb = P(a, "entry"), P(b, "entry")
    la, ia, da = _snap(pa)
    lb, ib, db = _snap(pb)
    chord = float(np.linalg.norm(pb - pa)) * 1e3
    if la != lb:
        # 5T (throat opening) -> 6T (outside the throat arm): the loop must cross the arm out of the string plane.
        # The model has no grommet path for it; ESTIMATE = in-plane chord + over the beam (2 x half depth + depth).
        est = chord + 2 * (D["frame_depth"] / 2) * 1e3 + D["frame_depth"] * 1e3
        return {"chord_mm": chord, "along_frame_mm": est, "outline": "crosses the throat arm (3D)",
                "note": "ESTIMATE: entries on different outline loops (throat opening vs outside); the loop must pass "
                        "over the throat arm - path not defined by the model, verify on a real racket"}
    L = LOOPS[la]
    seg = np.linalg.norm(np.diff(np.vstack([L, L[:1]]), axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    per = cum[-1]
    s = abs(cum[ib] - cum[ia])
    arc = min(s, per - s) + da + db
    # the string centre runs half a string diameter outside the surface: tiny extra (2*pi*r over the wrap) - included
    return {"chord_mm": chord, "along_frame_mm": float(arc + np.pi * STRING_D / 2) * 1e3,
            "outline": ["outside", "bed", "throat opening"][la], "snap_mm": [float(da * 1e3), float(db * 1e3)]}


MAINS_A = [f"M{i:02d}" for i in range(8, 0, -1)]              # M08 .. M01 (end A, left)
MAINS_B = [f"M{i:02d}" for i in range(9, 17)]                 # M09 .. M16 (end B, right)


def side_route(mains):
    """Centre-out: first main head -> throat, then alternating; loop k at throat if k even (0-based), else head."""
    out, loops = [], []
    for k, m in enumerate(mains):
        d = "head->throat" if k % 2 == 0 else "throat->head"
        out.append({"main": m, "dir": d, **main_len(m)})
        if k + 1 < len(mains):
            end = "throat" if k % 2 == 0 else "head"
            a, b = f"{m}-{end}", f"{mains[k + 1]}-{end}"
            loops.append({"from": a, "to": b, "labels": f"{label(a)} -> {label(b)}", **outside_path(a, b)})
    last_exit = f"{mains[-1]}-head" if len(mains) % 2 == 0 else f"{mains[-1]}-throat"
    return out, loops, last_exit


def tie_off(exit_hole, tie_hole):
    p = outside_path(exit_hole, tie_hole)
    return {"from": exit_hole, "to": tie_hole, "labels": f"{label(exit_hole)} -> {label(tie_hole)}",
            "along_frame_mm": p["along_frame_mm"], "chord_mm": p["chord_mm"],
            "tie_hole_length_mm": H[tie_hole]["length"] * 1e3}


def pulled_through(side_mm, mains, loops_mm, start_used_mm=0.0):
    """String drawn through holes when the remaining length trails the working end (hand over hand), per main.
    After main k is entered, everything not yet installed passes through that main's two holes."""
    used, rows = start_used_mm, []
    for k, m in enumerate(mains):
        remaining_before = side_mm - used
        used += m["total_mm"] + (loops_mm[k - 1] if k > 0 else 0.0)
        remaining_after = side_mm - used
        rows.append({"main": m["main"], "tail_drawn_through_mm": max(remaining_after, 0.0),
                     "strokes_150mm": int(np.ceil(max(remaining_after, 0.0) / (STROKE * 1e3)))})
    return rows


def main():
    rA, lA, exA = side_route(MAINS_A)
    rB, lB, exB = side_route(MAINS_B)
    head_link = {"from": "M08-head", "to": "M09-head", "labels": "1H left -> 1H right",
                 **outside_path("M08-head", "M09-head")}
    tieA = tie_off(exA, "M04-head")       # Wilson: tie off mains at 5H (M04-head = 5H left, M13-head = 5H right)
    tieB = tie_off(exB, "M13-head")
    assert label("M04-head").startswith("5H") and label("M13-head").startswith("5H")
    assert label(exA).startswith("9H") and label(exB).startswith("9H")

    mains_mm = sum(m["total_mm"] for m in rA + rB)
    loops_geo = sum(l["along_frame_mm"] for l in lA + lB) + head_link["along_frame_mm"]
    out = {
        "racket": D["model"], "rules": D["stringing_rules_2019_diagram"],
        "mains": rA[::-1] + rB, "loops_side_A": lA, "loops_side_B": lB, "head_link": head_link,
        "last_exit": {"A": exA, "B": exB}, "tie_off": {"A": tieA, "B": tieB},
        "totals_mm": {"16_mains": mains_mm, "mains_A": sum(m["total_mm"] for m in rA),
                      "mains_B": sum(m["total_mm"] for m in rB),
                      "loops_geometric_14_plus_head_link": loops_geo,
                      "loops_A_geo": sum(l["along_frame_mm"] for l in lA),
                      "loops_B_geo": sum(l["along_frame_mm"] for l in lB)},
    }
    print(json.dumps(out["totals_mm"], indent=1))
    for m in out["mains"]:
        print(f"{m['main']} {m['head']:9s}/{m['throat']:9s} bed {m['bed_mm']:6.1f} holes {m['holes_mm']:5.1f} "
              f"total {m['total_mm']:6.1f}")
    for l in lA + lB + [head_link]:
        print(f"loop {l['labels']:22s} chord {l['chord_mm']:5.1f} along frame {l['along_frame_mm']:5.1f} ({l.get('outline')})")
    print("tie-off", json.dumps(tieA), json.dumps(tieB))
    (HERE / "string_length_study.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
