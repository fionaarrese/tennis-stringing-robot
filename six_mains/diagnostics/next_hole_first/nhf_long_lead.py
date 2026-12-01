r"""nhf_long_lead.py - PLANNER ONLY (mj_step disabled; reads checkpoints/nhf/after_P2.pkl; writes nhf_long_lead.json).
After N3 tries 1-2 (2026-11-22): a released end in M06-head springs back out of the bore (stiff U-loop + loop weight;
the bore gives no axial hold), so the end must be held until clamp A closes on M06 -> ONE push of ~108 mm with the grip
~106 mm behind the tip. Checks: (a) walk-back regrips along the straight tail (15 mm slides, clamp A on M07),
(b) a second pull with lead 106 mm to a ~420 mm tail (reach, collisions) for several pull lines, (c) carry to the
pre-push pose 112 mm in front of M06-head, (d) the 108 mm push, (e) release openings at the push end."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "m07_feasibility"))
import m07_feasibility as F  # noqa: E402
from m07_feasibility import (TT, THT, CLOSED_PLAN, OPEN, goto_q, place_segments, place_strings, poly_segs, clear,
                             unit, WALL_CLEAR, scene_fc)  # noqa: E402
import step_L_test as SL  # noqa: E402
from ms_core import pinch_rot  # noqa: E402

CK = SL.CKPT / "nhf" / "after_P2.pkl"
LEAD = 0.106


def main():
    t0 = time.time()
    run = F.setup()
    S, P = run.S, run.P
    extra = S.load(CK)
    run.notes, run.flags = extra["notes"], extra["flags"]
    run.set_side(extra["side"])
    S.active = "A"
    P.sync(S)
    q0 = S.q_cmd.copy()
    H = {n: scene_fc.hole_world(n) for n in ("M06-head", "M07-head", "M07-throat", "M08-head", "M08-throat")}
    h6, h7 = H["M06-head"], H["M07-head"]
    out7, f6 = -h7["dir"], h6["dir"]
    pts, arc = F.arcs(S)
    a7h, a7t, a8t, a8h = (S.arc_from_A(H[n]["entry"])[0] for n in ("M07-head", "M07-throat", "M08-throat", "M08-head"))
    fixed = poly_segs(pts, (arc > a7h + 0.013) & (arc < a8h - 0.013)) + poly_segs(pts, arc > a8h + 0.002)
    R = {"start": str(CK), "tail_mm": round(a7h * 1000, 1), "pad_mm": (S.pad() * 1000).round(1).tolist(),
         "grip_behind_tip_mm": round(float(S.arc_from_tip(S.pad())[0]) * 1000, 1)}
    rot_t = pinch_rot(out7)
    # (a) walk back along the straight tail: pad from lead 18 to lead 106 (toward M07-head)
    tip = pts[0]
    lead0 = R["grip_behind_tip_mm"] / 1000
    p_wb = S.pad() + (-out7) * (LEAD - lead0)
    try:
        place_strings(run, lambda s: s < a7h + 0.02)
        qs = P.line(q0, p_wb, rot_t, OPEN, "walk back (open, normal opening)")
        R["a_walk_back"] = {"ok": True, "pad_after_mm": (p_wb * 1000).round(1).tolist(), "clearance": clear(run, qs)}
        q_wb = qs[-1]
    except THT.Failure as e:
        R["a_walk_back"] = {"ok": False, "why": str(e)[:200]}
        q_wb = q0
    # (b) second pull: lead 106, tail 218 -> 420 mm: hand travels ~200 mm; pull lines
    rows = []
    best = None
    for hd, rise in ((0, 0), (0, -10), (-20, -10), (-30, -20), (-30, 0), (-45, -20), (0, -25), (-60, -20), (-45, 0)):
        c = math.radians(hd)
        hz = unit(out7 * math.cos(c) + np.array([1.0, 0, 0]) * math.sin(c))
        d = hz * math.cos(math.radians(rise)) + np.array([0, 0, math.sin(math.radians(rise))])
        row = {"heading": hd, "rise": rise}
        for L in (0.200, 0.250, 0.150):
            try:
                place_segments(P, fixed)
                qs = P.line(q_wb, p_wb + d * L, pinch_rot(d) if hd or rise else rot_t, CLOSED_PLAN, "second pull")
                row.update({"ok": True, "pull_mm": round(L * 1000), "clearance": clear(run, qs)})
                if best is None:
                    best = (qs[-1], p_wb + d * L, L, hd, rise)
                break
            except THT.Failure as e:
                row.update({"ok": False, "why": str(e)[:160]})
        rows.append(row)
    R["b_second_pull"] = rows
    # (c) carry to 112 mm in front of M06-head and (d) the 108 mm push, (e) release openings
    rot6 = pinch_rot(f6)
    pre = h6["entry"] - f6 * (LEAD + 0.006)
    limit = h6["entry"] - f6 * WALL_CLEAR
    if best is not None:
        q_b = best[0]
        try:
            place_segments(P, fixed)
            qq = goto_q(P, q_b, pre + [0, 0, 0.05], rot6, CLOSED_PLAN, "carry (hand turns 180 deg)")
            qq += P.line(qq[-1], pre, rot6, CLOSED_PLAN, "lower in front of M06-head")
            qp = P.line(qq[-1], limit, rot6, CLOSED_PLAN, "ONE push 108 mm")
            R["c_carry"] = {"ok": True, "from_pull": {"heading": best[3], "rise": best[4], "pull_mm": round(best[2] * 1000)},
                            "clearance": clear(run, qq)}
            R["d_push"] = {"ok": True, "push_mm": round(float(np.linalg.norm(limit - pre)) * 1000, 1), "clearance": clear(run, qp)}
            R["e_release_at_push_end"] = {f"{w * 1000:.1f}": P.collision(qp[-1], w) or "ok" for w in (0.0035, 0.0045, 0.0056)}
        except THT.Failure as e:
            R["c_carry"] = {"ok": False, "why": str(e)[:200]}
    R["tail_after_second_pull_mm"] = None if best is None else round((a7h + best[2]) * 1000)
    R["loop_after_push_estimate_mm"] = None if best is None else round((a7h + best[2] - 0.093) * 1000)
    R["wall_s"] = round(time.time() - t0, 1)
    (HERE / "nhf_long_lead.json").write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float)[:20000])


if __name__ == "__main__":
    main()
