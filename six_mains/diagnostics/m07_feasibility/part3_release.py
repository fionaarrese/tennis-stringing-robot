"""part3_release.py - PLANNER ONLY: release openings at the A14 push end vs distance from M07-head's inner end."""
import json, numpy as np
import m07_feasibility as F
from m07_feasibility import TT, THT, CLOSED_PLAN, OPEN, goto_q, place_segments, poly_segs, scene_fc, HERE
run = F.setup(); S, P = run.S, run.P; P.sync(S); q0 = S.q_cmd.copy()
h7t, h7h, h8h, h8t = (scene_fc.hole_world(n) for n in ("M07-throat", "M07-head", "M08-head", "M08-throat"))
fwd = h7t["dir"]; pts, arc = F.arcs(S)
a8t, a8h = S.arc_from_A(h8t["entry"])[0], S.arc_from_A(h8h["entry"])[0]
segs = poly_segs(pts, (arc > a8h + 0.002) | ((arc > a8t + 0.013) & (arc < a8h - 0.013)))
rot = TT.TILTED_ROT(fwd, 0.0)[0]; out = {}
for wall in (0.004, 0.005, 0.006, 0.007, 0.008, 0.010):
    p_reg = np.array([h7t["entry"][0], (h7h["exit"] - fwd * (wall + 0.034))[1], h7t["entry"][2]])
    pe = np.array([p_reg[0], (h7h["exit"] - fwd * wall)[1], p_reg[2]])
    place_segments(P, segs)
    try:
        qq = goto_q(P, q0, p_reg + [0, 0, 0.03], rot, OPEN, "above"); qq += P.line(qq[-1], p_reg, rot, OPEN, "down")
        qq += P.line(qq[-1], pe, rot, CLOSED_PLAN, "push")
        out[f"{wall*1000:.0f}_mm"] = {f"{w*1000:.1f}": (P.collision(qq[-1], w) or "ok") for w in (0.015, 0.012, 0.010, 0.0056, 0.003)}
    except THT.Failure as e:
        out[f"{wall*1000:.0f}_mm"] = str(e)
(HERE / "part3_release.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
