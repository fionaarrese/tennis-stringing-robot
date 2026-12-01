r"""kdp_short.py - dual-Panda tie-off with the SHORTEST feasible free tail (2026-11-27). Reuses kdp_core / kdp_run
(handoff stages H0-H6 incl. the sliding guide) unchanged; only the placement row, the tail and the output folders differ.
  placement: placement_short.json, Panda 2 base (0.35, 0.10) m, pedestal 0.70 m (as before), push approach from the +U side
             (the released loop springs toward +U: into the guide's palm instead of off the fingertips)
  tail:      tip 8 mm above the anchor, lead 90 mm (push depth 60 mm), loop top 40 mm above the grip -> see the log
Checkpoints: six_mains/checkpoints/knot_dual_panda_short/ (validated stages only: after_<stage>; failures are *_at_stop)
States for the video: states_<tag>.pkl (every 67 steps = 33.5 ms, ~30 fps).
    .venv\Scripts\python.exe six_mains\experimental\knot_dual_panda\kdp_short.py --tag _s1 --to H6 --record
"""
import argparse
import json
import math
import pickle

import numpy as np

import kdp_core as C
import kdp_run as KR

C.CK = C.SIX / "checkpoints" / "knot_dual_panda_short"
SEL = ((0.35, 0.1), 0.70)
LEAD = 90.0
TIP_V = 8.0
REC_EVERY = 67


class Rec30(KR.Rec):
    def __init__(self, run):
        self.run, self.states = run, []
        self._step = run.step

        def step(label):
            self._step(label)
            if run._k % REC_EVERY == 0:
                self.states.append((float(run.d.time), run.d.qpos.copy(), label))
        run.step = step


def placement():
    rows = json.loads((C.RES / "placement_short.json").read_text())
    pl = [r for r in rows if r.get("ok") and tuple(r["base"]) == SEL[0] and abs(r["base_z_m"] - SEL[1]) < 1e-6][0]
    pl["lead_mm"] = LEAD
    import os
    if os.environ.get("KDP_PULL"):                       # Strategy B: receiver pull direction override (V, W mm)
        pl["pull_to_VW"] = [float(v) for v in os.environ["KDP_PULL"].split(",")]
    return pl


def make_run(tag, pl):
    F = C.KS.Frame()
    pts = C.tail_points(F, lead=LEAD, tip_v=TIP_V)
    run = C.DualRun(pts, tag, tuple(pl["base"]), math.radians(pl["yaw_deg"]), bz2=pl["base_z_m"])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    run.tail_out_mm = round(float(seg.sum() - run.arc_at_point(F.hole["entry"])) * 1000, 1)
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_s1")
    ap.add_argument("--to", default="H6")
    ap.add_argument("--from_ck", default=None)
    ap.add_argument("--from_tag", default=None)
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    a.feed = False
    pl = placement()
    run = make_run(a.tag, pl)
    rec = Rec30(run) if a.record else None
    out = {"placement": {k: pl[k] for k in ("base", "base_z_m", "yaw_deg", "depth_mm", "lead_mm", "behind_mm", "pusher", "receiver",
                                            "P2_push_approach_local", "P1_recv_approach_local", "pull_to_VW", "handoff_clearance_mm")},
           "tail_pieces": run.n, "tail_out_of_mouth_mm": run.tail_out_mm, "stages": {}}
    print("tail out of the mouth", run.tail_out_mm, "mm,", run.n, "pieces", flush=True)
    KR.execute(run, KR.handoff_stages(run, pl, out), KR.ORDER_C, a, out, rec)


if __name__ == "__main__":
    main()
