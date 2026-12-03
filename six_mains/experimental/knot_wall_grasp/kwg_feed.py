r"""kwg_feed.py - continue the autonomous 5H feed from _t3 after_F1 (copied unchanged to checkpoints/knot_wall_grasp/dual_w0_after_F1.pkl)
with a DEPTH-VERIFIED Panda 2 grasp. Diagnosis of _t4 (probe_t4.py): the planned grasp point (sX 120) is ~45 mm from every
solid, the string was NOT pushed sideways (finger axis offset 0.9 mm) but ended 3.7 mm beyond the fingertip pad end along
the approach (pads cover approach -3..+3 mm), so the fingers closed past it. The new grasp only adds a pre-close check:
the string point between the open fingers is measured in the pad frame and the open hand is moved (ordinary straight
Cartesian moves, live collision checks, the 1 N open-hand limit) until the string sits ZT mm inside the pads and centred
between them; one retry with a deeper target if the close still misses. Everything else = kdo_feed (unchanged).
    .venv\Scripts\python.exe six_mains\experimental\knot_wall_grasp\kwg_feed.py --tag _w1 --to F2 --record
"""
import argparse
import json
import os
import sys

import numpy as np

from _paths import R, C, NEW_CK, RES, HERE
import kdo_feed as M   # noqa: E402
import kdo_core as O   # noqa: E402
import kdp_run as KR   # noqa: E402
import kdp_short as KSH  # noqa: E402

T = C.T
ZT = float(os.environ.get("KWG_ZT", "-2.0"))


def centred(run, k):
    """(y, z) mm of the string where it crosses the pad x axis (pad frame: x along the grasp, y finger axis, z approach)."""
    d = run.d
    Rh = d.site_xmat[run.A[k].pad_site].reshape(3, 3)
    rel = (run.tail() - run.pad(k)) @ Rh * 1000
    near = rel[np.abs(rel[:, 0]) < 8]
    if len(near) == 0:
        return None, Rh
    i = int(np.argmin(near[:, 1] ** 2 + near[:, 2] ** 2))
    return near[i], Rh


def install(run, log):
    orig = run.grasp

    def grasp(k, label):
        if k != 2:
            return orig(k, label)
        run.allow_tail = {2}
        for attempt, zt in enumerate((ZT, ZT - 1.5)):
            moves = []
            for it in range(6):
                r, Rh = centred(run, 2)
                if r is None:
                    raise T.Stop(f"{label}: no string within 8 mm of Panda 2's finger axis")
                ey, ez = r[1], r[2] - zt
                moves.append([round(float(x), 2) for x in r])
                if abs(ey) < 0.4 and abs(ez) < 0.6:
                    break
                if abs(ey) > 6 or abs(ez) > 12:
                    raise T.Stop(f"{label}: string {r.round(1).tolist()} too far from the open fingers")
                corr = Rh @ np.array([0.0, ey, ez]) * 1e-3
                run.carts(2, run.K_pad(2)[0] + corr, run.A[2].R, f"{label}: centre the string between the open fingers", speed=0.004, step_mm=0.5)
                run.wait(0.15, f"{label}: settle before close")
            r, _ = centred(run, 2)
            ent = {"attempt": attempt, "target_z_mm": zt, "centring": moves, "before_close_yz_mm": [round(float(r[1]), 2), round(float(r[2]), 2)]}
            log.append(ent)
            try:
                f = orig(k, label)
                ent["finger_N"] = f
                return f
            except T.Stop as e:
                ent["miss"] = str(e)[:120]
                if attempt == 1:
                    raise
                run.fingers(2, C.OPEN, f"{label}: re-open after the miss", ramp=0.4, wait=0.3)
    run.grasp = grasp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_w1")
    ap.add_argument("--to", default="F2")
    ap.add_argument("--from_ck", default="F1")
    ap.add_argument("--from_tag", default="_w0")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--plan", default="feed_plan_t3_live2.json")
    a = ap.parse_args()
    C.CK, C.RES = NEW_CK, RES
    plan = json.loads((RES / a.plan).read_text())
    pl = R.placement()
    run = R.make_run(a.tag, pl)
    rec = KSH.Rec30(run) if a.record else None
    glog = []
    install(run, glog)
    out = {"site": O.SITE, "plan": a.plan, "resume": f"{a.from_tag} after_{a.from_ck}", "grasp_log": glog, "stages": {}}
    k0 = plan.get("k0", 1)
    order = [a.from_ck] + [f"F{k}" for k in range(k0, k0 + len(plan["cycles"]))] + ["FS"]
    print("order", order, flush=True)
    KR.execute(run, M.stages(run, pl, plan, out), order, a, out, rec)
    print("grasp log", json.dumps(glog), flush=True)


if __name__ == "__main__":
    sys.argv[0] = __file__
    main()
