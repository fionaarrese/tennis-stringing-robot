r"""
tip_holder_test5.py - step L with the unused string HANGING beside the machine (option 1, 2026-11-12).

Starting from test 2's after_A11 (tip held by model clamp A = the TF7000 tip holder at M07-throat; model clamp B =
the fixed central clamp holds end B on M09 at the head), in the two-rail TF7000 model:

  H  the white tray and the start guide are taken out of the simulation (collisions off, hidden) - they are artificial
     supports from the old method and do not exist on a real TF7000. The 2.6 m of unused string that lay coiled on
     the tray falls and hangs beside the head end of the machine. It is left to settle (until it moves less than
     SETTLE_MOVE per second, at most SETTLE_MAX s), then checked BEFORE any pulling:
       - no contact with the racket supports' pads, lips or posts (in an earlier run loose head-side string wrapped
         around the head support posts), contacts with the support arms / machine body are reported;
       - no contact with the robot;
       - no tangling: string-on-string contacts (pieces more than 3 apart) not more than before + 2;
       - no new string-racket contacts away from the holes;
       - the tip in the tip holder and end B in the fixed clamp unchanged (< 0.5 mm).
     Any failure stops the run before step L.
  L  feed end A's remaining string through M08 (tip_holder_test4: fingers and pull along the same line, safety
     monitor 4 N / 1 mm / 1.5 mm); the guide drop of test 4 is skipped (the guide is already gone).

Unchanged: string, V-groove fingertips, 0.5 ms, the 0.625 mm string-frame limit, grip-crush check, robot contacts.

    .venv\Scripts\python.exe six_mains\tip_holder_test5.py
"""
import argparse
import json
import time

import numpy as np

import tip_holder_test4 as T4          # two-rail TF7000 model, aligned pull, safety monitor
from tip_holder_test4 import TM, T, CKPT, T2, THT

OUT = CKPT / "tip_holder5"
TAG = "_tip_holder5"
SETTLE_MAX = 10.0           # s
SETTLE_STEP = 1.0           # s
SETTLE_MOVE = 0.005         # m per SETTLE_STEP: settled when no piece moves more than this
SUPPORT_NEAR_FRAME = ("tf7000_pad_", "tf7000_lip_", "tf7000_post_")
SUPPORT_LOW = ("tf7000_arm_", "tf7000_railbed")


def _remove_tray_and_guide(model):
    gone = []
    for g in range(model.ngeom):
        b = model.body(model.geom_bodyid[g]).name
        if b in ("fc_tray", "fc_start_guide"):
            model.geom_contype[g] = 0
            model.geom_conaffinity[g] = 0
            model.geom_rgba[g, 3] = 0.0
            gone.append(model.geom(g).name)
    return gone


class TipHolderRun5(T4.TipHolderRun4):
    STEPS = [s for s in T4.TipHolderRun4.STEPS if s[0] != "L"]
    STEPS = STEPS[:STEPS.index(next(s for s in STEPS if s[0] == "A12"))] + \
        [("H", "the tray and guide are removed: the unused string hangs beside the machine and settles", "hang_settle"),
         next(s for s in T4.TipHolderRun4.STEPS if s[0] == "L")] + \
        STEPS[STEPS.index(next(s for s in STEPS if s[0] == "A12")):]

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.removed = _remove_tray_and_guide(self.S.model)
        _remove_tray_and_guide(self.P.model)             # the planner must not avoid a tray that is not there

    # ---- H -----------------------------------------------------------------------------------------------------
    def _contact_report(self):
        S, m, d = self.S, self.S.model, self.S.data
        if not hasattr(self, "_cls"):
            names = [m.geom(g).name for g in range(m.ngeom)]
            body = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
            self._cls = []
            for g, (n, b) in enumerate(zip(names, body)):
                if n.startswith("string_g"):
                    c = ("string", int(n[8:]))
                elif n.startswith(SUPPORT_NEAR_FRAME):
                    c = ("support_near_frame", n)
                elif n.startswith(SUPPORT_LOW):
                    c = ("support_low", n)
                elif n.startswith("racket"):
                    c = ("racket", n)
                elif b.startswith("link") or b in ("hand", "left_finger", "right_finger"):
                    c = ("robot", b)
                elif n == "floor" or n.startswith("floor"):
                    c = ("floor", n)
                elif b.startswith("tf7000"):
                    c = ("machine", b)
                else:
                    c = ("other", n)
                self._cls.append(c)
        rep = {"support_near_frame": set(), "support_low": set(), "robot": set(), "machine": set(), "floor": 0,
               "self_touch": 0, "racket_away_from_holes": 0}
        _, on_racket, self_touch = self._string_state()
        rep["racket_away_from_holes"], rep["self_touch"] = on_racket, self_touch
        for c in d.contact[:d.ncon]:
            a, b = self._cls[c.geom1], self._cls[c.geom2]
            if a[0] != "string":
                a, b = b, a
            if a[0] != "string" or b[0] == "string":
                continue
            if b[0] in ("support_near_frame", "support_low", "robot", "machine"):
                rep[b[0]].add(b[1])
            elif b[0] == "floor":
                rep["floor"] += 1
        return {k: (sorted(v) if isinstance(v, set) else v) for k, v in rep.items()}

    def hang_settle(self):
        S = self.S
        r = self.partial
        r["removed_geoms"] = self.removed
        before = self._contact_report()
        tip0, endB0 = self.tip_beyond_holder_mm(), self.end_B_to_clamp_B_mm()
        r["before"] = before
        p = S.string_points("A").copy()
        moves, settled = [], False
        t0 = S.data.time
        while S.data.time - t0 < SETTLE_MAX - 1e-9:
            S.wait(SETTLE_STEP, "the unused string hangs and settles")
            q = S.string_points("A").copy()
            mv = float(np.linalg.norm(q - p, axis=1).max())
            moves.append(round(mv * 1000, 1))
            p = q
            if mv < SETTLE_MOVE:
                settled = True
                break
        after = self._contact_report()
        z = S.string_points("A")[:, 2]
        r.update({"settle_seconds": round(S.data.time - t0, 1), "settled": settled,
                  "largest_move_per_second_mm": moves, "after": after,
                  "lowest_string_point_z_m": round(float(z.min()), 3),
                  "tip_moved_in_tip_holder_mm": round(self.tip_beyond_holder_mm() - tip0, 2),
                  "end_B_moved_in_fixed_clamp_mm": round(self.end_B_to_clamp_B_mm() - endB0, 2)})
        problems = []
        if not settled:
            problems.append(f"still moving after {SETTLE_MAX:.0f} s")
        if after["support_near_frame"]:
            problems.append(f"touches the racket supports near the frame: {after['support_near_frame']}")
        if after["robot"]:
            problems.append(f"touches the robot: {after['robot']}")
        if after["self_touch"] > before["self_touch"] + 2:
            problems.append(f"tangling: string touches itself at {after['self_touch']} places (before {before['self_touch']})")
        if after["racket_away_from_holes"] > before["racket_away_from_holes"]:
            problems.append(f"new string-racket contacts away from the holes: {after['racket_away_from_holes']}")
        if abs(r["tip_moved_in_tip_holder_mm"]) > 0.5 or abs(r["end_B_moved_in_fixed_clamp_mm"]) > 0.5:
            problems.append("the tip or end B moved in its clamp")
        r["problems"] = problems
        if problems:
            raise THT.Failure("hanging string not safe: " + "; ".join(problems))
        return r

    # ---- L: no guide to drop -------------------------------------------------------------------------------------
    def guide_check(self):
        return {"guide": "removed in step H (tray and guide are not part of the machine)"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="H")
    ap.add_argument("--to", dest="stop", default="L")
    ap.add_argument("--load-dir", default=str(T2.OUT))
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    t0 = time.time()
    run = TipHolderRun5(a.load_dir, OUT, a.tag)
    summary = run.run(a.start, a.stop, TM.START)
    print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
