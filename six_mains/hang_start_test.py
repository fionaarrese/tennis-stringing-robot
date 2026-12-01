r"""
hang_start_test.py - realistic start without the artificial tray and start guide (option 2, 2026-11-12), then the
two-clamp experiment A2 .. A11 and step L in the two-rail TF7000 model.

The start is prepared like a human stringer would (user's choice, 2026-11-12): end B is already in M09-head and held by
the fixed TF7000 clamp (model clamp B), the Panda holds end A 15 mm from its tip in front of M08-head, and the unused
middle of the string hangs freely beside the head end of the machine. It is built from tail_method's state after A1
(the same ends, held the same way), with the tray and the start guide removed from the simulation; the string falls
and is let settle:

  1. natural phase (NATURAL_S, unchanged physics): how fast does the hanging string come to rest by itself?
  2. setup drag (until it is at rest, at most DRAG_MAX_S): string speeds x VEL_KEEP per millisecond, as in the
     original start-state setup (four_mains/settle_start.py). Setup only - switched off before the robot starts.
  3. check (CHECK_S, unchanged physics): the string must lie still (no piece moves more than CHECK_MOVE); resting
     contact with the racket supports is allowed, WRAPPING is not (the string must not turn more than WRAP_DEG around
     a support within +-WRAP_ARC along itself), no string-support/frame overlap above 0.625 mm, no string touching the
     robot away from its grip, no tangling (string-on-string contacts <= TANGLE_MAX), end A unmoved in the fingers
     and end B unmoved in the fixed clamp (< END_MOVE).
Then the start is saved as checkpoints/hang_start/after_A1.pkl and, only if every check passed, the robot runs
A2 .. A11 (tail_method / tip_holder_test2: tilted A9 carry and A10 push, tip holder closes in A11) and step L
(tip_holder_test4: grip and pull along the same line, safety monitor 4 N / 1 mm / 1.5 mm).

Unchanged: string physics (pieces, stiffness, the x~200 mass scale with gravity compensation, damping), V-groove
fingertips, 0.5 ms, all validation limits.

    .venv\Scripts\python.exe six_mains\hang_start_test.py --settle        (build and check the start, then stop)
    .venv\Scripts\python.exe six_mains\hang_start_test.py                 (A2 .. L from the checked start)
"""
import argparse
import json
import math
import time

import numpy as np

import tip_holder_test5 as T5           # two-rail TF7000, tray + guide removed in __init__, aligned pull, monitor
from tip_holder_test5 import TM, T, CKPT, THT
from settle_start import string_dofs

OUT = CKPT / "hang_start"
TAG = "_hang_start"
RESULT = TM.RESULTS / "hang_start_settle.json"
NATURAL_S, SAMPLE_S = 10.0, 0.5
DRAG_MAX_S, VEL_KEEP, REST_SPEED = 40.0, 0.995, 0.002     # m/s: at rest when no piece moves faster
# Try 1 (0.995/ms = 5 /s) was ~11x overdamped for the hanging loop, whose pendulum period is ~28 s in the simulation
# (x~200 inertia: free motion ~14x slower than real): the string crept toward rest with a ~100 s time constant and was
# still moving (38 mm/s, accelerating) in the check. Near-critical setup drag for that swing: 0.9995/ms (0.5 /s).
CHECK_S, CHECK_MOVE = 5.0, 0.005
WRAP_DEG, WRAP_ARC = 90.0, 0.020
TANGLE_MAX, END_MOVE = 2, 0.0005


class HangRun(T5.TipHolderRun5):
    STEPS = [s for s in T5.TipHolderRun5.STEPS if s[0] not in ("G", "H")]

    # ---- the start ------------------------------------------------------------------------------------------
    def _pts(self):
        return self.S.string_points("A").copy()                      # end B ... end A

    def _support_report(self):
        """Contacts of the string with supports / robot / itself, and wrapping angles at the supports."""
        S, m, d = self.S, self.S.model, self.S.data
        rep = self._contact_report()
        pts = self._pts()
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        names = [m.geom(g).name for g in range(m.ngeom)]
        wraps, deepest = [], 0.0
        n = len(pts) - 1
        for c in d.contact[:d.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if names[a].startswith("string_g") and names[b].startswith(("tf7000_pad_", "tf7000_lip_", "tf7000_post_",
                                                                            "tf7000_arm_", "racket")):
                    deepest = max(deepest, -c.dist)
                    if names[b].startswith("racket"):
                        continue
                    k = int(names[a][8:])
                    s0 = arc[min(k, n)]
                    i0 = int(np.searchsorted(arc, s0 - WRAP_ARC))
                    i1 = min(int(np.searchsorted(arc, s0 + WRAP_ARC)), n)
                    t0 = pts[min(i0 + 1, n)] - pts[max(i0, 0)]
                    t1 = pts[i1] - pts[max(i1 - 1, 0)]
                    ang = math.degrees(math.acos(np.clip(t0 @ t1 / (np.linalg.norm(t0) * np.linalg.norm(t1)), -1, 1)))
                    wraps.append({"support": names[b], "piece": k, "turn_deg_over_40mm": round(ang, 1)})
        rep["support_contacts"] = wraps
        rep["max_turn_at_a_support_deg"] = max([w["turn_deg_over_40mm"] for w in wraps], default=0.0)
        rep["deepest_overlap_with_supports_or_frame_mm"] = round(deepest * 1000, 3)
        # robot contacts away from the grip (end A's last 70 mm are in or near the fingers)
        rob = [x for x in rep["robot"]]
        rep["robot_contacts_away_from_grip"] = []
        sid = self._sid
        for c in d.contact[:d.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if sid[a] >= 0 and self._cls[b][0] == "robot" and sid[a] < n - 30:
                    rep["robot_contacts_away_from_grip"].append({"piece": int(sid[a]), "robot": self._cls[b][1]})
        rep["robot"] = rob
        return rep

    def build_start(self, source=None, out_dir=None, result=None):
        source, out_dir, result = source or TM.OUT / "after_A1.pkl", out_dir or OUT, result or RESULT
        S, m, d = self.S, self.S.model, self.S.data
        extra = S.load(source)                    # end B clamped in M09-head, end A in the fingers
        out = {"source": "tail_method checkpoint after A1 (B1-B3 and A1 done), tray and start guide removed",
               "removed_geoms": self.removed, "t0": round(d.time, 3)}
        self.set_side("A")
        S.active = "A"
        grip0 = self.grip_point_arc()
        endB0 = self.end_B_to_clamp_B_mm()
        sdofs = string_dofs(m, range(len(self._pts()) - 1))[1]

        def sample_phase(seconds, label, drag):
            rows, p = [], self._pts()
            t_end = d.time + seconds
            keep = VEL_KEEP ** (m.opt.timestep / 0.001)
            while d.time < t_end - 1e-9:
                t_s = d.time + SAMPLE_S
                while d.time < t_s - 1e-9:
                    S.step(label)
                    if drag:
                        d.qvel[sdofs] *= keep
                q = self._pts()
                rows.append({"t": round(d.time, 2), "max_move_mm": round(float(np.linalg.norm(q - p, axis=1).max()) * 1000, 1),
                             "max_speed_mm_s": round(float(np.linalg.norm(q - p, axis=1).max()) / SAMPLE_S * 1000, 1),
                             "lowest_z_m": round(float(q[:, 2].min()), 3)})
                p = q
                if drag and len(rows) >= 2 and max(r["max_speed_mm_s"] for r in rows[-2:]) < REST_SPEED * 1000:
                    break
            return rows

        S.mark("start: the unused string falls and hangs (tray and guide removed)")
        if NATURAL_S > 0:
            nat = sample_phase(NATURAL_S, "start: the string hangs (natural)", False)
        else:
            nat = [{"t": round(d.time, 2), "max_move_mm": 0.0, "max_speed_mm_s": 0.0, "lowest_z_m": None}]
        sp = [r["max_speed_mm_s"] for r in nat]
        k = int(np.argmax(sp))
        decay = None
        if k < len(sp) - 2 and sp[-1] > 0:
            decay = round((nat[-1]["t"] - nat[k]["t"]) * math.log(2) / max(1e-9, math.log(sp[k] / sp[-1])), 1)
        out["natural"] = {"seconds": NATURAL_S, "samples": nat, "peak_speed_mm_s": sp[k],
                          "speed_halving_time_s": decay}
        S.mark("start: setup drag (string speeds x0.995 per ms) until the string is at rest")
        dr = sample_phase(DRAG_MAX_S, "start: setup drag", True)
        out["setup_drag"] = {"velocity_keep_per_ms": VEL_KEEP, "seconds": round(dr[-1]["t"] - nat[-1]["t"], 1), "at_rest": dr[-1]["max_speed_mm_s"] < REST_SPEED * 1000,
                             "final_speed_mm_s": dr[-1]["max_speed_mm_s"]}
        S.mark("start: check with unchanged physics")
        before = self._support_report()
        p0 = self._pts()
        chk = sample_phase(CHECK_S, "start: check (unchanged physics)", False)
        p1 = self._pts()
        after = self._support_report()
        self.set_side("A")
        S.active = "A"
        out["check"] = {"seconds": CHECK_S, "largest_move_mm": round(float(np.linalg.norm(p1 - p0, axis=1).max()) * 1000, 2),
                        "samples": chk, "contacts": after,
                        "end_A_slip_in_fingers_mm": round(abs(self.grip_point_arc() - grip0) * 1000, 3),
                        "end_B_moved_in_fixed_clamp_mm": round(self.end_B_to_clamp_B_mm() - endB0, 3),
                        "lowest_string_point_z_m": round(float(p1[:, 2].min()), 3)}
        c = out["check"]
        problems = []
        if c["largest_move_mm"] > CHECK_MOVE * 1000:
            problems.append(f"not at rest: moved {c['largest_move_mm']} mm in {CHECK_S:.0f} s")
        if after["max_turn_at_a_support_deg"] > WRAP_DEG:
            problems.append(f"wraps around a support ({after['max_turn_at_a_support_deg']} deg)")
        if after["deepest_overlap_with_supports_or_frame_mm"] > 0.625:
            problems.append(f"overlap {after['deepest_overlap_with_supports_or_frame_mm']} mm with a support/frame")
        if after["robot_contacts_away_from_grip"]:
            problems.append(f"touches the robot away from the grip: {after['robot_contacts_away_from_grip'][:3]}")
        if after["self_touch"] > TANGLE_MAX:
            problems.append(f"tangled: touches itself at {after['self_touch']} places")
        if c["end_A_slip_in_fingers_mm"] > END_MOVE * 1000 or abs(c["end_B_moved_in_fixed_clamp_mm"]) > END_MOVE * 1000:
            problems.append("an end moved in the fingers or the fixed clamp")
        out["problems"] = problems
        out["valid"] = not problems
        out["string_physics"] = {"mass_scale_note": "every piece has ~200x the real mass; gravity compensation keeps the "
                                 "real weight (~2 g/m), so free motion under gravity runs ~14x slower than real",
                                 "joint_damping": float(m.dof_damping[sdofs[0]])}
        extra = dict(extra)
        extra["notes"] = dict(extra.get("notes", {}))
        extra["notes"]["start"] = {"kind": "stringer-prepared, unused string hanging (no tray, no start guide)",
                                   "settle_summary": {k: out[k] for k in ("natural", "setup_drag") if k in out}}
        out_dir.mkdir(parents=True, exist_ok=True)
        S.save(out_dir / "after_A1.pkl", extra=extra)
        result.write_text(json.dumps(out, indent=1, default=float))
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settle", action="store_true")
    ap.add_argument("--natural", type=float, default=NATURAL_S)
    ap.add_argument("--drag-keep", type=float, default=VEL_KEEP)
    ap.add_argument("--drag-max", type=float, default=DRAG_MAX_S)
    ap.add_argument("--rest-mm-s", type=float, default=REST_SPEED * 1000)
    ap.add_argument("--from", dest="start", default="A2")
    ap.add_argument("--to", dest="stop", default="L")
    a = ap.parse_args()
    t0 = time.time()
    NATURAL_S, VEL_KEEP, DRAG_MAX_S, REST_SPEED = a.natural, a.drag_keep, a.drag_max, a.rest_mm_s / 1000
    if a.settle:
        run = HangRun(OUT, OUT, TAG)
        res = run.build_start()
        print(json.dumps({k: v for k, v in res.items() if k not in ("removed_geoms",)}, indent=1, default=float)[:6000])
    else:
        if not json.loads(RESULT.read_text()).get("valid"):
            raise SystemExit("the start state did not pass its checks - not running the robot steps")
        run = HangRun(OUT, OUT, TAG)
        summary = run.run(a.start, a.stop, TM.START)
        print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
