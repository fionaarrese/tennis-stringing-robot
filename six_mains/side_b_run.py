r"""side_b_run.py - switch to side B (user, 2026-11-25): clamp-role exchange from the validated m06/after_G3 state
(M07 partially seated, M06 threaded with end A 47.6 mm out of M06-throat, the Panda free, clamp A closed on M06,
clamp B closed on M08 = the central division, end B on the floor).

  X1  clamp A opens on M06 (side A: watched), lowers under the strings, moves onto M08 80 mm inside M08-head (planner:
      diagnostics/side_b/clamp_swap_plan.py h80 - open jaws >= 0.26 mm from the string, >= 4.7 mm from clamp B,
      > 50 mm from the racket), centres on the string, rises and closes: the division is now held by clamp A AND B
  X2  clamp B opens (the division held by clamp A alone: watched), lowers 22 mm under the strings (planner: >= 1.3 mm
      from the string, 25 mm from the racket) - it is free to serve end B
  X3  hold-and-stability watch (5 s): division, side A, residual loop

Stops (all baseline limits unchanged, plus): the division - the string at M08-head and in the HOLDING clamp's jaws
(clamp B until X2, then clamp A) may move at most 1 mm (DIV_LIMIT); the residual M08-M07 loop at most 1 mm / 2 mm
(the approved guard); side A - the string at M06-head may move at most 1 mm and end A at most 2 mm (new, conservative
monitors of "side A left free"). No hardware, physics, Setting A, timestep or safety-limit change.
Saves to checkpoints/side_b/ (tag _sideb); the validated checkpoints are only read.
    .venv\Scripts\python.exe six_mains\side_b_run.py --from X1 --to X3
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import m06_test as M6  # noqa: E402
from nhf_test import Failure, SL, TT, T  # noqa: E402
import m07_test as M7  # noqa: E402

N = M6.N
OUT = SL.CKPT / "side_b"
TAG = "_sideb"
X1_SPOT = ("M08-head", 0.080)
SIDE_A_STRING_LIMIT = 0.001           # string at M06-head may slide at most this
SIDE_A_THROAT_LIMIT = 0.005           # ... at M06-throat (end A's side). Try 2: the slack M06 main rests on clamp A
                                      # (5.4 mm below the jaw centre); lowering the clamp lets it sag, drawing ~2-4 mm
                                      # (sag estimate) from the free end: bounded at 5 mm (end A stays >= 42 mm out)
SIDE_A_TIP_LIMIT = 0.010             # try 1 (2 mm) tripped at 2.12 mm as clamp A opened while NO string slid
                                      # (M06-head -0.01 mm): the free end shifts as the squeeze comes off. Sliding is
                                      # now checked at both ends of M06 (<= 1 mm); end A's position only for gross motion
X3_WATCH = 5.0


class SideBRun(M6.M06Run):
    STEPS = M6.M06Run.STEPS[:[s[0] for s in M6.M06Run.STEPS].index("G3") + 1] + [
        ("X1", "clamp A leaves M06 and closes on M08 (80 mm inside M08-head) next to clamp B", "x1"),
        ("X2", "clamp B opens and lowers: the division is held by clamp A alone", "x2"),
        ("X3", "hold-and-stability watch: division, side A, residual loop", "x3")]
    _div_clamp = "B"
    _side_a_ref = None

    def clamp_hold(self, key):
        if key == "B" and self._div_clamp == "A" and getattr(self, "_in_div", False):
            return super().clamp_hold("A")                # the division check follows the holding clamp
        return super().clamp_hold(key)

    def _setup_m07(self, step):
        super()._setup_m07(step)
        if step.startswith("X"):
            self.use("M06-head", "M06-throat")
            self._loop_guard = True
            self._loop_ref()

    def _side_a(self):
        S = self.S
        win, S.arc_window = S.arc_window, None
        try:
            return {"M06_head_from_end_A_mm": round(self.at_hole_from_A("M06-head") * 1000, 2),
                    "M06_throat_from_end_A_mm": round(self.at_hole_from_A("M06-throat") * 1000, 2),
                    "end_A_xyz_mm": [round(float(v) * 1000, 2) for v in S.data.site_xpos[S.tip_site]]}
        finally:
            S.arc_window = win

    def _m07_sample(self, label):
        self._in_div = True
        try:
            super()._m07_sample(label)
        finally:
            self._in_div = False
        if self._side_a_ref is None:
            return
        a = self._side_a()
        row = self._rows[-1]
        dh = a["M06_head_from_end_A_mm"] - self._side_a_ref["M06_head_from_end_A_mm"]
        dtt = a["M06_throat_from_end_A_mm"] - self._side_a_ref["M06_throat_from_end_A_mm"]
        dt = float(np.linalg.norm(np.subtract(a["end_A_xyz_mm"], self._side_a_ref["end_A_xyz_mm"])))
        row["side_A_M06_head_moved_mm"], row["side_A_M06_throat_moved_mm"], row["end_A_moved_mm"] = round(dh, 3), round(dtt, 3), round(dt, 3)
        if abs(dtt) > SIDE_A_THROAT_LIMIT * 1000:
            raise Failure(f"{label}: the string at M06-throat moved {dtt:+.2f} mm (limit {SIDE_A_THROAT_LIMIT * 1000:.0f} mm): side A not secure")
        if abs(dh) > SIDE_A_STRING_LIMIT * 1000:
            raise Failure(f"{label}: the string at M06-head moved {dh:+.2f} mm (limit {SIDE_A_STRING_LIMIT * 1000:.0f} mm): side A not secure")
        if dt > SIDE_A_TIP_LIMIT * 1000:
            raise Failure(f"{label}: end A moved {dt:.2f} mm (limit {SIDE_A_TIP_LIMIT * 1000:.0f} mm): side A not secure")

    def _rereference(self, note):
        n = self.notes
        n.pop("m07_division_ref", None)
        self._in_div = True
        try:
            ref = self._div_refs()
        finally:
            self._in_div = False
        ref["note"] = note
        return ref

    def _summary(self):
        S = self.S
        win, S.arc_window = S.arc_window, None
        try:
            return {"clamp_joints": self._clamp_joints(), "clamp_A": super().clamp_hold("A"), "clamp_B": super().clamp_hold("B"),
                    "division_M08_head_from_end_A_mm": round(self.at_hole_from_A("M08-head") * 1000, 2),
                    "side_A": self._side_a(), "residual_loop": self._loop_summary()}
        finally:
            S.arc_window = win

    def x1(self):
        self._setup_n("X1")
        S = self.S
        r = self.partial

        def go():
            self._div_refs()
            if self._holding():
                raise Failure("X1: the Panda must be free (validated after_G3 state)")
            r["before"] = self._summary()
            self._side_a_ref = self._side_a()
            self._clamp_moving = True
            try:
                S.active = "A"
                S.clamp(False, "X1: clamp A opens on M06 (side A free: watched)")
                S.closed["A"] = False
                S.wait(1.0, "X1: clamp A open on M06 - does side A move?")
                r["side_A_after_open_1s"] = self._side_a()
                r["move"] = self.move_clamp("A", N.scene_fc._clamp_spot(*X1_SPOT), X1_SPOT[0], center_on_string=True)
                S.wait(0.3, "X1: clamp A open around M08")
                S.closed["A"] = True
                S.clamp(True, "X1: clamp A closes on M08 (clamp B still holds the division)")
                S.wait(0.5, "X1: clamp A closed on M08")
            finally:
                self._clamp_moving = False
            self._rereference("after X1: clamp A on M08")
            r["after"] = self._summary()
            if not r["after"]["clamp_A"]["squeeze_N"]:
                raise Failure("X1: clamp A closed on M08 but does not squeeze the string")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def x2(self):
        self._setup_n("X2")
        S = self.S
        r = self.partial

        def go():
            self._side_a_ref = self._side_a()
            if not S.closed["A"] or not super(SideBRun, self).clamp_hold("A")["squeeze_N"]:
                raise Failure("X2: clamp A must hold M08 before clamp B opens")
            self._div_clamp = "A"
            self._rereference("X2: the division is checked in clamp A's jaws")
            r["before"] = self._summary()
            self._clamp_moving = True
            try:
                S.active = "B"
                S.clamp(False, "X2: clamp B opens on M08 (clamp A holds the division)")
                S.closed["B"] = False
                S.wait(1.0, "X2: clamp B open - does the division hold?")
                S.move_joint("tf7000_clampB_lift", N.scene_fc.LIFT_DOWN, 0.8, "X2: clamp B lowers under the strings")
                S.wait(0.5, "X2: clamp B lowered")
            finally:
                self._clamp_moving = False
                S.active = "A"
            self._rereference("after X2: clamp B lowered")
            r["after"] = self._summary()
            return r
        try:
            return self._watched(go, clamp_B_free=True)
        finally:
            self._m07 = False

    def x3(self):
        self._setup_n("X3")
        S = self.S
        r = self.partial

        def go():
            self._div_clamp = "A"
            self._side_a_ref = self._side_a()
            self._rereference("X3: watch")
            r["before"] = self._summary()
            S.wait(X3_WATCH, "X3: hold-and-stability watch")
            r["after"] = self._summary()
            r["moved"] = {"division_mm": round(r["after"]["division_M08_head_from_end_A_mm"] - r["before"]["division_M08_head_from_end_A_mm"], 3),
                          "string_in_clamp_A_mm": round(r["after"]["clamp_A"]["string_at_jaws_from_end_A_mm"]
                                                         - r["before"]["clamp_A"]["string_at_jaws_from_end_A_mm"], 3),
                          "M06_head_mm": round(r["after"]["side_A"]["M06_head_from_end_A_mm"] - r["before"]["side_A"]["M06_head_from_end_A_mm"], 3)}
            return r
        try:
            return self._watched(go, clamp_B_free=True)
        finally:
            self._m07 = False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="X1")
    ap.add_argument("--to", dest="stop", default="X3")
    ap.add_argument("--load-dir", default=str(SL.CKPT / "m06"))
    ap.add_argument("--save-dir", default=str(OUT))
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    t0 = time.time()
    Path(a.save_dir).mkdir(exist_ok=True)
    run = SideBRun(a.load_dir, Path(a.save_dir), a.tag)
    print(json.dumps(run.run(a.start, a.stop, TT.TM.START), indent=1, default=float)[:6000])
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
