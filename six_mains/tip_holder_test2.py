r"""
tip_holder_test2.py - the M08 -> M07 transition of tip_holder_test.py with ONE change: step A9 (carry the tip around
the frame to M07-throat) approaches the hole with the string tilted down into it (2026-11-11).

Why: in the first test (tip_holder_test.py, run_console_tip_holder.txt) the hand lowered the string level with the
hole. Behind the fingers the string runs straight back along the hole axis and crosses the middle of the throat
about 68 mm behind the tip, where the throat surface is ~10 mm ABOVE the hole axis (racket_col_throat_0261 at
z = 1.0553 vs the hole at 1.045). The string was pressed onto that ridge, bent at the fingers, and the 47 mm of free
string ahead of them swung 8.6 mm sideways / 18 deg off line.

The change (as a human stringer does): the string is held tilted down into the hole by TILT_DEG. Behind the fingers
it then rises 68 mm x tan(14 deg) = 17 mm over the 10 mm ridge. 14 deg is below the 16.6 deg a 1.25 mm string can pass
straight through a 4 mm x 9.2 mm hole (racket/hole_data.json). The hand is posed by the same IK and the same
collision-checked planner (joint-space carry, then straight lines). Nothing else changes: string, fingertips, 0.5 ms,
limits.

    .venv\Scripts\python.exe six_mains\tip_holder_test2.py --from A9 --to A9      (Part 2: only the A9 test)
"""
import argparse
import json
import math
import time

import numpy as np

import tip_holder_test as THT
from tip_holder_test import TM, T, CKPT
from main_string_run import APPROACH_SPEED, CLOSED_PLAN
import two_mains_run as tm

OUT = CKPT / "tip_holder2"
TAG = "_tip_holder2"
TILT_DEG = 14.0
IN_HOLE = 0.005        # A10: tilted push until the tip is this far into the hole (of 9.2 mm), then level the hand
LEVEL_STEPS = 7        # A10: levelled in 2 deg steps while pushing on along the hole (the line planner keeps one
                       # hand orientation per straight line, so the tilt is reduced segment by segment)


def tilted_rot(forward, tilt_deg):
    """Like ms_core.pinch_rot (string along the hand x axis), but the string direction points tilt_deg below horizontal."""
    f = np.asarray(forward, float).copy()
    f[2] = 0
    f /= np.linalg.norm(f)
    a = math.radians(tilt_deg)
    x = f * math.cos(a) - np.array([0, 0, 1.0]) * math.sin(a)
    z = np.array([0, 0, -1.0])
    z = z - (z @ x) * x
    z /= np.linalg.norm(z)
    return np.column_stack([x, np.cross(z, x), z]), x


class TipHolderRun2(THT.TipHolderRun):

    def behind_contacts(self):
        """String-frame contacts of the string just behind the fingers (20-45 pieces from end A's tip)."""
        S, m, d = self.S, self.S.model, self.S.data
        n = sum(1 for g in range(m.ngeom) if m.geom(g).name.startswith("string_g"))
        deep, where = 0.0, None
        for c in d.contact[:d.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                na, nb = m.geom(a).name, m.geom(b).name
                if na.startswith("string_g") and n - 45 <= int(na[8:]) <= n - 20 and nb.startswith("racket"):
                    if -c.dist >= deep:
                        deep, where = -c.dist, c.pos.copy()
        return {"touching": where is not None, "overlap_mm": round(deep * 1000, 3),
                "where_mm": None if where is None else [round(float(v) * 1000, 1) for v in where]}

    def s9(self):
        """Carry the tip around the frame (hand turns 180 deg) to just outside M07-throat, string tilted into the hole."""
        S = self.S
        h7 = self.h["M07-throat"]
        u = h7["dir"]
        self.use("M07-throat", "M07-head")
        rot, x = tilted_rot(u, TILT_DEG)
        self.rot = rot
        lead = self.grip_point_arc()
        tip_goal = h7["entry"] - u * tm.PRE_GAP                # on the hole axis, PRE_GAP in front of the hole
        pre = tip_goal - x * lead                              # the pad, lead behind the tip along the tilted string
        above = pre + np.array([0, 0, 0.05])
        S.mark("carry the tip around the frame (tilted approach)")
        self.goto(above, CLOSED_PLAN, "carry the tip around (hand turns 180 deg)")
        self.line(pre, CLOSED_PLAN, "lower the tilted tip in front of M07-throat", APPROACH_SPEED)
        S.wait(0.5, "hold in front of M07-throat")
        corrections, behind = [], [self.behind_contacts()]
        for _ in range(2):                                     # aim: move the hand so the tip lies on the hole axis
            off = S.tip() - h7["entry"]
            off -= u * (off @ u)
            corrections.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0003:
                break
            self.line(S.pad() - off, CLOSED_PLAN, "aim the tip at the hole", APPROACH_SPEED)
            S.wait(0.3, "hold in front of M07-throat")
            behind.append(self.behind_contacts())
        tip = S.tip()
        axis_off = tip - h7["entry"]
        axis_off -= u * (axis_off @ u)
        return {"tilt_deg": TILT_DEG, "grip_point_from_tip_mm": round(lead * 1000, 1),
                "aim_offsets_before_correction_mm": corrections,
                "tip_in_front_of_hole_mm": round(float((h7["entry"] - tip) @ u) * 1000, 1),
                "tip_off_hole_axis_mm": round(float(np.linalg.norm(axis_off)) * 1000, 2),
                "tip_direction_below_horizontal_deg": round(math.degrees(math.asin(np.clip(-S.tip_dir()[2], -1, 1))), 1),
                "tip_direction_vs_hole_deg": round(math.degrees(math.acos(np.clip(S.tip_dir() @ u, -1, 1))), 1),
                "string_behind_fingers_on_the_frame": behind, "max_bend_deg": S.max_bend_deg()}


    def s10(self):
        """Run 11's A10a (aim, then ONE push past the tip holder's jaws), with the push along the TILTED string
        direction of the new A9, ending where the original push ended along the hole axis (WALL_CLEAR from the
        frame). The original pushed toward a point level with the hole, which would lower the string behind the
        fingers onto the throat again."""
        S, h = self.S, self.head
        u = h["dir"]
        rot, x = tilted_rot(u, TILT_DEG)
        self.rot = rot
        r = self.partial
        corr = []
        for _ in range(3):
            off = S.tip() - h["entry"]
            off -= u * (off @ u)
            corr.append(round(float(np.linalg.norm(off)) * 1000, 2))
            if np.linalg.norm(off) < 0.0003:
                break
            self.line(S.pad() - off, CLOSED_PLAN, "insert into M07-throat: aim the end at the hole", APPROACH_SPEED / 2)
            S.wait(0.3, "hold")
        arc0, tip0, pad0 = self.grip_point_arc(), S.tip(), S.pad()
        # phase 1: along the tilted string until the tip is IN_HOLE inside the hole (the hole now guides it)
        ahead = float((h["entry"] - tip0) @ u)                     # tip in front of the hole (horizontal)
        s1 = (ahead + IN_HOLE) / float(x @ u)
        S.mark("insert into M07-throat: push 1 (tilted, then levelled)")
        self.line(pad0 + x * s1, CLOSED_PLAN, "insert into M07-throat: push 1, tilted into the hole", THT.F.m1.PUSH_SPEED)
        tip_in_hole_tilted = round(float((S.tip() - h["entry"]) @ u) * 1000, 1)
        # phase 2: keep pushing along the hole while the hand levels in LEVEL_STEPS steps, ending at run 11's end pose
        p1, pf = S.pad(), h["entry"] - u * THT.F.WALL_CLEAR
        for k in range(1, LEVEL_STEPS + 1):
            self.rot, _ = tilted_rot(u, TILT_DEG * (1 - k / LEVEL_STEPS))
            self.line(p1 + (pf - p1) * k / LEVEL_STEPS, CLOSED_PLAN, "insert into M07-throat: push 1, levelling",
                      THT.F.m1.PUSH_SPEED)
        s = s1
        r.update({"tilt_deg": TILT_DEG, "aim_offsets_mm": corr, "tilted_push_mm": round(s1 * 1000, 1),
                  "tip_in_hole_after_tilted_push_mm": tip_in_hole_tilted, "levelling_steps": LEVEL_STEPS,
                  "pad_moved_mm": round(float((S.pad() - pad0) @ u) * 1000, 2),
                  "tip_moved_mm": round(float((S.tip() - tip0) @ u) * 1000, 2),
                  "slip_in_grip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3), "max_bend_deg": S.max_bend_deg(),
                  "tip_inside_racket_mm": round((self.tip_progress() - h["length"]) * 1000, 1),
                  "tip_below_string_plane_mm": round(float(h["entry"][2] - S.tip()[2]) * 1000, 1),
                  "end_beyond_clamp_jaws_mm": round(self.beyond_jaws(), 1),
                  "string_behind_fingers_on_the_frame": self.behind_contacts()})
        if S.max_pen["value"] < -0.000625:
            raise THT.Failure(f"push 1: string-frame overlap {-S.max_pen['value'] * 1000:.2f} mm")
        if r["tip_moved_mm"] < 0.6 * r["pad_moved_mm"]:
            raise THT.Failure("push 1: the string does not follow the hand")
        if self.beyond_jaws() < 0:
            raise THT.Failure("push 1: the end has not passed clamp A's jaws")
        return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="A9")
    ap.add_argument("--to", dest="stop", default="A9")
    ap.add_argument("--load-dir", default=str(THT.OUT))
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    t0 = time.time()
    run = TipHolderRun2(a.load_dir, OUT, a.tag)
    summary = run.run(a.start, a.stop, TM.START)
    print(json.dumps(summary, indent=1, default=float))
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
