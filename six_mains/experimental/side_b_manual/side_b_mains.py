r"""side_b_mains.py - side B mains M09 -> M10 -> M11 after the validated clamp-role exchange (user, 2026-11-25).

Starts from the VALIDATED checkpoints/side_b/after_X3.pkl (read only): clamp A holds the division on M08 (80 mm inside
M08-head), clamp B open and lowered under M08, the Panda free, end B on the floor (1.31 m from the Panda base).
Saves ONLY to checkpoints/side_b_manual/ (tag _sbm*).

I1  MANUAL END-B INITIALIZATION (user-approved, experimental starting condition, NOT a Panda action):
    a virtual hand - an external force (MuJoCo xfrc_applied, capped at I_FMAX per piece) on end B's first I_PIECES
    string pieces ONLY - draws end B along the planner-checked path (init_plan.py: >= 50 mm from every solid and the
    Panda on the lift / transfer legs, 3.9 mm from post_head_L and on M09-head's axis for the insertion):
      lift (straight up from the floor to the string plane) -> transfer (level, to 120 mm in front of M09-head on its
      axis) -> approach (along the axis) -> insert (along the axis, to 53.6 mm past M09-head's entry, the validated
      K1A / B3 depth, correct direction head -> throat)
    then the force is ramped to zero and the string settles under the unchanged physics; a watch checks that end B
    does not spring back. Every other piece (the whole rest of side B) moves only by the string's own physics: the
    string keeps its length, pieces, material and connectivity, and cannot pass through solids (contacts on).
    Saved also as checkpoints/side_b_manual/manual_end_B_initialization.pkl.
J1  clamp B (open, lowered) moves from M08 to M09 (11 mm inside M09-head's inner end, as K1A / B3), centres on end B,
    rises and closes on it: the side-B tip holder (as after B3)
Then the side-B primitives of four_mains/fc_run.py (b4 ...), wrapped in the side-B monitor (division in clamp A,
side A, residual loop, robot contacts, validator), see the later steps.

Monitor (every sample, all baseline limits unchanged): the division (string at M08-head / in clamp A's jaws <= 1 mm),
side A (M06-head <= 1 mm, M06-throat <= 5 mm, end A <= 10 mm), residual M08-M07 loop (1 mm / 2 mm), overlap 0.625 mm,
robot contacts, validator. I1 adds: virtual-hand force per piece (logged), end B depth.
    .venv\Scripts\python.exe six_mains\experimental\side_b_manual\side_b_mains.py --from I1 --to J1
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIX = HERE.parents[1]
sys.path.insert(0, str(SIX))
sys.path.insert(0, str(HERE))
import side_b_run as SB  # noqa: E402
from side_b_run import M6, Failure, SL, TT, T  # noqa: E402


class IP:
    """The path of init_plan.py (planner-checked; copied here: importing init_plan disables mj_step)."""
    DEPTH, PRE, Z_LIFT = 0.0536, 0.120, 0.0

    @staticmethod
    def waypoints(E, u, tipB, z_plane):
        far = E - u * IP.PRE
        lift = np.array([tipB[0], tipB[1], z_plane + IP.Z_LIFT])
        above_far = np.array([far[0], far[1], z_plane + IP.Z_LIFT])
        return [("lift", tipB, lift), ("transfer", lift, above_far), ("to_axis", above_far, far),
                ("approach", far, E - u * 0.010), ("insert", E - u * 0.010, E + u * IP.DEPTH)]

N = M6.N
sc = N.scene_fc
OUT = SL.CKPT / "side_b_manual"
TAG = "_sbm"
I_PIECES = 5                 # end-B pieces driven by the virtual hand
I_FMAX = 0.3                 # N per piece (1.5 N total, below the 4 N pull limit)
I_KP, I_KD = 400.0, 2.0      # N/m, N s/m
I_SPEED = {"lift": 0.06, "transfer": 0.06, "to_axis": 0.02, "approach": 0.02, "insert": 0.010}
I_SETTLE_MAX = 30.0          # s
I_WATCH = 3.0                # s
I_SPRINGBACK_MAX = 0.002     # m: end B may move back at most this in the watch
J1_FROM_WALL = 0.011         # clamp B jaw centre 11 mm inside M09-head's inner end (rail 0.1526, as K1A)


class SideBMains(SB.SideBRun):
    STEPS = SB.SideBRun.STEPS + [
        ("I1", "MANUAL end-B initialization: virtual hand draws end B from the floor into M09-head (experimental)", "i1"),
        ("J1", "clamp B moves to M09 and closes on end B (side-B tip holder)", "j1")]

    def _setup_m07(self, step):
        super()._setup_m07(step)
        if step[0] in "IJ":
            self.use("M06-head", "M06-throat")
            self._loop_guard = True
            self._loop_ref()

    def _side_b_setup(self, step):
        self._setup_n(step)
        self._div_clamp = self.notes.get("sb_div_clamp", "A")        # T10B hands the division back to clamp B
        self.notes.pop("nhf_tip_ref", None)                            # (side A's end-A-in-clamp-A reference: not used here)
        self._side_a_ref = self._side_a()
        self._rereference(f"{step}: start")

    def depth_B(self):
        h9 = self.h["M09-head"]
        return float((self.S.string_points("A")[0] - h9["entry"]) @ h9["dir"])

    # ---- I1 ----------------------------------------------------------------------------------------------------
    def i1(self):
        S = self.S
        m, d = S.model, S.data
        r = self.partial
        self._side_b_setup("I1")
        self.S.active = "A"
        h9 = self.h["M09-head"]
        E, u = np.asarray(h9["entry"]), np.asarray(h9["dir"])
        bodies = [m.body(f"string_{i}").id for i in range(I_PIECES)]
        com0 = d.xipos[bodies[0]].copy()
        legs = IP.waypoints(E, u, com0, float(E[2]))
        legs[-1] = ("insert", legs[-1][1], E + u * (IP.DEPTH - sc.SEG / 2))
        # path polyline by arc length
        P = [com0]
        spd = []
        for name, a, b in legs:
            if np.linalg.norm(b - a) < 1e-6:
                continue
            P.append(b)
            spd.append((name, float(np.linalg.norm(b - a)), I_SPEED[name]))
        P = np.array(P)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        Ltot = cum[-1]

        def at(s):
            s = min(max(s, 0.0), Ltot)
            k = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
            return P[k] + (P[k + 1] - P[k]) * (s - cum[k]) / seg[k]

        def speed_at(s):
            for (name, ln, v), c0 in zip(spd, cum[:-1]):
                if s < c0 + ln + 1e-9:
                    return v, name
            return spd[-1][2], spd[-1][0]

        log, fmax_seen = [], [0.0]
        prev_x = {b: d.xipos[b].copy() for b in bodies}

        def drive(s, gain=1.0):
            for i, b in enumerate(bodies):
                si = s - i * sc.SEG
                if si < 0:                                   # pieces behind the start: only the tip piece is led at first
                    continue
                tgt = at(si)
                vel = (d.xipos[b] - prev_x[b]) / m.opt.timestep
                prev_x[b] = d.xipos[b].copy()
                f = gain * (I_KP * (tgt - d.xipos[b]) - I_KD * vel)
                n = float(np.linalg.norm(f))
                if n > I_FMAX:
                    f *= I_FMAX / n
                d.xfrc_applied[b, :3] = f
                fmax_seen[0] = max(fmax_seen[0], min(n, I_FMAX))

        def go():
            r["before"] = {"end_B_xyz_mm": np.round(S.string_points("A")[0] * 1000, 1).tolist(), "summary": self._summary(),
                           "path_mm": np.round(P * 1000, 1).tolist(), "path_length_mm": round(Ltot * 1000, 1)}
            S.mark("I1: MANUAL end-B initialization - virtual hand draws end B (experimental)")
            s, last, t0 = 0.0, -1.0, d.time
            try:
                while s < Ltot:
                    v, name = speed_at(s)
                    s = min(Ltot, s + v * m.opt.timestep)
                    drive(s)
                    d.ctrl[S.act[:7]] = S.q_cmd
                    S.step(f"I1 virtual hand: {name}")
                    if d.time - last >= 0.5:
                        last = d.time
                        tip = S.string_points("A")[0]
                        err = float(np.linalg.norm(d.xipos[bodies[0]] - at(s)))
                        log.append({"t": round(d.time, 2), "leg": name, "s_mm": round(s * 1000), "tip_mm": np.round(tip * 1000, 1).tolist(),
                                    "lead_error_mm": round(err * 1000, 2), "force_N": [round(float(np.linalg.norm(d.xfrc_applied[b, :3])), 3) for b in bodies]})
                        if err > 0.03:
                            raise Failure(f"I1: end B lags the virtual hand by {err * 1000:.0f} mm on the {name} leg (snagged?)")
                # hold, then ramp the force to zero
                for k in range(int(0.5 / m.opt.timestep)):
                    drive(Ltot)
                    d.ctrl[S.act[:7]] = S.q_cmd
                    S.step("I1 virtual hand: hold at the insertion depth")
                r["at_full_depth"] = {"depth_mm": round(self.depth_B() * 1000, 2), "lead_error_mm": round(float(np.linalg.norm(d.xipos[bodies[0]] - at(Ltot))) * 1000, 2)}
                n_r = int(0.5 / m.opt.timestep)
                for k in range(n_r):
                    drive(Ltot, 1.0 - (k + 1) / n_r)
                    d.ctrl[S.act[:7]] = S.q_cmd
                    S.step("I1 virtual hand: force ramps to zero")
            finally:
                d.xfrc_applied[:] = 0.0
            r["virtual_hand"] = {"pieces": [f"string_{i}" for i in range(I_PIECES)], "force_cap_N_per_piece": I_FMAX,
                                 "max_force_N_per_piece": round(fmax_seen[0], 3), "s": round(d.time - t0, 2), "log": log}
            r["after_release"] = {"depth_mm": round(self.depth_B() * 1000, 2)}
            S.mark("I1: virtual hand gone - the string settles under the unchanged physics")
            t1, prev, still = d.time, S.string_points("A").copy(), 0
            settle = []
            while d.time - t1 < I_SETTLE_MAX:
                S.wait(1.0, "I1: side B settles (nothing holds end B)")
                p = S.string_points("A")
                mv = np.linalg.norm(p - prev, axis=1)
                prev = p.copy()
                settle.append({"t": round(d.time, 1), "max_mm_per_s": round(float(mv.max()) * 1000, 2),
                               "end_B_60_pieces_max_mm_per_s": round(float(mv[:60].max()) * 1000, 2), "depth_mm": round(self.depth_B() * 1000, 2)})
                print(f"    I1 settle {settle[-1]}", flush=True)
                still = still + 1 if mv[:60].max() < 0.001 and mv.max() < 0.005 else 0
                if still >= 2:
                    break
            r["settle"] = settle
            d0, p0 = self.depth_B(), S.string_points("A")[0].copy()
            S.wait(I_WATCH, "I1: watch - does end B spring back?")
            r["watch"] = {"depth_before_mm": round(d0 * 1000, 2), "depth_after_mm": round(self.depth_B() * 1000, 2),
                          "end_B_moved_mm": round(float(np.linalg.norm(S.string_points("A")[0] - p0)) * 1000, 2)}
            if d0 - self.depth_B() > I_SPRINGBACK_MAX:
                raise Failure(f"I1: end B springs back {(d0 - self.depth_B()) * 1000:.1f} mm after the initialization")
            if self.depth_B() < 0.0134 + 0.010:
                raise Failure(f"I1: end B only {self.depth_B() * 1000:.1f} mm into M09-head")
            r["after"] = {"summary": self._summary(), "end_B_xyz_mm": np.round(S.string_points("A")[0] * 1000, 1).tolist()}
            return r
        try:
            return self._watched(go, clamp_B_free=True)
        finally:
            self._m07 = False

    # ---- J1 ----------------------------------------------------------------------------------------------------
    def j1(self):
        S = self.S
        r = self.partial
        self._side_b_setup("J1")

        def go():
            r["before"] = {"depth_mm": round(self.depth_B() * 1000, 2), "summary": self._summary()}
            self._clamp_moving = True
            try:
                S.active = "B"
                spot = sc._clamp_spot("M09-head", J1_FROM_WALL)
                r["move"] = self.move_clamp("B", spot, "M09-head", center_on_string=True)
                S.wait(0.3, "J1: clamp B open around end B")
                S.closed["B"] = True
                S.clamp(True, "J1: clamp B closes on end B in M09")
                S.wait(0.5, "J1: clamp B closed")
            finally:
                self._clamp_moving = False
            self._rereference("after J1")
            hb = SB.M6.M06Run.clamp_hold(self, "B")
            r["after"] = {"depth_mm": round(self.depth_B() * 1000, 2), "clamp_B": hb, "end_B_to_clamp_B_mm": self.end_B_to_clamp_B_mm(),
                          "summary": self._summary()}
            if not hb["squeeze_N"]:
                raise Failure("J1: clamp B closed but does not squeeze end B")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False


def fc_run_WIDE():
    return SB.M6.fc_run.WIDE_OPEN if hasattr(SB.M6, "fc_run") else SL.fc_run.WIDE_OPEN


def _planner_dist(P, q, finger, g1s, g2s, distmax=0.10):
    import mujoco
    m, d = P.model, P.cdata
    d.qpos[:] = P.template
    d.qpos[P.arm.qadr] = q
    d.qpos[P.arm.fadr] = finger
    mujoco.mj_forward(m, d)
    ft, best = np.zeros(6), (distmax, None)
    for a in g1s:
        for b in g2s:
            v = mujoco.mj_geomDistance(m, d, a, b, distmax, ft)
            if v < best[0]:
                best = (v, (m.geom(a).name, m.geom(b).name))
    return round(best[0] * 1000, 2), best[1]


class SideBM09(SideBMains):
    """M09 with the validated primitives. J1 (clamp B onto the parked end before any grasp) stopped safely: the free
    32 mm tip curls 2-4 mm up and 2-5 mm toward M08 and the rising open jaws pressed it with 2.08 N (> 2 N); an in-bed
    grasp would be 5 mm from the M08 string (s9_plan.py). So, as the validated B1-B3: grasp outside the head first."""
    STEPS = SB.SideBRun.STEPS + [SideBMains.STEPS[-2]] + [
        ("S9A", "M09: the Panda grasps end B outside M09-head (validated K1A grasp) and holds it on the hole axis", "s9a"),
        ("S9B", "M09: clamp B moves to M09 (11 mm inside the head) and closes on end B; the Panda lets go", "s9b"),
        ("S9C", "M09: regrasp inside, beyond clamp B; clamp B opens (A12 / B4)", "s9c"),
        ("S9D", "M09: pull across M09 toward M09-throat (A13 / B13; clamp B closes at every regrip)", "s9d"),
        ("S9E", "M09: push the end out of M09-throat (A14 / M4); clamp B closes, the Panda lets go", "s9e")]
    END_OUT = 0.065            # S9E: end pushed this far out of M09-throat (as M4)

    def _setup_m07(self, step):
        super()._setup_m07(step)
        if step.startswith("S"):
            self.use("M06-head", "M06-throat")
            self._loop_guard = True
            self._loop_ref()

    def _prep(self, step, use_clamp, keep_clamp, hold_rot=False):
        self._side_b_setup(step)
        self.set_side("B")
        self.use("M09-head", "M09-throat")
        self.use_clamp, self.keep_clamp = use_clamp, keep_clamp
        self.S.active = "B"
        # use() resets self.rot to the level pinch pose; S9B tries 2-5 then turned the 17-deg-tilted gripping hand at
        # once on the next line(): arm joints up to 10.4 rad/s, clamp-jaw spike 282 N. Keep the hand as it is.
        if hold_rot:
            self.rot = self.S.data.site_xmat[self.S.arm.site].reshape(3, 3).copy()

    def _clampB_vs_robot(self, spot):
        """Planner: clamp B's path (lower, across, along the rail, raise; jaws open) vs the robot as it stands now."""
        S, P = self.S, self.P
        P.sync(S, [S.pad()])
        m = P.model
        adr = {n: m.jnt_qposadr[m.joint(f"tf7000_clampB_{n}").id] for n in ("rail", "cross", "lift", "jaw0", "jaw1")}
        ROB = [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
        CB = [g for g in range(m.ngeom) if "clampB" in m.body(m.geom_bodyid[g]).name and (m.geom_contype[g] | m.geom_conaffinity[g])]
        q = S.data.qpos[S.arm.qadr].copy()
        fing = float(np.mean(S.data.qpos[S.arm.fadr]))
        tm0 = P.template.copy()
        r0, c0, l0 = (float(tm0[adr[k]]) for k in ("rail", "cross", "lift"))
        x, y = spot
        worst = (1e9, None)
        try:
            for rr, cc, ll in ([(r0, c0, l0 + (sc.LIFT_DOWN - l0) * t) for t in np.linspace(0, 1, 3)] +
                               [(r0, c0 + (y - c0) * t, sc.LIFT_DOWN) for t in np.linspace(0, 1, 4)] +
                               [(r0 + (x - r0) * t, y, sc.LIFT_DOWN) for t in np.linspace(0, 1, 6)] +
                               [(x, y, sc.LIFT_DOWN * (1 - t)) for t in np.linspace(0, 1, 5)]):
                P.template[adr["rail"]], P.template[adr["cross"]], P.template[adr["lift"]] = rr, cc, ll
                P.template[adr["jaw0"]] = P.template[adr["jaw1"]] = 0.0
                v = _planner_dist(P, q, fing, ROB, CB)
                if v[0] < worst[0]:
                    worst = (v[0], v[1], round(rr, 4), round(cc, 4), round(ll, 4))
        finally:
            P.template[:] = tm0
        return {"min_mm": worst[0], "where": worst[1:]}

    POST_LOWER = 0.0035         # S9B try 5
    GRASP_SOLID_CLEAR = 6.0    # mm. S9B try 1: the K1A grasp 22 mm outside M09-head left the open fingers 2.0 mm from
                                # tf7000_post_head_L (planner) and the lift touched it in physics (hard stop)

    def _solid_clear(self, q, finger):
        P = self.P
        m = P.model
        ROB = [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
        SOL = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(("racket_col", "tf7000"))
               and (m.geom_contype[g] | m.geom_conaffinity[g])]
        return _planner_dist(P, q, finger, ROB, SOL)

    def _pick_lift(self):
        """Planner: open-hand release moves (straight up 30 mm; back 15 mm along the string, then up) - the one with
        the largest clearance to solids (racket, TF7000)."""
        S, P = self.S, self.P
        P.sync(S, [S.pad()])
        q0 = S.data.qpos[S.arm.qadr].copy()
        rot = S.data.site_xmat[S.arm.site].reshape(3, 3).copy()
        pad0 = S.pad().copy()
        back = -self.h["M09-head"]["dir"]
        best = {"min_mm": -1.0}
        for name, wps in (("up30", [pad0 + [0, 0, 0.03]]), ("back15_up30", [pad0 + back * 0.015, pad0 + back * 0.015 + [0, 0, 0.03]]),
                          ("back25_up40", [pad0 + back * 0.025, pad0 + back * 0.025 + [0, 0, 0.04]])):
            q, mn, pts = q0.copy(), self._solid_clear(q0, TT.OPEN)[0], [pad0] + wps
            for a, b in zip(pts[:-1], pts[1:]):
                for t in np.linspace(0, 1, 7)[1:]:
                    q2, pe, ae = P.arm.solve(q, a + (b - a) * t, rot, iters=200)
                    if not P.arm.good(pe, ae):
                        mn = -1.0
                        break
                    q = q2
                    mn = min(mn, self._solid_clear(q, TT.OPEN)[0])
            if mn > best["min_mm"]:
                best = {"name": name, "min_mm": mn, "waypoints": [np.round(w, 5).tolist() for w in wps]}
        return best

    def _grasp_outside_head(self):
        """StepLRun._end_B_grasp's search (first point outside M09-head >= FINGER_CLEAR from other string, planner
        approach) with two more conditions: the open hand at the grasp and the closed hand moved onto the hole axis
        (S9A) are both >= GRASP_SOLID_CLEAR mm from every solid (racket, TF7000)."""
        import math
        S, P = self.S, self.P
        h9 = self.h["M09-head"]
        E, u = np.asarray(h9["entry"]), np.asarray(h9["dir"])
        out = -u
        pts = S.string_points("A")
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        refused = []
        for s in np.arange(0.060, 0.300, 0.004):
            i = int(np.argmin(abs(arc - s)))
            p = pts[i]
            if float((p - E) @ out) < 0.008:
                continue
            dmin = float(np.min(np.linalg.norm(pts[np.abs(arc - s) > SL.THT0.OWN_ARC] - p, axis=1)))
            if dmin < SL.THT0.FINGER_CLEAR:
                continue
            t = pts[min(i + 2, len(pts) - 1)] - pts[max(i - 2, 0)]
            t /= np.linalg.norm(t)
            hz = np.array([t[0], t[1], 0.0])
            hz = hz / np.linalg.norm(hz) if np.linalg.norm(hz) > 0.2 else out.copy()
            slope = math.degrees(math.asin(np.clip(-t[2], -1, 1)))
            rot = TT.T2.tilted_rot(hz, float(np.clip(slope, -40.0, 40.0)))[0]
            try:
                P.sync(S, [S.pad(), p + [0, 0, 0.06]])
                q = [q for _, qs in P.goto(S.q_cmd, p + [0, 0, 0.06], rot, TT.OPEN, "probe") for q in qs][-1]
                P.sync(S, [S.pad(), p])
                qg = np.asarray(P.line(q, p, rot, TT.OPEN, "probe")[-1])
            except Failure as e:
                refused.append(f"{round(s * 1000)} mm: {str(e)[:80]}")
                continue
            tgt = E + u * float((p - E) @ u)
            qt, pe, ae = P.arm.solve(qg, tgt, rot, iters=300)
            if not P.arm.good(pe, ae):
                refused.append(f"{round(s * 1000)} mm: no IK on the axis")
                continue
            c_open = self._solid_clear(qg, TT.OPEN)
            c_axis = self._solid_clear(qt, TT.OPEN)
            if min(c_open[0], c_axis[0]) < self.GRASP_SOLID_CLEAR:
                refused.append(f"{round(s * 1000)} mm: hand {min(c_open[0], c_axis[0])} mm from {c_open[1] if c_open[0] < c_axis[0] else c_axis[1]}")
                continue
            return p, rot, {"grasp_from_end_B_mm": round(s * 1000), "outside_M09_head_mm": round(float((p - E) @ out) * 1000, 1),
                            "clearance_to_other_string_mm": round(dmin * 1000, 1), "string_slope_down_deg": round(slope, 1),
                            "hand_to_solids_open_at_grasp_mm": c_open, "hand_to_solids_open_on_axis_mm": c_axis,
                            "refused": refused}
        raise Failure(f"S9A: no grasp point outside M09-head with the hand >= {self.GRASP_SOLID_CLEAR} mm from solids ({refused[-4:]})")

    def s9a(self):
        S = self.S
        r = self.partial
        self._prep("S9A", False, False)
        h9 = self.h["M09-head"]
        E, u = np.asarray(h9["entry"]), np.asarray(h9["dir"])

        def go():
            if self._holding():
                raise Failure("S9A: the Panda already holds the string")
            r["before"] = {"depth_mm": round(self.depth_B() * 1000, 2)}
            p, rot, info = self._grasp_outside_head()                # K1A's search + >= GRASP_SOLID_CLEAR to solids
            r.update(info)
            self.rot = rot
            S.mark("S9A: the Panda grasps end B outside M09-head")
            self.goto(p + [0, 0, 0.06], TT.OPEN, "S9A: above end B's string outside M09-head")
            self.line(p, TT.OPEN, "S9A: fingers down beside the string", TT.APPROACH_SPEED)
            r["grasp"] = self.grasp("S9A: grasp end B outside M09-head")
            r["grip_point_from_end_B_mm"] = round(self.grip_point_arc() * 1000, 1)
            self.notes["s9a_grasp_point"] = [float(v) for v in S.pad()]     # S9B puts the string back here
            pad = S.pad()
            tgt = E + u * float((pad - E) @ u)
            r["pad_off_axis_before_mm"] = round(float(np.linalg.norm(pad - tgt)) * 1000, 2)
            arc0 = self.grip_point_arc()
            self.line(tgt, TT.CLOSED_PLAN, "S9A: end B's string onto M09-head's axis", TT.APPROACH_SPEED / 2)
            S.wait(1.0, "S9A: hold end B on the axis")
            r["after"] = {"depth_mm": round(self.depth_B() * 1000, 2), "slip_mm": round(abs(self.grip_point_arc() - arc0) * 1000, 3),
                          "fingers_N": S.finger_string_contacts(), "pad_mm": np.round(S.pad() * 1000, 1).tolist()}
            if r["after"]["slip_mm"] > 1.0:
                raise Failure(f"S9A: end B slid {r['after']['slip_mm']} mm in the fingers")
            return r
        try:
            return self._watched(go, clamp_B_free=True)
        finally:
            self._m07 = False

    def s9b(self):
        S = self.S
        r = self.partial
        self._prep("S9B", True, True, hold_rot=True)
        spot = sc._clamp_spot("M09-head", J1_FROM_WALL)

        def go():
            if not self._holding():
                raise Failure("S9B: the Panda must hold end B while clamp B comes up")
            r["clamp_B_path_vs_robot_planner"] = chk = self._clampB_vs_robot(spot)
            if chk["min_mm"] < 3.0:
                raise Failure(f"S9B: clamp B's path comes {chk['min_mm']} mm from the robot (planner)")
            self._clamp_moving = True
            try:
                S.active = "B"
                r["move"] = self.move_clamp("B", spot, "M09-head", center_on_string=True)
                S.wait(0.3, "S9B: clamp B open around end B")
                S.closed["B"] = True
                S.clamp(True, "S9B: clamp B closes on end B in M09")
                S.wait(0.5, "S9B: clamp B closed")
            finally:
                self._clamp_moving = False
            self._rereference("S9B: clamp B on end B")
            hb = SB.M6.M06Run.clamp_hold(self, "B")
            r["clamp_B"] = hb
            if not hb["squeeze_N"]:
                raise Failure("S9B: clamp B closed but does not squeeze end B")
            r["end_B_beyond_clamp_B_jaw_centre_mm"] = self.end_B_to_clamp_B_mm()
            # S9B try 2: released on the axis, the string sprang 12 mm back toward its rest and hit post_head_L
            # (0.625 mm): first lay it back where S9A gripped it (its natural rest), slowly, then let go
            gp = self.notes.get("s9a_grasp_point")
            if gp is None:
                gp = json.loads((HERE / "s9a_grasp_point.json").read_text())["grasp_point_m"]   # planner re-run of S9A's search
            r["laid_back_to_mm"] = np.round(np.asarray(gp) * 1000, 1).tolist()
            # try 3: laying it back GRIPPED pinned it between the fingers and post_head_L (153 N, 0.628 mm). Try 4: the
            # validated open-finger slide (M07 _slide_back): fingers to the normal opening (the string stays loose
            # between them), the open hand moves slowly to the rest point, the string follows by itself
            # try 4 (open-finger guide to the S9A grasp point) also ended at 0.625 mm: with clamp B holding the inside
            # straight, that point is 7.5 mm below the post top (box top z 1040.5 mm, 6.6-18.7 mm out), and the falling
            # string hits the post edge. The validated K1A / K1P states rest on the post top with 0.04-0.06 mm.
            # Try 5: gripped, lower the string only POST_LOWER (straight line exit -> pad then clears the post top by
            # ~1.8 mm), open in place (narrow), lift.
            tgt = S.pad() + np.array([0, 0, -self.POST_LOWER])
            r["lowered_to_mm"] = np.round(tgt * 1000, 1).tolist()
            arc0 = self.grip_point_arc()
            self.line(tgt, TT.CLOSED_PLAN, "S9B: lower end B's string to just above the head post", TT.APPROACH_SPEED / 4)
            S.wait(0.5, "S9B: string just above the post")
            r["lower_slip_mm"] = round(abs(self.grip_point_arc() - arc0) * 1000, 3)
            S.mark("S9B: the Panda lets go in place (clamp B holds end B)")
            self.release("S9B: let go (clamp B holds end B)")
            S.wait(1.0, "S9B: string at rest")
            r["at_rest"] = {"fingers_N": S.finger_string_contacts(), "pad_mm": np.round(S.pad() * 1000, 1).tolist()}
            r["lift_choice"] = lift = self._pick_lift()
            if lift["min_mm"] < 3.0:
                raise Failure(f"S9B: no release lift keeps the hand >= 3 mm from solids (planner: {lift})")
            for w in lift["waypoints"]:
                self.line(np.asarray(w), TT.OPEN, f"S9B: lift ({lift['name']})", TT.APPROACH_SPEED)
            S.wait(1.0, "S9B: end B in clamp B, left alone")
            r["after"] = {"clamp_B": SB.M6.M06Run.clamp_hold(self, "B"), "depth_mm": round(self.depth_B() * 1000, 2),
                          "end_B_beyond_clamp_B_jaw_centre_mm": self.end_B_to_clamp_B_mm()}
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def s9c(self):
        S = self.S
        r = self.partial
        self._prep("S9C", True, False)

        def go():
            if not S.closed["B"]:
                raise Failure("S9C: clamp B must hold end B")
            r["end_B_beyond_clamp_B_jaw_centre_mm"] = self.end_B_to_clamp_B_mm()
            r.update(self.regrasp_beyond_clamp())                    # grasp; clamp B opens (use_clamp, not keep_clamp)
            r["clamp_B_open"] = not S.closed["B"]
            r["fingers_N"] = S.finger_string_contacts()
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def s9d(self):
        self._prep("S9D", True, False)

        def go():
            d0 = self.depth_B()
            r = self.pull_across_main()                              # s13: pull across M09 (regrips: clamp B closes)
            r["end_B_moved_along_M09_mm"] = round((self.depth_B() - d0) * 1000, 1)
            r["tip_to_M09_throat_inner_end_mm"] = round(float((self.h["M09-throat"]["exit"] - self.S.tip()) @ self.fwd) * 1000, 1)
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def s9e(self):
        S = self.S
        self._prep("S9E", True, False)

        def go():
            import six_run
            old = six_run.END_OUT_TARGET
            six_run.END_OUT_TARGET = self.END_OUT
            try:
                r = self.insert_second()                             # s14: out of M09-throat
            finally:
                six_run.END_OUT_TARGET = old
            r["target_out_of_M09_throat_mm"] = self.END_OUT * 1000
            self.release("S9E: release (clamp B closes on M09 first)")
            self.line(S.pad() + [0, 0, 0.03], TT.OPEN, "S9E: lift", TT.APPROACH_SPEED)
            S.wait(1.0, "S9E: tail left alone")
            r["after_release"] = {"clamp_B": SB.M6.M06Run.clamp_hold(self, "B"),
                                  "end_B_out_of_M09_throat_mm": round(self.tip_past_throat_outside() * 1000, 1)}
            if not r["after_release"]["clamp_B"]["squeeze_N"]:
                raise Failure("S9E: clamp B does not hold M09 after the release")
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False


class SideBM10(SideBM09):
    """M10 next-hole-first. The clamps share one rail (bases cannot pass: m10_clamp_plan.py, carriages -8.5 mm), so
    clamp B (rail above clamp A) cannot reach M10-throat. The validated role exchange is reversed instead: clamp B takes
    the division back at its own validated spot (M08, 30 mm inside the head, as LC), clamp A leaves M08 and becomes
    side B's tip holder at M10-throat (11 mm inside the inner end, as four_mains' C step). Primitives: four_mains
    b8 (pull more string out of M09-throat), b9 (carry around, hand turns 180 deg), b10 (pushes past the clamp,
    15 mm beyond its jaws), b11 (wide release, clamp holds M10)."""
    STEPS = SideBM09.STEPS + [
        ("T10A", "M10: pull more string out of M09-throat (b8: flat, regrip, up; clamp B on M09 closes at the release)", "t10a"),
        ("T10R", "M10: grasp end B near its tip (planned: leads 32-64 mm x hand rolls; clamp B keeps M09)", "t10r"),
        ("T10B", "M10: clamp B takes the division back (M08, 30 mm), clamp A leaves M08 for M10-throat (open)", "t10b"),
        ("T10C", "M10: carry end B around to M10-throat (b9, hand turns 180 deg)", "t10c"),
        ("T10D", "M10: push end B into M10-throat, 15 mm past clamp A's jaws (b10)", "t10d"),
        ("T10E", "M10: wide release, lift; clamp A holds end B in M10 (b11)", "t10e")]
    T10A_PULL, T10A_INC = 0.160, 0.020        # try 6: 8 strokes of 20 mm, a fresh grip each
    T10A_SPEED = 0.010        # try 3 at b8's 20 mm/s: 3.89 mm grip slip hauling the 1.25 m head loop; S9D drew the same
                              # loop through M09 at the validated A13/B13 5 mm/s without slip
    W1_DEPTH = 0.030          # clamp B on M08, from M08-head's inner end (step L's validated division spot)
    W2_DEPTH = 0.011          # clamp A on M10, from M10-throat's inner end (four_mains CLAMP_A_M10_FROM_WALL = 11 mm)

    def _setup_m07(self, step):
        super()._setup_m07(step)
        if step.startswith("T"):
            self.use("M06-head", "M06-throat")
            self._loop_guard = True
            self._loop_ref()

    def _prep_t(self, step, holes, use_clamp, keep_clamp, hold_rot=True):
        self._side_b_setup(step)
        self.set_side("B")
        self.use(*holes)
        self.use_clamp, self.keep_clamp = use_clamp, keep_clamp
        self.S.active = self.notes.get("sb_tip_clamp", "B")
        if hold_rot:
            self.rot = self.S.data.site_xmat[self.S.arm.site].reshape(3, 3).copy()

    def _clamp_vs_robot(self, key, spot):
        S, P = self.S, self.P
        P.sync(S, [S.pad()])
        m = P.model
        adr = {n: m.jnt_qposadr[m.joint(f"tf7000_clamp{key}_{n}").id] for n in ("rail", "cross", "lift", "jaw0", "jaw1")}
        ROB = [g for g in range(m.ngeom) if m.geom_bodyid[g] in P.robot and (m.geom_contype[g] | m.geom_conaffinity[g])]
        CK = [g for g in range(m.ngeom) if f"clamp{key}" in m.body(m.geom_bodyid[g]).name and (m.geom_contype[g] | m.geom_conaffinity[g])]
        q = S.data.qpos[S.arm.qadr].copy()
        fing = float(np.mean(S.data.qpos[S.arm.fadr]))
        tm0 = P.template.copy()
        r0, c0, l0 = (float(tm0[adr[k]]) for k in ("rail", "cross", "lift"))
        x, y = spot
        worst = (1e9, None)
        try:
            for rr, cc, ll in ([(r0, c0, l0 + (sc.LIFT_DOWN - l0) * t) for t in np.linspace(0, 1, 3)] +
                               [(r0, c0 + (y - c0) * t, sc.LIFT_DOWN) for t in np.linspace(0, 1, 4)] +
                               [(r0 + (x - r0) * t, y, sc.LIFT_DOWN) for t in np.linspace(0, 1, 12)] +
                               [(x, y, sc.LIFT_DOWN * (1 - t)) for t in np.linspace(0, 1, 5)]):
                P.template[adr["rail"]], P.template[adr["cross"]], P.template[adr["lift"]] = rr, cc, ll
                P.template[adr["jaw0"]] = P.template[adr["jaw1"]] = 0.0
                v = _planner_dist(P, q, fing, ROB, CK)
                if v[0] < worst[0]:
                    worst = (v[0], v[1], round(rr, 4), round(cc, 4), round(ll, 4))
        finally:
            P.template[:] = tm0
        return {"min_mm": worst[0], "where": worst[1:]}

    def _budget(self):
        S = self.S
        win, S.arc_window = S.arc_window, None
        try:
            pts = S.string_points("A")
            arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            out = {}
            for h in ("M08-head", "M09-head", "M09-throat", "M10-throat", "M10-head", "M11-head"):
                hh = self.h[h]
                c = (np.asarray(hh["entry"]) + np.asarray(hh["exit"])) / 2
                dd = np.linalg.norm(pts - c, axis=1)
                i = int(np.argmin(dd))
                out[h] = round(float(arcB[i]) * 1000, 1) if dd[i] < 0.003 else None
            out["head_link_M08_M09_mm"] = round(out["M08-head"] - out["M09-head"], 1) if out["M08-head"] and out["M09-head"] else None
            return out
        finally:
            S.arc_window = win

    def _b8_slide(self):
        """four_mains b8 (grasp outside M09-throat, pull PULL_OUT_FLAT straight out, regrip M07_GRIP behind the tip,
        pull PULL_OUT_UP at PULL_OUT_UP_DEG) with the regrip of two_mains_run.pull_across instead of b8's release + 30 mm
        lift + new approach (T10A try 1: that lift dragged the released tail into M09-throat's edge, 0.839 mm): release
        to the normal opening (clamp B closes on M09 first), slide the open hand along the string, close (clamp B
        opens)."""
        import math
        S = self.S
        tm = TT.tm
        self.use("M09-head", "M09-throat")
        r = {}
        # try 2: the release after the flat pull itself (no lift) threw the recoiling tail into M09-throat's edge
        # (0.839 mm, same as try 1). Try 3: no release - grasp M07_GRIP behind the tip at once (the lead b9 needs),
        # then both pulls in one grip
        S.arc_window = 0.12
        try:
            want = S.point_at_distance_from_tip(tm.M07_GRIP)
        finally:
            S.arc_window = None
        g = self.grasp_string_near(want, "T10A: grasp the tail 32 mm behind end B")
        r["grasp"] = g
        gg = g
        tip0, a0 = S.tip(), self.grip_point_arc()
        # tries 3-4 (20 / 5 mm/s): 3.89 / 4.78 mm grip slip and 0.619 mm at M09-throat's edge - the grip sat below the
        # hole axis and the pulled tail wrapped the exit edge. Try 5: onto the axis first, then straight out along it
        # (no 35-deg up pull), in T10A_INC increments with the slip checked after each
        th = self.throat
        pad = S.pad()
        tgt = np.asarray(th["entry"]) + self.fwd * float((pad - np.asarray(th["entry"])) @ self.fwd)
        r["pad_off_M09_throat_axis_mm"] = round(float(np.linalg.norm(pad - tgt)) * 1000, 2)
        self.line(tgt, TT.CLOSED_PLAN, "T10A: tail onto M09-throat's axis", TT.APPROACH_SPEED / 4)
        S.mark("T10A: pull string straight out of M09-throat along its axis")
        # try 5 (one grip): 2.32 mm slip after 60 mm (~4 % creep while hauling the head loop). Try 6: T10A_INC strokes,
        # each with its own grip (slip <= 1 mm per stroke, as step L's / M07's per-stroke guard): after a stroke clamp B
        # closes on M09, the fingers open to the normal opening, the open hand slides back along the axis, closes,
        # clamp B opens (two_mains_run.pull_across's regrip). Last: slide forward to M07_GRIP behind the tip.
        rows, a1 = [], a0
        n = int(round(self.T10A_PULL / self.T10A_INC))
        E = np.asarray(th["entry"])
        for k in range(1, n + 1):
            pad = S.pad()
            on_ax = E + self.fwd * float((pad - E) @ self.fwd)
            if float(np.linalg.norm(pad - on_ax)) > 0.0005:
                self.line(on_ax, TT.CLOSED_PLAN, f"T10A: stroke {k}: string onto M09-throat's axis", TT.APPROACH_SPEED / 4)
            tgt = on_ax
            ak = self.grip_point_arc()
            self.line(tgt + self.fwd * self.T10A_INC, TT.CLOSED_PLAN, f"T10A: stroke {k}/{n} along M09-throat's axis", self.T10A_SPEED)
            slip = abs(self.grip_point_arc() - ak)
            rows.append({"k": k, "t": round(S.data.time, 2), "slip_mm": round(slip * 1000, 3), "fingers_N": S.finger_string_contacts(),
                         "overlap_so_far_mm": round(max(0.0, -S.max_pen["value"]) * 1000, 3),
                         "string_out_of_M09_throat_mm": round(S.arc_from_tip(th["entry"])[0] * 1000, 1)})
            self.partial["increments"] = rows
            if slip > TT.PT.GRIP_SLIP_STOP:
                raise Failure(f"T10A: the string slid {slip * 1000:.2f} mm in the fingers in stroke {k}")
            self.release(f"T10A: stroke {k}: release to regrip (clamp B closes on M09)")
            S.wait(0.3, f"T10A: stroke {k}: string loose between the open fingers")
            if k == n:
                # tries 7-8: the regrip near the tip (slide, then top-down 32/40/48 mm) was refused by the planner (left
                # finger vs the racket frame: the axis pull lays the tail over the throat). T10A now ends here - clamp B
                # holds M09, the hand opens wide and lifts (a checkpoint) - and T10R plans the regrip (leads x rolls)
                S.fingers(fc_run_WIDE(), f"T10A: stroke {k}: open the fingers wide", 0.4)
                self.line(S.pad() + [0, 0, 0.03], fc_run_WIDE(), "T10A: lift the wide-open hand", TT.APPROACH_SPEED)
                S.fingers(TT.OPEN, "T10A: fingers back to the normal opening", 0.3)
                break
            # try 6: sliding back along the AXIS missed the regrip (the released 107 mm tail sagged out of the open
            # fingers): slide to where the string really is, at the wanted arc; a miss -> validated grasp from above
            S.arc_window = 0.40
            try:
                a_t = (self.grip_point_arc() + self.T10A_INC) if k < n else tm.M07_GRIP
                g = S.point_at_distance_from_tip(a_t)
            finally:
                S.arc_window = None
            self.line(g, TT.OPEN, f"T10A: stroke {k}: slide the open hand along the string", TT.APPROACH_SPEED / 2)
            try:
                self.grasp(f"T10A: stroke {k}: regrip (clamp B opens)")
            except Failure as e:
                if "did not grip" not in str(e) or self._holding():
                    raise
                self.notes.setdefault("sb_recoveries", []).append({"t": round(S.data.time, 2), "what": f"T10A stroke {k}: regrip missed -> grasp from above", "why": str(e)[:160]})
                S.fingers(TT.OPEN, f"T10A: stroke {k}: reopen", 0.3)
                S.arc_window = 0.40
                try:
                    g = S.point_at_distance_from_tip(a_t)
                finally:
                    S.arc_window = None
                self.grasp_string_near(g, f"T10A: stroke {k}: regrip from above")
        a1 = self.grip_point_arc()
        r["increments"] = rows
        slip_a, slip_b = max(x["slip_mm"] for x in rows) / 1000, 0.0
        r.update({"pulled_tip_mm": round(float(np.linalg.norm(S.tip() - tip0)) * 1000, 1),
                  "slip_in_grip_mm": round((slip_a + slip_b) * 1000, 3), "regrip_point_from_tip_mm": round(a1 * 1000, 1),
                  "regrip_force_N": gg.get("finger_force_N"), "max_bend_deg": S.max_bend_deg(),
                  "string_out_of_M09_throat_mm": round(S.arc_from_tip(self.throat["entry"])[0] * 1000, 1)})
        return r

    def t10a(self):
        S = self.S
        self._prep_t("T10A", ("M09-head", "M09-throat"), True, False, hold_rot=False)
        r0 = self.partial

        def go():
            if self._holding():
                raise Failure("T10A: the Panda already holds the string")
            if not S.closed["B"]:
                raise Failure("T10A: clamp B must hold M09")
            b0 = self._budget()
            r = self._b8_slide()
            r["budget_before_after"] = [b0, self._budget()]
            r["clamp_B_open_while_holding"] = not S.closed["B"]
            r0.update(r)
            return r0
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    T10R_LEADS = (0.106, 0.090, 0.120, 0.075, 0.140)   # tries 1-2 at 32 mm: the tail lies on the racket handle there;
                                                     # 106 mm = NHF P3/P4 validated LONG_LEAD (one push past the clamp)
    T10R_ROLLS = (0, 30, -30, 45, -45, 60, -60, 90, -90)

    def t10r(self):
        S, P = self.S, self.P
        self._prep_t("T10R", ("M09-head", "M09-throat"), True, True, hold_rot=False)
        r = self.partial

        def go():
            if self._holding():
                raise Failure("T10R: the Panda already holds the string")
            if not S.closed["B"]:
                raise Failure("T10R: clamp B must hold M09")
            refused, pick = [], None
            for lead in self.T10R_LEADS:
                S.arc_window = 0.40
                try:
                    g = S.point_at_distance_from_tip(lead)
                    g2 = S.point_at_distance_from_tip(lead + 0.010)
                finally:
                    S.arc_window = None
                t = g - g2
                t /= np.linalg.norm(t)
                pts = S.string_points("A")
                arcB = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
                dmin = float(np.min(np.linalg.norm(pts[np.abs(arcB - lead) > SL.THT0.OWN_ARC] - g, axis=1)))
                for roll in self.T10R_ROLLS:
                    rot, nrm = self._rl_rot(t, roll)
                    appr = g + nrm * 0.06
                    try:
                        P.sync(S, [S.pad(), appr])
                        q1 = [q for _, qs in P.goto(S.q_cmd, appr, rot, TT.OPEN, "probe") for q in qs][-1]
                        P.sync(S, [S.pad(), g])
                        qg = np.asarray(P.line(q1, g, rot, TT.OPEN, "probe")[-1])
                    except Failure as e:
                        refused.append(f"lead {lead * 1000:.0f} roll {roll}: {str(e)[:70]}")
                        continue
                    c = self._solid_clear(qg, TT.OPEN)
                    if c[0] < 3.0:
                        refused.append(f"lead {lead * 1000:.0f} roll {roll}: hand {c[0]} mm from {c[1]}")
                        continue
                    pick = {"lead_mm": round(lead * 1000), "roll_deg": roll, "hand_to_solids_mm": c,
                            "other_string_mm": round(dmin * 1000, 1), "g": g, "rot": rot, "appr": appr}
                    break
                if pick:
                    break
            r["refused"] = refused[-12:]
            if not pick:
                raise Failure(f"T10R: no planned grasp near end B ({refused[-4:]})")
            r["pick"] = {k: v for k, v in pick.items() if k not in ("g", "rot", "appr")}
            self.rot = pick["rot"]
            S.mark(f"T10R: grasp end B {pick['lead_mm']} mm behind its tip (roll {pick['roll_deg']} deg)")
            self.goto(pick["appr"], TT.OPEN, "T10R: to the approach point")
            self.line(pick["g"], TT.OPEN, "T10R: fingers in beside the string", TT.APPROACH_SPEED)
            # try 1 closed on nothing: as M07Run.grasp_string_near - re-measure the same string point, follow it with
            # the open fingers (<= 3 corrections, each planned), close; a miss reopens and tries again (<= 3)
            S.arc_window = 0.40
            try:
                s_arc = S.arc_from_tip(pick["g"])[0]
            finally:
                S.arc_window = None
            log = []
            for k in range(1, 4):
                for _ in range(3):
                    S.arc_window = 0.40
                    try:
                        g2 = S.point_at_distance_from_tip(s_arc)
                    finally:
                        S.arc_window = None
                    off = float(np.linalg.norm(g2 - S.pad()))
                    if off < 0.0008:
                        break
                    if off > 0.020:
                        raise Failure(f"T10R: the string moved {off * 1000:.1f} mm away from the open fingers")
                    log.append({"attempt": k, "t": round(S.data.time, 3), "followed_mm": round(off * 1000, 2)})
                    self.line(g2, TT.OPEN, "T10R: follow the string (re-measured)", TT.APPROACH_SPEED / 2)
                try:
                    r["grasp"] = self.grasp(f"T10R: grasp near end B (clamp B keeps M09), attempt {k}")
                    break
                except Failure as e:
                    log.append({"attempt": k, "missed": str(e)[:120]})
                    if "did not grip" not in str(e) or k == 3:
                        r["follow"] = log
                        raise
                    S.fingers(TT.OPEN, "T10R: reopen after a missed grasp", 0.3)
                    S.wait(0.3, "T10R: string settles")
            r["follow"] = log
            r["grip_behind_tip_mm"] = round(self.grip_point_arc() * 1000, 1)
            r["budget"] = self._budget()
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def t10b(self):
        S = self.S
        r = self.partial
        self._prep_t("T10B", ("M09-head", "M09-throat"), True, True)
        w1 = sc._clamp_spot("M08-head", self.W1_DEPTH)
        w2 = sc._clamp_spot("M10-throat", self.W2_DEPTH)

        def go():
            if not self._holding():
                raise Failure("T10B: the Panda must hold end B while the clamps change jobs")
            r["clamp_B_path_vs_robot_planner"] = c1 = self._clamp_vs_robot("B", w1)
            if c1["min_mm"] < 3.0:
                raise Failure(f"T10B: clamp B's path to M08 comes {c1['min_mm']} mm from the robot (planner)")
            self._clamp_moving = True
            try:
                if S.closed["B"]:
                    S.active = "B"
                    S.clamp(False, "T10B: clamp B opens on M09 (the Panda holds end B)")
                    S.closed["B"] = False
                    S.wait(0.3, "T10B: clamp B open")
                S.active = "B"
                r["W1"] = self.move_clamp("B", w1, "M08-head", center_on_string=True)
                S.wait(0.3, "T10B: clamp B open around M08")
                S.closed["B"] = True
                S.clamp(True, "T10B: clamp B closes on M08 (clamp A still holds the division)")
                S.wait(0.5, "T10B: clamp B closed on M08")
            finally:
                self._clamp_moving = False
            hb = SB.M6.M06Run.clamp_hold(self, "B")
            r["clamp_B_on_M08"] = hb
            if not hb["squeeze_N"]:
                raise Failure("T10B: clamp B closed on M08 but does not squeeze")
            # the division is now checked in clamp B's jaws (its validated holder from LC to X1)
            self.notes["sb_div_clamp"] = "B"
            self._div_clamp = "B"
            self._rereference("T10B: the division is checked in clamp B's jaws")
            r["clamp_A_path_vs_robot_planner"] = c2 = self._clamp_vs_robot("A", w2)
            if c2["min_mm"] < 3.0:
                raise Failure(f"T10B: clamp A's path to M10-throat comes {c2['min_mm']} mm from the robot (planner)")
            self._clamp_moving = True
            try:
                S.active = "A"
                S.clamp(False, "T10B: clamp A opens on M08 (clamp B holds the division)")
                S.closed["A"] = False
                S.wait(1.0, "T10B: clamp A open - does the division hold?")
                r["W2"] = self.move_clamp("A", w2, "M10-throat")
                S.wait(0.3, "T10B: clamp A open at M10-throat")
            finally:
                self._clamp_moving = False
            self._rereference("after T10B")
            self.clamp_of = {"A": "A", "B": "A"}
            self.notes["sb_tip_clamp"] = "A"
            S.active = "A"
            r["after"] = {"clamp_B": SB.M6.M06Run.clamp_hold(self, "B"), "clamp_joints": self._clamp_joints(),
                          "fingers_N": S.finger_string_contacts()}
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def t10c(self):
        self._prep_t("T10C", ("M09-head", "M09-throat"), True, True)

        def go():
            if not self._holding():
                raise Failure("T10C: the Panda must hold end B")
            r = self.b9()
            r["budget"] = self._budget()
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def t10d(self):
        self._prep_t("T10D", ("M10-throat", "M10-head"), True, False)

        def go():
            if not self._holding():
                raise Failure("T10D: the Panda must hold end B")
            r = self.b10()
            r["budget"] = self._budget()
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False

    def t10e(self):
        S = self.S
        self._prep_t("T10E", ("M10-throat", "M10-head"), True, True)

        def go():
            r = self.b11()
            ha = SB.M6.M06Run.clamp_hold(self, "A")
            r["clamp_A_holds_end_B"] = ha
            if not ha["squeeze_N"]:
                raise Failure("T10E: clamp A does not hold end B in M10")
            r["budget"] = self._budget()
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False


class SideBM10P(SideBM10):
    """M10, second branch. Branch 1 (T10A axis strokes, T10R 75 mm lead, T10B swap: all ok; checkpoints *_branch1)
    ended at T10C: the carry's pre-pose (lead + 6 mm outside M10-throat) lies in the racket handle (planner). A string
    leaving M09-throat points along M09's axis - over the handle - and a released tail springs back there, so near the
    tip it can only be grasped from far back. T10P keeps the tip in hand instead: grasp M07_GRIP behind the tip while
    the tail is still short (after_S9E, as T10A try 3), then b8's geometry (PULL_OUT_FLAT straight, PULL_OUT_UP at
    PULL_OUT_UP_DEG up, above the handle) in P_INC strokes; after each stroke the grip is renewed IN PLACE (clamp B
    closes on M09, fingers open to the normal opening and close again at the same point, clamp B opens) so the creep
    (~4 % of the pulled length per grip, T10A tries 3-5) never exceeds 1 mm per grip. The Panda never lets go."""
    STEPS = SideBM09.STEPS + [
        ("T10P", "M10: grasp 32 mm behind end B; pull 60 mm flat + 100 mm up out of M09-throat, in-place regrips", "t10p")] + \
        [s for s in SideBM10.STEPS if s[0] in ("T10B", "T10C", "T10D", "T10E")]
    P_INC = 0.020
    P_FLAT, P_UP = 0.020, 0.120
    P_UP_DEG = 15.0

    def _close_following(self, s_arc, label):
        S = self.S
        log = []
        for k in range(1, 4):
            for _ in range(3):
                S.arc_window = 0.40
                try:
                    g2 = S.point_at_distance_from_tip(s_arc)
                finally:
                    S.arc_window = None
                off = float(np.linalg.norm(g2 - S.pad()))
                if off < 0.0008:
                    break
                if off > 0.020:
                    raise Failure(f"{label}: the string moved {off * 1000:.1f} mm away from the open fingers")
                log.append({"attempt": k, "followed_mm": round(off * 1000, 2)})
                self.line(g2, TT.OPEN, f"{label}: follow the string (re-measured)", TT.APPROACH_SPEED / 2)
            try:
                self.grasp(f"{label}: close again (clamp B opens), attempt {k}")
                return log
            except Failure as e:
                log.append({"attempt": k, "missed": str(e)[:100]})
                if "did not grip" not in str(e) or k == 3:
                    raise
                S.fingers(TT.OPEN, f"{label}: reopen after a missed grasp", 0.3)
                S.wait(0.3, f"{label}: string settles")
        return log

    def t10p(self):
        import math
        S = self.S
        tm = TT.tm
        self._prep_t("T10P", ("M09-head", "M09-throat"), True, False, hold_rot=False)
        r = self.partial

        def go():
            if self._holding():
                raise Failure("T10P: the Panda already holds the string")
            if not S.closed["B"]:
                raise Failure("T10P: clamp B must hold M09")
            b0 = self._budget()
            S.arc_window = 0.12
            try:
                want = S.point_at_distance_from_tip(tm.M07_GRIP)
            finally:
                S.arc_window = None
            r["grasp"] = self.grasp_string_near(want, "T10P: grasp the tail 32 mm behind end B")
            r["grip_behind_tip_mm"] = round(self.grip_point_arc() * 1000, 1)
            th = self.throat
            E = np.asarray(th["entry"])
            pad = S.pad()
            on_ax = E + self.fwd * float((pad - E) @ self.fwd)
            r["pad_off_M09_throat_axis_mm"] = round(float(np.linalg.norm(pad - on_ax)) * 1000, 2)
            self.line(on_ax, TT.CLOSED_PLAN, "T10P: tail onto M09-throat's axis", TT.APPROACH_SPEED / 4)
            up = math.radians(self.P_UP_DEG)       # try 3 at b8 35 deg: 0.693 mm on M09-throat's top edge at a release
            d_up = self.fwd * math.cos(up) + np.array([0, 0, math.sin(up)])
            # try 2: the 3rd flat stroke drove the tip (32 mm ahead of the fingers) into racket_col_throat_0229, ~120 mm
            # out along M09's axis (0.636 mm, slip 1.08 mm): only P_FLAT straight, then up (above the throat part)
            plan = [("flat", self.fwd)] * int(round(self.P_FLAT / self.P_INC)) + \
                   [("up", d_up)] * int(round(self.P_UP / self.P_INC))
            rows = []
            for k, (kind, dvec) in enumerate(plan, 1):
                ak = self.grip_point_arc()
                self.line(S.pad() + dvec * self.P_INC, TT.CLOSED_PLAN, f"T10P: stroke {k}/{len(plan)} ({kind})", self.T10A_SPEED)
                slip = abs(self.grip_point_arc() - ak)
                rows.append({"k": k, "kind": kind, "t": round(S.data.time, 2), "slip_mm": round(slip * 1000, 3),
                             "fingers_N": S.finger_string_contacts(), "overlap_so_far_mm": round(max(0.0, -S.max_pen["value"]) * 1000, 3),
                             "string_out_of_M09_throat_mm": round(S.arc_from_tip(th["entry"])[0] * 1000, 1),
                             "grip_behind_tip_mm": round(self.grip_point_arc() * 1000, 1)})
                r["strokes"] = rows
                if slip > TT.PT.GRIP_SLIP_STOP:
                    raise Failure(f"T10P: the string slid {slip * 1000:.2f} mm in the fingers in stroke {k}")
                if k < len(plan):
                    s_arc = self.grip_point_arc()
                    self.release(f"T10P: stroke {k}: renew the grip in place (clamp B closes on M09)")
                    S.wait(0.2, f"T10P: stroke {k}: fingers at the normal opening")
                    # try 1: closing again at once missed (the released tail moved out of the open fingers):
                    # re-measure the same string point and follow it, then close (M07Run.grasp_string_near)
                    rows[-1]["regrip"] = self._close_following(s_arc, f"T10P: stroke {k}")
            r["budget_before_after"] = [b0, self._budget()]
            r["clamp_B_open_while_holding"] = not S.closed["B"]
            return r
        try:
            return self._watched(go, clamp_B_free=False)
        finally:
            self._m07 = False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="S9A")
    ap.add_argument("--to", dest="stop", default="S9E")
    ap.add_argument("--load-dir", default=str(SL.CKPT / "side_b_manual"))
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    run = SideBM10P(a.load_dir, OUT, a.tag)
    res = run.run(a.start, a.stop, TT.TM.START)
    if (OUT / "after_I1.pkl").exists() and not (OUT / "manual_end_B_initialization.pkl").exists():
        shutil.copy2(OUT / "after_I1.pkl", OUT / "manual_end_B_initialization.pkl")
    print(json.dumps(res, indent=1, default=float)[:6000])
    print(f"wall time {time.time() - t0:.0f} s, peak memory {T.peak_memory_mb()} MB", flush=True)
