"""
tm_core.py - planning and physics for milestone 2, reusing milestone 1 (main_string/ms_core.py).

Same IK, the same collision-aware planner (in a model without the string) and the same physics
execution as milestone 1; only adapted to the longer string with shorter pieces (scene_two.py).
Adds:
  * checkpoints: the complete physics state can be saved and restored exactly, so a later stage can
    be developed without re-simulating the earlier ones (restoring the exact state is the same as
    continuing the simulation: nothing about the string is changed);
  * measurements of how the string slides through a hole (material coordinate at the hole).
"""
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "main_string"))

import ms_core  # noqa: E402
from ms_core import Arm, Failure, pinch_rot  # noqa: E402,F401
from scene_two import build_spec, piece_lengths  # noqa: E402


class Planner(ms_core.Planner):
    def __init__(self, **kw):
        self.model = build_spec(with_string=False, **kw).compile()
        self.arm = Arm(self.model)
        self.cdata = mujoco.MjData(self.model)
        m = self.model
        link0 = m.body("link0").id
        self.robot = {b for b in range(m.nbody) if m.body_rootid[b] == link0}
        self.base = link0
        self.floor = m.geom("floor").id


class Sim(ms_core.Sim):
    def __init__(self, segs=None, **kw):
        self.segs = np.array(piece_lengths() if segs is None else segs)
        self.n = len(self.segs)
        self.length = float(self.segs.sum())
        self.model = build_spec(segs=list(self.segs), **kw).compile()
        m = self.model
        self.data = mujoco.MjData(m)
        mujoco.mj_forward(m, self.data)
        self.arm = Arm(m)
        self.act = np.array([m.actuator(f"actuator{i}").id for i in range(1, 9)])
        link0 = m.body("link0").id
        self.robot = {b for b in range(m.nbody) if m.body_rootid[b] == link0}
        self.base = link0
        self.string_bodies = [m.body(f"string_{i}").id for i in range(self.n)]
        self.string_geoms = {m.geom(f"string_g{i}").id for i in range(self.n)}
        self.racket_geoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith("racket_col_")}
        self.feeder_geoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith(("feeder_wall", "clamp_"))}
        self.clamp_act = [m.actuator(f"clamp_act{k}").id for k in (0, 1)]
        self.clamp_closed = False
        self.grip_force = 30.0           # N per finger (scene default)
        self.grip_track = None
        self.finger_geoms = {"left": {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("left_finger").id},
                             "right": {g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("right_finger").id}}
        self.floor = m.geom("floor").id
        self.tip_site = m.site("string_tip").id
        self.frames, self.frame_times, self.phase_marks = [], [], []
        self.next_frame = 0.0
        self.robot_hits = []
        self.events = []
        self.q_cmd = None
        self.finger_cmd = 0.0
        self.max_pen = {"value": 0.0, "where": None}
        self.unstable = False
        self.robot_mask = np.zeros(m.nbody, bool)
        self.robot_mask[list(self.robot)] = True
        self.string_mask = np.zeros(m.ngeom, bool)
        self.string_mask[list(self.string_geoms)] = True
        self.racket_mask = np.zeros(m.ngeom, bool)
        self.racket_mask[list(self.racket_geoms)] = True

    def string_points(self):
        d = self.data
        pts = [d.xpos[b] - d.xmat[b].reshape(3, 3)[:, 2] * (s / 2) for b, s in zip(self.string_bodies, self.segs)]
        pts.append(d.site_xpos[self.tip_site].copy())
        return np.array(pts)

    def _check_contacts(self, label):
        """Robot touching the racket, feeder or table (same check as milestone 1, vectorized)."""
        m, d = self.model, self.data
        if d.ncon == 0:
            return
        g = d.contact.geom[:d.ncon]
        b = m.geom_bodyid[g]
        r = self.robot_mask[b]
        hit = r[:, 0] ^ r[:, 1]
        if not hit.any():
            return
        for k in np.nonzero(hit)[0]:
            other = g[k, 1] if r[k, 0] else g[k, 0]
            if other in self.racket_geoms or other in self.feeder_geoms or (other == self.floor and self.base not in b[k]):
                what = ("racket" if other in self.racket_geoms else m.geom(other).name.split("_")[0]
                        if other in self.feeder_geoms else "table")
                part = m.body(b[k, 0] if r[k, 0] else b[k, 1]).name
                text = f"{part} touches the {what}"
                if not self.robot_hits or self.robot_hits[-1]["what"] != text:
                    self.robot_hits.append({"what": text, "during": label, "t": round(d.time, 3)})

    def step(self, label):
        super().step(label)
        if self.frames and self.frames[-1].dtype != np.float32:
            self.frames[-1] = self.frames[-1].astype(np.float32)
        # (MuJoCo resets the whole simulation when it detects a bad acceleration, and counts a warning)
        if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            self.unstable = True
            raise Failure(f"{label}: the simulation became numerically unstable")
        self._k = getattr(self, "_k", 0) + 1
        if self._k % 10 == 0:
            self._check_penetration(label)
            if getattr(self, "grip_track", None) is not None:
                self._track_grip()

    # ---- grip force and what the fingers do to the string -----------------------------------------
    def set_grip_force(self, force, label, ramp=0.3):
        """Change the force-limited grasp (each finger squeezes with `force`), like the Franka Hand's
        grasp(width, force) with a new force. Ramped, while the arm holds still."""
        a = self.act[7]
        f0 = self.model.actuator_forcerange[a, 1] / 2
        t0 = self.data.time
        while self.data.time - t0 < ramp + 0.2:
            u = min(1.0, (self.data.time - t0) / ramp)
            f = f0 + (force - f0) * u
            self.model.actuator_forcerange[a] = [-2 * f, 2 * f]
            self.data.ctrl[self.act[:7]] = self.q_cmd
            self.step(label)
        self.grip_force = force

    def grip_detail(self):
        """Squeeze (normal force) of each finger on the string, the pulling force the fingers pass to
        the string (friction, along the string), and the deepest finger-string overlap in the contact
        model (how far the steel presses into the string model)."""
        m, d = self.model, self.data
        f = np.zeros(6)
        out = {"left": 0.0, "right": 0.0, "pull": np.zeros(3), "overlap": 0.0}
        for i in range(d.ncon):
            c = d.contact[i]
            for side, gs in self.finger_geoms.items():
                if (c.geom1 in gs and c.geom2 in self.string_geoms) or (c.geom2 in gs and c.geom1 in self.string_geoms):
                    mujoco.mj_contactForce(m, d, i, f)
                    out[side] += f[0]
                    fw = c.frame.reshape(3, 3).T @ f[:3]          # force on geom2, world frame
                    out["pull"] += fw if c.geom2 in self.string_geoms else -fw
                    out["overlap"] = max(out["overlap"], -c.dist)
        return out

    def _track_grip(self):
        g = self.grip_detail()
        t = self.grip_track
        fwd = t["fwd"]
        t["n"] += 1
        t["max_squeeze_N"] = max(t["max_squeeze_N"], g["left"], g["right"])
        t["min_squeeze_N"] = min(t["min_squeeze_N"], g["left"], g["right"])
        t["max_pull_N"] = max(t["max_pull_N"], float(g["pull"] @ fwd))
        t["max_finger_string_overlap_mm"] = max(t["max_finger_string_overlap_mm"], g["overlap"] * 1000)
        pull = float(g["pull"] @ fwd)
        if pull > 4.0 and not t["_in_spike"]:
            t["pull_spikes_over_4N"] += 1
        t["_in_spike"] = pull > 4.0
        # string-frame overlap deeper than the string radius (0.625 mm): counted as significant
        d = self.data
        if d.ncon:
            gg = d.contact.geom[:d.ncon]
            sf = (self.string_mask[gg[:, 0]] & self.racket_mask[gg[:, 1]]) | (self.string_mask[gg[:, 1]] & self.racket_mask[gg[:, 0]])
            if sf.any() and d.contact.dist[:d.ncon][sf].min() < -0.000625:
                t["ms_with_string_frame_overlap_over_0.625mm"] += 10

    def start_grip_track(self, fwd):
        self.grip_track = {"fwd": np.asarray(fwd), "n": 0, "max_squeeze_N": 0.0, "min_squeeze_N": 1e9,
                           "max_pull_N": 0.0, "max_finger_string_overlap_mm": 0.0, "pull_spikes_over_4N": 0,
                           "_in_spike": False, "ms_with_string_frame_overlap_over_0.625mm": 0}

    def stop_grip_track(self):
        t, self.grip_track = self.grip_track, None
        t.pop("fwd"), t.pop("_in_spike")
        return {k: round(v, 3) if isinstance(v, float) else v for k, v in t.items()}

    def _check_penetration(self, label):
        """Deepest string-frame overlap seen so far (contact model check, every 10 ms)."""
        m, d = self.model, self.data
        if d.ncon == 0:
            return
        g = d.contact.geom[:d.ncon]
        sf = (self.string_mask[g[:, 0]] & self.racket_mask[g[:, 1]]) | (self.string_mask[g[:, 1]] & self.racket_mask[g[:, 0]])
        if not sf.any():
            return
        dist = d.contact.dist[:d.ncon][sf]
        k = int(np.argmin(dist))
        if dist[k] < self.max_pen["value"]:
            self.max_pen = {"value": float(dist[k]), "where": label, "t": round(d.time, 3),
                            "pos": np.round(d.contact.pos[:d.ncon][sf][k], 4).tolist()}

    def clamp(self, close, label, ramp=0.3, wait=0.5):
        """Close (squeeze with the clamp force) or open the stringing-machine clamp; the robot holds still."""
        from scene_two import CLAMP_CLOSE_CMD
        start = self.data.ctrl[self.clamp_act[0]]
        goal = CLAMP_CLOSE_CMD if close else 0.0
        t0 = self.data.time
        while self.data.time - t0 < max(wait, ramp):
            u = min(1.0, (self.data.time - t0) / ramp)
            self.data.ctrl[self.clamp_act] = start + (goal - start) * u
            self.data.ctrl[self.act[:7]] = self.q_cmd
            self.step(label)
        self.clamp_closed = close

    def clamp_string_force(self):
        m, d = self.model, self.data
        f, tot = np.zeros(6), 0.0
        jaw = {m.geom("clamp_jaw0").id, m.geom("clamp_jaw1").id}
        for i, c in enumerate(d.contact[:d.ncon]):
            if (c.geom1 in jaw and c.geom2 in self.string_geoms) or (c.geom2 in jaw and c.geom1 in self.string_geoms):
                mujoco.mj_contactForce(m, d, i, f)
                tot += f[0]
        return round(tot / 2, 1)

    # ---- string measurements -----------------------------------------------------------------
    def material_at(self, p):
        """Distance along the string from the TAIL to the string point nearest p (this changes
        exactly by the amount of string that slid past p)."""
        s, _ = self.arc_from_tip(p)
        return self.length - s

    def string_through(self, h, pts=None):
        """Largest distance (mm) of the string centerline from the hole axis inside the hole
        channel, or None if the string does not run through the hole."""
        pts = self.string_points() if pts is None else pts
        axis = h["exit"] - h["entry"]
        L = np.linalg.norm(axis)
        u = axis / L
        inside = []
        for a, b in zip(pts[:-1], pts[1:]):
            for t in np.linspace(0, 1, 6):
                p = a + (b - a) * t
                s = (p - h["entry"]) @ u
                if 0 <= s <= L:
                    inside.append(np.linalg.norm(p - h["entry"] - u * s))
        if not inside or min(inside) > 0.0025:
            return None
        near = [x for x in inside if x < 0.0025]
        return round(max(near) * 1000, 3)

    def max_bend_deg(self):
        pts = self.string_points()
        dd = np.diff(pts, axis=0)
        dd /= np.linalg.norm(dd, axis=1)[:, None]
        cos = np.clip(np.einsum("ij,ij->i", dd[:-1], dd[1:]), -1, 1)
        return round(float(np.degrees(np.arccos(cos)).max()), 2)

    # ---- checkpoints -----------------------------------------------------------------------------
    def save(self, path, extra=None):
        m, d = self.model, self.data
        size = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION)
        state = np.zeros(size)
        mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        keep = {k: getattr(self, k) for k in ("frame_times", "phase_marks", "next_frame", "robot_hits",
                                              "events", "q_cmd", "finger_cmd", "max_pen", "clamp_closed", "grip_force")}
        with open(path, "wb") as f:
            pickle.dump({"state": state, "frames": np.array(self.frames, np.float32), "keep": keep,
                         "extra": extra}, f)

    def load(self, path):
        with open(path, "rb") as f:
            c = pickle.load(f)
        m, d = self.model, self.data
        mujoco.mj_setState(m, d, c["state"], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m, d)
        self.frames = list(c["frames"])
        for k, v in c["keep"].items():
            setattr(self, k, v)
        return c["extra"]
