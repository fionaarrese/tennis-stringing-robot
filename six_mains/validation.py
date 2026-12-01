r"""
validation.py - shared, task-based validation rules (2026-11-13, agreed with the user).

Every contact and check falls into one of three classes:
  NORMAL   physical contacts that are part of real stringing (string on the frame, in the holes, on the TF7000
           supports, on the floor, on other string; clamp jaws on the string they hold; fingers at the grip):
           logged (samples, episodes, duration, force, overlap), never a stop by themselves
  MINOR    unexpected but harmless while small (robot brushing loose string, an open clamp touching the string,
           pulled string rubbing on other string): logged, flagged when they reach APPROACH of their limit, a stop
           only past the limit
  FAILURE  a stop at once: string-solid overlap > 0.625 mm, finger-string force > 300 N, MuJoCo instability, robot
           touching a solid, robot touching the string in the active section or past 1 N / 10 mm drag, open clamp
           pressing on the string > 2 N, the pulled section touching itself
Limits kept unchanged (checked where they were): 4 N feeding force, 1 mm grip slip, 1.5 mm tip movement in clamp A
(tip_holder_test4's pull guard), 10 deg hand turn and clamp-frame / clamp-robot contacts (step_L_test's monitor),
the per-step 0.625 mm and grip-crush checks of the run framework.

Settling is local and task-based (replaces "the whole string still"): before an action, string pieces within ZONE_R
of where the action happens (planned hand path, worked holes, a closing clamp) must move < ZONE_SPEED, no piece
moving faster than that may be within ROBOT_CLEAR of the robot, and the kinetic energy (robot and clamps still) must
not jump to more than KE_RISE_FACTOR x its maximum over the previous RISE_WINDOW - motion far away may continue if it
is dying out. A jump like that with nothing driving the system is treated as numerical instability. (A total-energy
check was tried first on the recorded K1H states: the energy stored in contacts and in the clamp-jaw servos is not
measurable, and its slow exchange with the string's bending springs, ~2.5e-6 J/s, looked like a rise while the
motion was dying out - false alarms. Normal decaying motion changed the kinetic energy by up to ~1.8x in 1-3 s.)

Before a regrasp the settling is reach-based (ReachSettle, user 2026-11-13; the first Option 1 run stopped because
LocalSettle's 300 mm stroke zone held the free loop's bobbing tip, 8.5 mm/s, and measured robot clearance from the
hovering hand): only the string within GRASP_R of the next grasp point must be still (< ZONE_SPEED); motion elsewhere
is fine if its observed range plus PATH_MARGIN stays clear of the planned hand path for the next stroke only.
"""
import mujoco
import numpy as np

NORMAL, MINOR, FAILURE = "normal", "minor", "failure"

OVERLAP_LIMIT = 0.000625      # m, any string-solid contact: the string radius (beyond it the string can pass through)
GRIP_CRUSH_N = 300.0          # finger-string contact force: 10 x the 30 N grip (unchanged)
SPIKE_LOG_N = 90.0            # finger-string force logged as a spike (3 x the grip), with its duration
ROBOT_STRING_N = 1.0          # robot touching loose string: stop above this force (provisional) ...
ROBOT_STRING_DRAG = 0.010     # ... or when the touched piece is dragged this far during the touch (m, provisional)
OPEN_CLAMP_N = 2.0            # an open clamp touching the string: stop above this force
APPROACH = 0.5                # flag a minor contact when it reaches this fraction of its stop limit
OVERLAP_WARN = 0.5 * OVERLAP_LIMIT   # string-solid overlap above half the limit: a WARNING (logged, printed), not a stop
GRIP_PIECES = 6               # finger contacts within this many pieces (30 mm) of the grip are the grip itself
SELF_SKIP = 3                 # string-string contacts between pieces this close are neighbours, not contacts

ZONE_R = 0.10                 # active zone: within this of the planned hand path, the worked hole(s), a closing clamp
ZONE_SPEED = 0.005            # m/s: string in the active zone must move slower than this ...
ROBOT_CLEAR = 0.05            # ... and no string moving faster than ZONE_SPEED within this of the robot
SETTLE_DT = 1.0               # s between settling checks
SETTLE_CHECKS = 2             # zone and robot rules met this many checks in a row ...
SETTLE_MIN_S = 3.0            # ... and at least this long (so the energy trend over RISE_WINDOW is known)
SETTLE_MAX_S = 10.0           # else stop and report
RISE_WINDOW = 3.0             # s
KE_RISE_FACTOR = 3.0          # kinetic energy above this x its maximum over the previous RISE_WINDOW ...
KE_FLOOR_J = 1e-6             # ... and above this (~ the whole string at 2-3 mm/s) = numerical, stop
# reach-based settling before a regrasp (user, 2026-11-13; replaces LocalSettle's zones there, see ReachSettle)
GRASP_R = 0.030               # string within this of the next grasp point must move < ZONE_SPEED
PATH_MARGIN = 0.010           # moving string elsewhere: its observed range + this must stay clear of the planned hand path
ENVELOPE_WINDOW = 3.0         # s of observed motion that make the range (>= 2 periods of the loop's ~1.5 s bob)
# FAILURE (2026-11-14, step L feeding): string jamming / buckling - the string no longer advances through the hole
FEED_CHECK_AFTER = 0.030      # m of hand travel in a stroke before the check applies
FEED_MIN_RATIO = 0.5          # string advanced through the fed hole / hand travel below this = jammed or buckling
                              # (healthy L2 strokes: 0.96-0.97)


def feed_failure(hand_travel_m, fed_m):
    """FAILURE class: the string is not advancing with the hand (jammed, or buckling between grip and hole)."""
    if hand_travel_m >= FEED_CHECK_AFTER and fed_m < FEED_MIN_RATIO * hand_travel_m:
        return (f"string not advancing: {fed_m * 1000:.1f} mm through the hole for {hand_travel_m * 1000:.1f} mm of "
                f"hand travel (< {FEED_MIN_RATIO:.0%}): jammed or buckling")
    return None


class Validator:
    """Classifies every contact each sample, keeps the contact ledger, returns the failures."""

    def __init__(self, m, robot_bodies, finger_geoms, base_body=None):
        self.m = m
        ng = m.ngeom
        self.piece = np.full(ng, -1)
        i = 0
        while True:
            try:
                self.piece[m.geom(f"string_g{i}").id] = i
            except KeyError:
                break
            i += 1
        self.n = i
        self.robot = np.isin(m.geom_bodyid, list(robot_bodies))
        self.finger = np.zeros(ng, bool)
        self.finger[list(finger_geoms)] = True
        self.base = base_body
        self.floor = m.geom("floor").id
        self.kind = []
        for g in range(ng):
            nm, bn = m.geom(g).name, m.body(m.geom_bodyid[g]).name
            if self.piece[g] >= 0:
                k = "string"
            elif self.robot[g]:
                k = "robot"
            elif g == self.floor:
                k = "floor"
            elif nm.startswith("racket_col_"):
                k = "racket"
            elif "clampA" in bn or "clampA" in nm:
                k = "clampA"
            elif "clampB" in bn or "clampB" in nm:
                k = "clampB"
            elif nm.startswith(("tf7000_pad_", "tf7000_lip_", "tf7000_post_")):
                k = "support"
            elif nm.startswith("tf7000_") or nm == "robot_pedestal":
                k = "machine"
            else:
                k = "other"
            self.kind.append(k)
        self.robot_col = [g for g in range(ng) if self.robot[g] and (m.geom_contype[g] | m.geom_conaffinity[g])]
        self.ledger, self.flags, self.spikes = {}, [], []
        self.overlap_warnings = []
        self._ep, self._touch, self._spike = {}, {}, None
        self.max_drag = {"value_mm": 0.0}
        self.max_robot_string_N = {"value": 0.0}
        self.max_open_clamp_N = {"value": 0.0}
        self.bad0 = None

    # ---- one sample ----------------------------------------------------------------------------------------
    def scan(self, d, t, dt, clamp_closed, grip_piece=None, active=None, pts=None):
        """Classify all contacts; update the ledger; return a list of failure texts (empty = carry on).
        clamp_closed: {"A": bool, "B": bool}; grip_piece: piece index at the fingers (or None, not holding);
        active(i) -> bool: piece i is in the section being worked (grip to the nearest hole / clamp)."""
        m, f6 = self.m, np.zeros(6)
        fails, groups = [], {}
        robot_touch, finger_max, open_force = {}, 0.0, {"A": 0.0, "B": 0.0}
        nb = int(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        if self.bad0 is None:
            self.bad0 = nb
        if nb > self.bad0:
            fails.append("MuJoCo reports numerical instability (bad acceleration)")
        act = active or (lambda i: False)
        for k in range(d.ncon):
            c = d.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            k1, k2 = self.kind[g1], self.kind[g2]
            if "string" not in (k1, k2) and "robot" not in (k1, k2):
                continue
            mujoco.mj_contactForce(m, d, k, f6)
            force, over = abs(float(f6[0])), max(0.0, -float(c.dist))
            if k1 == "string" and k2 == "string":
                i, j = self.piece[g1], self.piece[g2]
                if abs(i - j) <= SELF_SKIP:
                    continue
                if act(i) and act(j):
                    key = (FAILURE, "pulled section touches itself")
                    fails.append(f"the string section being pulled touches itself (pieces {i}, {j})")
                elif act(i) or act(j):
                    key = (MINOR, "pulled string rubs on other string")
                else:
                    key = (NORMAL, "string on string")
            elif "string" in (k1, k2):
                gs, go = (g1, g2) if k1 == "string" else (g2, g1)
                i, ko = self.piece[gs], self.kind[go]
                if ko == "robot":
                    if self.finger[go]:                     # crush check on every finger-string contact (as before)
                        finger_max = max(finger_max, force)
                    if self.finger[go] and grip_piece is not None and abs(i - grip_piece) <= GRIP_PIECES:
                        key = (NORMAL, "fingers grip the string")
                    elif act(i):
                        key = (FAILURE, "robot touches the active string section")
                        fails.append(f"{m.body(m.geom_bodyid[go]).name} touches the string being worked "
                                     f"(piece {i}, {force:.2f} N)")
                    else:
                        key = (MINOR, "robot touches loose string")
                        robot_touch[i] = robot_touch.get(i, 0.0) + force
                else:
                    if ko in ("clampA", "clampB"):
                        ck = ko[-1]
                        if clamp_closed.get(ck):
                            key = (NORMAL, f"clamp {ck} holds the string")
                        else:
                            key = (MINOR, f"open clamp {ck} touches the string")
                            open_force[ck] += force
                    else:
                        key = (NORMAL, {"racket": "string on racket frame", "floor": "string on floor",
                                        "support": "string on TF7000 racket support",
                                        "machine": "string on TF7000 (other part)"}.get(ko, f"string on {ko}"))
                    if over > OVERLAP_LIMIT:
                        fails.append(f"string-{ko} overlap {over * 1000:.3f} mm (limit {OVERLAP_LIMIT * 1000:.3f} mm) "
                                     f"at piece {i} ({m.geom(go).name})")
                    elif over > OVERLAP_WARN:
                        self._overlap_warning(over, t, i, m.geom(go).name, [round(float(x) * 1000) for x in c.pos])
            else:                                        # robot with a non-string solid
                gr, go = (g1, g2) if k1 == "robot" else (g2, g1)
                ko = self.kind[go]
                if ko == "robot" or (ko == "floor" and m.geom_bodyid[gr] == self.base):
                    continue
                key = (FAILURE, f"robot touches {ko}")
                fails.append(f"{m.body(m.geom_bodyid[gr]).name} touches {m.geom(go).name or ko}")
            e = groups.setdefault(key, {"n": 0, "force": 0.0, "max_force": 0.0, "overlap": 0.0})
            e["n"] += 1
            e["force"] += force
            e["max_force"] = max(e["max_force"], force)
            e["overlap"] = max(e["overlap"], over)
        # finger-string force: crush stop (unchanged 300 N), spikes logged with their duration
        if finger_max > GRIP_CRUSH_N:
            fails.append(f"finger-string contact {finger_max:.0f} N (limit {GRIP_CRUSH_N:.0f} N)")
        if finger_max > SPIKE_LOG_N:
            if self._spike is None:
                self._spike = {"t0": round(t, 4), "max_N": 0.0}
                self.spikes.append(self._spike)
            self._spike["max_N"] = round(max(self._spike["max_N"], finger_max), 1)
            self._spike["duration_s"] = round(t - self._spike["t0"] + dt, 4)
        else:
            self._spike = None
        # robot brushing loose string: force and drag of the touched piece during the touch
        if robot_touch and pts is not None:
            for i, fN in robot_touch.items():
                p0 = self._touch.setdefault(i, pts[i].copy())
                drag = float(np.linalg.norm(pts[i] - p0))
                self._minor_value("robot touches loose string: force", fN, ROBOT_STRING_N, t, i, "N")
                self._minor_value("robot touches loose string: drag", drag, ROBOT_STRING_DRAG, t, i, "m")
                if fN > self.max_robot_string_N["value"]:
                    self.max_robot_string_N = {"value": round(fN, 3), "t": round(t, 3), "piece": int(i)}
                if drag * 1000 > self.max_drag["value_mm"]:
                    self.max_drag = {"value_mm": round(drag * 1000, 2), "t": round(t, 3), "piece": int(i)}
                if fN > ROBOT_STRING_N:
                    fails.append(f"the robot presses on loose string with {fN:.2f} N (limit {ROBOT_STRING_N} N, piece {i})")
                if drag > ROBOT_STRING_DRAG:
                    fails.append(f"the robot drags loose string {drag * 1000:.1f} mm (limit {ROBOT_STRING_DRAG * 1000:.0f} mm, piece {i})")
        self._touch = {i: p for i, p in self._touch.items() if i in robot_touch}
        for ck, fN in open_force.items():
            if fN > 0:
                self._minor_value(f"open clamp {ck} touches the string", fN, OPEN_CLAMP_N, t, None, "N")
                if fN > self.max_open_clamp_N["value"]:
                    self.max_open_clamp_N = {"value": round(fN, 3), "t": round(t, 3), "clamp": ck}
                if fN > OPEN_CLAMP_N:
                    fails.append(f"open clamp {ck} presses on the string with {fN:.2f} N (limit {OPEN_CLAMP_N} N)")
        self._update_ledger(groups, t, dt)
        return fails

    def _overlap_warning(self, over, t, piece, part, pos_mm):
        """String-solid overlap above half the 0.625 mm limit: one warning per episode (gap > 0.1 s), with its maximum."""
        w = self.overlap_warnings[-1] if self.overlap_warnings else None
        if w is not None and t - w["t_last"] <= 0.1:
            w["t_last"] = round(t, 3)
            if over * 1000 > w["max_mm"]:
                w.update(max_mm=round(over * 1000, 3), piece=int(piece), part=part, pos_mm=pos_mm)
            return
        self.overlap_warnings.append({"t": round(t, 3), "t_last": round(t, 3), "max_mm": round(over * 1000, 3),
                                      "piece": int(piece), "part": part, "pos_mm": pos_mm})
        print(f"    WARNING t={t:.3f}: string-solid overlap {over * 1000:.3f} mm > half the limit "
              f"({OVERLAP_WARN * 1000:.4f} mm) at piece {piece} ({part}, {pos_mm} mm)", flush=True)

    def _minor_value(self, what, value, limit, t, piece, unit):
        if value < APPROACH * limit:
            return
        last = next((f for f in reversed(self.flags) if f["what"] == what), None)
        if last is not None and t - last["t_last"] <= 0.1:          # same episode: keep its maximum
            last["t_last"] = round(t, 3)
            if value > last["max"]:
                last["max"] = round(value, 5)
            return
        self.flags.append({"what": what, "t": round(t, 3), "t_last": round(t, 3), "max": round(value, 5),
                           "limit": limit, "unit": unit, "piece": None if piece is None else int(piece)})

    def _update_ledger(self, groups, t, dt):
        for key, e in groups.items():
            L = self.ledger.setdefault(key, {"samples": 0, "episodes": 0, "contact_s": 0.0, "longest_episode_s": 0.0,
                                             "first_t": round(t, 3), "max_force_N": 0.0, "max_total_force_N": 0.0,
                                             "max_overlap_mm": 0.0, "max_contacts": 0})
            L["samples"] += 1
            L["contact_s"] = round(L["contact_s"] + dt, 4)
            L["last_t"] = round(t, 3)
            L["max_force_N"] = round(max(L["max_force_N"], e["max_force"]), 3)
            L["max_total_force_N"] = round(max(L["max_total_force_N"], e["force"]), 3)
            L["max_overlap_mm"] = round(max(L["max_overlap_mm"], e["overlap"] * 1000), 4)
            L["max_contacts"] = max(L["max_contacts"], e["n"])
            if key not in self._ep:
                L["episodes"] += 1
                self._ep[key] = t
            L["longest_episode_s"] = round(max(L["longest_episode_s"], t - self._ep[key] + dt), 4)
        for key in [k for k in self._ep if k not in groups]:
            del self._ep[key]

    def summary(self):
        out = {c: {} for c in (NORMAL, MINOR, FAILURE)}
        for (c, g), L in sorted(self.ledger.items()):
            out[c][g] = L
        return {"contacts": out, "approaching_a_limit": self.flags[-40:], "approaching_count": len(self.flags),
                "finger_force_spikes_over_90N": self.spikes[-20:], "spike_count": len(self.spikes),
                "max_robot_on_loose_string_N": self.max_robot_string_N, "max_loose_string_drag_by_robot": self.max_drag,
                "max_open_clamp_on_string_N": self.max_open_clamp_N,
                "overlap_warnings_over_half_limit": self.overlap_warnings[-40:],
                "overlap_warning_count": len(self.overlap_warnings),
                "limits": {"overlap_mm": OVERLAP_LIMIT * 1000, "grip_crush_N": GRIP_CRUSH_N,
                           "robot_on_loose_string_N": ROBOT_STRING_N, "robot_drag_mm": ROBOT_STRING_DRAG * 1000,
                           "open_clamp_N": OPEN_CLAMP_N}}

    # ---- energy (for the rising-energy check) ------------------------------------------------------------------
    def energy(self, d):
        """(total, kinetic) energy in J of the model as simulated: kinetic with the model's (scaled) masses, springs,
        and gravity with each body's real weight (mass x (1 - gravcomp)). mj_energyPos counts gravity on the full
        mass, so its gravity term is replaced."""
        m = self.m
        mujoco.mj_energyPos(m, d)
        mujoco.mj_energyVel(m, d)
        gz = d.xipos @ m.opt.gravity
        grav_full = -float(np.sum(m.body_mass * gz))
        grav_real = -float(np.sum(m.body_mass * (1.0 - m.body_gravcomp) * gz))
        return float(d.energy[0]) - grav_full + grav_real + float(d.energy[1]), float(d.energy[1])

    def robot_spheres(self, d):
        return d.geom_xpos[self.robot_col].copy(), self.m.geom_rbound[self.robot_col].copy()


def capsule_dist(p, a, b):
    ab = b - a
    L2 = float(ab @ ab)
    u = np.zeros(len(p)) if L2 < 1e-12 else np.clip((p - a) @ ab / L2, 0, 1)
    return np.linalg.norm(a + u[:, None] * ab - p, axis=1)


class LocalSettle:
    """Task-based settling: zones = [(a, b, r), ...] capsules (a == b: sphere) around where the next action happens."""

    def __init__(self, validator, zones):
        self.V, self.zones = validator, zones
        self.prev, self.hist = None, []

    def check(self, d, t, pts, exclude=None):
        """pts: string points (piece ends) from the same end each call. Returns a row (None for the first call)."""
        E, KE = self.V.energy(d)
        prior = [ke for tt, ke in self.hist if tt >= t - RISE_WINDOW - 1e-6]
        known = bool(self.hist) and self.hist[0][0] <= t - RISE_WINDOW + 1e-6
        self.hist.append((t, KE))
        if self.prev is None:
            self.prev = (t, pts.copy())
            return None
        t0, p0 = self.prev
        self.prev = (t, pts.copy())
        v = np.linalg.norm(pts - p0, axis=1) / max(t - t0, 1e-9)
        if exclude is not None:
            v = np.where(exclude, 0.0, v)
        zd = np.min([capsule_dist(pts, a, b) - r for a, b, r in self.zones], axis=0)
        inz = zd <= 0
        moving = v >= ZONE_SPEED
        c, rb = self.V.robot_spheres(d)
        rd = np.min(np.linalg.norm(pts[:, None, :] - c[None], axis=2) - rb[None], axis=1)
        mv_rd = rd[moving]
        ratio = KE / max(max(prior), 1e-12) if known and prior else None
        kz = int(np.argmax(np.where(inz, v, -1))) if inz.any() else None
        ko = int(np.argmax(np.where(inz, -1, v))) if (~inz).any() else None
        return {"t": round(t, 3),
                "zone_pieces": int(inz.sum()),
                "zone_max_mm_s": round(float(v[inz].max()) * 1000, 2) if inz.any() else 0.0,
                "zone_fastest_xyz_mm": None if kz is None else [round(float(x) * 1000) for x in pts[kz]],
                "zone_ok": bool(not inz.any() or v[inz].max() < ZONE_SPEED),
                "moving_string_to_robot_min_mm": round(float(mv_rd.min()) * 1000, 1) if len(mv_rd) else None,
                "robot_ok": bool(len(mv_rd) == 0 or mv_rd.min() >= ROBOT_CLEAR),
                "elsewhere_max_mm_s": round(float(v[~inz].max()) * 1000, 2) if (~inz).any() else 0.0,
                "elsewhere_fastest_xyz_mm": None if ko is None else [round(float(x) * 1000) for x in pts[ko]],
                "energy_J": round(E, 7), "kinetic_J": round(KE, 8),
                "kinetic_vs_previous_3s_max": None if ratio is None else round(ratio, 2),
                "energy_rising": bool(ratio is not None and ratio > KE_RISE_FACTOR and KE > KE_FLOOR_J)}


class ReachSettle:
    """Settling judged by what the next grasp and the planned motion need (user, 2026-11-13), used before a regrasp:
      * the string within GRASP_R of the next grasp point moves < ZONE_SPEED (fastest 20 ms sample in the last
        SETTLE_DT, stricter than LocalSettle's 1 s average);
      * string moving anywhere else is allowed if its observed range over ENVELOPE_WINDOW, plus PATH_MARGIN, stays
        clear of the planned hand trajectory - next stroke only (the caller plans it and measures it against
        envelope() with the robot's collision geometry);
      * the kinetic-energy jump rule as LocalSettle (numerical instability).
    sample() is fed by the monitor every 20 ms."""

    def __init__(self, validator):
        self.V = validator
        self.t, self.p, self.hist = [], [], []

    def sample(self, t, pts):
        self.t.append(t)
        self.p.append(pts.copy())
        while self.t and self.t[0] < t - ENVELOPE_WINDOW - 1e-9:
            self.t.pop(0)
            self.p.pop(0)

    def envelope(self):
        """(centre, range radius, fastest speed over the window, fastest speed in the last SETTLE_DT) per string
        point: the box the point stayed in, as its centre and half diagonal."""
        P, T = np.asarray(self.p), np.asarray(self.t)
        lo, hi = P.min(0), P.max(0)
        if len(T) < 2:
            z = np.zeros(P.shape[1])
            return (lo + hi) / 2, np.linalg.norm(hi - lo, axis=1) / 2, z, z
        v = np.linalg.norm(np.diff(P, axis=0), axis=2) / np.diff(T)[:, None]
        recent = T[1:] >= T[-1] - SETTLE_DT - 1e-9
        return (lo + hi) / 2, np.linalg.norm(hi - lo, axis=1) / 2, v.max(0), v[recent].max(0)

    def energy(self, d, t):
        E, KE = self.V.energy(d)
        prior = [ke for tt, ke in self.hist if tt >= t - RISE_WINDOW - 1e-6]
        known = bool(self.hist) and self.hist[0][0] <= t - RISE_WINDOW + 1e-6
        self.hist.append((t, KE))
        ratio = KE / max(max(prior), 1e-12) if known and prior else None
        return {"energy_J": round(E, 7), "kinetic_J": round(KE, 8),
                "kinetic_vs_previous_3s_max": None if ratio is None else round(ratio, 2),
                "energy_rising": bool(ratio is not None and ratio > KE_RISE_FACTOR and KE > KE_FLOOR_J)}
