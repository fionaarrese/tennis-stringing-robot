r"""
test_clamp_m07_finetip.py - diagnostic (2026-11-04): test_clamp_m07.py with a finer string near end A.

Question: does the A12 regrasp jam (test_clamp_m07_vgroove) come from the 5 mm string pieces? Between clamp A's
jaws and the fingers there are only ~3 mm of string, shorter than one 5 mm piece, so the string can bend there at
one joint only. Here the last FINE_PIECES pieces at end A (5 mm each) are each split in two 2.5 mm pieces, and the
physics time step is 0.5 ms (as loop_test_seg2.5mm_dt0.5ms). Same material (E, density, friction, contact
softness); stiffness and mass per piece follow the string model's rules for the piece length (string_model.py:
bending spring E*I / mean piece length, each piece the scaled mass of a 10 mm milestone-1 piece). The rest of the
string, the robot, machine, racket and all limits and checks are unchanged.

Start: the same saved state as test_clamp_m07 (run 10 after A9). The 5 mm string is converted to the new pieces
exactly: each split piece's two halves get the old piece's position, direction and velocity (the shape does not
change; the check is printed). Then A10a, A11, A12, A13 exactly as test_clamp_m07.

    SLIM_PADS=vgroove .venv\Scripts\python.exe six_mains\test_clamp_m07_finetip.py
        -> results/test_clamp_m07_vgroove_finetip2.5mm_dt0.5ms.json (+ recording)
"""
import os
import pickle

import mujoco
import numpy as np

import six_run
import fc_run
import slim_gripper
import test_clamp_m07 as T

sc = six_run.scene_fc
# last FINE_PIECES pieces at end A split in two (default 11 = 55 mm). Odd, so that the stiff welds between
# sub-chains (every 10th joint) fall in the middle of an old piece, never on a joint the 5 mm string had.
# FINE_PIECES=0: the 5 mm string unchanged (only the time step changes).
FINE_PIECES = int(os.environ.get("FINE_PIECES", 11))
DT = float(os.environ.get("DT_MS", 0.5)) / 1000               # time step from the start
DT_A12 = os.environ.get("DT_A12_MS")                             # optional: a different time step during A12 only
DT_A13 = os.environ.get("DT_A13_MS")                             # ... and from A13 on (default: back to DT)
N_OLD = sc.n_seg()
SEGS = [sc.SEG] * (N_OLD - FINE_PIECES) + [sc.SEG / 2] * (2 * FINE_PIECES)


def old_piece(j):
    """New piece j -> (old piece, offset of its centre from the old centre along the piece, m)."""
    s = N_OLD - FINE_PIECES
    if j < s:
        return j, 0.0
    k = j - s
    return s + k // 2, (-1 if k % 2 == 0 else 1) * sc.SEG / 4


# ---- the run code with pieces of different lengths (all uses of the single piece length) -----------------------
_init = fc_run.FCSim.__init__


def _sim_init(self):
    _init(self)
    m = self.model
    self.segs = np.array([2 * m.geom_size[m.geom(f"string_g{i}").id][1] for i in range(self.n)])
    self.length = float(self.segs.sum())


def _string_points(self, end=None):
    d = self.data
    pts = d.xpos[self.string_bodies] - d.xmat[self.string_bodies].reshape(-1, 3, 3)[:, :, 2] * (self.segs[:, None] / 2)
    pts = np.vstack([pts, d.site_xpos[self.tip_site]])
    return pts if (end or self.end) == "A" else pts[::-1].copy()


def _outside_loop(self, h1, h2):
    S = self.S
    a1, d1 = S.arc_from_A(h1["entry"])
    a2, d2 = S.arc_from_A(h2["entry"])
    pts = S.string_points("A")[::-1]
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    lo, hi = min(a1, a2), max(a1, a2)
    sel = pts[(cum >= lo - 1e-9) & (cum <= hi + 1e-9)]
    out = -h1["dir"]
    face = (h1["entry"] + h2["entry"]) / 2
    r = {"length_mm": round((hi - lo) * 1000, 1)}
    if len(sel):
        r["reaches_out_mm"] = round(float(((sel - face) @ out).max()) * 1000, 1)
        r["highest_above_string_plane_mm"] = round(float(sel[:, 2].max() - sc.ZR) * 1000, 1)
    if max(d1, d2) > 0.003:
        r["note"] = "the string is not at both hole entries"
    return r


fc_run.FCSim.__init__ = _sim_init
fc_run.FCSim.string_points = _string_points
fc_run.FCRun._outside_loop = _outside_loop

# the 5 mm model, only to read the saved state
S5 = fc_run.FCSim()

_add = sc.add_string_pieces
sc.add_string_pieces = lambda spec, segs, start, direction, **kw: _add(spec, SEGS, start, direction, **kw)
sc.n_seg = lambda: len(SEGS)
CONVERSION = {}


def _qsize(m, j):
    t = m.jnt_type[j]
    return {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}[int(t)]


def _state(m, d):
    st = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m, d, st, mujoco.mjtState.mjSTATE_INTEGRATION)
    return st


def load_converted(self, path):
    """FCSim.load for the fine-tip model: load the 5 mm state, then convert it piece by piece."""
    extra = _load(S5, path)
    with open(path, "rb") as f:
        keep = pickle.load(f)["keep"]
    m0, d0, m, d = S5.model, S5.data, self.model, self.data
    m.opt.timestep = DT
    mujoco.mj_resetData(m, d)
    d.time = d0.time
    # everything but the string: by name
    for j in range(m.njnt):
        nm = m.joint(j).name
        if nm.startswith("string_"):
            continue
        j0 = m0.joint(nm).id
        nq, nv = _qsize(m, j)
        a, a0, v, v0 = m.jnt_qposadr[j], m0.jnt_qposadr[j0], m.jnt_dofadr[j], m0.jnt_dofadr[j0]
        d.qpos[a:a + nq] = d0.qpos[a0:a0 + nq]
        d.qvel[v:v + nv] = d0.qvel[v0:v0 + nv]
        d.qacc_warmstart[v:v + nv] = d0.qacc_warmstart[v0:v0 + nv]
        d.qfrc_applied[v:v + nv] = d0.qfrc_applied[v0:v0 + nv]
    assert [m.actuator(i).name for i in range(m.nu)] == [m0.actuator(i).name for i in range(m0.nu)]
    d.ctrl[:] = d0.ctrl
    d.act[:] = d0.act
    d.mocap_pos[:], d.mocap_quat[:] = d0.mocap_pos, d0.mocap_quat
    for b in range(m.nbody):
        if not m.body(b).name.startswith("string_"):
            d.xfrc_applied[b] = d0.xfrc_applied[m0.body(m.body(b).name).id]
    for e in range(m.neq):
        nm = m.equality(e).name
        try:
            e0 = m0.equality(nm).id
        except KeyError:
            continue                               # a weld of the new sub-chains: as built (on)
        d.eq_active[e] = d0.eq_active[e0]
        if not nm.startswith("string_weld"):
            m.eq_data[e] = m0.eq_data[e0]
    for e in range(m0.neq):                         # nothing else may hold a string piece
        if not m0.equality(e).name.startswith("string_weld"):
            for ob in (m0.eq_obj1id[e], m0.eq_obj2id[e]):
                if m0.eq_objtype[e] == mujoco.mjtObj.mjOBJ_BODY:
                    assert not m0.body(ob).name.startswith("string_"), m0.equality(e).name
    # the string: the pose and velocity of every new piece from its old piece
    v6 = np.zeros(6)
    P, Rs, W, V = [], [], [], []
    for j in range(self.n):
        o, off = old_piece(j)
        ob = m0.body(f"string_{o}").id
        R = d0.xmat[ob].reshape(3, 3).copy()
        p = d0.xpos[ob] + R[:, 2] * off
        mujoco.mj_objectVelocity(m0, d0, mujoco.mjtObj.mjOBJ_XBODY, ob, v6, 0)
        w, v = v6[:3].copy(), v6[3:] + np.cross(v6[:3], p - d0.xpos[ob])
        P.append(p), Rs.append(R), W.append(w), V.append(v)
    q = np.zeros(4)
    for j in range(self.n):
        try:
            jf = m.joint(f"string_free{j}").id
            a, v = m.jnt_qposadr[jf], m.jnt_dofadr[jf]
            mujoco.mju_mat2Quat(q, Rs[j].flatten())
            d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = P[j], q
            d.qvel[v:v + 3], d.qvel[v + 3:v + 6] = V[j], Rs[j].T @ W[j]
        except KeyError:
            jb = m.joint(f"string_j{j}").id
            a, v = m.jnt_qposadr[jb], m.jnt_dofadr[jb]
            mujoco.mju_mat2Quat(q, (Rs[j - 1].T @ Rs[j]).flatten())
            d.qpos[a:a + 4] = q
            d.qvel[v:v + 3] = Rs[j].T @ (W[j] - W[j - 1])
    if FINE_PIECES == 0:                            # same model: copy the saved state exactly (bit-identical start)
        mujoco.mj_setState(m, d, _state(m0, d0), mujoco.mjtState.mjSTATE_INTEGRATION)
        m.eq_data[:] = m0.eq_data
    mujoco.mj_forward(m, d)
    # check: the converted string lies where the old one was and moves as it did
    pe = max(float(np.linalg.norm(d.xpos[m.body(f"string_{j}").id] - P[j])) for j in range(self.n))
    ve = 0.0
    for j in range(self.n):
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, m.body(f"string_{j}").id, v6, 0)
        ve = max(ve, float(np.linalg.norm(v6[3:] - V[j])), float(np.linalg.norm(v6[:3] - W[j])) * 0.0025)
    tip_e = float(np.linalg.norm(d.site_xpos[self.tip_site] - d0.site_xpos[S5.tip_site]))
    hand_e = float(np.linalg.norm(d.site_xpos[self.arm.site] - d0.site_xpos[S5.arm.site]))
    welds = [j for j in range(N_OLD - FINE_PIECES, self.n) if j % 10 == 0]
    CONVERSION.update({"string_pieces_before_after": [N_OLD, self.n],
                       "fine_pieces_at_end_A": 2 * FINE_PIECES, "fine_piece_mm": sc.SEG / 2 * 1000,
                       "fine_part_mm": FINE_PIECES * sc.SEG * 1000, "time_step_ms": DT * 1000,
                       "max_piece_position_change_mm": round(pe * 1000, 5), "tip_position_change_mm": round(tip_e * 1000, 5),
                       "hand_position_change_mm": round(hand_e * 1000, 6),
                       "max_velocity_change_m_per_s": round(ve, 6),
                       "stiff_sub_chain_welds_in_fine_part_mm_from_end_A": [round((self.n - j) * sc.SEG / 2 * 1000, 1) for j in welds]})
    print("conversion:", CONVERSION, flush=True)
    if pe > 2e-6 or tip_e > 2e-6:
        raise RuntimeError("the converted string is not where the 5 mm string was")
    for key, v in keep.items():
        if key not in ("eq_data", "ctrl"):
            setattr(self, key, getattr(S5, key))
    self.frames = []
    m.actuator_forcerange[self.act[7]] = [-2 * self.grip_force, 2 * self.grip_force]
    return extra


_load = fc_run.FCSim.load
fc_run.FCSim.load = load_converted
T.SUFFIX = (slim_gripper.PAD_SUFFIX + ("_finetip2.5mm" if FINE_PIECES else "_5mm") + f"_dt{DT * 1000:g}ms"
            + (f"_A12dt{float(DT_A12):g}ms" if DT_A12 else ""))
T.OUT_CKPT = six_run.CKPT / ("test_clamp_m07" + T.SUFFIX)
T.EXTRA = {"string_conversion": CONVERSION}
T.STEPLOG = True
T.MONITOR = True
T.STEPLOG_STEPS = tuple(os.environ.get("STEPLOG_STEPS", "A12").split(","))
T.STOP_AFTER = os.environ.get("STOP_AFTER") or None
if DT_A12:
    T.DT_STEPS = {"A12": float(DT_A12) / 1000, "A13": float(DT_A13 or DT * 1000) / 1000}
SCHEDULE = os.environ.get("DT_SCHEDULE")        # e.g. "A11:0.5,A12:0.5,A13:1" (ms from that step on)
if SCHEDULE:
    T.DT_STEPS = {k: float(v) / 1000 for k, v in (x.split(":") for x in SCHEDULE.split(","))}
    T.SUFFIX += "_" + SCHEDULE.replace(":", "dt").replace(",", "_") + "ms"

if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:              # only convert the saved state and print the check
        R = six_run.SixRun(load_dir=T.SRC, save_dir=T.OUT_CKPT, tag="_check")
        R.S.load(T.SRC / "after_A9.pkl")
        m = R.S.model
        print("joint stiffness (N m/rad) at the last joints:",
              [round(float(m.jnt_stiffness[m.joint(f"string_j{j}").id]), 6) for j in range(R.S.n - 25, R.S.n)
               if j % 10], "| 5 mm joint:", round(float(S5.model.jnt_stiffness[S5.model.joint("string_j5").id]), 6))
    else:
        T.main()
