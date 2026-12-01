r"""
replay_viewer.py - interactive MuJoCo replay of RECORDED states (read-only; no physics is ever stepped).

Plays the per-step frame files the runs saved (30 frames per simulated second, joint positions only):
  step L division  checkpoints/step_L/frames_after_{K1A,K1B,K1S,K1C,L2..L7,LC}.npz
  M07 (validated)  checkpoints/m07/frames_after_{M1,M3,M4,M5a,M5b}.npz      (up to after_M5b)
  Transfer / TakeUp  checkpoints/nhf_transfer/ (T02-T06), checkpoints/nhf_takeup/ (T07, TC: M07 partially seated)
  Side B           checkpoints/side_b/ (X1-X3 exchange), checkpoints/side_b_manual/ (I1 MANUAL init, S9A-S9E M09, T10* M10),
                   checkpoints/side_b_m10/ (M10 tilted entry: T10M carry, T10Q aim, T10N push, T10E clamp-A handoff, T10L)
Only the current step's frames are in memory; switching step loads the next file. Nothing is written anywhere.
The model is built the same way the runs build it (step_L_test.StepLRun, as the research videos do); only
mj_forward is called, to place the bodies of each recorded frame.

    .venv\Scripts\python.exe six_mains\replay_viewer.py              (starts at L2)
    .venv\Scripts\python.exe six_mains\replay_viewer.py --step M3
    .venv\Scripts\python.exe six_mains\replay_viewer.py --list

Keys (in the viewer window):
  Space            pause / resume
  = / -            faster / slower (0.1x ... 16x)
  Page Down / Up   next / previous step              Home   restart the step
  Right / Left     jump +2 s / -2 s                  . / ,  one frame forward / back (while paused)
  Mouse            left drag rotate, right drag move, scroll zoom, double-click a body to centre on it
  (the viewer's own keys also work, e.g. T transparency, W wireframe, C contacts, Tab hide the left panel)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CK = HERE / "checkpoints"
STEPS = ([("Division", s, CK / "step_L" / f"frames_after_{s}.npz") for s in
          ("K1A", "K1B", "K1S", "K1C", "L2", "L3", "L4", "L5", "L6", "L7", "LC")] +
         [("M07", s, CK / "m07" / f"frames_after_{s}.npz") for s in ("M1", "M3", "M4", "M5a", "M5b")] +
         # next-hole-first (2026-11-22, checkpoints/nhf/, continues from M07's after_M4):
         [("NextHole", s, CK / "nhf" / f"frames_after_{s}.npz") for s in
          ("Q1", "Q2", "P4", "N2", "N3", "N4", "N5", "T01")] +
         # reserve-loop transfer from after_T01 (2026-11-23, checkpoints/nhf_transfer/):
         [("Transfer", s, CK / "nhf_transfer" / f"frames_after_{s}.npz") for s in
          (*[f"T{k:02d}" for k in range(2, 41)], "TC")] +
         # adaptive take-up of the last old loop from nhf_transfer/after_T06 (run _rlTU3, 2026-11-23; PARTIALLY SEATED):
         [("TakeUp", s, CK / "nhf_takeup" / f"frames_after_{s}.npz") for s in ("T07", "TC")] +
         # side B (2026-11-25/26): validated clamp-role exchange (checkpoints/side_b/), then checkpoints/side_b_manual/:
         # I1 = the user-approved MANUAL end-B initialization (experimental), then autonomous M09 / M10
         [("SideB-exchange", s, CK / "side_b" / f"frames_after_{s}.npz") for s in ("X1", "X2", "X3")] +
         [("SideB-MANUAL-init", "I1", CK / "side_b_manual" / "frames_after_I1.npz")] +
         [("SideB-M09", s, CK / "side_b_manual" / f"frames_after_{s}.npz") for s in ("S9A", "S9B", "S9C", "S9D", "S9E")] +
         [("SideB-M10", s, CK / "side_b_manual" / f"frames_after_{s}.npz") for s in
          ("T10A_branch1", "T10R_branch1", "T10B_branch1", "T10P", "T10B", "T10C", "T10D", "T10E")] +
         # M10 on the tilted entry line (2026-11-26, checkpoints/side_b_m10/, experimental branch from T10B_branch1)
         [("SideB-M10-tilt", s, CK / "side_b_m10" / f"frames_after_{s}.npz") for s in
          ("T10M", "T10Q", "T10N", "T10E", "T10L", "T10F_noLift", "T10F_wrapped")] +
         # M10 routing redesign (2026-11-26, checkpoints/side_b_m10r/, from after_S9E): rising T10A' strokes (9 / 12 deg)
         [("SideB-M10-route", s, CK / "side_b_m10r" / f"frames_after_{s}.npz") for s in ("T10A_up9", "T10A_up12", "T10A", "T10B")])
STEPS = [s for s in STEPS if s[2].exists()]
# phase labels (only these small arrays are read from the full recordings)
MARK_FILES = {"Division": [HERE / "results" / "six_recording_stepL_A5_L7_LC_division_complete.npz"],
              "M07": [HERE / "results" / "six_recording_m07_try10_M5c_slide_escape.npz"],
              "NextHole": [HERE / "results" / "six_recording_nhf_Q1N5.npz", HERE / "results" / "six_recording_nhf.npz"]}
SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
KEY = dict(SPACE=32, EQUAL=61, MINUS=45, KP_ADD=334, KP_SUB=333, RIGHT=262, LEFT=263, PGUP=266, PGDN=267,
           HOME=268, PERIOD=46, COMMA=44)


def load_marks(group):
    t, txt = [], []
    for f in MARK_FILES.get(group, []):
        if f.exists():
            z = np.load(f)
            t += list(z["marks_t"])
            txt += list(z["marks_text"])
    o = np.argsort(t, kind="stable")
    return np.asarray(t)[o], [str(txt[i]) for i in o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="L2")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for g, s, f in STEPS:
            print(f"{g:9s} {s:5s} {f.relative_to(HERE)}")
        return
    names = [s for _, s, _ in STEPS]
    if a.step not in names:
        sys.exit(f"unknown step {a.step}; choose from {names}")

    import mujoco
    import mujoco.viewer
    print("building the scene (as the runs do; no physics is stepped) ...", flush=True)
    import step_L_test as SL
    run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_viewer")        # constructor only: builds the model, writes nothing
    m = run.S.model
    d = mujoco.MjData(m)
    hole = SL.scene_fc.hole_world
    centre = (hole("M08-throat")["entry"] + hole("M07-head")["entry"]) / 2
    marks = {gname: load_marks(gname) for gname in MARK_FILES}

    st = dict(i=names.index(a.step), Q=None, T=None, k=0, play=True, si=min(range(len(SPEEDS)),
              key=lambda j: abs(SPEEDS[j] - a.speed)), t=0.0, reload=True, jump=0.0, nudge=0, restart=False)

    def key(c):
        if c == KEY["SPACE"]:
            st["play"] = not st["play"]
        elif c in (KEY["EQUAL"], KEY["KP_ADD"]):
            st["si"] = min(st["si"] + 1, len(SPEEDS) - 1)
        elif c in (KEY["MINUS"], KEY["KP_SUB"]):
            st["si"] = max(st["si"] - 1, 0)
        elif c == KEY["PGDN"]:
            st["i"], st["reload"] = (st["i"] + 1) % len(STEPS), True
        elif c == KEY["PGUP"]:
            st["i"], st["reload"] = (st["i"] - 1) % len(STEPS), True
        elif c == KEY["HOME"]:
            st["restart"] = True
        elif c == KEY["RIGHT"]:
            st["jump"] += 2.0
        elif c == KEY["LEFT"]:
            st["jump"] -= 2.0
        elif c == KEY["PERIOD"]:
            st["nudge"] += 1
        elif c == KEY["COMMA"]:
            st["nudge"] -= 1

    def load(i):
        g, s, f = STEPS[i]
        st["Q"] = st["T"] = None
        z = np.load(f)                                  # one step only (<= ~40 MB as float32)
        st["Q"], st["T"] = z["qpos"], z["t"]
        if st["Q"].shape[1] != m.nq:
            sys.exit(f"{f.name}: {st['Q'].shape[1]} positions per frame, model has {m.nq}")
        st["t"], st["k"], st["reload"] = float(st["T"][0]), -1, False
        print(f"{g} {s}: {len(st['T'])} frames, t {st['T'][0]:.1f}-{st['T'][-1]:.1f} s", flush=True)

    with mujoco.viewer.launch_passive(m, d, key_callback=key, show_left_ui=False) as v:
        v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = centre, 0.9, 90, -45
        last = time.perf_counter()
        while v.is_running():
            now = time.perf_counter()
            dt, last = now - last, now
            if st["reload"]:
                load(st["i"])
            T = st["T"]
            if st["restart"]:
                st["t"], st["restart"] = float(T[0]), False
            if st["play"]:
                st["t"] += dt * SPEEDS[st["si"]]
            st["t"] += st["jump"]
            st["jump"] = 0.0
            st["t"] = float(np.clip(st["t"], T[0], T[-1]))
            k = int(np.clip(np.searchsorted(T, st["t"], side="right") - 1, 0, len(T) - 1))
            if st["nudge"]:
                k = int(np.clip(k + st["nudge"], 0, len(T) - 1))
                st["t"], st["nudge"] = float(T[k]), 0
            if st["play"] and st["t"] >= T[-1]:
                st["play"] = False                      # stop at the end of the step (Page Down for the next)
            if k != st["k"]:
                st["k"] = k
                d.qpos[:] = st["Q"][k]
                d.time = float(T[k])
                mujoco.mj_forward(m, d)
            g, s, _ = STEPS[st["i"]]
            mt, mtxt = marks.get(g, (np.zeros(0), []))
            j = int(np.searchsorted(mt, T[k] + 1e-6)) - 1
            phase = mtxt[j] if j >= 0 and len(mtxt) else ""
            v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                          f"{g}  {s}   ({st['i'] + 1}/{len(STEPS)})",
                          f"t {T[k]:7.2f} s  [{T[0]:.1f}-{T[-1]:.1f}]   speed {SPEEDS[st['si']]:g}x   "
                          f"{'playing' if st['play'] else 'PAUSED'}"),
                         (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, phase[:100],
                          "Space pause  =/- speed  PgDn/PgUp step  Home restart  Left/Right 2 s  ,/. frame")])
            v.sync()
            time.sleep(max(0.0, 1 / 60 - (time.perf_counter() - now)))


if __name__ == "__main__":
    main()
