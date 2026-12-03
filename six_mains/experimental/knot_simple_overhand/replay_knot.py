r"""replay_knot.py - interactive MuJoCo replay of the selected bimanual overhand experiment (the chain shown in video 21d).

Only RECORDED states are re-posed (mj_forward); no physics is stepped. The segments are the same recordings, trimmed at the
same checkpoints, that render_slide11_complete.py uses for video 21d.

    .venv\Scripts\python.exe six_mains\experimental\knot_simple_overhand\replay_knot.py            # window, starts at segment 1
    .venv\Scripts\python.exe six_mains\experimental\knot_simple_overhand\replay_knot.py --seg 9    # start at the knot-stop grasp
    .venv\Scripts\python.exe six_mains\experimental\knot_simple_overhand\replay_knot.py --list     # segments, frames, time span
    .venv\Scripts\python.exe six_mains\experimental\knot_simple_overhand\replay_knot.py --check    # headless: every frame re-posed

Keys: SPACE pause/play, PAGE DOWN / PAGE UP next / previous segment, + / - speed, HOME restart segment, LEFT / RIGHT -/+ 1 s.
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kbo_core as B  # noqa: E402
import ksho_core as S  # noqa: E402

K, C = S.K, S.C
C.CK = K.CK = S.M.CK = S.CK
SPEEDS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]


def ck_time(name):
    return pickle.load(open(S.CK / f"{name}.pkl", "rb"))["time"]


def rows(rec, upto=None, prefix=None):
    rs = pickle.load(open(S.CK / f"{rec}.pkl", "rb"))
    t1 = ck_time(upto) + 1e-6 if upto else np.inf
    return [(r[0], r[1], r[2]) for r in rs if r[0] <= t1 and (prefix is None or r[2].startswith(prefix))]


def segments():
    """(title, status, rows) in the order of video 21d."""
    d1 = rows("states_kbc_d1")
    k4a = pickle.load(open(S.CK / "kbe_K4a_loop_released.pkl", "rb"))
    return [
        ("1 Assisted open-loop initialization + robotic tip passage (Panda 2 pushes the tail through)", "ASSISTED init, then ROBOT",
         d1),
        ("2 Panda 1 lets go of the loop (re-created checkpoint, still frame)", "CHECKPOINT", [(k4a["time"], k4a["qpos"], "K4a")]),
        ("3 Panda 1 grasps the threaded end beyond the loop (correct side)", "ROBOT",
         rows("states_kbe_f2", "kbe_f2_K4b_P1_on_threaded_end_P2_holding", "K4b")),
        ("4 Panda 2 opens wide and leaves; diagnostic pull draws string through the loop", "ROBOT",
         rows("states_kbe_g7", "kbe_g7_K4_handoff_done")),
        ("5 Panda 2 pinches the crossing at the hole", "ROBOT", rows("states_kbe_g9", "kbe_g9_K5a_both_holding", "K5a")),
        ("6 Cooperative pull-through (hook passes through the loop)", "ROBOT", rows("states_kbe_h3", "kbe_h3_K5_stroke09_validated", "K5:")),
        ("7 Panda 2 leaves the pinch and grasps only the standing part", "ROBOT", rows("states_kbe_j1", None, "K5s")),
        ("8 Contact validation + load / unload test", "ROBOT", rows("states_kbe_j2", "kbe_j2_K5s_independent_standing_grasp", "K5v")),
        ("9 Panda 2 grasps the LOOP strand next to the crossing (knot stop)", "ROBOT", rows("states_kbg_c2", None, "K5s")),
        ("10 Validation, positioning toward the grommet, pull-through, cooperative tightening (to K7 6 N)", "ROBOT",
         rows("states_kbg_c3k7")),
    ]


def build():
    geo = B.install(HOOK_U=-0.265)
    run, _ = S.make_run("_replay")
    K.park_arms(run)
    return run, geo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", type=int, default=1)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    segs = segments()
    if a.list:
        for title, status, rs in segs:
            print(f"{len(rs):5d} frames  t {rs[0][0]:7.2f} -> {rs[-1][0]:7.2f} s  [{status}]  {title}")
        return 0
    import mujoco
    print("building the knot scene (as the runs do; no physics is stepped) ...", flush=True)
    run, _ = build()
    m, d = run.m, mujoco.MjData(run.m)
    if a.check:
        n = 0
        for title, _, rs in segs:
            for t, q, _ in rs:
                if len(q) != m.nq:
                    print("FAIL", title, "qpos size", len(q), "!=", m.nq)
                    return 1
                d.qpos[:] = q
                mujoco.mj_forward(m, d)
                if not np.all(np.isfinite(d.xpos)):
                    print("FAIL non-finite pose", title, t)
                    return 1
                n += 1
        print(f"PASS: {len(segs)} segments, {n} recorded frames re-posed")
        return 0

    import mujoco.viewer
    KEY = dict(SPACE=32, EQUAL=61, MINUS=45, KP_ADD=334, KP_SUB=333, RIGHT=262, LEFT=263, PGUP=266, PGDN=267, HOME=268)  # GLFW codes
    st = dict(i=max(0, min(a.seg - 1, len(segs) - 1)), t=None, play=True, k=-1, jump=0.0, restart=True,
              si=min(range(len(SPEEDS)), key=lambda j: abs(SPEEDS[j] - a.speed)))

    def key(c):
        if c == KEY["SPACE"]:
            st["play"] = not st["play"]
        elif c in (KEY["EQUAL"], KEY["KP_ADD"]):
            st["si"] = min(st["si"] + 1, len(SPEEDS) - 1)
        elif c in (KEY["MINUS"], KEY["KP_SUB"]):
            st["si"] = max(st["si"] - 1, 0)
        elif c == KEY["PGDN"]:
            st["i"], st["restart"] = (st["i"] + 1) % len(segs), True
        elif c == KEY["PGUP"]:
            st["i"], st["restart"] = (st["i"] - 1) % len(segs), True
        elif c == KEY["HOME"]:
            st["restart"] = True
        elif c == KEY["RIGHT"]:
            st["jump"] += 1.0
        elif c == KEY["LEFT"]:
            st["jump"] -= 1.0

    centre = run.G.world(np.array([[0.04, 0.0, 0.05]]))[0]
    with mujoco.viewer.launch_passive(m, d, key_callback=key, show_left_ui=False) as v:
        v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = centre, 0.55, 35, -25
        last = time.perf_counter()
        while v.is_running():
            now = time.perf_counter()
            dt, last = now - last, now
            title, status, rs = segs[st["i"]]
            T = np.array([r[0] for r in rs])
            if st["restart"]:
                st["t"], st["restart"], st["k"], st["play"] = float(T[0]), False, -1, True
            if st["play"]:
                st["t"] += dt * SPEEDS[st["si"]]
            st["t"] = float(np.clip(st["t"] + st["jump"], T[0], T[-1]))
            st["jump"] = 0.0
            k = int(np.clip(np.searchsorted(T, st["t"], side="right") - 1, 0, len(T) - 1))
            if st["play"] and st["t"] >= T[-1]:
                st["play"] = False
            if k != st["k"]:
                st["k"] = k
                d.qpos[:] = rs[k][1]
                d.time = float(T[k])
                mujoco.mj_forward(m, d)
            v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                          f"{title}   ({st['i'] + 1}/{len(segs)})  [{status}]",
                          f"t {T[k]:7.2f} s   speed {SPEEDS[st['si']]:g}x   {'playing' if st['play'] else 'PAUSED'}"),
                         (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, rs[k][2][:110],
                          "SPACE pause  PGDN/PGUP segment  +/- speed  HOME restart  LEFT/RIGHT 1 s")])
            v.sync()
            time.sleep(1 / 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
