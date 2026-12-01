r"""g5b_loop_jump.py - PLANNER ONLY. G5b try 1 (2026-11-24): 1 s after the first release the residual-loop guard read
4.92 mm (0.14 mm one sample before, length unchanged). Real hit by the released U loop, or a measurement artefact?
Replays the last frames of six_recording_m06g5.npz on after_G5a."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent / "m07_feasibility")); sys.path.insert(0, str(HERE.parent / "next_hole_first"))
import m07_feasibility as F
import m06_test as M6
from loop_access import load
run = M6.M06Run(str(M6.OUT), str(HERE / "sandbox_never_written"), "_dry")
load(run, HERE.parents[1] / "checkpoints" / "m06" / "after_G5a.pkl")
S = run.S
ref = run.notes.get("m06_loop_ref")
print("ref in notes:", ref is not None, "len", ref and ref["len_mm"], "t", ref and ref["t"])
rec = np.load(HERE.parents[1] / "results" / "six_recording_m06g5.npz")
q, t = rec["qpos"], rec["t"]
for k in (-40, -20, -10, -5, -3, -2, -1):
    S.data.qpos[:] = q[k]; F.mujoco.mj_forward(S.model, S.data)
    o = run._old(); pts, aA, sel, e7, e8, lo, hi = o
    g = run.loop_guard_state()
    tail = pts[aA < run.at_hole_from_A("M06-throat")]
    old = pts[sel]
    dmin = float(np.min(np.linalg.norm(old[:, None] - tail[None], axis=2)))
    print(round(float(t[k]), 3), "moved", g["moved_max_mm"], "grew", g["grew_mm"], "lo/hi from A mm", round(lo * 1000, 1), round(hi * 1000, 1),
          "n old pts", int(sel.sum()), "tail-to-old-loop mm", round(dmin * 1000, 1), "tip depth M05", round(run.m05_depth() * 1000, 1))
