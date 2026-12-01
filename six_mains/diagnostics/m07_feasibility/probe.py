"""probe.py - read-only look at after_LC (no physics step). Loads the checkpoint into memory, prints geometry."""
import sys, json, time
from pathlib import Path
import numpy as np, mujoco
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import step_L_test as SL
from tf7000 import JAW
_step = mujoco.mj_step
mujoco.mj_step = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("mj_step forbidden in the planner study"))
t0 = time.time()
run = SL.StepLRun(SL.OUT, HERE / "sandbox_out_never_written", "_m07plan")
S = run.S
extra = S.load(SL.OUT / "after_LC.pkl")
run.notes = extra["notes"]; run.clamp_of = extra.get("clamp_of", {"A": "A", "B": "B"}); run.side = None
run.set_side(extra["side"]); run.use(*extra["use"])
print("loaded", time.time() - t0, "s; t =", S.data.time, "side", extra["side"], "use", extra["use"], "clamp_of", run.clamp_of, "flags", extra["flags"])
print("closed", S.closed, "active", S.active, "end", S.end)
m, d = S.model, S.data
for j in range(m.njnt):
    n = m.joint(j).name
    if n.startswith("tf7000_clamp"):
        print(" ", n, round(float(d.qpos[m.jnt_qposadr[j]]), 5))
for k in ("A", "B"):
    jc = (d.xpos[S.jaw_body_ids[k][0]] + d.xpos[S.jaw_body_ids[k][1]]) / 2
    print("jaw centre", k, (jc * 1000).round(1))
pts = S.string_points("A")[::-1]   # from end A
arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
print("string length", arc[-1], "pieces", len(pts) - 1)
for hn in ("M07-throat", "M07-head", "M08-throat", "M08-head", "M06-head", "M06-throat", "M09-head"):
    h = run.h[hn] if hn in run.h else SL.scene_fc.hole_world(hn)
    print(hn, "entry", (h["entry"] * 1000).round(1), "dir", np.round(h["dir"], 3), "arc from A at entry", round(S.arc_from_A(h["entry"])[0] * 1000, 1))
print("end A tip", (pts[0] * 1000).round(1), "end B", (pts[-1] * 1000).round(1))
jcA = (d.xpos[S.jaw_body_ids["A"][0]] + d.xpos[S.jaw_body_ids["A"][1]]) / 2
u7 = -SL.scene_fc.hole_world("M07-throat")["dir"] * -1  # into racket along M07 from throat
print("tip beyond clamp A jaws (along M07 into the bed), mm", round(float((pts[0] - jcA) @ SL.scene_fc.hole_world("M07-throat")["dir"] - JAW[1]) * 1000, 1), "JAW", JAW)
print("first 12 pts from end A (mm):"); print((pts[:60:5] * 1000).round(1))
# side B near the head: pieces within 150 mm of M07-head entry
e7 = SL.scene_fc.hole_world("M07-head")["entry"]
dist = np.linalg.norm(pts - e7, axis=1)
a_m08h = S.arc_from_A(SL.scene_fc.hole_world("M08-head")["entry"])[0]
sb = arc > a_m08h
print("side B pieces near M07-head (<60 mm):", int(((dist < 0.06) & sb).sum()), "closest", round(float(dist[sb].min()) * 1000, 1))
print("side B path from M08-head outward every 40 mm:")
i0 = int(np.argmin(abs(arc - a_m08h)))
print((pts[i0:i0 + 120:8] * 1000).round(1))
print("robot hand pad now", (S.pad() * 1000).round(1))
mujoco.mj_step = _step
