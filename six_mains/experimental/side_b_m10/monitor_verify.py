r"""monitor_verify.py - verifies the physics-step overlap stop of m10_tilt_run.M10Tilt._watched on a RECORDED failure:
T10G try 2 (run _m10t_fh2) started from after_T10F (now after_T10F_wrapped) and logged string-frame overlap 0.626 mm
at t = 1574.525 s, but ran on until a missed regrip at ~1567-1590 s. Replayed deterministically here; expected: stop
at the first sample past 0.625 mm. Saves nothing to the experiment folders (scratch save dir)."""
import json, shutil, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m10_tilt_run as R
SC = Path(r"C:\Users\farre\AppData\Local\Temp\claude\C--WINDOWS-system32\fccd8b1b-be03-48eb-a5fe-17138e7d0930\scratchpad\monitor_verify")
(SC / "load").mkdir(parents=True, exist_ok=True)
shutil.copy2(R.OUT / "after_T10F_wrapped.pkl", SC / "load" / "after_T10F.pkl")
t0 = time.time()
run = R.M10Tilt(str(SC / "load"), SC / "save", "_monverify")
res = run.run("T10G", "T10G", R.TT.TM.START)
st = run.log[-1]
print(json.dumps({"ok": st["ok"], "detail": st.get("detail"), "t_end": st.get("t_end"),
                  "recorded_failure": {"overlap_mm": 0.626, "t": 1574.525, "then_failed_on": "missed regrip"},
                  "wall_s": round(time.time() - t0)}, indent=1))
