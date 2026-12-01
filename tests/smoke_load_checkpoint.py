"""smoke_load_checkpoint.py - lightweight smoke test, NO physics is stepped and nothing is written.

Builds the validated main-stringing scene exactly as the runs and the replay viewer do (step_L_test.StepLRun constructor)
and restores three validated checkpoints with mj_setState + mj_forward. Needs the replay / checkpoint data pack
(docs/DATA.md). Verified 2026-12-01: model builds in ~8 s; all three checkpoints load.

    .venv\\Scripts\\python.exe tests\\smoke_load_checkpoint.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "six_mains"))
CHECKPOINTS = ("step_L/after_LC.pkl",            # string division complete, clamp B holds
               "side_b/after_X3.pkl",            # clamp-role exchange done
               "side_b_manual/after_S9E.pkl")    # M09 threaded


def main():
    t0 = time.time()
    import step_L_test as SL
    run = SL.StepLRun(str(SL.OUT), str(SL.OUT), "_smoke")      # constructor only: builds the model, writes nothing
    S = run.S
    print(f"model built: nq {S.model.nq}, ngeom {S.model.ngeom}, {time.time() - t0:.1f} s", flush=True)
    failed = 0
    for ck in CHECKPOINTS:
        p = ROOT / "six_mains" / "checkpoints" / ck
        if not p.exists():
            print(f"MISSING {ck} (download the data pack, docs/DATA.md)")
            failed += 1
            continue
        try:
            S.load(str(p))
            print(f"OK      {ck}  sim time {float(S.data.time):.3f} s")
        except Exception as e:  # noqa: BLE001
            print(f"FAILED  {ck}: {type(e).__name__}: {e}")
            failed += 1
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
