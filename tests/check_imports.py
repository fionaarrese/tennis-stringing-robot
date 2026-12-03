"""check_imports.py - runtime import check (no physics). For each entry script: start a fresh interpreter whose
sys.path[0] is the script's folder (as `python script.py` would), import it under a non-__main__ name, and report every
loaded project module plus any import error. No main() is executed, so no physics runs."""
import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENTRIES = [
    # four-main robotic stringing (initial threading -> division -> M07 -> M06 -> clamp exchange -> M09), replay and video
    "six_mains/replay_viewer.py", "research_videos/final_mains_demo/make_final_demo.py", "six_mains/six_run.py",
    "six_mains/pull_through_test.py", "six_mains/tip_holder_test5.py", "six_mains/transition_test.py", "six_mains/step_L_test.py",
    "six_mains/m07_test.py", "six_mains/nhf_test.py", "six_mains/reserve_loop.py", "six_mains/m06_test.py", "six_mains/side_b_run.py",
    "six_mains/experimental/side_b_manual/side_b_mains.py", "six_mains/validation.py", "build_scene.py", "test_racket.py",
    # selected bimanual overhand experiment (kbg_c3, video 21d): runners, replay and renderer
    "six_mains/experimental/knot_simple_overhand/kbc_run.py", "six_mains/experimental/knot_simple_overhand/kbe_run.py",
    "six_mains/experimental/knot_simple_overhand/kbg_run.py", "six_mains/experimental/knot_simple_overhand/replay_knot.py",
    "research_videos/presentation_assets/render_slide11_complete.py"]
CHILD = r'''
import sys, json, importlib.util, os
root, entry = sys.argv[1], sys.argv[2]
d = os.path.dirname(entry); sys.path.insert(0, d); os.chdir(root)
sys.argv = [entry, "--help-not-run"]
err = None
try:
    spec = importlib.util.spec_from_file_location("entry_under_test", entry)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
except SystemExit: pass
except BaseException as e: err = f"{type(e).__name__}: {e}"
mods = sorted({os.path.relpath(getattr(v, "__file__", "") or "", root).replace(os.sep, "/") for v in list(sys.modules.values())
               if (getattr(v, "__file__", "") or "").startswith(root) and ".venv" not in (getattr(v, "__file__", "") or "")})
print("JSON" + json.dumps({"err": err, "mods": mods}))
'''
out = {}
for e in ENTRIES:
    p = ROOT / e
    if not p.exists():
        out[e] = {"err": "ENTRY MISSING"}
        print("MISSING ENTRY", e); continue
    r = subprocess.run([sys.executable, "-c", CHILD, str(ROOT), str(p)], capture_output=True, text=True, timeout=900)
    line = [l for l in r.stdout.splitlines() if l.startswith("JSON")]
    res = json.loads(line[-1][4:]) if line else {"err": "no output: " + r.stderr[-400:]}
    out[e] = res
    print(("OK  " if not res["err"] else "ERR ") + e, len(res.get("mods", [])), "modules", res["err"] or "", flush=True)
bad = [e for e, r in out.items() if r.get("err")]
print(f"{len(out) - len(bad)}/{len(out)} entry scripts import cleanly")
sys.exit(1 if bad else 0)
