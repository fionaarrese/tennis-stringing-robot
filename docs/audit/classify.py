"""Read-only project inventory + classification (2026-12-01).
Inputs: the project tree, imports.json (static import graph), the 687-file protected manifest.
Outputs (scratchpad): file_inventory.csv, summary.json. Nothing in the project is written."""
import csv, json, re, ast
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"C:\Users\farre\tennis-stringing-robot")
HERE = Path(__file__).resolve().parent
G = json.load(open(HERE / "imports.json"))
PROT = {l.split(None, 1)[1].strip().lstrip("*").removeprefix("./") for l in
        (ROOT / "six_mains/experimental/knot_physics_refined/baseline_hashes.sha256").read_text().splitlines() if l.strip()}

MAIN_ENTRIES = ["six_mains/replay_viewer.py", "research_videos/final_mains_demo/make_final_demo.py", "six_mains/step_L_test.py",
                "six_mains/m07_test.py", "six_mains/nhf_test.py", "six_mains/m06_test.py", "six_mains/side_b_run.py",
                "six_mains/reserve_loop.py", "six_mains/hang_start_test.py", "six_mains/pull_through_test.py",
                "six_mains/transition_test.py", "six_mains/experimental/side_b_manual/side_b_mains.py",
                "six_mains/show_six.py", "build_scene.py", "test_racket.py", "racket_v3/generate_racket_v3.py"]
KNOT_DIR = "six_mains/experimental/"
KNOT_ENTRIES = [KNOT_DIR + x for x in (
    "knot_final_assisted/kfa_run.py", "knot_final_assisted/kfa_robot.py", "knot_final_assisted/kfa_video.py",
    "knot_final_assisted/kfa_init.py", "knot_autonomous_final/kat_run.py", "knot_autonomous_final/kat_feed.py",
    "knot_autonomous_final/kat_feed_plan_out.py", "knot_autonomous_final/kaf_run.py", "knot_autonomous_final/probe_p1reach.py",
    "knot_physics_refined/kpr_test.py", "knot_dual_panda/kdp_run.py", "knot_dual_panda/kdp_short.py",
    "knot_dual_panda/kdp_video.py", "knot_dual_panda/kdp_demo_video.py", "knot_dual_panda_official/kdo_run.py",
    "knot_dual_panda_official/kdo_feed.py", "knot_dual_panda_official/kdo_feed_plan.py")]


def closure(entries):
    seen, st = set(), list(entries)
    while st:
        f = st.pop()
        if f in seen or f not in G:
            continue
        seen.add(f)
        for d in G[f].get("deps", []):
            st += d["files"]
    return seen


MAIN = closure(MAIN_ENTRIES)
KNOT = closure(KNOT_ENTRIES) - MAIN
# data names referenced by the final code (string literals)
lits = set()
for f in MAIN | KNOT:
    try:
        t = ast.parse((ROOT / f).read_text(encoding="utf-8", errors="replace"))
    except Exception:
        continue
    for n in ast.walk(t):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 200:
            lits.add(n.value)
lit_names = set()
for s in lits:
    for tok in re.split(r"[\s/\\:]+", s):
        if "." in tok and len(tok) > 4:
            lit_names.add(tok)
REPLAY_DIRS = {"step_L", "m07", "nhf", "nhf_transfer", "nhf_takeup", "side_b", "side_b_manual", "side_b_m10", "side_b_m10r", "m06"}
KEY_CK = {"after_LC.pkl", "after_M4.pkl", "after_M5a.pkl", "after_T01.pkl", "after_T06.pkl", "after_TC.pkl",
          "after_M07_partially_seated.pkl", "after_G3.pkl", "after_X3.pkl", "after_I1.pkl", "manual_end_B_initialization.pkl",
          "after_S9E.pkl", "after_A11.pkl", "start_state.pkl"}
KEY_VIDEOS = {"final_mains_demo.mp4", "dual_handoff_diagnostic.mp4", "dual_panda_knot_demo.mp4", "parnell_final_demo.mp4"}
KNOT_KEY_CK = {"final_robot_tightened_parnell_released_stable.pkl", "loose_parnell_settled_1.pkl", "loose_parnell_init_1.pkl",
               "robot_1_load_5N.pkl", "robot_1_load_10N.pkl", "dual_a1_after_H5r.pkl", "dual_t3_after_F1.pkl",
               "states_init_1.pkl", "states_robot_1.pkl", "states_s1.pkl", "states_t3.pkl"}

rows = []
for p in ROOT.rglob("*"):
    if not p.is_file():
        continue
    r = p.relative_to(ROOT).as_posix()
    parts = r.split("/")
    top = parts[0] if len(parts) > 1 else "(root)"
    name, ext = p.name, p.suffix.lower()
    size = p.stat().st_size
    prot = r in PROT
    req, main_sys, knot_sys, cat, why = "", "", "", "", ""
    main_sys = "yes" if (r in MAIN or top in ("racket", "stringing_machine", "four_mains", "main_string", "tf7000_mains", "two_mains")
                         and r in MAIN) else ""
    if top == ".venv":
        cat, why = "LOCAL ONLY", "Python virtual environment (recreate from requirements.txt)"
    elif top == "mujoco_menagerie":
        if r.startswith("mujoco_menagerie/franka_emika_panda/"):
            cat, why, req = "KEEP FINAL", "Franka Panda model (Apache-2.0, DeepMind menagerie @0059d43); loaded by every scene", "yes"
        else:
            cat, why = "SAFE TO REMOVE LATER", "other menagerie robots: not referenced by any project code (public upstream repo)"
    elif "__pycache__" in parts or ext == ".pyc":
        cat, why = "SAFE TO REMOVE LATER", "Python bytecode cache (regenerated automatically)"
    elif name == "MUJOCO_LOG.TXT":
        cat, why = "SAFE TO REMOVE LATER", "MuJoCo warning log (regenerated)"
    elif top in ("backups",):
        cat, why = "RESEARCH ARCHIVE", "frozen pre-change copies (2026-11-01..16)"
    elif top == "milestones":
        cat, why = ("LOCAL ONLY" if ext in (".pkl", ".npz", ".mp4") else "RESEARCH ARCHIVE"), "frozen step-L milestone copy (code + data + docs)"
    elif r.startswith("racket_v3/reference/"):
        cat, why = "LOCAL ONLY", "THIRD-PARTY copyrighted reference (Wilson PDF / retailer photos): do NOT publish"
    elif ext == ".py":
        if r in MAIN:
            cat, why, req = "KEEP FINAL", "imported by the validated main-stringing chain / replay / final video", "yes"
        elif r in KNOT:
            cat, why, req, knot_sys = "KEEP FINAL", "knot research code on the current (assisted Parnell / autonomous) path", "yes", "yes"
        elif r.startswith(KNOT_DIR + "knot"):
            cat, why, knot_sys = "RESEARCH ARCHIVE", "earlier knot experiment / planner study", "yes"
        else:
            cat, why = "RESEARCH ARCHIVE", "experiment, feasibility study, diagnostic or superseded run script"
    elif ext in (".pkl", ".npz", ".npy"):
        sub = parts[2] if len(parts) > 3 and parts[1] == "checkpoints" else ""
        if name.startswith("frames_after_") and sub in REPLAY_DIRS:
            cat, why, req = "LOCAL ONLY", "replay-viewer / final-video frames (release asset: replay pack)", "yes"
        elif name in KEY_CK or name in KNOT_KEY_CK or name in ("six_recording_pull_through.npz", "six_recording_transition_A11.npz"):
            cat, why, req = "LOCAL ONLY", "validated checkpoint / recording needed to resume or render (release asset)", "yes"
        else:
            cat, why = "LOCAL ONLY", "intermediate / failed-attempt checkpoint or recording (archive)"
    elif ext in (".mp4", ".webm"):
        if "_parts" in parts:
            cat, why = ("LOCAL ONLY" if prot else "SAFE TO REMOVE LATER"), "render intermediate (joined into the final MP4)"
        elif name in KEY_VIDEOS:
            cat, why, req = "LOCAL ONLY", "presentation video (GitHub Release asset)", ""
        else:
            cat, why = "LOCAL ONLY", "research / diagnostic video"
    elif r.startswith("racket/") and ext in (".stl", ".json"):
        cat, why, req = "KEEP FINAL", "active racket model data read by every scene", "yes"
    elif name in lit_names and ext in (".json", ".xml", ".stl", ".obj", ".txt", ".csv"):
        cat, why, req = "KEEP FINAL", "data file read by final code (name referenced)", "yes"
    elif ext == ".md":
        key = name in ("README.md", "DEMO_SUMMARY.md", "VIDEO_CAPTIONS.md", "HANGING_START_RESULTS.md", "RESEARCH_PROGRESS_SUMMARY.md")
        cat, why = ("KEEP FINAL" if key and top in ("research_videos", "six_mains", "main_string", "stringing_machine", "tf7000_mains", "two_mains") else "RESEARCH ARCHIVE"), "documentation"
    elif ext in (".png", ".jpg") and ("screenshots" in parts and top == "research_videos"):
        cat, why = "KEEP FINAL", "presentation screenshot (small)"
    elif ext in (".png", ".jpg", ".html", ".pdf"):
        cat, why = "RESEARCH ARCHIVE", "figure / screenshot / report"
    elif ext in (".json", ".txt", ".log", ".csv", ".md5", ".sha256", ".sh"):
        cat, why = "RESEARCH ARCHIVE", "results, run log or helper script"
    elif ext in (".stl", ".obj", ".xml", ".sldprt", ".swb"):
        cat, why = ("RESEARCH ARCHIVE" if top in ("solidworks", "backups") else "UNCERTAIN"), \
            "CAD / generated model file (regenerable or superseded; not referenced by final code)"
    else:
        cat, why = "UNCERTAIN", "purpose not established"
    if prot and cat == "SAFE TO REMOVE LATER":
        cat, why = "LOCAL ONLY", why + " [PROTECTED baseline file]"
    if r.startswith(KNOT_DIR + "knot") or "/knot_" in r or r.startswith("research_videos/knot"):
        knot_sys = "yes"
    validated = ""
    if "fail" in name.lower() or "at_stop" in name or "FAILED" in name:
        validated = "failed/stopped attempt"
    rows.append({"path": r, "top": top, "ext": ext, "bytes": size, "category": cat, "main_stringing": main_sys or ("" if knot_sys else ""),
                 "knot_research": knot_sys, "required_to_run_or_replay": req, "imported_by": len(G.get(r, {}).get("imported_by", [])),
                 "protected_baseline": "yes" if prot else "", "result_status": validated, "reason": why})

rows.sort(key=lambda x: x["path"])
with open(HERE / "file_inventory.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
agg = defaultdict(lambda: [0, 0])
aggtop = defaultdict(lambda: defaultdict(lambda: [0, 0]))
for x in rows:
    agg[x["category"]][0] += 1
    agg[x["category"]][1] += x["bytes"]
    aggtop[x["top"]][x["category"]][0] += 1
    aggtop[x["top"]][x["category"]][1] += x["bytes"]
summ = {"files": len(rows), "bytes": sum(x["bytes"] for x in rows), "main_closure_py": len(MAIN), "knot_closure_py": len(KNOT),
        "by_category": {k: {"files": v[0], "MB": round(v[1] / 2**20, 1)} for k, v in sorted(agg.items())},
        "by_top": {t: {k: {"files": v[0], "MB": round(v[1] / 2**20, 1)} for k, v in d.items()} for t, d in sorted(aggtop.items())},
        "protected_missing": sorted(PROT - {x["path"] for x in rows}),
        "final_py": sorted(MAIN), "knot_py": sorted(KNOT),
        "uncertain": [x["path"] for x in rows if x["category"] == "UNCERTAIN"][:200]}
json.dump(summ, open(HERE / "summary.json", "w"), indent=1)
print(json.dumps({k: summ[k] for k in ("files", "bytes", "main_closure_py", "knot_closure_py", "by_category")}, indent=1))
print("protected missing:", len(summ["protected_missing"]), "uncertain:", sum(1 for x in rows if x["category"] == "UNCERTAIN"))
