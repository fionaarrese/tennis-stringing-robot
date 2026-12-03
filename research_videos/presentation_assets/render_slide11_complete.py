r"""render_slide11_complete.py - renders the bimanual overhand video (video 21d) ONLY from recorded MuJoCo states
(static scene, mj_forward only; no physics is stepped), chained across the resumed runs of the selected experiment:
  states_kbc_d1.pkl          assisted open-loop initialization + K1-K3 robotic tip passage          [run kbc_d1]
  kbe_K4a_loop_released.pkl  Panda 1 opens on the loop (still frame, re-created deterministically by kbe_plan.py)
  states_kbe_f2/_g7/_g9/_h3  correct-side handoff (K4b/K4), Panda 2 release, crossing pinch, cooperative pull-through
  states_kbe_j1/_j2          Panda 2 grasps the standing part (contact-validated)
  states_kbg_c2              Panda 2 grasps the loop strand next to the crossing (knot stop)       [run kbg_c2]
  states_kbg_c3k7            validation, positioning toward the grommet, pull-through, K7 tightening (trimmed at K7_6N)
Whole string magenta, 1920x1080, 30 fps, H.264.

Supported in this repository (data: docs/DATA.md):
    .venv/Scripts/python.exe research_videos/presentation_assets/render_slide11_complete.py _c3k7 --near-partial
        -> 21d_bimanual_overhand_near_frame_progress.mp4 + 22d_bimanual_overhand_near_frame_progress.png (about 15 min)
    ... _c3k7 --near-partial --preview out.png      contact sheet of key frames only (about 1 min)
The other modes (--partial, --chain, --tighten) belong to earlier experiments whose recordings are kept in the research archive.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "six_mains" / "experimental" / "knot_simple_overhand"))
import ksho_core as S  # noqa: E402
import kbo_core as B  # noqa: E402
import render_slide6_video as V  # noqa: E402

args = [x for x in sys.argv[1:] if not x.startswith("--") and not x.endswith(".png")]
TAG = args[0] if args else "_g7"
PREVIEW = "--preview" in sys.argv
W, H, FPS = V.W, V.H, V.FPS
ASSIST = ("Assisted initialization", "ASSISTED", (130, 170, 235))
ROBOT = ("Bimanual robotic knot", "ROBOT", (120, 210, 140))
PARTIAL = "--partial" in sys.argv
TIGHT = "--tighten" in sys.argv          # fallback: chain up to the validated kbe_j3_K7_10N state (no release)
NEAR = "--near" in sys.argv or "--near-partial" in sys.argv              # 2026-12-03 near-frame study: chain ... j2 -> kbg_c2 (loop-stop grasp) -> kbg TAG
NEARP = "--near-partial" in sys.argv     # near-frame study, partial-progress output name (21d / 22d)
VIDEO = OUT / ("21d_bimanual_overhand_near_frame_progress.mp4" if NEARP else "21_complete_bimanual_overhand.mp4" if NEAR else
               "21c_bimanual_overhand_tightening.mp4" if TIGHT else "21b_bimanual_overhand_partial_progress.mp4" if PARTIAL else "21_complete_bimanual_overhand.mp4")
FINALPNG = OUT / ("22d_bimanual_overhand_near_frame_progress.png" if NEARP else "22_complete_overhand_final.png" if NEAR else
                  "22c_bimanual_overhand_tightening.png" if TIGHT else "22b_bimanual_overhand_partial_progress.png" if PARTIAL else "22_complete_overhand_final.png")


def lerp_cam(a, b, t):
    t = t * t * (3 - 2 * t)
    return tuple(a[k] + (b[k] - a[k]) * t for k in range(4))


def main():
    t0 = time.time()
    B.install(HOOK_U=-0.265)
    run, _ = S.make_run("_v11")
    sc = V.Scene(run)
    g = run.G
    d1 = pickle.load(open(S.CK / "states_kbc_d1.pkl", "rb"))
    k4a = pickle.load(open(S.CK / "kbe_K4a_loop_released.pkl", "rb"))["qpos"]
    f2_ck_t = pickle.load(open(S.CK / "kbe_f2_K4b_P1_on_threaded_end_P2_holding.pkl", "rb"))["time"]
    f2 = [r for r in pickle.load(open(S.CK / "states_kbe_f2.pkl", "rb")) if r[0] <= f2_ck_t + 1e-6]
    if "--chain" in sys.argv or NEAR:   # full chain: g7 -> g9 (K5a) -> h3 (strokes 1-9) -> j1 (leave pinch + standing grasp) -> j2 (validation) -> TAG
        def upto(tag, ck):
            t_ = pickle.load(open(S.CK / f"{ck}.pkl", "rb"))["time"]
            return [r for r in pickle.load(open(S.CK / f"states_kbe{tag}.pkl", "rb")) if r[0] <= t_ + 1e-6]
        g7 = upto("_g7", "kbe_g7_K4_handoff_done")
        g9 = [r for r in upto("_g9", "kbe_g9_K5a_both_holding") if r[2].startswith("K5a")]
        h3 = [r for r in upto("_h3", "kbe_h3_K5_stroke09_validated") if r[2].startswith("K5:")]
        j1 = [r for r in pickle.load(open(S.CK / "states_kbe_j1.pkl", "rb")) if r[2].startswith("K5s")]
        j2 = [r for r in upto("_j2", "kbe_j2_K5s_independent_standing_grasp") if r[2].startswith("K5v")]
        if NEAR:
            j2 = upto("_j2", "kbe_j2_K5s_independent_standing_grasp")
            j2 = [r for r in j2 if r[2].startswith("K5v")]
            c2 = [(r[0], r[1], "KN " + r[2]) for r in pickle.load(open(S.CK / "states_kbg_c2.pkl", "rb")) if r[2].startswith("K5s")]
            jt = c2 + pickle.load(open(S.CK / f"states_kbg{TAG}.pkl", "rb"))
        else:
            jt = pickle.load(open(S.CK / f"states_kbe{TAG}.pkl", "rb"))
        if TIGHT:
            t10 = pickle.load(open(S.CK / "kbe_j3_K7_10N.pkl", "rb"))["time"]
            jt = [r for r in jt if r[0] <= t10 + 1e-6]
        for r in j1 + j2:
            r_ = (r[0], r[1], "K5s" + r[2][3:]) if not r[2].startswith("K5s") else r
        rr = g7 + g9 + h3 + [(r[0], r[1], "KS " + r[2]) for r in j1 + j2] + jt
        st = {}
        for t_ in ("_g7", "_g9", "_h3", "_j1", "_j2", TAG):
            try:
                st.update(json.loads((S.RES / f"run_kbe{t_}.json").read_text())["stages"])
            except Exception:
                pass
        if NEAR:
            for t_ in ("_c2", TAG):
                st.update(json.loads((S.RES / f"run_kbg{t_}.json").read_text())["stages"])
        res = {"loop_idx": [111, 251], "stages": st}
    elif PARTIAL:      # chained: g7 (release + diagnostic pull, up to K4_handoff_done) -> g9 (K5a, up to its checkpoint) -> TAG (K5 strokes)
        t_k4 = pickle.load(open(S.CK / "kbe_g7_K4_handoff_done.pkl", "rb"))["time"]
        t_k5a = pickle.load(open(S.CK / "kbe_g9_K5a_both_holding.pkl", "rb"))["time"]
        rr = ([r for r in pickle.load(open(S.CK / "states_kbe_g7.pkl", "rb")) if r[0] <= t_k4 + 1e-6]
              + [r for r in pickle.load(open(S.CK / "states_kbe_g9.pkl", "rb")) if r[0] <= t_k5a + 1e-6 and r[2].startswith("K5a")]
              + [r for r in pickle.load(open(S.CK / f"states_kbe{TAG}.pkl", "rb")) if r[2].startswith("K5:")])
        st = {}
        for t_ in ("_g7", "_g9", TAG):
            st.update(json.loads((S.RES / f"run_kbe{t_}.json").read_text())["stages"])
        res = {"loop_idx": [111, 251], "stages": st}
    else:
        rr = pickle.load(open(S.CK / f"states_kbe{TAG}.pkl", "rb"))
        res = json.loads((S.RES / f"run_kbe{TAG}.json").read_text())
        st = res["stages"]

    def seg(rows, *prefixes):
        return [r for r in rows if r[2].startswith(prefixes)]

    k1, k3 = seg(d1, "K1", "K2"), seg(d1, "K3")
    k4b = seg(f2, "K4b")
    k4p1 = [r for r in rr if "Panda 1 rolls" in r[2]]
    k4p2 = [r for r in rr if r[2].startswith("K4:") and "Panda 1 rolls" not in r[2]]
    k4v, k5a = seg(rr, "K4v"), seg(rr, "K5a")
    k5all = [r for r in seg(rr, "K5") if not r[2].startswith("K5a")]
    tks = next((r[0] for r in rr if r[2].startswith("KS ")), None)
    kN = seg(rr, "KN ")
    kGP = seg(rr, "GP")
    kV2 = [r for r in seg(rr, "K5v") if kN and r[0] > kN[-1][0]]
    if kN:
        rr = [r for r in rr if not (r[2].startswith("K5v") and r[0] > kN[-1][0])]
    k5 = [r for r in k5all if tks is None or r[0] < tks]
    k5b = [r for r in k5all if tks is not None and r[0] > tks]
    k7, k8 = seg(rr, "K7"), seg(rr, "K8")
    kS = seg(rr, "KS ")
    print({n: len(x) for n, x in (("k1", k1), ("k3", k3), ("k4b", k4b), ("k4p1", k4p1), ("k4p2", k4p2), ("k4v", k4v), ("k5a", k5a),
                                   ("k5", k5), ("k7", k7), ("k8", k8))}, rr[-1][2], flush=True)
    q0, q_final = d1[0][1], rr[-1][1]
    mouth = np.asarray(S.M.hw("M13-head")["entry"])
    loopc = g.world(np.array([[0.0, 0.040, 0.052]]))[0]
    mid13 = (np.asarray(S.M.hw("M13-throat")["entry"]) + np.asarray(S.M.hw("M13-head")["entry"])) / 2

    def knot_c(q):
        run.d.qpos[:] = q
        mujoco.mj_forward(run.m, run.d)
        P = run.pts("tail")[int(res.get("loop_idx", [111])[0]) - 25:]
        D = np.linalg.norm(P[:, None] - P[None], axis=2)
        ii, jj = np.nonzero((D < 0.0025) & (np.abs(np.arange(len(P))[:, None] - np.arange(len(P))[None]) > 8))
        return P[np.unique(np.concatenate([ii, jj]))].mean(axis=0) if len(ii) else None
    kf = knot_c(q_final)
    kf = kf if kf is not None else mouth
    WIDE = (mid13 * 0.3 + loopc * 0.4 + g.world(np.array([[0.12, 0.0, 0.05]]))[0] * 0.3 + np.array([0, 0, 0.10]), 90, -28, 1.70)
    CLOSE = (loopc, 38, -16, 0.34)
    PASS = (loopc + g.u * 0.06, 30, -12, 0.36)
    HAND = (g.world(np.array([[0.09, 0.03, 0.05]]))[0], 35, -22, 0.50)
    PULL = (g.world(np.array([[0.10, 0.02, 0.04]]))[0], 40, -30, 0.75)
    FINAL = (kf * 0.7 + mouth * 0.3, 30, -25, 0.14) if not TIGHT else ((kf + mouth) / 2, 30, -28, 0.45)
    if PREVIEW:
        tiles = [sc.draw(q0, WIDE), sc.draw(q0, CLOSE), sc.draw(k3[-1][1], PASS), sc.draw(k4a, PASS)]
        for grp, cam in ((k4b, HAND), (k4p2, HAND), (k5a, PULL), (k5, PULL), (k7, FINAL), (k8, FINAL)):
            if grp:
                tiles.append(sc.draw(grp[-1][1], cam))
        tiles.append(sc.draw(q_final, WIDE))
        cols = 4
        rws = (len(tiles) + cols - 1) // cols
        sh = Image.new("RGB", (480 * cols, 270 * rws), "white")
        for i, t in enumerate(tiles):
            sh.paste(Image.fromarray(t).resize((480, 270)), ((i % cols) * 480, (i // cols) * 270))
        sh.save(sys.argv[-1])
        return
    import imageio_ffmpeg
    wr = imageio_ffmpeg.write_frames(str(VIDEO), (W, H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", quality=None, macro_block_size=8,
                                     output_params=["-crf", "20", "-preset", "fast", "-profile:v", "high", "-level", "4.1", "-movflags", "+faststart"])
    wr.send(None)
    n = 0

    def emit(a):
        nonlocal n
        wr.send(np.ascontiguousarray(a))
        n += 1

    def play(rs, nf, cam0, cam1, lab, sub):
        if not rs:
            return
        idx = np.linspace(0, len(rs) - 1, nf).round().astype(int)
        sim = rs[-1][0] - rs[0][0]
        for j, k in enumerate(idx):
            emit(V.overlay(sc.draw(rs[k][1], lerp_cam(cam0, cam1, j / max(nf - 1, 1))), lab[0], lab[1], sub,
                           sim / (nf / FPS) if sim > 0 else None, lab[2]))
    for i in range(40):
        emit(V.overlay(sc.draw(q0, (WIDE[0], WIDE[1] - 5 + 5 * i / 39, WIDE[2], WIDE[3])), "One main string, two Franka Pandas", None,
                       "secured end = machine clamp  |  free end leaves the frame at the head hole", None))
    for i in range(40):
        emit(V.overlay(sc.draw(q0, lerp_cam(WIDE, CLOSE, i / 39)), ASSIST[0], ASSIST[1],
                       "open 80 mm loop + open grippers placed by hand  |  tip NOT through the loop", None, ASSIST[2]))
    play(k1, 30, CLOSE, CLOSE, ROBOT, "Panda 1 holds the loop, Panda 2 grips the free end")
    play(k3, 90, CLOSE, PASS, ROBOT, "Panda 2 passes the tip through the loop - Panda 1 keeps it open")
    for i in range(30):
        emit(V.overlay(sc.draw(k4a, PASS), "Panda 1 lets go of the loop", None,
                       "Panda 2 keeps the threaded tail  |  resumed checkpoint (state re-created from the recorded run)", None))
    play(k4b, 60, PASS, HAND, ROBOT, "Panda 1 grasps the threaded end BEYOND the loop (material index checked)")
    play(k4p1 + k4p2, 75, HAND, HAND, ROBOT, "Panda 2 opens wide and leaves - Panda 1 keeps the threaded end")
    play(k4v, 30, HAND, HAND, ROBOT, f"diagnostic pull: {st.get('K4v_diag', {}).get('pulled_through_mm', 0):.0f} mm of string drawn through the loop")
    play(k5a, 60, HAND, PULL, ROBOT, "Panda 2 pinches the crossing at the hole" + ("  |  resumed checkpoint" if PARTIAL else ""))
    pt = max([r.get("pulled_through_mm") or 0 for r in st.get("K5", []) if isinstance(r, dict)] or [0])
    play(k5, 110 if kS else 180, PULL, PULL, ROBOT, f"cooperative pull-through: Panda 1 pulls, Panda 2 pinches the crossing (~{pt:.0f} mm drawn through)"
         + ("  |  resumed checkpoint" if PARTIAL else ""))
    if kS:
        play(kS, 90, PULL, PULL, ROBOT, "Panda 2 leaves the crossing pinch and grasps ONLY the standing part (load test)  |  resumed checkpoint")
        if kN:
            play(kN, 90, PULL, CLOSE, ROBOT, "NEW: Panda 2 lets go of the standing part and grasps the LOOP strand right at the crossing (knot stop)  |  resumed")
            play(kV2, 30, CLOSE, CLOSE, ROBOT, "grasp validated by finger contacts (loop pieces only) + load / unload test")
            play(kGP, 60, CLOSE, CLOSE, ROBOT, "positioning: Panda 2's fingers push the loose crossing toward the grommet")
            play(k5b, 120, CLOSE, PULL, ROBOT, "Panda 1 pulls the free end, Panda 2's grasp blocks the crossing - the loop is drawn through")
        else:
            play(k5b, 120, PULL, PULL, ROBOT, "independent control: Panda 1 pulls the free end, Panda 2 holds the standing part - the loop closes")
    f7 = [r for r in st.get("K7", []) if isinstance(r, dict)]
    fmax = max([r.get("F1_N", 0) for r in f7] or [0])
    play(k7, 120, PULL, PULL, ROBOT, f"both Pandas pull in opposite directions - knot core closes (actual pull up to {fmax:.1f} N)")
    play(k8, 60, FINAL, FINAL, ROBOT, "both Pandas ease, open and retreat")
    m8 = st.get("K8_2s") or {}
    if TIGHT:
        fin = V.overlay(sc.draw(q_final, FINAL), "Both Pandas tightened the overhand: knot core ~24.5 mm", None,
                        "actual pull 3.4 / 3.8 N  |  LIMITS: knot migrated ~200 mm from the hole, robots not released, stability not validated", None)
    elif k8 and m8:
        fin = V.overlay(sc.draw(q_final, FINAL), "Overhand knot after both robots released", None,
                        f"knot ~{m8.get('knot_diameter_mm', 0):.0f} mm, {m8.get('knot_to_mouth_mm', 0):.0f} mm from the hole  |  loop + grippers placed by hand; "
                        "everything else: robots", None)
    elif NEARP:
        r5 = [r for r in st.get("K7", []) if isinstance(r, dict)] or [r for r in st.get("K5", []) if isinstance(r, dict) and r.get("stroke")]
        r5 = r5[-1] if r5 else {}
        fin = V.overlay(sc.draw(q_final, ((kf + mouth) / 2, 30, -28, 0.30)), f"PARTIAL: knot positioned near the grommet and tightened to ~{r5.get('knot_diameter_mm', 0):.0f} mm - NOT released", None,
                        f"knot core {r5.get('core_dist_mm', 0):.0f} mm from the hole (before: 201 mm)  |  "
                        f"pull {r5.get('F1_N', 0):.1f} / {r5.get('F2_N', 0):.1f} N  |  release stopped (open-hand contact), stability not validated", None)
    else:
        fin = V.overlay(sc.draw(q_final, PULL), "PARTIAL: pull-through in progress - knot NOT tightened", None,
                        "stopped at a Panda 2 regrasp (slip watch)  |  loop + grippers: assisted; tip passage, handoff, pull-through: robots", None)
    Image.fromarray(fin).save(FINALPNG)
    for _ in range(45):
        emit(fin)
    wr.close()
    print("frames", n, "duration", round(n / FPS, 1), "s", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
