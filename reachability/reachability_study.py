"""
reachability_study.py - can ONE Franka Panda reach all 70 holes of a FLAT racket?

Run (takes ~10 minutes, uses all CPU cores):
    .venv\\Scripts\\python.exe reachability\\reachability_study.py

Steps:
  A. Current setup: robot where it was in the vertical scene (0.45 m in front of
     the head center, racket 0.25 m up), racket now flat. Full 3-level test.
  B. Base-position search (fast screening): the robot base is tried on a 10 cm
     grid all around the racket, for 4 racket heights. For every position a quick
     IK test counts how many holes look reachable.
  C. The most promising single positions and the best PAIRS of positions (two
     arms, same racket height) get the full 3-level test (IK + collision check +
     physics simulation). Then a movable base is simulated: starting from the best
     single position, extra "stops" are added one by one, each chosen by the full
     test as the one that verifies the most still-missing holes.
  D. Results: reachability/results/summary.md, results.json (the quick screening is
     cached in results/screening_cache.json; delete it to redo the screening).
     Pictures: run make_figures.py and render_screenshots.py afterwards.

Positions are given relative to the racket head center, in the racket's axes:
+x toward the tip of the head (the handle is at -x), +y across.
"""
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "racket"))

from horizontal_setup import CURRENT_BASE, CURRENT_HEIGHT, horizontal_holes  # noqa: E402
from reachability_core import tool_blocked_by_racket  # noqa: E402

RESULTS = HERE / "results"
HEIGHTS = [0.10, 0.25, 0.40, 0.55]          # racket height above the robot's floor
GRID = np.round(np.arange(-1.0, 1.0001, 0.1), 2)
KEEP_OUT = 0.15                             # base must stay this far from the racket outline
N_SINGLE_CANDIDATES = 8
N_PAIR_CANDIDATES = 6
MAX_STOPS = 6

_ev = None   # one Evaluator per worker process


def _init_worker():
    global _ev
    from reachability_core import Evaluator
    _ev = Evaluator()


def _quick(cfg):
    base, height = (cfg[0], cfg[1]), cfg[2]
    _ev.set_config(base, height)
    return cfg, _ev.quick_mask()


def _full(cfg):
    base, height = (cfg[0], cfg[1]), cfg[2]
    _ev.set_config(base, height)
    return cfg, _ev.full_report(verify=True)


def base_allowed(x, y):
    """Keep the robot out from under the racket (it would block the strings and the clamps)."""
    import generate_racket as g
    if math.hypot(x, y) > 1.1:
        return False
    if g.point_in_polygon(np.array([x, y]), g.oval_outline(g.FRAME_WALL / 2 + KEEP_OUT)):
        return False
    # handle + throat area (from the butt to the bottom of the head)
    if g.BUTT_X - KEEP_OUT < x < -g.HEAD_LENGTH / 2 + 0.02 and abs(y) < 0.07 + KEEP_OUT:
        return False
    return True


def bits(mask):
    return bin(mask).count("1")


def levels_count(report):
    lv = [r["level"] for r in report]
    return {"ik_reachable": sum(v >= 1 for v in lv), "collision_free": sum(v >= 2 for v in lv),
            "verified": sum(v >= 3 for v in lv), "unreachable": sum(v == 0 for v in lv)}


def union_report(reports):
    """Best level per hole over several arms / base stops."""
    out = []
    for rows in zip(*reports):
        best = max(rows, key=lambda r: r["level"])
        out.append({**best, "by": [i for i, r in enumerate(rows) if r["level"] == 3]})
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    cache = RESULTS / "screening_cache.json"
    with Pool(processes=16, initializer=_init_worker) as pool:
        # ---- A + B: current setup (full) and the grid (quick) -------------------
        grid = [(x, y, h) for h in HEIGHTS for x in GRID for y in GRID if base_allowed(x, y)]
        if cache.exists():
            # The quick screening takes ~10 min, so its result is saved and reused.
            # Delete results/screening_cache.json to run it again.
            quick = {tuple(map(float, k.split(","))): v for k, v in json.loads(cache.read_text()).items()}
            print(f"Reusing the screening of {len(quick)} base positions from {cache.name}")
        else:
            print(f"Screening {len(grid)} base positions x heights ...", flush=True)
            quick = dict(pool.map(_quick, grid, chunksize=4))
            cache.write_text(json.dumps({f"{c[0]},{c[1]},{c[2]}": m for c, m in quick.items()}))
            print(f"  done in {time.time() - t0:.0f} s", flush=True)

        # ---- C: choose candidates -------------------------------------------------------
        singles = sorted(quick, key=lambda c: -bits(quick[c]))[:N_SINGLE_CANDIDATES]
        pairs = []
        for h in HEIGHTS:
            cfgs = [c for c in quick if c[2] == h]
            for i, a in enumerate(cfgs):
                for b in cfgs[i + 1:]:
                    pairs.append((bits(quick[a] | quick[b]), a, b))
        pairs.sort(reverse=True)
        pair_candidates = []
        for score, a, b in pairs:
            if len(pair_candidates) >= N_PAIR_CANDIDATES:
                break
            if all(math.dist(a[:2], p[0][:2]) + math.dist(b[:2], p[1][:2]) > 0.25 for p in pair_candidates):
                pair_candidates.append((a, b))
        current = (CURRENT_BASE[0], CURRENT_BASE[1], CURRENT_HEIGHT)
        to_check = list(dict.fromkeys([current] + singles + [c for p in pair_candidates for c in p]))
        print(f"Full 3-level test of {len(to_check)} configurations ...", flush=True)
        full = dict(pool.map(_full, to_check, chunksize=1))
        print(f"  done in {time.time() - t0:.0f} s", flush=True)

        def score(rep):
            c = levels_count(rep)
            return (c["verified"], c["collision_free"], c["ik_reachable"])

        best_single = max((c for c in full if c != current), key=lambda c: score(full[c]))

        # ---- Movable base: one arm that drives to a few "stops" (same racket height).
        # Start at the best single position; then repeatedly full-test the 16 positions
        # that look best for the holes still missing, and keep the one that VERIFIES the
        # most new holes. Stop when nothing new can be verified.
        names = [r["name"] for r in full[best_single]]
        h_best = best_single[2]
        stops = [best_single]
        done = {r["name"] for r in full[best_single] if r["level"] == 3}
        while len(stops) < MAX_STOPS and len(done) < 70:
            missing = sum(1 << i for i, n in enumerate(names) if n not in done)
            pool_cfgs = sorted((c for c in quick if c[2] == h_best and c not in stops),
                               key=lambda c: -bits(quick[c] & missing))[:16]
            new = [c for c in pool_cfgs if c not in full]
            if new:
                full.update(dict(pool.map(_full, new, chunksize=1)))
            gain = {c: {r["name"] for r in full[c] if r["level"] == 3} - done for c in pool_cfgs}
            best = max(gain, key=lambda c: len(gain[c]))
            if not gain[best]:
                break
            stops.append(best)
            done |= gain[best]
            print(f"  movable base stop {len(stops)}: {best[:2]} adds {len(gain[best])} holes", flush=True)

    # ---- D: pick the winners from the FULL results --------------------------------------
    best_pair, best_pair_score = None, None
    checked = list(full)
    for i, a in enumerate(checked):
        for b in checked[i + 1:]:
            if a[2] != b[2]:
                continue   # both arms must see the same racket
            s = score(union_report([full[a], full[b]]))
            if best_pair is None or s > best_pair_score:
                best_pair, best_pair_score = (a, b), s
    stop_report = union_report([full[s] for s in stops])

    setups = {
        "current": {"bases": [current[:2]], "height": current[2], "report": full[current]},
        "best_single": {"bases": [best_single[:2]], "height": best_single[2], "report": full[best_single]},
        "two_arms": {"bases": [best_pair[0][:2], best_pair[1][:2]], "height": best_pair[0][2],
                     "report": union_report([full[best_pair[0]], full[best_pair[1]]])},
        "movable_base": {"bases": [s[:2] for s in stops], "height": h_best, "report": stop_report},
    }
    for s in setups.values():
        s["counts"] = levels_count(s["report"])
    blocked = [h["name"] for h in horizontal_holes() if tool_blocked_by_racket(h)]

    # Quick-screening heat maps (for the picture) and full data.
    heat = {f"{c[0]},{c[1]},{c[2]}": bits(m) for c, m in quick.items()}
    (RESULTS / "results.json").write_text(json.dumps({
        "levels": {"0": "unreachable", "1": "IK-reachable (pose + straight push) but collides",
                   "2": "collision-free (kinematic) but failed the physics check",
                   "3": "verified: physics simulation passed with zero contacts"},
        "setups": setups, "quick_screening": heat, "blocked_by_racket": blocked,
        "full_tests": {f"{c[0]},{c[1]},{c[2]}": levels_count(r) for c, r in full.items()},
    }, indent=1, default=float))
    write_summary(setups, blocked)
    print(f"Finished in {time.time() - t0:.0f} s. See reachability/results/summary.md")


def reason_counts(report):
    counts = {}
    for r in report:
        if r["level"] < 3:
            key = r["reason"] if r["level"] == 0 else f"{r['reason']}: {r['detail']}"
            counts[key] = counts.get(key, 0) + 1
    return counts


def write_summary(setups, blocked):
    names = {"current": "Current position (1 arm)", "best_single": "Best single fixed position (1 arm)",
             "two_arms": "Two fixed arms", "movable_base": "One arm on a movable base"}
    lines = ["# Reachability of the 70 racket holes (racket lying flat)", "",
             "| Setup | Robot base(s) (x, y) rel. to head center | Racket height | "
             "IK-reachable | Collision-free (kinematic) | Verified in physics | Unreachable |",
             "|---|---|---|---|---|---|---|"]
    for key, s in setups.items():
        c = s["counts"]
        bases = "; ".join(f"({b[0]:+.1f}, {b[1]:+.1f})" for b in s["bases"])
        lines.append(f"| {names[key]} | {bases} | {s['height']:.2f} m | {c['ik_reachable']}/70 | "
                     f"{c['collision_free']}/70 | **{c['verified']}/70** | {c['unreachable']}/70 |")
    lines += ["", "Why holes fail (not verified):", ""]
    for key, s in setups.items():
        lines.append(f"- **{names[key]}**: " + ", ".join(f"{v} {k}" for k, v in
                                                          sorted(reason_counts(s["report"]).items(),
                                                                 key=lambda kv: -kv[1])) or "none")
    lines += ["", f"Holes blocked by the racket itself ({len(blocked)}): with the probe fully inserted, the "
              "probe, fingers or hand would overlap the throat or handle, so NO robot from ANY position can "
              "do them with this straight probe: " + ", ".join(blocked)]
    lines += ["", "Holes not verified, per setup:", ""]
    for key, s in setups.items():
        missing = [r["name"] for r in s["report"] if r["level"] < 3]
        lines.append(f"- **{names[key]}**: {', '.join(missing) if missing else 'none'}")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
