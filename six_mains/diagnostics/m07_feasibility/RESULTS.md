# M07 from `after_LC`: planner-only feasibility (2026-11-20)

**No physics was run.** `mj_step` was disabled in every process, nothing was saved apart from these JSON files, and the md5 of every `checkpoints/step_L/*.pkl` is identical before and after (`md5_before.txt` = `md5_after.txt`).

Scripts in this folder:

| Script | Covers | Run time |
|---|---|---|
| `m07_feasibility.py` | the full sequence | 592 s |
| `m07_feasibility_part2.py` | side B, rolled grasps, clamp A depth on M06 | 237 s |
| `part3_release.py` | release opening at the A14 push end | ~200 s |
| `probe.py` | the start state | — |

**Planner model:** the same planner as the runs (IK, robot self-collision, racket, TF7000 including both clamps and the head posts), with the string as capsule obstacles (string radius + 1.5 mm).

## Start state (`after_LC`, t = 539.87 s)

| Item | Value |
|---|---|
| End A's tip | 13.7 mm beyond clamp A's jaws, inside the bed near M07-throat |
| Clamp A | closed |
| Clamp B | closed on M08, 30.0 mm inside M08-head |
| Loop M08-throat → M07-throat | 1,241.3 mm, hanging beyond the throat; lowest point 0.971 m; no floor contact |
| M08 between M08-throat and clamp B | 310.5 mm of string over a 309.4 mm straight line (1.1 mm slack) |
| **Side B** | leaves M08-head and drapes across the front of M07-head: 10.0 mm from the M07-head entry, crossing the M07 axis ~38 mm out, ~10 mm below the string plane |

Because M08 has only 1.1 mm of slack, the final loop snug cannot draw string from M08; clamp B protects the division.

## Planned sequence and results

| | Step (validated origin) | Planner result |
|---|---|---|
| M0 | *(recommended, new)* lay side B to its own side (+x): grasp it 60–120 mm out of M08-head, carry ~55 mm toward +x, 15 mm release, lift | **ok** for all 4 grasp points; ≥ 18 mm from the frame, ≥ 45 mm from clamp B, other string ≥ 39.9 mm away |
| M1 | A12 (run 11 / test D2): grasp end A inside, pad centre 5.5 mm beyond clamp A's jaws, **clamp A still closed** | **ok**. String ahead of the pad edge 5.7 mm (rule ≥ 1); hand to clamp A 3.4 mm (as designed); frame 16.9 mm; nearest other string 15.8 mm |
| M2 | clamp A opens; the Panda holds | **ok**. Open jaws 1.5 mm from the string, 3.4 mm from the closed hand; the jaws stay raised around M07 |
| M3 | A13: pull across M07 to 4 mm from M07-head's inner end, 301 mm | **ok**. Clamp B ≥ 6.7 mm, frame ≥ 1.0 mm (the WALL_CLEAR design point), clamp A ≥ 3.4 mm. Draws 301 mm of the loop into M07; the end is then ~4 mm into M07-head |
| M4 | A14: push the end 30 mm out of M07-head; ≤ 34 mm regrasps (run 11: 2 pushes, 1 regrasp) | **ok** with regrasps 10, 20 or 34 mm behind the push end. **Before every release clamp A closes** on M07 (the string runs through its jaw centre; 0.0 mm off the axis) |
| | release at the push end (4 mm from the wall) | only ≤ 3 mm per finger is collision-free (run 11 released there without contact). 5.6 mm needs the push to stop ≥ 5 mm from the wall; 12 mm needs ≥ 6 mm; 15 mm needs ≥ 7 mm |
| M5 | hand over hand at M07-head (step L's validated stroke): grasp outside the hole 16–20 mm, pull ≤ 150 mm, clamp A closes, wide release, lift, retreat, pre-settle + settle, regrasp | **ok**. Grasp approach and close are collision-free **with side B as an obstacle** for an unrolled hand at 12–24 mm (rolled hands hit the TF7000 head post). All releases 15 / 12 / 10 / 5.6 mm are ok at the grasp. 22–24 of 24 pull lines per grasp are collision-free |
| | pull line | **recommended: heading −30° (toward −x, away from side B), rise 20°.** Capstan factor 1.20; clamp B ≥ 40 mm; frame ≥ 8.6 mm (16 mm grasp); 15 mm release ok; does **not** cross side B in plan view. Lines at 0° or +15/+30° cross side B (the tail would lie 4–40 mm above it). Fallbacks: −30°/10°, −45°/20° |
| | strokes | the loop must lose 1,141 mm (to ~100 mm), of which ~346 mm goes in M3 + M4. That leaves **~6 strokes + 1 final force-limited snug** |
| M6 | snug the throat loop: final pull force-limited at 1 N (as A15/A24) | geometric: the loop is outside the throat, 369 mm from the head work area and 25.7 mm from clamp A's jaws. M08 cannot feed (1.1 mm slack), so only the loop shortens |
| M7 | clamp A (closed on M07 at the throat side) holds; the Panda releases the 832 mm tail, lifts; 3 s watch; checkpoint `after_M07` | clamp A stays where it is the whole time; the jaws are on the M07 axis |

The rule "the Panda never releases the working string unless clamp A holds" holds at every release: M4 (each regrasp), M5 (each stroke) and M7.

## Obstacles and risks

1. **Side B in front of M07-head (the main risk).**
   - The grasp point is ~7 mm from side B. The planner's capsules clear it, but the 13 mm open-finger rule used for outside grasps is not met.
   - If side B swings, the fingers could catch it, and the tail pulled at 0° would drape over it.
   - **Mitigation:** M0 (side B laid to +x, planner-feasible; whether it stays there needs physics) plus the −30° pull line.
   - With the hypothetical dressed shape, side B is 10.7–13.4 mm from the grasp.
2. **A14 release at the wall:** use ≤ 3 mm per finger at 4 mm, or stop the push before a regrasp at 5–7 mm.
3. **Tight but collision-free clearances:**
   - frame 1.0 mm at the A13 end (design value, validated in run 11);
   - clamp B 6.7 mm from the closed hand at the A13 end;
   - clamp A 3.4 mm at the A12 grasp.
4. **Not yet validated in this chain:**
   - the hand-over-hand stroke at a **head** hole (so far only at M08-throat);
   - A12–A14 with Setting A finger contact (run 11 used the default contact; Setting A was designed to remove chatter);
   - the growing tail (to 832 mm) hanging on the −x side, and the loop swing (pre-settling from L7 applies).
5. **Physics must confirm:** M0's side-B shape after release, loop and tail swing, and slip/forces in all pulls.

## Reuse for M06

**Only partly reusable.**
- **Reusable:** the strokes and clamp handling.
- **Mirrored:** M06 runs head → throat, so its hand-over-hand happens at **M06-throat (3T)**. That is like the validated step L strokes at M08-throat, but the throat arm crosses the 3T axis ~49 mm out (`sixteen_mains/feasibility/RESULTS.md`).
- **Clamp A cannot hold the tip at M06-head 11 mm while clamp B is on M08 at 30 mm.**

  | Clamp A depth inside M06-head | Distance to clamp B |
  |---|---|
  | 11–50 mm | −2.9 mm (overlap) |
  | 55–60 mm | 0.0 mm (touching) |
  | **70 mm** | **7.2 mm** |
  | 80 mm | 17.2 mm |

  Clamp A must sit ≥ 70 mm inside M06-head. The tip would then have to be pushed ~90 mm into the bed before clamp A can hold it, which means pushes with regrasps while nothing holds the string. That conflicts with the release rule unless a new holding method is approved.
- M06 needs its own planner study:
  - the carry M07-head → M06-head with the 832 mm tail;
  - insertion with clamp A at ≥ 70 mm;
  - the 3T pull-out.

## Estimated physics runtime for M07

Based on run 11 (A12 + A13 61 min, A14 13.6 min, on the 2.4 m string) and step L strokes (13–31 min, typically 17 min, on this 3.3 m string):

| Part | Wall time |
|---|---|
| M0 | 10–15 min |
| M1–M2 | ~10 min |
| M3 | 40–60 min |
| M4 | 15–25 min |
| M5, ~6 strokes | 1.7–2.5 h |
| M6–M7 | 20–30 min |
| **Total** | **≈ 3.5–4.5 h** if every step passes first time. Peak memory ≈ 0.75 GB. |

A physics run must write to a new checkpoint folder (e.g. `checkpoints/m07/`), load `after_LC` read-only, and never overwrite `checkpoints/step_L/`.
