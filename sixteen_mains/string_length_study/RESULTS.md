# String length and stringing strategy for all 16 mains (2026-11-20)

**Planner and geometry only: no physics was run.** Nothing in the model, checkpoints or recordings was changed.

Scripts:
- `string_length_study.py`: geometry from `racket/hole_data.json` and the racket outline → `string_length_study.json`.
- `budget.py`: length budgets, current-string capacity and stroke counts → `string_budget.json`.

Measured simulation values are quoted from earlier results, with their sources given.

## 1. Pattern and tie-off holes (verified)

The model stores Wilson's rules, and I checked them against the original sheet (`racket_v3/reference/wilson_blade98_16x19_2019.pdf`, rendered and read):

> "One 37' (11.0 m) length (ss: 10') or 20' (6.1 m) mains and 17' (5.2 m) crosses. Start mains at head. Mains skip 8T and 8H. Tie off mains at 5H."

How this maps onto the model's hole labels (`wilson_label` in `hole_data.json`):

| Wilson | Model hole (left / right) | Role |
|---|---|---|
| 1H | M08-head / M09-head | start: head link between the two centre mains |
| 8H, 8T | C01±y, C19±y | cross holes; the mains skip them |
| 9H | M01-head / M16-head | each side's last main exits here |
| **5H** | **M04-head / M13-head** | **mains tie-off**, one per side |

Each side strings 8 mains outward, alternating direction: head → throat for M08/M09, then throat → head, and so on. The 8th main (M01 / M16) ends throat → head at 9H. From there the tail runs outside the frame to 5H: 77 mm along the frame, entering a 14.7 mm hole. The rules are self-consistent.

**What the model cannot determine (must be verified on a real racket or grommet set):**
1. **The 5T → 6T throat loop (M04 → M03 and M13 → M14).** In the model, 5T exits into the throat opening while 6T exits outside the throat arm, so this loop must pass over the throat arm. The model defines no path for it. I estimate 66 mm (25 mm chord plus going over the 20.6 mm-deep beam); a real grommet strip could make it shorter or longer.
2. **Whether the 5H grommet takes a second string** (the tie-off) beside the M04 / M13 main. The model hole is 4 mm, an estimate, and two 1.25 mm strings fit geometrically.
3. **Hole positions around 7H–9H.** They are estimated from the diagram (moved 1.25–1.5 mm), which affects the M01 / M02 lengths by about ±2 mm.
4. **The knot itself** (the length a robot-tied knot consumes). It is not designed yet, so I reserve generously (§2).

## 2. String length

### Geometric minimum (outer hole entry to outer hole entry, string centreline)

Lengths include both holes.

| Main | Holes | Length (mm) | | Main | Holes | Length (mm) |
|---|---|---|---|---|---|---|
| M08 | 1H–1T | 352.8 | | M09 | 1H–1T | 352.8 |
| M07 | 2H–2T | 350.8 | | M10 | 2H–2T | 350.8 |
| M06 | 3H–3T | 346.8 | | M11 | 3H–3T | 346.8 |
| M05 | 4H–4T | 338.9 | | M12 | 4H–4T | 338.9 |
| M04 | 5H–5T | 331.1 | | M13 | 5H–5T | 331.1 |
| M03 | 6H–6T | 315.1 | | M14 | 6H–6T | 315.1 |
| M02 | 7H–7T | 286.6 | | M15 | 7H–7T | 286.6 |
| M01 | 9H–9T | 239.6 | | M16 | 9H–9T | 239.6 |
| **Side A** | | **2,561.7** | | **Side B** | | **2,561.7** |

Loops outside the frame, measured along the outer surface between hole entries:

| Loop (per side) | Length (mm) |
|---|---|
| 1T–2T | 16.1 |
| 2H–3H | 12.2 |
| 3T–4T | 19.7 |
| 4H–5H | 13.6 |
| 5T–6T | 66.2 (estimate, see §1) |
| 6H–7H | 29.7 |
| 7T–9T | 35.6 |
| **7 loops** | **193** |

- The head link 1H–1H is 13.3 mm.
- **Minimum geometric length for 16 mains:** 5,123 + 387 + 13 = **5,523 mm**.
- **Cross-check with Wilson:** 6.1 m − 5.52 m = 0.58 m, or about **290 mm per end** for gripping in a tension head and a hand-tied knot. This is consistent with our geometry, which supports the model's accuracy.

### Allowances (each counted once)

| Allowance | Simulation value | Why / what it covers |
|---|---|---|
| **Robotic manipulation: untensioned loops** | 100 mm per loop (130 mm for 5T–6T) instead of 12–66 mm; head link 100 mm. **+1,160 mm in total** | The simulation cannot tension, so loops stay as snug as the robot leaves them: measured 87 mm (four-main run), and 55–70 mm at a 1 N pull (`feasibility/RESULTS.md` d). The string stays on the racket, so this is real consumption. |
| **Robotic manipulation: grasp, pull, release, regrasp** | **0 extra** | During every main the tail is longer than one grasp (12–24 mm outside the hole) plus a 150 mm stroke. The only point where the tail is shortest is after the last main, which is covered by the finishing allowance below. |
| **Finishing (tie-off) per end** | **400 mm** beyond the last main's exit (9H) | 9H → 5H along the frame (77 mm) + the 5H hole (15 mm) + a wrap and knot around the M04 / M13 main (~100 mm) + ~200 mm free end that a robot can grasp. This is ~110 mm more than a human needs (~290 mm), because robotic knotting is not designed yet. It also covers the last grasp and pull. |
| **Safety margin per side** | **300 mm** | Two validated strokes. Also covers three loops ending 100 mm looser than planned, or the 5T–6T path being longer than estimated. |

### Recommended lengths (simulation, centre-out)

| | Side A (end A → M08-head) | Side B (M08-head → end B) |
|---|---|---|
| 8 mains | 2,561.7 | 2,561.7 |
| Loops (untensioned) | 730 (7) | 730 (7) + 100 head link |
| Finishing end | 400 | 400 |
| Safety margin | 300 | 300 |
| **Total** | **≈ 3,990 mm → 4.0 m** | **≈ 4,090 mm → 4.1 m** |

**Recommended total: 8.1 m.**
- Division point: **≈ 3,990 mm from end A** at M08-head.
- Split: 5.52 m geometry, +1.16 m manipulation (untensioned loops), +0.80 m finishing ends, +0.60 m margin.
- For comparison, a real string needs 6.1 m (Wilson). If tensioning were ever modelled, the loops would shrink to geometric size and ~6.9 m would be enough.

## 3. Is the current 3.3 m string useful?

Yes, for a demonstration of several consecutive centre mains, but not for 16.

From `after_LC`, side A has 1,282.6 mm left beyond M08. That is the 1,241 mm loop plus the tip, and agrees with the measured loop.

| Side | Next mains that fit (100 mm untensioned loops) | Tail left |
|---|---|---|
| A | **M07** | 832 mm |
| A | **M06** | 385 mm |
| A | M05 | does not fit (would need 439 mm) |
| B (1,664.6 mm, end B must first be re-inserted into M09-head) | **M09** | 1,212 mm |
| B | **M10** | 761 mm |
| B | **M11** | 314 mm |

- **Capacity:** at most 3 mains per side, 6 in total: M06–M11, exactly the six central mains.
- **Coincidence with access limits:** these are also the mains whose motions the earlier kinematic study found reachable (M08–M11 and M06/M11). The 4T/5T throat holes of M05 / M04 / M12 / M13 are a known access problem (`PLAN.md` §4, `feasibility/RESULTS.md` a, b). So with the current string, length is not what limits the demo.
- **Continuing side A from `after_LC`:** this is possible and is the cheapest path. M07 draws the loop through M07 (≈1,140 mm, ~8 strokes of 150 mm). M06 draws ≈730 mm (~5 strokes).
- **Tails after the third main** (385 mm on side A, 314 mm on side B) are enough for the robot to grasp and hold the end in a clamp. They are not enough for the full 400 mm tie-off reserve, and a third main ends at the throat, not at 9H, so a Wilson 5H tie-off does not apply anyway.
- **Recommendation:** treat M07 + M06 as the demo. M09 / M10 are the stretch goal, and M11 is tight.

## 4. Strategy comparison

**The routing is the same in both strategies.** Centre-out (Wilson) and side-to-side M01 → M16 produce the same 16 mains and the same 15 loops: 7 per side plus 1H–1H. The reason is that both alternate direction, and in both the centre mains run head → throat. So side-to-side is physically valid; only the order and the start and finish differ. Its start end (9H left) and finish end (9H right) can even reach the same 5H tie-offs. However, Wilson's instructions do not describe it.

| | **A: centre-out** (current) | **B: side-to-side** |
|---|---|---|
| Compatibility with the Wilson pattern | follows "start mains at head"; tie-off 5H on each side | same holes and loops, but not the manufacturer's order; tie-offs are possible, but its start is not covered by the instructions |
| Routing validity | verified (§1); 5T–6T loop path to verify | identical routing, so the same verification applies |
| String length | 8.1 m (4.0 + 4.1) | ~8.1 m in one length (same consumption; the start tail stays fixed at M01) |
| String drawn through holes | 2 × 16.9 m = **33.8 m, ≈ 234 strokes** (incl. a ≈ 23-stroke division) | **62.1 m, ≈ 424 strokes**: every main pulls all remaining string |
| Clamps | clamp B fixed at the centre (validated); clamp A moves outward on each side, alternating | one clamp fixed at M01 (outer, angled 9H / 9T holes, never checked); the other crosses all 15 mains |
| Where the hard holes come | at the end of each side (4T / 5T, then 6–9) | **first** (9H / 9T, 7T / 9T, 5T): the riskiest motions before any result |
| Tangling / unused string | ≤ 4 m per side, split across two sides; each side's loop hangs on its own side | up to 7.7 m on one end, swept across the robot's workspace from left to right |
| Friction | each pull goes through 1 main (previous main clamped) | same per pull, but 2× the total length |
| Reuse of validated work | **all of it**: `after_LC`, the division, clamp B, string-tracking grasp, pre-settling, pulls | division and clamp-B work not used; new start, new outer-hole insertion |
| Compute / complexity | lower; resumes now | ≈ 1.8× the strokes, plus a full restart and new motions |
| Realism | standard practice (centre-out mains load the frame evenly) and the manufacturer's instruction | non-standard for this racket; a real side-to-side main pattern under tension would distort the frame (no effect in our untensioned simulation, but a presentation weakness) |

**Recommendation: Strategy A (centre-out).** It is the manufacturer's method, it continues directly from `after_LC`, and it needs about half the string handling.

## 5. Impact of a longer string (8.1 m)

1. **New initial state: yes.** The string length is fixed in the compiled model (682 pieces). A checkpoint cannot be lengthened, so a new scene, a new hanging start and a new settle are needed.
   - Do this in a new folder; existing files stay untouched.
   - The 3.3 m start settled in 28 s simulated (8 min of compute). Expect ~1 h for 8.1 m.
2. **Division: yes, unless the start is prepared differently.**
   - Repeated as now, side A needs 3,990 − 670 = 3,320 mm through M08: **≈ 23 strokes instead of 7**.
   - Alternative (needs your approval): a stringer-prepared start with the middle already at M08-head, as a human prepares a two-piece string. This skips the feed; the validated division on the 3.3 m string remains the demonstration of the method.
3. **Feeding strokes:** ≈ 234 in total for 16 mains (§4), against 7 so far.
4. **Speed and stability:**
   - 8.1 m is ≈ 1,640 pieces (5 mm; 2.5 mm at the ends). Measured benchmarks (`PLAN.md` §5): 2.4 m costs 2.8–3.3 s, and 6.8 m costs 13.6–17 s of compute per simulated second.
   - Expect **~3.5–4× slower per stroke than now** (now ≈ 17 min per stroke, range 13–31 min), so ≈ 1 h per stroke.
   - Stability: 0.5 ms stays stable (2 ms was unstable for long strings). Longer hanging loops swing with a longer period, so pre-settling waits grow. More floor contacts.
   - Memory ≈ 1 GB peak; fine on 16 GB if rendering never runs alongside.
   - **Full 16 mains ≈ 234 h of strokes + ≈ 40 h of per-main steps ≈ 11–12 days of continuous compute with zero failures.**
5. **Interference:** with the string plane at 1.045 m, ~3 m per side would lie on the floor. Hanging loops can swing into the robot pedestal or the TF7000 stand. The Panda's working area is far above the floor, but each loop's swing must stay clear of the hand path; this is checked by the existing clearance rules, which would stop more often.
6. **Passive storage:** a static, smooth, shallow floor box beside the head end that only the string collides with. It is a few dozen lines in a new scene file plus one settle check (~1–2 h).
   - It is realistic, since stringers let the coil lie on the floor or in a box. It is not a spool and does not cut the string.
   - It is not needed for the 3.3 m demo. It is a scene change, so it needs approval.
7. **Reuse:** yes. The string-tracking grasp, adaptive pull lines, release / retreat, pre-settling, clamp control and `validation.py` are all parametric. Not yet validated in the hanging-string chain:
   - pulling the end out at a **head** hole (M07-head);
   - the head-side carry 2H → 3H (old A17–A19, validated only in the tray scene);
   - pull-out at **3T** (M06-throat).

## 6. What is validated, feasible or untested

| | Status |
|---|---|
| M08 strung; division 1,635.4 / 1,664.6 mm; clamp B holds | **validated in physics** (`after_LC`) |
| Total lengths, tie-off holes, current-string capacity, stroke counts | **geometrically determined** (this study) |
| M07, M06, M09–M11 motions | **kinematically feasible** (earlier IK study); M07 / M06 analogues validated only in the tray scene; **need physics** in this chain |
| M05 / M04 / M12 / M13 throat insertion and pull-out (4T / 5T) | **not feasible so far** (physics tests 2026-11-01: hole-wall overlap 1.05–1.42 mm, no grasp pose at 4T) |
| 5T–6T loop over the throat arm; robot knot | **undefined**; verify on a real racket / not designed |
| 16 mains in two weeks | **not realistic**: ≈ 11–12 days of compute with zero failures, plus the unsolved 4T / 5T access |
