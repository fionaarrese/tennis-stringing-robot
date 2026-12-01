# M06 planner feasibility (2026-11-23)

Planner only. The study started from `checkpoints/nhf_takeup/after_M07_partially_seated.pkl`.

The full write-up is in `results/HANGING_START_RESULTS.md`, section "M06 planner feasibility". In short:

- **Steps that pass:**
  - G1, grasping end A beyond clamp A's jaws.
  - G2, opening clamp A and pulling across M06.
  - G3, pushing the end out of M06-throat.
  - G6, moving clamp A to M05-throat at 20 mm.
- **G4 is blocked.** The robot cannot grasp the end outside M06-throat: the residual M08–M07 loop comes within 3.8 mm of the exit axis, and the throat arm sits 48.7 mm out.
- **G5 is blocked** for the entry into M05-throat:
  - along the axis, by the throat arm 23.3 mm out;
  - turned in-plane, by the old loop.
  - Only entries 30° above the plane are clear, and that is not a validated insertion.
- **What-if:** with the residual loop turned 60° down or 90° up out of the string plane, G4 and the turned G5 entries clear the 10 mm margin.

## Natural-loop study (2026-11-24)
Scripts: `natural_loop_study.py` and `hole_channel.py`. Full write-up: `results/HANGING_START_RESULTS.md`, "M06 with the residual loop in its natural position".
- G4 best: planner gap 3.7 mm (5.2 mm real clearance) at 35 mm out. Nothing is free of solids at 40 mm or more.
- M05 entry toward the centre: 8.7 / 7.9 / 7.2 / 6.2 mm planner gap at 8 / 10 / 12 / 15°.
- The M05-throat channel is 4 × 4 × 12.7 mm, so the straight-pass angle is 12.2°.
- The `M05_channel` block of the JSON is wrong (it hit the visual mesh and mixed units). Use `hole_channel.txt`.

## External clamp-A handoff at M05-throat (2026-11-24, planner only)
Script: `clamp_ext_plan.py`. Output: `clamp_ext_plan.json`, `console_clamp_ext.txt`. Start: `m06_long/after_G5a`.

**Not feasible.** Outside M05-throat the open space is a narrow wedge. It lies between:
- the frame pieces around the hole (`racket_col_throat_0316`, `0320`, `0324`);
- the throat arm, whose pieces (`racket_col_throat_0297` to `0309`) run diagonally from 10 to 28 mm in front of the hole and are the full frame depth (±10.3 mm).

**Clamp A against the racket.** The jaws were placed on the 8° entry line 3–30 mm out, swivel −8°, string plane. Rail, cross and swivel are all within range. Racket clearance (negative = the clamp overlaps the racket):

| jaw centre out of the hole (mm) | 3 | 6 | 8 | 10 | 12 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|---|---|
| racket clearance (mm) | −4.3 | −1.7 | −0.4 | **+0.6** | −0.2 | −1.1 | −2.5 | −3.5 | −4.3 |

The clamp head (12.4 × 8 mm), its tower (5 mm radius) and the open jaws (12.3 mm across) do not fit between the frame and the arm. Nowhere is the clearance the 3 mm used for clamp spots.

The clamp's lift only lowers it; it cannot raise the jaws above the string plane, which is where the string crosses the throat arm. Clamp B is more than 100 mm away; the TF7000 supports are at least 40 mm away.

**The Panda alongside clamp A.** The Panda's poses along the 8° line are free of solids only for a pad 6–18 mm out. At the one spot that clears the racket (jaws 10 mm out), the open fingers can never pass the clamp, so no release-and-regrasp cycle exists. The spots that would allow 4–12 mm cycles (jaws 3–5 or 25–30 mm out) are 2.7–4.3 mm inside the racket.

## M05 single-stroke insertion: alternative gripper poses (2026-11-25, planner only)
Scripts: `single_stroke_plan.py` (search), `single_stroke_check.py` (best candidates at 1 mm steps, with clearances), `straight_span_check.py` (free string vs racket). Output: the `*_m06_long.json` files and the `console_single_stroke*.txt` / `console_straight_span.txt` consoles. Start: `m06_long/after_G5a`.

**Not feasible with the existing hand.** The deepest continuous push is **14 mm**; 38.7 mm is needed.

**What was searched.** 162 path families × 12 wrist rolls (0–330°), about 94,000 IK poses checked against the full Panda geometry:
- 32 straight entry lines inside the channel's aim cone (aim band ≥ 0.5 mm, angle 10° or less);
- 130 curved paths of constant radius (60, 100 and 160 mm) bending in eight directions around the entry line, with the hand turning continuously to stay tangent;
- pad positions 4–100 mm out of the entry, so any grasp lead from 10 to 94 mm.

For each pose: one continuous IK chain, the full Panda against solids, at least 3.5 mm planner from the residual loop and at least 10 mm from all other string. The follow-up also checks the free string itself (real radius 0.625 mm) against the racket.

**The geometric facts:**
- **Robot near the frame.** Below a pad position of 6 mm out, the fingers always hit the frame wall around the hole (133 of 162 families). One push therefore needs a lead of at least 38.7 + 6 = 44.7 mm.
- **Straight lines.** Toward the centre, the Panda's far finger hits the throat arm once the pad is more than 22–26 mm out. That is 14 mm of insertion at −10° (lead 20 mm, pad 26 → 6 mm). Away from the centre, the robot fits with the pad beyond the arm (44–100 mm out), but the string itself then passes through the arm (−1.7 to −1.8 mm).
- **The free string is the hard limit.** Every straight line from M05-throat in the entry cone meets the throat arm (`racket_col_throat_0289`–`0305`) within 17–40 mm:

  | yaw (°, − = toward centre) | −10 | −8 | −6 | −4 | −2 | 0 | +4 | +8 | +10 |
  |---|---|---|---|---|---|---|---|---|---|
  | longest straight free span (mm) | 40 | 33 | 30 | 27 | 25 | 23 | 20 | 18 | 17 |

  Pitch does not change these spans: the arm is the full frame depth. Before the tip reaches the channel, the string held by the fingers is a straight cantilever. So the lead plus the 6 mm pre-gap would have to be at least 50.7 mm, longer than the 40 mm maximum.
- **Curved paths (toward the centre, R = 100–160 mm, lead 46 mm).** These clear everything in the planner:
  - Panda to the racket: 1.2–2.6 mm;
  - Panda to the residual loop: 3.9–6.4 mm planner;
  - Panda to other string: 20 mm or more;
  - free string to the residual loop: 5.8–8.2 mm real;
  - Panda to the TF7000: 15 mm or more; to clamps A and B: more than 100 mm;
  - joint steps: 0.012 rad or less;
  - buckling load: 3.6 N at the start.

  These paths are not physically realisable. An unguided cantilever cannot hold an 18–30° bend; the string would go straight and miss the hole. A curve can only form once the channel guides the tip about 12.7 mm in. By then the pad would still have to be on the straight line 33–52 mm out, where the far finger hits the throat arm.
- **Current lead (12.3 mm).** Without regrasping, about 6 mm is the most a single push can insert.

**Conclusion.**
- No pose, grasp lead, approach or reorienting trajectory achieves 38.7 mm in one push. The limits are:
  - the frame wall, which sets a lead of at least 44.7 mm;
  - the throat arm, which allows a straight string of at most 40 mm and keeps the Panda's pad within 26 mm.
- Fingertip extensions don't help. With the 40 mm string limit the pad would have to end 5–19 mm inside the 4 mm hole.
- A different sequence without letting go of the tip needs a guide that holds the end in the hole between strokes. The passive one-way retainer at M05-throat is still the simplest reliable option: it makes the validated 5–14 mm strokes plus regrasps safe.

## M05 insertion with a longer grasp and existing-surface guidance (2026-11-25, planner only)
Script: `diagnostics/m06_feasibility/guide_surface_check.py`. Output: `guide_surface_check_m06_long.json`, `console_guide_surface.txt`. Start: `m06_long/after_G5a`.

**Not feasible: no existing surface can guide the string into M05-throat.**
- **Mechanics.** The part of a pushed string beyond its last support travels straight. A surface it touches can only steer the tip along that surface. A compressed string pressed on a convex edge bows away from it; it can be guided only by a surface on the outside of the bend that it slides along. A guide therefore has to run alongside an entry line inside the channel's 12.2° cone, within about 1 mm, and lead into the mouth.
- **Measured.** 79 entry lines in the cone, in plane and out of plane, were checked against every racket and TF7000 solid, using the real string radius of 0.625 mm:
  - Every line is blocked head-on by the throat arm (`racket_col_throat_0287`–`0307`) 17–45 mm out, at 14–40° to its surface.
  - The only solid within 1 mm alongside any line is the 1–7 mm just before that hit. It is the approach to the obstacle, not a guide.
  - Nothing runs alongside the lines between the mouth (3 mm) and the arm.
  - Out of plane, the arm is full depth (±10.3 mm), so its top and bottom faces are 10 mm from the string plane.
  - The nearest TF7000 surfaces (the throat lips and pads) are 82 mm or more from the entry and 10–13 mm below the plane.
  - A surface reached by the tip can only push it along the arm, which is away from the hole.
- **Longer grasp (30–100 mm behind the tip).** Until the channel guides the tip, the string beyond the fingers is a straight cantilever of length lead + 6 mm.
  - 38.7 mm of insertion needs a lead of at least 44.7 mm, because the fingers hit the frame wall when the grip point is less than 6 mm out. That means a straight span of at least 50.7 mm.
  - The longest unobstructed straight line is 40 mm at −10°. At −12° it is 45 mm, but the aim band there is only 0.05 mm, so it can't be used.
  - The Panda's far finger hits the arm once the grip point is more than 26 mm out on those lines.
  - Continuous insertion therefore stays at 14 mm or less (lead 20 mm) at every lead, guided or not.
- **Recommendation.** The passive one-way retainer at M05-throat, which needs new hardware and your approval.

## Clamp A in G1–G5 and gravity-assisted M05 insertion (2026-11-25, code, recordings and analysis only)
**Clamp A, as implemented.** Checked in `m06_test.py` and in the recordings `six_recording_m06long.npz` and `_m06g5.npz` (t = 1024.6 to 1180.9 s).
- **It never moves in G1–G5b.** Rail 0.0929, cross −0.0261, lift 0 and swivel 0 stay constant. It sits on M06, 67.5 mm inside M06-head, where N4 put it. Only the jaws open and close (0 ↔ 1.7 mm).
- **Jaw timeline:**
  - G1: opens after the Panda takes the end.
  - G2: open.
  - G3: closes on M06 for the release.
  - G4a: opens for the draw, then closes.
  - G4b: stays closed during the slide-back releases.
  - G4c/G4d: opens for the long draw, then closes.
  - G5a and G5b: closed on M06 the whole time, the anchor for the G5b releases.
  - G6 is the first step that moves it, after the insertion.
- **It doesn't restrict the Panda.** During G5 it is more than 100 mm from the robot (`single_stroke_check`).
- **Difference from the intended workflow.** It never retracts. Instead it re-closes on M06, the previous hole, at every Panda release, as the anchor for regrasps (G3, G4b, G5b). The same pattern was used in the validated N3 ("clamp A holds M07 at every regrasp").
  - Threading an end through a hole always needs a regrasp, since the fingers can't follow the end through. A literal "never release until clamp A closes on the new hole" is therefore impossible.
  - The correction: keep clamp A as the anchor on the previous hole during the threading regrasps, and require a single continuous push for the last insertion into the next hole. That last insertion is what M05 can't provide.

**Gravity-assisted insertion: not feasible.**
- **Model parameters:**
  - Effective weight: 1.985 g/m. Each piece carries about 200× the real mass, with gravcomp 0.9975.
  - Bending stiffness: EI = 4.79e-4 N m², from 0.1917 N m/rad × 2.5 mm. Using the 5.0 mm piece spacing it would be 9.59e-4.
  - The M05-throat axis is horizontal, (0, −1, 0).
- **Passive sag of a free cantilever (lower EI, which gives the most sag):**

  | free length (mm) | tip sag (mm) | tip slope | tightest bend radius (m) |
  |---|---|---|---|
  | 30 | 0.004 | 0.01° | 55 |
  | 50 | 0.03 | 0.05° | 20 |
  | 70 | 0.12 | 0.13° | 10 |
  | 100 | 0.51 | 0.39° | 4.9 |

- **What is needed.**
  - To pass over the full-depth throat arm (±10.3 mm), the string must be at least 10.9 mm above the plane where it crosses the arm, 17–40 mm out (`straight_span_check`, `guide_surface_check`). It must still enter within about 10° of the axis.
  - A free tip aimed 10° up rises only 4.06 mm at 23 mm out and 7.06 mm at 40 mm. Gravity adds 0.0005 mm and 0.004 mm respectively.
  - That would take a bend radius of about 38 mm or less near the tip. Gravity's moment is zero at a free tip and grows with the square of the distance from it, so gravity gives radii of metres.
- **Hanging the tip from above** would need a 90° turn into the horizontal channel, while the channel accepts at most 12.2°.
- **Conclusion.** The string stays straight to within about 0.5 mm, so this is the already-rejected straight-cantilever case:
  - the longest clear straight line is 40 mm, against the 50.7 mm a 38.7 mm insertion needs;
  - the fingers hit the arm with the grip more than 26 mm out;
  - the deepest continuous insertion is still about 14 mm.

## Clamp A repositioned closer to M05-throat (2026-11-25, planner only, existing hardware)
Script: `diagnostics/m06_feasibility/clamp_inside_plan.py`. Output: `clamp_inside_plan.json`, `console_clamp_inside.txt`. Start: `m06/after_G5a`.

**Not feasible with the existing clamp.** Clamp A was placed inside the bed with its jaw centre 3–11 mm inside M05-throat's inner end, on M05's line. Swivel on the line and ±8°; jaws open and closed; real geometry of the tower, head and jaws.
- The clamp head overlaps the frame's bottom ring pieces (`racket_col_ring_0010/0011_bottom`) at jaw centres of 6 mm or less: −0.3 to −4.0 mm. At 7 mm it clears by 0.0 / +0.6 / −0.4 mm (swivel 0 / +8 / −8°). Clearance is 3.5 mm at the validated 11 mm spot.
- Clamp B is more than 100 mm away; the Panda at the stroke-end pose is 16 mm or more away.
- At 7 mm the tip must be 12.7 + 7 − 3 = 16.7 mm in just to reach the jaws, and 22.7 mm to fill them. It needs 31.7 mm with the validated "9 mm or more beyond the jaws" for the next regrasp.
- The longest continuous push is about 14 mm, which is 1.3 mm past the inner end.
- **Margins.** The 14 mm limit comes from real robot–solid contact: the fingers against the frame wall below a 6 mm pad, and the far finger against the throat arm above 26 mm. Planner margins are not the limit; the string gaps there are 7.4 mm (residual loop) and 19.6 mm (other string), against the 3.5 mm and 10 mm required. Relaxing margins locally therefore gains nothing, and no exception is proposed.
- **Next:** the passive-retainer branch (experimental model, below).

## EXPERIMENTAL (hardware-assisted, not baseline): passive one-way retainer at M05-throat (2026-11-25), NOT validated
Sandbox: `experimental/retainer_m05/` (`retainer_model.py`, `retainer_run.py`, `replay_probe.py`, `plan_check.json`).
- The baseline is untouched: the scene builder is patched only inside the sandbox process.
- Validated checkpoints are only read, and mapped into the larger experimental state.
- Saves go only to `checkpoints/exp_retainer/`, which is still empty because no step passed.
- Logs: `results/six_log_ret_try1.json`, `six_log_ret2.json`. Recordings: `six_recording_ret_try1.npz`, `six_recording_ret2.npz`. Consoles: `run_console_ret*_G5b_R1*.txt`.

**Design**, about 5 × 5 × 7.5 mm, on the frame face at the mouth, aligned with the 8° entry line:
- an anvil under the string and two side cheeks;
- a hinged pawl with a rounded edge (0.4 mm radius) resting on the string 2.5 mm out of the entry;
- the pivot 1.5 mm further out and 4.5 mm up, at 71.6°, which self-locks for friction above 0.33 (the pawl's is 0.8);
- an over-centre stop at 86°, a spring preload of about 0.1 N, and a release motor.

**Planner check (passed):**
- the base fits the frame face 0.47 mm deep, treated as the mount;
- 0.67 mm from the string, with no load at the start;
- the Panda is at least 1.5 mm from the retainer with the pad 9 mm or more out, fingers closed or open, so the stroke end becomes 9 mm instead of 7;
- clamp A at its M05 spot is 21 mm away.

**Physics.** Both tries start at `m06/after_G5a` and run the unchanged G5b guards. In both, stroke 1 reached 3.0 mm at 0.31 N with no slip.
- **Try 1** (retainer contacts as soft as the racket's, solref 0.02):
  - In the release probe the grip eased to about 0.4 N and the pawl closed only 0.07 rad at 0.8 N.
  - The string slid under it and out (3.3 mm → −6.7 mm), whipped and hit the fingers: robot on loose string 13.4 N (limit 1 N), drag 2.9 mm. The run stopped.
  - Cause: the contact was too soft to wedge.
- **Try 2** (string-like contact, solref 0.002):
  - The pawl locked, with a 20.6 N normal force.
  - About 0.3 s later it was forced open (−0.31 rad) and the end crept 3.83 mm out, to 0.8 mm outside the mouth.
  - The probe guard refused the release and the Panda kept holding; no safety limit was reached.
  - Likely cause: the tip is only 3 mm in, so the 5 mm end piece pivots about its joint under the pawl and levers it open. The first stroke cannot go deeper, because the retainer itself moves the stroke end out to a 9 mm pad.
- **Status:** not validated. The M05 handoff is not achieved. No video or replay step was made, because nothing succeeded.
