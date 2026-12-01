# Stage 2, test A: finer string pieces (2.5 mm) vs the current 5 mm string at the A10 insertion

Script: `loop_test.py` (start shape from `extract_a9_shape.py`). Results: `results/loop_test_seg*.json` (+ recordings, consoles).

## Set-up (identical for all runs)
- Start: run 10's real string shape just before A10 (`six_mains/checkpoints/run10_grip41_pull110/after_A9.pkl`, read only).
  - 255 mm of string from 60 mm inside M08 (held fixed there), out of M08-throat, around the outside loop, back to the hand.
  - Gripped 41 mm behind the tip; the tip 6 mm in front of M07-throat; clamp A waits open inside M07.
- Same material: bending stiffness E·I, weight per metre, radius, friction, contact settings. Only the piece length differs.
- Same A10 method and limits as the six-main run: 0.625 mm string–frame overlap limit; grip-jam check (300 N, or a finger past closed).
- Steps:
  - T1: grasp;
  - T2: hold still for 7 s, as long as a clamp move;
  - T3: push 1;
  - T4: release and watch for 2 s;
  - T5: slide back 15 mm (open), centre the fingers, regrasp, push again.

## Results

| | 5 mm, 1 ms step | 2.5 mm, 1 ms step | 2.5 mm, 0.5 ms step |
|---|---|---|---|
| Grasp | ok (37–41 N) | **jams at once** (80 kN, fingers −0.24 mm) | ok (38–40 N) |
| Hold 7 s: slip in grip | 0.001 mm | (jammed) | 0.007 mm |
| Push 1: tip inside the hole | 36.9 mm, 0.04 mm overlap | – | 36.8 mm, 0.02 mm overlap |
| Release: string moves off the pad centre | 1.14 mm | – | 1.17 mm |
| Release: end pushed back out of M07 in 2 s | **20.3 mm** | – | **10.2 mm** |
| Release: loop rises to (above string bed) | +4.1 mm | – | +2.8 mm |
| Slide back with open fingers | string dragged out of the hole | – | string dragged out of the hole |
| Push 2 | regrasp missed the string; 2.19 mm overlap | – | loop buckled up 28 mm; **1.70 mm overlap** |
| Wall time per simulated second | ≈1.7 s | ≈20 s (jam) | 7.4 s |

## What this means
1. **The finer string does not solve A10.** It roughly halves the spring-back:
   - the end is pushed back 10 mm instead of 20 mm;
   - the loop rises 2.8 mm instead of 4.1 mm.

   The failure sequence is the same in both models:
   - after the release, nothing holds the inserted string, and the bent loop's stored spring energy pushes the end back out;
   - the open fingers, sliding back, drag the string along with them;
   - the next push re-buckles the loop into the hole edge.
2. **The 2.5 mm string needs a 0.5 ms time step.** At 1 ms the grip jams immediately, before any motion. That is a numerical artefact, the same "grip crush" seen earlier. At 0.5 ms the grip is clean, but this test runs about 4× slower.
3. **With a fresh, centred grasp, the current fingertips hold the string well.** Slip stayed below 0.01 mm over 7 s in both models. The grip loss in `test_clamp_m08` started from the run-10 state, where the string had already been carried around the frame.
4. **Correction (from the run-10 recording).** In this rig, clamp A stays open when the robot lets go. In the six-main A10, every release first closes clamp A, and after push 1 the clamp did squeeze the string (jaws pressing about 0.12 mm into it on both sides).
   - The end therefore moved back only about 1 mm in the real run, against 10–20 mm in this rig.
   - The rig's larger spring-back comes from the open clamp, not from M08 being held fixed.
   - In both cases the outside string between the frame and the hand still springs up when released. That is what spoiled the second, outside regrasp in run 10.

   Next test: `six_mains/test_clamp_m07.py`. After push 1, the clamp holds the string and the robot regrasps it **inside**, beyond the jaws, instead of outside.

# Stage 2, test B (2026-11-03): solid face blocks in the fingertip collision model

Change (`main_string/slim_gripper.py`, `SOLID_PADS`):
- The pad blocks and the face above the pad now reach from the gripping face back to the rear of the 2 mm steel tip.
  - Before, they were only 0.4 mm thick, less than the string radius, so a string pressed in more than 0.2 mm was pushed out through the back of the block.
- The outer shape, grooves, mass, friction and grip force are unchanged.
- `SLIM_PADS=thin` reproduces the old model: the regenerated thin-pad `test_clamp_m07` matched the original in all 252 samples.

New validation:
- **Overlap limit over the whole step.** The 0.625 mm string-frame limit is now checked over every whole step (`six_run.check_step_overlap`, `rig.Rig.step`).
- **Grip-crush check bug found and fixed.** `SixRun` defined `step` twice, and the second definition silently replaced the first. So the grip-crush check (300 N, or a finger past closed) **never ran before 2026-11-03**. Both checks now run after every step.

| | thin pads (original) | solid pads |
|---|---|---|
| loop_test 5 mm: grasp / 7 s hold slip | ok / 0.001 mm | ok / 0.000 mm |
| push 1 | 36.9 mm in, 0.04 mm overlap | 36.9 mm in, 0.04 mm overlap |
| release: end pushed back (no clamp in the rig) | 20.3 mm | 4.5 mm |
| release: loop rises to | +4.1 mm | +2.8 mm |
| regrasp | fails: the open hand, sliding back 15 mm while touching the string, drags it out of the hole | same |
| clamp-M07 A10a (one push) | ok, end 10.3 mm beyond the jaws | ok, end 10.6 mm beyond the jaws |
| clamp-M07 A11: grip jam when the clamp starts closing | 76-92 kN, fingers -0.25 mm | 25 kN, right finger -0.19 mm |
| A11 string-frame overlap | 3.9 mm | 2.2 mm (+1 finger-racket touch) |
| A12 space beyond the jaws | -10.9 mm (string dragged out) | 6.7 mm (needs 9.0) |

What remains: the groove model.
- The groove is a square slot 0.8 mm wide, a stand-in for the approved V-groove. The string is 1.25 mm thick, so it normally rests on the two slot edges.
- In the solid-pad jam, the string slips down into the slot: its centre sits 0.08–0.38 mm deep in the finger frame.
- There, the two slot walls press straight at each other (±z, 0.22 mm overlap each), and nothing pushes the string back out.
  - The box behind the groove pushes the string along its own length (normal ±x), not outward.
- A V-groove's sloped sides always have an outward component, so a real string cannot jam like this.
- The A12 failure (too little string beyond the jaws) is a consequence of the jam: the string came along when the jammed fingers opened.

Diagnostic: scratchpad `jam_solid.py` (contacts from the solid-pad recording at t = 119.84–119.95 s).

# Stage 2, test C (2026-11-04): the approved 90-degree V-groove (`SLIM_PADS=vgroove`, now the default)

Model (`main_string/slim_gripper.py`):
- The solid square blocks stay. Inside each square slot, tilted boxes form the two 45-degree sides of the V (`_v_fill`).
- Checked: all fill-box corners lie inside the real V-grooved tip. The finger mass is unchanged (20.1 g).
- The string rests exactly as before (centre 0.48 mm in front of the face).
- In a static probe, pressing the string into the slot gives 42–66 % outward push, against 20–35 % for the square slot.
- **Rejected first attempt:** convex-mesh pad blocks.
  - MuJoCo's mesh collision gave inconsistent contact directions at the groove edge: one side pushed straight out, the other along the slope.
  - The string walked out of the groove during the 7 s hold: 5.2 mm slip, fingers past closed, 320 N.
  - Results kept as `loop_test_seg5mm_vgroove_MESH_attempt*`.

| | thin | solid | V-groove |
|---|---|---|---|
| loop_test grasp / hold slip / push 1 | ok / 0.001 / 36.9 mm | ok / 0.000 / 36.9 mm | ok / 0.000 / 36.9 mm |
| loop_test release: end pushed back (no clamp) | 20.3 mm | 4.5 mm | 7.1 mm |
| clamp-M07 A10a | ok | ok | ok |
| **A11** (clamp closes, robot lets go) | jam 76–92 kN, overlap 3.9 mm | jam 25 kN, overlap 2.2 mm | **clean**: no jam, clamp 28.3 N, end moved back 0.0 mm, overlap 0.43 mm, no robot contacts |
| A12 space beyond the jaws (needs 9.0 mm) | −10.9 mm | 6.7 mm | **9.7 mm** |
| A12 regrasp | (not reached) | (not reached) | fingers close cleanly on the string (rest opening, 14–21 N), then jam 0.15 s later (16–22 kN, finger −0.03 mm, overlap 1.13 mm) |

What happened at A12 (`test_clamp_m07_vgroove_recording.npz`, t = 131.70–131.87 s):
1. **131.70 s:** the string is centred in both V-grooves; all contacts point outward.
2. **By 131.73 s:** the string has climbed about 0.35 mm out of the groove (up, along the finger), the fingers opened to 0.6 mm, and the string slid 1.9 mm along through the CLOSED clamp. The clamp squeeze dropped from 28 N to 7 N. The hand was not moving.
3. **131.77 s:** the string snaps back and is driven into the left finger with kN forces. Every finger contact still pushes outward, so the force comes from outside the groove.

The two candidate causes are not yet separated:
- **(a) Clamp and fingers fight over a stiff stub.** The fingers hold the string only 5.6 mm from the jaws. The 3 mm gap between the jaw end and the pad edge is shorter than one 5 mm string piece, so a single joint is all that lets the string bend between clamp and fingers. Any height mismatch between the groove and the clamped string must be forced, and the position-controlled arm supplies kN. A real 1.25 mm string over 3 mm is also stiff: about 70 N per 0.35 mm offset.
- **(b) The square pit where the grooves cross.** That pit still has vertical walls, and the string bridges it.

# Stage 2, test D (2026-11-04): what causes the A12 regrasp jam? Two separate diagnostics

Both start from the same saved state as test C (run 10 after A9). Limits and checks are unchanged:
0.625 mm overlap, robot contacts, grip-crush check.

**D1: V-shaped groove crossing** (`SLIM_PADS=vcross`, 5 mm pieces, 1 ms)
- Model: where the grooves cross, the steel now has the true crossed-V shape.
  - 8 triangles × 8 tilted boxes each.
  - All box corners lie inside the real steel; the crossing is complete to 0.1 mm below the true surface (the square pit left 57 % of it empty).
  - The string rests exactly as before (same 7 contacts).
- A10a ok. A11 clean: clamp 28.1 N, end moved back 0.0 mm.
- **A12 jams.** The fingers close cleanly (28.6 N, 0.5 mm opening, string centred) and hold for 0.15 s.
- Then, within one 33 ms recording frame (131.80 → 131.83 s):
  - the ARM jumps 14.7 mrad (4.6 mm at the hand) while it is commanded to stand still;
  - the string is driven through the right finger's face (centre 0.72 mm inside the steel; 47–72 kN; overlap 1.65 mm).
- Results: `six_mains/results/test_clamp_m07_vcross*`.

**D2: 2.5 mm pieces at the tip, 0.5 ms** (`six_mains/test_clamp_m07_finetip.py`, `SLIM_PADS=vgroove` = test C's pads)
- The last 55 mm of end A are 22 pieces of 2.5 mm; the rest of the string is unchanged; the time step is 0.5 ms.
- Same material: each joint's spring is E·I / piece length, so the bending stiffness is unchanged.
- The saved state was converted exactly: pieces moved < 0.001 mm, velocities unchanged.
- **A12 passes.**
  - Fingers 0.48 mm (rest opening), 39 N per finger, end 5.1 mm ahead of the fingers.
  - Over every physics step after the grasp: finger force ≤ 21.6 N, hand drift 0.028 mm, overlap 0.11 mm.
  - The clamp then opens and the robot holds the string alone.
- **A13 also passes:** pulled 297 mm along M07, 0 regrasps, 0.022 mm slip, overlap 0.19 mm, no robot contacts.
  - One flagged touch: the right finger touched the string once, about 250 mm behind the grip, at t = 137.32 s.
- Wall time 61 min, against 9 min for D1.
- Results: `six_mains/results/test_clamp_m07_vgroove_finetip2.5mm_dt0.5ms*`.

**Conclusion**
- The A12 jam comes from the string discretization and time step, not from the groove crossing.
- With the square crossing, finer pieces and 0.5 ms, the regrasp works. With the true V crossing but 5 mm pieces and 1 ms, it still jams.
- In D1 the jam starts with a sudden jump of the whole arm while it is holding still. That is the mark of a numerical event in the stiff clamp → 3 mm stub → fingers chain (one 5 mm piece spanning both holds), not of a fingertip shape.
- D2 changes the piece length and the time step together, so it does not tell which of the two is responsible.

---

## Test E: timestep vs. string piece length, and the fastest reliable setup (2026-11-04)

All runs start from `checkpoints/run10_grip41_pull110/after_A9.pkl` and use V-groove pads, the TF7000 clamp, the same materials and grip force, and the same limits (0.625 mm string-frame overlap, crush check, robot contacts). One CPU thread. Scripts: `six_mains/test_clamp_m07_finetip.py` (settings `FINE_PIECES`, `DT_MS`, `DT_SCHEDULE`), with per-physics-step monitoring added to `test_clamp_m07.py`. Results are in `six_mains/results/test_clamp_m07_vgroove_*`.

| # | String | Timestep | A10a | A11 | A12 | A13 | Max overlap (A13) | Slip (A13) | Min grip (A13) | Worst force spike | Robot hits | Wall | Peak memory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C | 5 mm | 1 ms | ok | ok | **jam** | — | — | — | — | kN at A12 | none | ~390 s to A12 | — |
| E1 | 2.5 mm tip | 1 ms | ok | ok | **fail**: 84 kN, 1.43 mm | — | — | — | — | 84 kN | none | 490 s | 630 MB |
| D2 | 2.5 mm tip | 0.5 ms | ok | ok | ok | ok | 0.19 mm | 0.022 mm | 36 N | not monitored (run before the per-step monitor) | none | 3683 s | not measured |
| H | 5 mm | 0.5 ms | ok | ok | ok | ok | 0.51 mm | 0.206 mm | 0 N (brief) | 91 N | none | 3539 s | 631 MB |
| G | 5 mm | 0.5 ms, A13 at 1 ms | ok | ok | ok | **fail**: 0.70 mm for 10 ms, 10.8 kN | 0.70 mm | 0.58 mm | 0 N | 10.8 kN | none | 2047 s | 632 MB |
| M | 5 mm (start differs by round-off) | 1 ms, A12 at 0.5 ms | ok | ok, but hidden 26 kN spike | ok | ok | 0.50 mm | 0.094 mm | 36 N | 26 kN | none | 1966 s | 631 MB |
| R | 5 mm (start differs by round-off) | 1 ms | 13 kN spike | **fail**: 2.02 mm, 115 kN, finger hit racket | — | — | — | — | — | 115 kN | finger | — | — |

"Worst force spike" is the largest finger-string or jaw-string contact force on any single physics step. These spikes do not show in the end-of-step checks (they found M's 26 kN spike). D2 ran before this monitor existed, so its value is unknown; its per-millisecond grip and overlap checks were clean.

**Findings**
1. **The timestep caused the A12 jam; the piece length did not.** At 1 ms, the 2.5 mm tip still fails A12 (E1). At 0.5 ms, the original 5 mm string passes A12 and the whole of A10a–A13 (H).
2. **1 ms is unreliable for string handling.** The contact softness (timeconst 0.002 s) is exactly 2 × 1 ms, the smallest value MuJoCo allows, so the stiff clamp→stub→finger contacts have no margin. Runs whose start states differ only by round-off (~1e-16) end up clean, with a hidden 26 kN spike, or failing (C/M/R). Every string step (A10a, A11, A12, A13) failed at 1 ms in at least one run.
3. **Switching the timestep is safe in itself.** At 1→0.5 ms (start of A12) and 0.5→1 ms (start of A13), the per-step logs show no jump in force, finger opening, hand speed or solver effort. G failed 3.5 s after its switch, at the hardest moment of the pull (t ≈ 136.0 s). That is a failure of the 1 ms step itself.
4. **t ≈ 136.0 s is the critical moment of A13.** H (5 mm, 0.5 ms) also feels it: single-step finger contacts drop to ~1 N for a few steps between 136.01 and 136.11 s, overlap rises to 0.51 mm (82 % of the limit), and slip is 0.21 mm. D2 (2.5 mm tip, 0.5 ms) goes through the same moment with 36 N minimum grip, 0.19 mm overlap and 0.02 mm slip.
5. **The fine tip costs little.** D2 took 3683 s and H took 3539 s, only 4 % more. Memory is about 630 MB in every run that measured it.

**Recommendation for the six-main run:** 2.5 mm tip pieces with 0.5 ms for every step in which the robot or clamp touches the string. The 5 mm / 0.5 ms setup also passes every test, but with much less safety margin (0.51 vs 0.19 mm overlap, brief loss of one finger's grip) for a 4 % saving. Using 1 ms during robot moves that do not handle the string was not tested. The switch mechanics are shown to be safe, so this could be tried later, but each such step would need its own validation.
