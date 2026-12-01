# Figure and screenshot captions (research progress, November 2026)

All images are rendered from recorded MuJoCo 3.15 states (0.5 ms timestep) or plotted from logged signals. Nothing is
re-simulated or interpolated.

## Figures

**Figure 1 — Fingertip contact: original vs. Setting A** (`fig1_contact_comparison.png`).
(a, b) Same saved start state and grasp, hand stationary. With the original contact (time constant 2 ms, damping
ratio 1.0), the string oscillates ±0.13 mm in the V-groove at about 250 Hz, and the normal force per finger swings
between about 12 and 90 N. With Setting A (damping ratio 2.0, time constant unchanged), the string stays put and the
force is constant at about 39 N.
(c) Full L4 stroke from the same checkpoint: the original contact slipped 1.37 mm and stopped the run at 55 mm fed;
Setting A fed 152.9 mm with 0.01 mm slip.
(d) Over the 3 s hold: peak-to-peak vibration fell from 0.281 to 0.0001 mm, slip from 0.447 to 0.011 mm, and mean
solver iterations from 15.5 to 11.7.

**Figure 2 — Feeding progress and loop growth** (`fig2_loop_growth.png`).
(a) String fed through M08 and the external loop's length after each validated ~150 mm stroke: 765.8 mm of the
required 965 mm after five strokes, with the loop growing from 276 to 1,041 mm. The hatched bars show L6 attempt 3,
whose stroke fed 152.4 mm but whose release was not validated. (A later rerun with a 15 mm release passed L6:
152.1 mm, 917.9 mm in total; see screenshot 9.)
(b, c) Loop shape (M07-throat to M08-throat) after each stroke, in the M08-throat frame (side and top views). After
stroke 5 the loop stands upright in the vertical plane of the hole axis.

**Figure 3 — L6 attempt 3: sideways pull and release contact** (`fig3_L6_sideways_release.png`).
(a, b) Candidate pull lines at the accepted settling check, with their clearance from the moving loop's swept range
(10 mm required). The planner tries them in order: all ten lines along the hole axis (0° heading) and the first
sideways lines are rejected, and +20°/rise 30° (11.2 mm) is chosen.
(c) After the wide release (5.6 mm per finger), the released grip point recoils into the open finger slot and drifts
4.5 mm sideways onto the right finger's inner face. The contact (5.09 N, limit 1 N) stopped the run. The dashed line
shows the 15 mm opening. It was proposed after this attempt and validated in the later rerun (screenshot 9).
(d) The gap to the right finger closes 1.05 s after the release command.

## Screenshots (2560×1440)
1. `screenshot_1_overview_clamps_routing.png` — Setup and routing at the start of step L: end A runs through M08, its
   tip is held at M07 by clamp A (orange), clamp B (green) waits open under M08, end B is free, and the string hangs
   naturally.
2. `screenshot_2_push_through_M08_head.png` — A2: the Panda pushes end A's tip through M08-head.
3. `screenshot_3_carry_around_frame.png` — A9: the tip is carried up and around the frame to M07-throat.
4. `screenshot_4_loop_after_stroke_5.png` — After the fifth validated stroke: 765.8 mm fed, loop 1,041 mm.
5. `screenshot_5_string_tracking_grasp.png` — String-tracking grasp: finger grooves (white) aligned with the measured
   string direction (green).
6. `screenshot_6_contact_comparison.png` — Grip chatter with the original contact vs. a stable grip with Setting A.
   This comes from an isolated diagnostic test, not the main run.
7. `screenshot_7_L6_sideways_pull.png` — L6 attempt 3: rejected straight pull lines and the chosen sideways line.
   This is a separate run; the step did not pass.
8. `screenshot_8_L6_release_contact.png` — L6 attempt 3: the released string contacts the right finger, which
   triggers the safety stop.
9. `screenshot_9_L6_wide_release_pass.png` — L6 rerun from `after_L5` with the fingers opened 15 mm each. The released
   string recoils into the wider slot without touching the fingers (0.0 N). L6 passed, and the checkpoint `after_L6`
   was saved.
10. `screenshot_10_L7_settling_stop.png` — L7, same run: the 1.19 m loop is still swinging after the 10 s settling
    window (5.43 mm/s near the grasp point, limit 5 mm/s). The red circle marks where the loop slides on the racket
    frame at t 496.3 s and re-excites the swing. The run stopped and no limit was breached.
11. `screenshot_11_status_and_options.png` — Current status (917.9 of 965 mm fed) and options for settling the loop
    before L7. The options have not been simulated.

## String division (second video, `string_division_complete.mp4`)
1. `division_screenshot_1_final_stroke.png` — L7, the final 46.5 mm stroke after pre-settling. The fingers follow the
   string (≤ 2.6°), and the division point (green) arrives at M08-head.
2. `division_screenshot_2_clamp_B_closed.png` — LC: clamp B, centred on the string by a pre-checked 4.38 mm shift,
   closes on M08 (27.9 N) while the Panda still holds the string.
3. `division_screenshot_3_division_held.png` — LC: after the Panda lets go, clamp B alone holds the division (0.00 mm
   in 3 s). Side A is 1,635.4 mm and side B is 1,664.6 mm.
4. `division_screenshot_4_result.png` — Result card: the division's lengths, clamp forces and safety margins.
