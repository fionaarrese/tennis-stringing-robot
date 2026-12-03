# Limitations and future work

## Simulation and modelling
- All results are MuJoCo simulation; there is no hardware validation.
- The racket (Wilson Blade 98 16×19 geometry) and the TF7000 are project-made reconstructions from public information, not
  manufacturer CAD.
- The string inertia is scaled for numerical stability (free motion about 14× slower than reality). Contact parameters are
  tuned in simulation.
- The grommet dimensions, frame-edge rounding and the plastic bending moment (M_p = 0.0358 N·m) are estimates, not
  measured properties.

## Four-main stringing
- Four mains are threaded (M08, M07, M06, M09). **M07 is partially seated** (71.7 mm residual loop).
- **End-B preparation was assisted** (virtual hand, ≤ 0.3 N on five pieces).
- **No string is tensioned**; final tensioning has not been modelled or validated.
- M05 (end springback at the throat) and M10 (loop routing round the throat arm) are unresolved. The remaining mains and all
  cross strings are not done.

## Bimanual overhand knot (selected experiment `kbg_c3`)
- The open loop and the open grippers at the start are **placed by hand** (assisted initialization).
- The knot was tightened only to ≈30 mm overall extent, with its centre ≈51 mm from the hole. It is not a compact, closed
  knot seated against the grommet.
- The actual pull at the "6 N" step was 2.14 N (Panda 1) and 0.63 N (Panda 2). The commanded steps were displacement-limited
  moves with a force cap, not closed-loop force control.
- **Release of both robots, post-release stability and holding load were not validated.** Opening Panda 2 first made the held
  loop strand press its open fingers at 1.83 N (above the 1.5 N experimental limit).
- The open-gripper-on-string limit was raised from 1 N to 1.5 N for these stages, in an isolated experimental setting with
  documented restrictions (see methodology §4).
- This is a simple overhand stopper on one main, not a validated professional tennis tie-off (half hitch / Parnell) and not
  part of a fully strung racket.
- Follow-up tests after this experiment (kept in the external research archive) indicate that the knot's remaining opening is
  limited by the string model's bending stiffness at the authorised forces. A string-only diagnostic with up to 10 N on the
  free end kept a loop opening of about 12 mm. A compact knot would need higher tightening forces or different material
  parameters, both of which require validation.

## Future work
1. Knot: a validated release sequence (free-end placement, release order, wrist orientation), tightening under closed-loop
   force control, seating against the grommet, holding-load tests, then the standard half hitch / Parnell tie-off.
2. Remaining mains: M05 (clamp-jaw reach for a partly inserted end), M10 routing, outer mains.
3. Cross-string weaving (only geometric and planner studies exist; see `docs/media/23_future_work_cross_string_geometry_concept.png`).
4. String tensioning: tension-head model and a tension-and-clamp sequence.
5. Measured string, grommet and contact properties; real-time string inertia; hardware experiments.
