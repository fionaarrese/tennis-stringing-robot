# Feasibility tests before the 16-main run (2026-11-01)

Status: **tests only; the 16-main run was NOT started.** Nothing in four_mains/ was changed or overwritten.
All tests ran one at a time on one CPU core (largest process ~0.4 GB).
Settings as planned for the full run: Newton solver, noslip 10, 1 ms time step.

Files (all in this folder): `throat_angled_reach.py` (kinematic search), `rig.py` (physics test rig that reuses
four_mains' robot / gripper / TF7000 / string code unchanged), `test_throat.py` (tests a, b), `test_tail_pull.py`
(test c), `chain_bend_test.py` (test d), `show_frame.py` (pictures). Logs and recordings: `results/`.

Test-rig honesty note: each physics test starts from a hand-made situation (e.g. "the end is held in front of
M05-throat") instead of the whole stringing sequence before it, and the rig may hold the string end still for
1-2 s while the drawn start shape settles (switched off before the test). Everything after that is physics.

## 0. New geometry finding (explains the throat problem)

Rays cast outward along each throat-hole axis (`probe` in the session; numbers below):

| Hole | Throat arm crosses the hole axis at |
|---|---|
| M07-throat / M10 | 77 mm outside the hole |
| M06-throat / M11 | 49 mm |
| M05-throat / M12 | 24 mm |
| M04-throat / M13 | 12 mm |
| M03-throat and outward | no obstruction (those holes point outward) |

So at 4T/5T a straight string along the hole axis would pass **through the frame** a few centimetres out.
The earlier idea "hold the string 70 mm in front of M05-throat" (PLAN.md) is **physically impossible** and is
withdrawn. The string must come in at an angle, and the fingers must work in the narrow corner between the
throat bridge and the arm.

## (a) M05-throat insertion (angled) - NOT feasible within our limits

Kinematic search (`results/throat_angled_reach.json`): 7 angled hand poses can push to 8-12 mm from the hole
(string coming down 20-50 deg from above and/or turned 20 deg sideways). But in these poses a finger is
**less than 1 mm from the frame**: the hand fits only if the fingers open no more than 0.2 mm beside the string.

Physics (robot pushes in short strokes, aiming the end at the hole before each push, as step B9):

| Approach | Result |
|---|---|
| 35 deg from above | end aimed to 0.05 mm, but push 1 pressed the string **1.05-1.42 mm** into the hole wall (limit 0.625 mm); in one run the hand also touched the racket |
| 50 deg from above | could not be set up cleanly (string not between the fingertips) |
| flat, 20 deg sideways | finger pinched the string against the frame (contact force spike ~300 kN) |

Cause: entering at an angle, the string must bend inside the 12.7 mm hole channel; our rigid 5 mm string
pieces wedge against the hole wall instead of bending smoothly (a real string bends through the grommet).

## (b) M04-throat pull-out - NOT feasible

- Grasping the end outside the hole: **no hand pose at all** (35 poses x 5, 7, 9 mm out): the 12 mm gap
  between hole and arm is narrower than the fingers need.
- Pushing the end far out from inside (to grasp it wherever the arm deflects it): the string jammed at the
  inner end of the hole (drilled 6 deg to the main), **1.13-1.15 mm overlap**, then buckled inside the racket
  (50 deg kink, 15 mm slip in the fingers); the end never came out. Pushing along the hole axis instead of the
  main line gave the same result.

## (c) Long spare string ("tail") - the spare cannot be left lying on the table

Set-up: string through M06, end 30 mm out of M06-throat; 1.6 m spare in a zig-zag on the head tray; the far
end fixed at M07-head (stand-in for "M07 is clamped"). 2.7 m string, 541 pieces.

| Finding | Value |
|---|---|
| The released end slides back into the racket (spare uncoils) | **84 mm in 1 s** (normal tray: 1 piece in 18 touches it) |
| ... with every piece touching the tray (slower model) | still **50 mm in 1 s** |
| Pull force needed to draw spare through M06 (first cycle) | < 1 N |
| Grasp + pull at 50 mm/s, straight up at 35 deg (first try) | lost the grip (string pressed 2.3 mm into the hole wall) |
| Computing time, 2.7 m string, robot test | 4.5 s per simulated second |

Why: polyester string is stiff. A 17 mm U-turn springs open with about 1.5 N; the spare string's own weight
gives at most ~0.01 N of friction on a table. A real stringer has the same problem and keeps hold of the coil.
So the spare must always be held: by the robot, by a TF7000 clamp while the robot regrasps, or by a passive
guide on the table (like the milestone-2 feeder tube). The hand-over-hand pulling itself (force < 1 N) is easy;
it must use step A8's motion (flat along the hole first, 20 mm/s), not a fast upward pull.

## (d) Faster string model (sub-chains of 5 pieces instead of 10) - NOT equivalent, keep 10

| | chain 10 (current) | chain 5 (2x faster on long strings) |
|---|---|---|
| Cantilever sag vs beam theory | 1.02 | 0.985 (same overall stiffness) |
| Loop tightening: loop length when the pull reaches 1 N | **55 mm** | **70 mm** |
| Pull force at a 100 mm loop | 0.56 N | 0.80 N |
| Deepest overlap | 0.18 mm | 0.14 mm |

Chain 5 is as stiff as chain 10 over long spans but 25-40 % stiffer in tight bends, so loops end 15 mm looser
under the same rule. It changes the behaviour that matters most (loops at the frame) -> rejected.
(The "compensated" variants were ~15 % too soft over long spans: also rejected.)
