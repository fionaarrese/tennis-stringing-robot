# Phase 1 plan: all 16 mains (Wilson Blade 98 16x19, Panda + slim gripper, TF7000)

Status: **plan only, waiting for approval.** Only short tests were run (benchmarks, kinematic studies,
two short physics segments from saved checkpoints). Previous results are untouched.

## 1. Stringing order (Wilson instructions, `racket_v3/reference/wilson_blade98_16x19_2019.pdf`)

"Start mains at head. Mains skip 8T and 8H. Tie off mains at 5H." String for the mains: 20 ft (6.1 m).
The string is folded in the middle. End A strings the left side, end B the right side, each outward,
alternating direction. A human alternates sides (M08, M09, M07, M10, ...); we do the same, so that
each clamp move is short.

| # | End A (left) | End B (right) | Direction | Tail leaves at |
|---|---|---|---|---|
| 1 | M08 | M09 | head -> throat | throat |
| 2 | M07 | M10 | throat -> head | head |
| 3 | M06 | M11 | head -> throat | throat |
| 4 | M05 | M12 | throat -> head | head |
| 5 | M04 | M13 | head -> throat | throat |
| 6 | M03 | M14 | throat -> head | head |
| 7 | M02 | M15 | head -> throat | throat |
| 8 | M01 | M16 | throat -> head | head (then tie-off at 5H, later) |

## 2. String length

Measured on our racket model (hole to hole, outer ends):

| Item | Length |
|---|---|
| 16 mains (M08/M09 353 mm ... M01/M16 232 mm) | **5.10 m** |
| 15 loops outside the frame, tensioned (hole spacing 10.3-32.1 mm + wrap) | ~0.45 m |
| Two tails for tensioning and the tie-off at 5H | ~0.55 m |
| **Real stringing total** | **~6.1 m = Wilson's 20 ft** (a good check of the model) |
| 15 loops untensioned, as snug as the robot gets them (measured 87 mm for a 10.7 mm spacing) | ~1.0-1.4 m |
| **Simulation total (untensioned loops + 0.4 m tails for future tensioning)** | **7.2 m** (1440 pieces of 5 mm) |

## 3. How the two string ends are used (a change from the four-main run)

In the four-main run the spare string lay in the middle (the "head link") and every pull drew string
from there through all mains already installed. That only worked because nothing held those mains, and
it is why the loops could creep open. For 16 mains it cannot work:
- the loops stay snug only if the previous main is clamped (as on a real machine), and then no string
  can come through it;
- drawing string through 7 loops multiplies friction (capstan effect, about x2.6 per loop at friction 0.3).

So, like a human stringer: **the spare string trails behind each free end, and after each insertion the
robot pulls the whole remaining tail through the new main** (hand over hand). The loop is tightened at
the end of that pull (milestone-2 force-limited draw), then the TF7000 clamp moves onto the new main.
Total tail pulled through holes: about 15 m per side.

## 4. Reach and approach study (kinematic: IK + collision checks; physics must confirm)

Files: `four_mains/results/reach_all16.json`, `reach_alternatives.json`, `results/approach_study.json`.
Obstacles: racket, TF7000 (clamps lowered), tray, installed mains and loops.

| Mains | Status | Solution |
|---|---|---|
| M08, M09, M07, M10, M06, M11 | all motions OK | as the four-main run |
| M03, M14, M02, M15, M13 (push out) | blocked at 4 mm before the hole | stop the fingers 6 mm before the hole |
| M01, M16 (push out) | blocked at 4 mm | stop 8 mm before the hole |
| M01 (pull out at the head) | blocked | hand rolled 30 deg about the string |
| M05, M12 (insert at the throat) and the carry from M06/M11 | blocked | hand 70 mm in front of the hole (64 mm string stub): **unproven in physics** |
| M04, M13 (pull out at the throat) | blocked at every turntable angle, hand roll and distance up to 40 mm | **no solution yet**: push the tip ~70 mm out from inside and grasp it there (to be tested) |

Why: outside the throat holes of mains 4 and 5 on each side (4T, 5T), the throat arm of the frame is
within 4 mm of the hole axis from 10-20 mm out to about 60 mm. Turning the turntable does not help
(it moves the robot relative to the racket, not the frame relative to the hole). This is a real
access problem; human stringers solve it with pliers or an awl.

## 5. Simulation speed and memory (measured)

Physics only (`bench_long_string.py`, `profile` tests; 1 ms time step):

| String | Setting | Computing time per simulated second | RAM (process) |
|---|---|---|---|
| 2.4 m (480 pieces) | Newton (current) | 2.8-3.3 s | 0.30 GB |
| 6.8 m (1360 pieces) | Newton | 13.6-17 s | 0.33 GB |
| 6.8 m | Newton + noslip | 15.3 s | 0.33 GB |
| 6.8 m | 2 ms time step | unstable | - |
| 6.8 m | MuJoCo sleep | 13.8 s (no gain: the string is one connected island) | - |
| 6.8 m | PGS solver | 7.2 s, **rejected** (see below) | - |
| 6.8 m | sub-chains of 5 pieces (now 10) | 8.7 s (changes the bending model: needs a bend test) | - |

84% of the time is the constraint solver. The robot run adds about 7 s per simulated second (planning,
contact and penetration checks in Python): measured 10.5 s per simulated second for the 2.4 m run with noslip.

Physics checks from saved states (continuing after A14/A16):

| Test | Result |
|---|---|
| noslip on, A15-A16 | loop 87 mm, **0 mm growth** after release (before: +50 mm, later 263 mm) |
| noslip + B4 grip 12 mm beyond clamp B's jaws (was 5.5 mm), Newton, B4-C-B5 | **all OK**, grip 30/30 N, slip in M09 pull 0.003 mm (before 0.02 mm), deepest overlap 0.67 mm (step C) |
| same with PGS | overlaps 1.5 mm, wrong grasp point, B5 lost the string: **PGS rejected** |

Estimate for the 16-main run with a 7.2 m string:
- RAM: ~0.4 GB model + planner, plus up to ~0.2 GB of video frames per main (saved to disk at each
  checkpoint): **peak ~1 GB**. Disk: ~1.5 GB of recording at 15 frames/s.
- Speed: ~25 s of computing per simulated second (Newton + noslip + run overhead); ~15 s if sub-chains of 5
  pieces pass a bend test.
- Simulated time: ~150 s per main (four-main run) x 16 + ~2000 s of hand-over-hand tail pulling
  = ~4400 s.
- **Runtime: ~30 h on one core (~18 h with the shorter sub-chains), plus re-runs of failed steps from the
  last checkpoint.** Realistically 2-3 days.

## 6. Proposed optimizations

1. Keep Newton + noslip (10 iterations). PGS and a 2 ms time step were tested and rejected; sleep gives nothing.
2. Test sub-chains of 5 pieces (2x faster) against the bend tests of milestone 2; use only if equal.
3. Cut the Python overhead per step (vectorized contact/penetration checks, fewer checks while the
   string lies still).
4. Record video at 15 frames/s; write frames to disk at every checkpoint; render the video by streaming.
5. Plan every robot motion first (IK + collisions, as now); for each main run a kinematic dry run before physics.
6. A checkpoint after every step and a "validated" checkpoint after every main; resume from the last one.
7. Faster pulls (50 mm/s) for the tail far from the frame; slow (5 mm/s) near holes and clamps (validated).

Not possible without breaking the rules: a lumped or coarser "unused" string. With pull-through
stringing every part of the string except the middle passes through the holes and around the frame,
so all of it needs the fine 5 mm pieces. A spool or a separate string would cut the string.

## 7. Main risks and limitations

1. **M04/M05/M12/M13 at the throat**: no proven way for the slim gripper to insert or pull out next to
   the throat arms. Up to 8 mains (4T and 5T holes, both sides) depend on a new technique that must
   be tested first.
2. **Tail handling**: a 3.6 m tail must be pulled through each main. At the throat there is no table
   (racket handle, TF7000 throat support, robot base), so a tail leaving at the throat hangs down
   unless the robot lays it around the frame toward the head table. This new motion must be designed and tested.
3. **Clamps**: both TF7000 clamp bases share one rail and cannot pass each other; each main needs a
   clamp move under the installed strings (four-main lift method). Not yet checked for the outer mains.
4. **Runtime**: tens of hours on one core, with long re-runs after a failure.
5. Unchanged limitations: no tension (loops ~60-90 mm instead of ~25 mm), ideal string sensing,
   estimated friction values, rigid 5 mm pieces.

## 8. Proposed order of work

1. Short feasibility tests in physics (minutes to an hour each), from existing checkpoints where possible:
   (a) 70 mm-stub insertion at M05-throat; (b) push-out then far grasp at M04-throat; (c) tail
   pull-through and tail laying; (d) bend test with 5-piece sub-chains.
2. New scene (7.2 m string, larger table, zig-zag start), settle, and a dry run of the full plan
   (kinematics + clamp moves).
3. Full physics run main by main (M08/M09 first), validated checkpoint after each main.
4. Results table, screenshots, 30-45 s video, README.
