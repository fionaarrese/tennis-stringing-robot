# Draft notes (design part of the README; results are added after the run)

## 1. The Wilson Blade 98 16x19 main-string procedure

Source: Wilson's own stringing instructions, `racket_v3/reference/wilson_blade98_16x19_2019.pdf`:
"16 Mains x 19 Crosses. One 37' (11.0 m) length or 20' (6.1 m) mains and 17' (5.2 m) crosses. Start
mains at head. Mains skip 8T and 8H. Tie off mains at 5H. One-piece: start crosses at top at 8H, tie off
crosses at 6T. Two-piece: start crosses at top at 8H, tie off crosses at 9H & 6T."
The diagram shows two arrows going INTO the two centre mains at the head, and arrows pointing toward the
head on the outermost mains.

Wilson numbers the holes from the centre outward, per side: 1H...9H at the head, 1T...9T at the throat.
8H and 8T are cross holes (the mains skip them), so the 8 mains of each side use holes 1-7 and 9.
In our names: M08 = 1 left, M07 = 2 left, ... M02 = 7 left, M01 = 9 left; M09 = 1 right ... M16 = 9 right.

How the two ends are used (one continuous string for the mains):
* The string is folded at its middle. End A goes into 1H left (M08-head), end B into 1H right (M09-head);
  the middle of the string stays outside the head, between the two holes (the "head link").
* Each end then strings its own side outward, alternating throat and head:

| Main (Wilson) | End A (left side) | End B (right side) | direction |
|---|---|---|---|
| 1 | M08: 1H -> 1T | M09: 1H -> 1T | head -> throat |
| 2 | M07: 2T -> 2H | M10: 2T -> 2H | throat -> head |
| 3 | M06: 3H -> 3T | M11: 3H -> 3T | head -> throat |
| 4 | M05: 4T -> 4H | M12: 4T -> 4H | throat -> head |
| 5 | M04: 5H -> 5T | M13: 5H -> 5T | head -> throat |
| 6 | M03: 6T -> 6H | M14: 6T -> 6H | throat -> head |
| 7 | M02: 7H -> 7T | M15: 7H -> 7T | head -> throat |
| 8 | M01: 9T -> 9H | M16: 9T -> 9H | throat -> head |

* Both ends finish outside the head at 9H. Two-piece mains: both are tied off ("tie off mains at 5H").
  One-piece: the long end goes on to the crosses (start at 8H, the cross hole next to 9H); the short end
  is tied off at 5H.
* A human stringer tensions each main right after pulling it through and alternates sides:
  M08, M09 (centre pair), M07, M10, M06, M11, ... M01, M16.

## 2. The order used here and why
...
