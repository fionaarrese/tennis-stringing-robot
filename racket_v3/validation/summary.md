# Racket v3 (Wilson Blade 98 16x19 v9 reconstruction) - validation

## Checks

- **PASS** total length 685.8 mm (spec 685.8)
- **PASS** string bed 98.4 sq in (spec 98)
- **PASS** thickness: frame 20.6 mm (spec 20.6), grip/butt cap up to 39.5 mm
- **PASS** head width 262.5 mm (photo 262.4)
- **PASS** visual mesh is a closed solid
- **PASS** 70 holes: 32 main + 38 cross
- **PASS** every hole goes through the head frame or throat bridge (none in the arms or handle)
- **PASS** no two holes closer than 1.0 mm 
- **PASS** free space (4 mm) in front of every hole
- **PASS** right side, head: order from the center = 1H 2H 3H 4H 5H 6H 7H 8H 9H (Wilson: mains 1-7, then C01 at 8H, outermost main at 9H)
- **PASS** left side, head: order from the center = 1H 2H 3H 4H 5H 6H 7H 8H 9H (Wilson: mains 1-7, then C01 at 8H, outermost main at 9H)
- **PASS** right side, throat: order from the center = 1T 2T 3T 4T 5T 6T 7T 8T 9T (Wilson: mains 1-7, then C19 at 8T, outermost main at 9T)
- **PASS** left side, throat: order from the center = 1T 2T 3T 4T 5T 6T 7T 8T 9T (Wilson: mains 1-7, then C19 at 8T, outermost main at 9T)
- **PASS** visual mesh: hole open along its axis, solid 2.6 mm (in plane) / 3.2 mm (across) around it: 70/70
- **PASS** collision model: same ray test: 70/70
- **PASS** 2 mm probe-thick cylinder fills each hole without contact, collides shifted 1.5 mm: 70/70
- **PASS** same length and width as the MuJoCo mesh: 685.0 x 262.5 mm
- **PASS** SolidWorks part: hole open along its axis, solid around it: 70/70
- **PASS** pairs mirror-symmetric (same x, opposite y): 19/19
- **PASS** string between the two holes crosses the open string bed: 19/19
- **PASS** a straight 1.3 mm string passes through both holes without bending: 16/19

## Measurements and sources

| Quantity | v3 value | Source | Status |
|---|---|---|---|
| Length | 685.8 mm | v9 spec (27 in) | confirmed |
| Head size | 98.4 sq in | v9 spec (98 sq in); outline from Wilson diagram | confirmed (area), outline = diagram |
| String bed | 327.4 x 244.0 mm | Wilson 2019 diagram, scaled to 98 sq in | diagram, cross-checked on v9 photo |
| Beam (thickness) | 20.6 mm | v9 spec | confirmed |
| Frame width, sides | 9.24 mm | v9 photo width - diagram bed width | measured (about +-1 mm) |
| Frame at the tip (with bumper) | 13.4 mm | v9 photo (bridge position) + diagram bed length | measured (about +-1.5 mm) |
| Throat bridge | 12.3 mm at the center | v9 photo | measured; shape across the bridge ESTIMATED |
| Head max width | 262.4 mm | v9 photo | measured |
| Throat arms / opening | opening 353-477 mm from the tip | v9 photo | measured (about +-2 mm) |
| Grip | starts 520 mm from the tip, 34.5 mm wide | v9 photo | measured |
| Grip depth / octagon bevel | 31 / 8.5 mm | grip size L2 assumed | ESTIMATE |
| Bumper extent | +-50 deg around the tip | v9 photo (approximate) | ESTIMATE |
| Edge rounding | 3 mm | not visible | ESTIMATE |
| Hole diameter | 4.0 mm | not visible | ESTIMATE |
| Main string positions | +-5.4, 16.1, 26.2, 38.8, 49.5, 63.0, 77.3, 92.9 mm | Wilson 2019 diagram | diagram (about +-1.5 mm drawing accuracy) |
| Cross string positions | 130.2, 112.4, 95.0, 79.8, 67.9, 56.1, 43.1, 32.0, 19.1, 8.9, -3.1, -15.5, -27.6, -39.5, -53.1, -66.9, -81.6, -97.1, -116.8 mm | Wilson 2019 diagram | diagram (about +-1.5 mm) |

## Holes: 52 from the diagram as drawn, 18 with an estimated adjustment

| Hole | Wilson label | Role | Position | Direction | Moved | Angle to string |
|---|---|---|---|---|---|---|
| M08-throat | 1T left |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M07-throat | 2T left |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M06-throat | 3T left |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M05-throat | 4T left |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M04-throat | 5T left |  | diagram | estimate | 0.00 mm | 6 deg |
| M03-throat | 6T left | crosses tie-off (one piece and two piece) | diagram | estimate | 0.00 mm | 30 deg |
| M02-throat | 7T left |  | diagram | estimate | 0.00 mm | 8 deg |
| C19-y | 8T left |  | diagram | estimate | 0.00 mm | 30 deg |
| M01-throat | 9T left |  | diagram | estimate | 0.00 mm | 30 deg |
| C18-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C17-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C16-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C15-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C14-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C13-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C12-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C11-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C10-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C09-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C08-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C07-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C06-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C05-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C04-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C03-y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M01-head | 9H left | crosses tie-off (two piece) | estimate | estimate | 1.25 mm | 56 deg |
| C02-y | side |  | estimate | estimate | 1.25 mm | 35 deg |
| C01-y | 8H left | crosses start (top) | estimate | estimate | 1.50 mm | 46 deg |
| M02-head | 7H left |  | estimate | estimate | 1.50 mm | 44 deg |
| M03-head | 6H left |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M04-head | 5H left | mains tie-off | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M05-head | 4H left |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M06-head | 3H left |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M07-head | 2H left |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M08-head | 1H left |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M09-head | 1H right |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M10-head | 2H right |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M11-head | 3H right |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M12-head | 4H right |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M13-head | 5H right | mains tie-off | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M14-head | 6H right |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M15-head | 7H right |  | estimate | estimate | 1.50 mm | 44 deg |
| C01+y | 8H right | crosses start (top) | estimate | estimate | 1.50 mm | 46 deg |
| C02+y | side |  | estimate | estimate | 1.25 mm | 35 deg |
| M16-head | 9H right | crosses tie-off (two piece) | estimate | estimate | 1.25 mm | 56 deg |
| C03+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C04+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C05+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C06+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C07+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C08+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C09+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C10+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C11+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C12+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C13+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C14+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C15+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C16+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C17+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| C18+y | side |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M16-throat | 9T right |  | diagram | estimate | 0.00 mm | 30 deg |
| C19+y | 8T right |  | diagram | estimate | 0.00 mm | 30 deg |
| M15-throat | 7T right |  | diagram | estimate | 0.00 mm | 8 deg |
| M14-throat | 6T right | crosses tie-off (one piece and two piece) | diagram | estimate | 0.00 mm | 30 deg |
| M13-throat | 5T right |  | diagram | estimate | 0.00 mm | 6 deg |
| M12-throat | 4T right |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M11-throat | 3T right |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M10-throat | 2T right |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
| M09-throat | 1T right |  | diagram | parallel (spec) | 0.00 mm | 0 deg |
