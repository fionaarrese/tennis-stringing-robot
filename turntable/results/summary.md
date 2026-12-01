# Cross-string holes with a turntable (one fixed Panda)

Robot base fixed at (+0.30, -0.10) m from the head center; racket flat, 0.55 m above the robot base; racket turned around its head center.

| Racket angle | IK-reachable | Collision-free (approach + push) | Verified in physics | Unreachable |
|---|---|---|---|---|
| 0 deg | 37/38 | 36/38 | **36/38** | 1/38 |
| 180 deg (turned) | 36/38 | 31/38 | **31/38** | 2/38 |
| **0 or 180 deg** | 38/38 | 37/38 | **37/38** | 0/38 |

Verified only at 0 deg: 6 · only at 180 deg: 1 · at both: 30 · at neither: 1

| Hole | 0 deg | 180 deg | Accessible |
|---|---|---|---|
| C19-y | reachable, collides (collision) | reachable, collides (collision) | **no** |
| C18-y | verified | reachable, collides (collision) | yes |
| C17-y | verified | reachable, collides (collision) | yes |
| C16-y | verified | reachable, collides (collision) | yes |
| C15-y | verified | verified | yes |
| C14-y | verified | verified | yes |
| C13-y | verified | verified | yes |
| C12-y | verified | verified | yes |
| C11-y | verified | verified | yes |
| C10-y | verified | verified | yes |
| C09-y | verified | verified | yes |
| C08-y | verified | verified | yes |
| C07-y | verified | verified | yes |
| C06-y | verified | verified | yes |
| C05-y | verified | verified | yes |
| C04-y | verified | verified | yes |
| C03-y | verified | verified | yes |
| C02-y | verified | unreachable (orientation) | yes |
| C01-y | verified | unreachable (orientation) | yes |
| C01+y | verified | reachable, collides (collision) | yes |
| C02+y | verified | verified | yes |
| C03+y | verified | verified | yes |
| C04+y | verified | verified | yes |
| C05+y | verified | verified | yes |
| C06+y | verified | verified | yes |
| C07+y | verified | verified | yes |
| C08+y | verified | verified | yes |
| C09+y | verified | verified | yes |
| C10+y | verified | verified | yes |
| C11+y | verified | verified | yes |
| C12+y | verified | verified | yes |
| C13+y | verified | verified | yes |
| C14+y | verified | verified | yes |
| C15+y | verified | verified | yes |
| C16+y | verified | verified | yes |
| C17+y | verified | verified | yes |
| C18+y | verified | verified | yes |
| C19+y | unreachable (orientation) | verified | yes |
