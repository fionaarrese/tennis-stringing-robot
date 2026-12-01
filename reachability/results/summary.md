# Reachability of the 70 racket holes (racket lying flat)

| Setup | Robot base(s) (x, y) rel. to head center | Racket height | IK-reachable | Collision-free (kinematic) | Verified in physics | Unreachable |
|---|---|---|---|---|---|---|
| Current position (1 arm) | (+0.5, +0.0) | 0.25 m | 36/70 | 35/70 | **35/70** | 34/70 |
| Best single fixed position (1 arm) | (+0.3, -0.1) | 0.55 m | 53/70 | 53/70 | **53/70** | 17/70 |
| Two fixed arms | (+0.3, -0.1); (-0.9, -0.0) | 0.55 m | 70/70 | 62/70 | **62/70** | 0/70 |
| One arm on a movable base | (+0.3, -0.1); (-0.9, -0.0) | 0.55 m | 70/70 | 62/70 | **62/70** | 0/70 |

Why holes fail (not verified):

- **Current position (1 arm)**: 24 orientation, 8 joint limits, 2 insertion path, 1 collision: robot hits itself
- **Best single fixed position (1 arm)**: 17 orientation
- **Two fixed arms**: 6 collision: arm/hand hits the racket, 2 collision: probe hits the frame
- **One arm on a movable base**: 6 collision: arm/hand hits the racket, 2 collision: probe hits the frame

Holes blocked by the racket itself (8): with the probe fully inserted, the probe, fingers or hand would overlap the throat or handle, so NO robot from ANY position can do them with this straight probe: M12-throat, M11-throat, M10-throat, M09-throat, M08-throat, M07-throat, M06-throat, M05-throat

Holes not verified, per setup:

- **Current position (1 arm)**: M09-head, M10-head, M11-head, M12-head, M13-head, C16+y, C17+y, C18+y, M16-throat, C19+y, M15-throat, M14-throat, M13-throat, M12-throat, M11-throat, M10-throat, M09-throat, M08-throat, M07-throat, M06-throat, M05-throat, M04-throat, M03-throat, M02-throat, C19-y, M01-throat, C18-y, C17-y, C16-y, M03-head, M04-head, M05-head, M06-head, M07-head, M08-head
- **Best single fixed position (1 arm)**: C17+y, C18+y, M16-throat, C19+y, M15-throat, M14-throat, M13-throat, M12-throat, M11-throat, M10-throat, M09-throat, M08-throat, M07-throat, M06-throat, M05-throat, M04-throat, M03-throat
- **Two fixed arms**: M12-throat, M11-throat, M10-throat, M09-throat, M08-throat, M07-throat, M06-throat, M05-throat
- **One arm on a movable base**: M12-throat, M11-throat, M10-throat, M09-throat, M08-throat, M07-throat, M06-throat, M05-throat
