# Visibility (fpssim/visibility.py)

Ground truth: the per-seat visibility bitmask in the 24 Hz frames (`frames.npz` `vis`; teammates are in the mask
too and follow the same rule, which gave ~1 M extra labelled pairs per map for calibration).  25 games: Dust2 8,
Nevaio 8, Borgo 8, Molo 1 (the truncated Molo game 10015f40 has no frames.npz).

## Rule
1. Observer alive and not blind: `blind_start <= tick < blind_until` sees nothing (1 686 / 1 686 blind frames with
   no enemy visible; any flash, even "back turned", blinds for its whole hold+fade).
2. Horizontal: |yaw difference to the target's feet (xy)| <= 55 deg (largest visible value 54.99 deg on every map,
   enemies and teammates; no zoom dependence - zoom_fov never changes it).
3. Sample points on the target, H = 1.8 standing / 1.1 crouched - the cs2-web hit volumes (`server/game.js`):
   * head = H - 0.16 (head sphere centre: 1.64 / 0.94)
   * chest = centre of the upper-body box (0.75 .. H-0.18 standing, 0.45 .. H-0.18 crouched: 1.185 / 0.685)
   * abdomen = 0.3 H (0.54 / 0.33), fitted (the lower box centre 0.425 fits worse)
   Found by exhaustive search on a 2 cm grid over 155 k boundary pairs on Dust2 (exact mesh): head 1.64 + {0.54,
   1.18} leaves 17 errors among 121 k standing boundary pairs; crouched head 0.94 + {0.32, 0.52..0.66} 0 errors.
   The coordinator's 0.9/0.75/0.55/0.3 H set gives 550 FP / 153 FN on the same rows.
4. Per point: |elevation(eye -> point) - pitch| <= 45 deg (per point, not per target: the per-point test fits the
   teammate data, ~1 M pairs, best at 45-46 deg).
5. Per point: static line of sight eye -> point (eye = feet + 1.62, crouched 0.95) and not smoke-blocked
   (cs2-web segmentIntersectsSmoke with bloom and holes = `GrenadeSystem.smoke_blocks`).
6. Visible iff at least one point passes; `parts` = passing points (head/chest/abdomen).  Fires do not block.

Smoke explains the false positives of the smoke-free rule: on Dust2 enemy FP 1845 -> 507 (4-point fractional set)
and to ~0 with the hit-volume points; segments to all body points smoke-blocked -> visible in 0 / 164 734 cases.

## Alignment (enemy pairs, every frame, `python3 -m validate.visibility`; report in tmp/visval/report.json)
| map | enemy pairs | recorded visible | FP | FN | agreement | precision | recall |
|---|---|---|---|---|---|---|---|
| dust2 (exact mesh) | 11 508 290 | 40 412 | 0 | 5 | 0.999999 | 1.0000 | 0.9999 |
| borgo | 8 817 632 | 79 025 | 292 | 0 | 0.99997 | 0.9963 | 1.0000 |
| nevaio | 6 938 440 | 47 879 | 577 | 3 | 0.99992 | 0.9881 | 0.9999 |
| molo | 841 054 | 24 653 | 247 | 0 | 0.99971 | 0.9901 | 1.0000 |

On whitebox maps almost all residuals are false positives: the non-public mesh blocks slightly more than the boxes.

## Interface
```python
from fpssim.visibility import visible_enemies, LOS
los = LOS(trimesh_or_whitebox_static)            # build once per map
vis = visible_enemies(players, los, gs.smoke_blocks, tick)   # {seat: [(enemy_seat, ['head','chest',...])]}
```
players: objects/dicts with seat, team, alive, x, y, z, yaw, pitch, crouch, blind_until, blind_start.
Whitebox LOS uses the grenade-exact box model (`fpssim.grenades.BoxContact`: float32 boxes, stepped ramps, ground
-0.002), not `MapGeom.los` (wedge ramps).

## Known gaps
* Whitebox maps: the authoritative LOS mesh ("visible-world", facade trim, frames) is not public; the residual
  whitebox mismatches (borgo 292, nevaio 577, molo 247 FP; 0-3 FN) are rays the real mesh blocks but the boxes do
  not (trim / frames), plus grazing rays over box edges.  Not further reduced.
* `parts` cannot be validated (frames have no parts; no own training.jsonl available).  They are the passing points.
* Not examined in the time available: lean (always 0 in the recordings), ladders / air states, exact vertical limit
  shape (45 deg elevation-minus-pitch used; camera-frame rectangle not tested), Mirage (no games).
* Old `visible_parts(...)` signature kept for the current arena call but ignores smoke; switch the arena to
  `visible_enemies(..., smoke_fn=gs.smoke_blocks, tick=...)`.
