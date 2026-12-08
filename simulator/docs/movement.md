# Movement and collision (collision.py, movement.py)

Status: ground / air / jump / stairs / walls / ladders for the analytic whitebox maps (Borgo, Molo, Nevaio): **statistical-exact**
(median position error of a 3-tick step is micrometres; 96-99 % of steps within 1 mm-1 cm).  Dust2 / Mirage: **approximate**
(see "Dust2 / Mirage").  Player-vs-player contact: **approximate** (rule fitted to pin statistics, ~92 % per-block agreement).

## What the engine turned out to be
The authoritative movement is a Source/CS-style integrator with CS constants in metres (1 u = 0.0254 m).  Everything below was
recovered from 24 Hz frames by teacher forcing on *aligned 3-tick blocks* (frame pairs whose ticks are t, t+3 with t%3==0, i.e. exactly
one held 20 Hz action).  The held inputs are not recorded, so each block's (move_forward, move_right) is **inferred** by a search that
minimises the velocity+position residual; a parameter set is "right" when almost all blocks admit an input that reproduces the
velocity to < 0.01 m/s *and* the inferred magnitudes cluster on the 0.05 grid agents use (tools/movefit.py).

| quantity | fitted value | evidence |
|---|---|---|
| physics step | 60 Hz; yaw/pitch applied first, then wish dir with the *post-turn* yaw | 3-tick blocks reproduce to 1e-7 m/s |
| ground friction | `drop = max(speed, 2.54) * 5.2 * dt` (stopspeed 2.54 m/s) | decel ramps: 0.220 m/s per tick below 2.54 m/s |
| ground accel | `accelspeed = 5.5 * dt * M` with **M = weapon max speed (not the scaled wish speed)**, capped by `addspeed = wishspeed - v.wishdir` | 99.2 % of 28 k blocks exact at (5.5, 5.2); neighbours (5.0/5.3/5.7/6.0, 4.8/5.6) give 80-97 % |
| wish speed | `min(|(fwd,right)|,1) * M * factor`; factor: run 1, walk 0.45, crouch 0.4773, crouch+walk 0.344 | walk: 96 k blocks, 0.45 gives 96.7 % exact + 73 % on-grid, 0.40/0.50 give 8.6 % / 4 % on-grid; crouch factors from steady speeds 0.358 M / 0.258 M at input 0.75 (ambiguous: only the products with the agent's input are observable) |
| max speed M | weapon `max_speed` (catalogue), `scoped_max_speed` when zoom_level>0; knife 6.0 | knife steady 0.945*6.35 (assumes input 1.0; no knife speed in the catalogue) |
| position update | `pos += v_new * dt` (end-of-tick velocity, not the average) | 98.5 % of blocks < 0.1 mm vs 0.04 % for the averaged variant |
| air | no friction; `addspeed = min(wishspeed, 0.762) - v.wishdir`; `accel = 12*dt*wishspeed` | residuals vs. air-strafe frames ~2e-3 m/s median (collisions excluded) |
| gravity / jump | g = 20.32 m/s^2, jump v0 = 7.6708 m/s set at the start of the tick, `z += (vz_old+vz_new)/2*dt` | vz sequence 6.655, 5.977, 4.961 ... and z = 0.3562 after 3 ticks reproduced exactly; apex 1.4475 m |
| jump trigger | rising edge of `jump` while grounded (`last_jump` = previous tick's input); no jump buffer/cooldown visible (`land_until`, `jump_ready`, `jump_buffer_remaining` are constant 0 in all recordings) | |
| turn rates | yaw 3.0 rad/s, pitch 2.0 rad/s at |rate| = 1 (linear in the command, clipped at 1; no slow-down when zoomed) | rate histogram saturates exactly at +-0.05 rad/tick (yaw) and 0.0333 (pitch) |
| pitch limit | +-1.4835 rad (85 deg) | observed range -1.48 ... 1.15 |
| hull vs world | square, half width 0.3 m; heights 1.8 stand / 1.1 crouch (instant, `height` is only ever 1.8 or 1.1) | min Chebyshev clearance to *every* whitebox box is 0.3000 m; 0 hull/box overlaps in 0.9 M recorded player samples |
| floor heights | ground plane z = -0.00189, box/stair tops + 0.00011 (the collision mesh sits 2 mm below the analytic box floor) | z histogram: -0.00189, 1.20011, 2.40011, 0.12011 ... |
| stairs | the `ramps` are *stepped*: n steps (`stairs[].steps`), step i top = z0 + (i+0.5)(z1-z0)/n along the axis, z0 at the low coordinate | z levels 0.12, 0.36, 0.60 ... 2.28 observed; walls/steps treated as AABBs |
| step height | grounded players step onto tops <= feet + 0.45 (no `vertical_rules` in the recordings' static; largest observed single-frame rise is 0.36 = two 0.24 stairs; 0.45 is the CS value, **unverified**) | |
| wall response | axis-separated sweep of the square hull; the velocity component into a face is zeroed | wall-adjacent blocks: 97.8 % within 1 cm |
| objective lock | velocity forced to 0 and inputs ignored while `objective_locked` | speed is exactly 0 in all 930 locked frames |
| ladders | attach: snap to the descriptor `rail` x,y; climb 5.0 m/s up (1/12 m per tick, exact), 7.5 m/s down (normalised climb-rate histogram: 1.0 x540, -1.5 x123, 0 x2779 idle at top); z clamped to `top`; reaching `bottom` exits to `bottom_exit` on the ground; detach -> air with zero velocity; re-attach blocked 12 ticks (`reattach_until = tick+12`); attach reach <= ~1.4 m (largest observed pre-attach distance 1.43 m; lower bound only) | tools/ladder_scan.py, ladder_attach.py |
| `stamina`, `sprint`, `lean_offset`, `ads_progress` | constant (100 / false / 0 / 0) in every recording: sprint and lean were never used by any agent, so they are **not modelled** (no-ops) | |

## Player-vs-player contact (approximate)
Two players are separated by a *circle* of 0.7 m (min centre distance 0.69999 m in all recordings, versus 0.3 m square hull against walls).
The recordings show the signature "position frozen while velocity keeps evolving": 99.9 % of blocks in which a grounded player
with intended motion > 3 cm does not move start within 0.7 m of another player.  A global rule that reproduces this with 92 % per-block
accuracy (FN 29, FP 1495 of ~20 k pinned blocks): *a player that starts a tick touching another one (distance <= 0.7+1e-4, |dz| < 1.8)
does not move horizontally* (velocity and jump state keep integrating); a move that ends inside 0.7 m is pushed radially onto the circle.
The pin persists while airborne (P(pinned | pinned previous block) = 0.90 in the air, 0.93 on the ground; only 0.21 for airborne
players that were free before), so `PlayerState.pinned` carries it.  What releases a pin is **not understood** (7 % of touching
ground blocks move anyway) and the order in which the engine resolves pairs (seat order vs simultaneous) is unknown.  There are also
rare global stalls (all players' positions frozen for ~10 frames, 39 frames in the probe game) that are not simulated.

## Dust2 / Mirage (approximate, not exact)
The triangle collision meshes are not public.  `GridWorld` uses the kit `mapdata` (wall_cover_contours 1 m cells with height
envelopes, over-covering up to sqrt(2) m, merged vertical envelopes), walkable floor samples (kit cells + nav nodes + optional grounded
player traces from recordings, 0.5 m grid) and the same hull/step rules.  Floor under unvisited cells is unknown (= void), so the
simulator should be run with floor caches built by `tools/build_floor.py` from many recordings.  See the validation section for the
measured error.

## Validation results (teacher forcing, Borgo 8 games + Nevaio 7 games, 2 500 random + oversampled wall-adjacent 3-tick blocks per game)
Reproduce: `python -m validate.movement <rec_dir> --out x.json` per game, `python -m validate.movement_report <dir>`.
Groups: free_moving = moving and no player within 0.8 m; run/walk/crouch = grounded stance; air = grounded flag false at either end;
near_wall = hull within 0.1 m of a box; player_contact = another player within 0.8 m.  Errors are model(3 ticks) vs recorded frame position.

| map | games | group | n blocks | median pos err | p90 | p99 | <1 mm | <1 cm | vel med / p99 (mm/s) |
|---|---|---|---|---|---|---|---|---|---|
| borgo-r3-v54 | 8 | free_moving | 15141 | 0.010 mm | 0.13 mm | 8.4 mm | 96.6% | 99.1% | 0.06 / 79 |
| borgo-r3-v54 | 8 | run | 11301 | 0.007 mm | 0.13 mm | 21.5 mm | 96.9% | 98.7% | 0.22 / 327 |
| borgo-r3-v54 | 8 | walk | 2977 | 0.008 mm | 0.36 mm | 27.7 mm | 97.6% | 98.3% | 0.13 / 398 |
| borgo-r3-v54 | 8 | crouch | 168 | 0.008 mm | 0.08 mm | 2.3 mm | 97.6% | 99.4% | 0.46 / 136 |
| borgo-r3-v54 | 8 | air | 3255 | 0.091 mm | 54.98 mm | 255.1 mm | 77.7% | 84.1% | 0.05 / 713 |
| borgo-r3-v54 | 8 | near_wall | 4702 | 0.101 mm | 0.73 mm | 18.2 mm | 91.6% | 97.8% | 0.19 / 148 |
| borgo-r3-v54 | 8 | player_contact | 2560 | 0.000 mm | 117.64 mm | 269.8 mm | 75.5% | 77.5% | 2.63 / 1190 |
| nevaio-r3-v54 | 7 | free_moving | 12106 | 0.008 mm | 0.11 mm | 18.9 mm | 97.1% | 98.9% | 0.04 / 104 |
| nevaio-r3-v54 | 7 | run | 10145 | 0.007 mm | 0.10 mm | 52.1 mm | 97.3% | 98.3% | 0.06 / 224 |
| nevaio-r3-v54 | 7 | walk | 1807 | 0.011 mm | 0.32 mm | 36.9 mm | 95.1% | 96.5% | 0.26 / 436 |
| nevaio-r3-v54 | 7 | crouch | 226 | 0.014 mm | 0.08 mm | 5.9 mm | 99.6% | 99.6% | 0.42 / 129 |
| nevaio-r3-v54 | 7 | air | 1426 | 0.052 mm | 68.32 mm | 238.4 mm | 75.9% | 84.5% | 0.02 / 440 |
| nevaio-r3-v54 | 7 | near_wall | 2286 | 0.094 mm | 0.60 mm | 26.9 mm | 91.9% | 97.5% | 0.06 / 135 |
| nevaio-r3-v54 | 7 | player_contact | 1498 | 0.000 mm | 103.72 mm | 255.7 mm | 76.0% | 78.3% | 2.24 / 801 |

| map | games | 1 s rollouts (all / no player within 1 m) | median end-pos err | p90 | p99 | <1 cm | mean path |
|---|---|---|---|---|---|---|---|
| borgo-r3-v54 | 8 | 964 (no contact) | 2.86 mm | 43.3 mm | 147 mm | 71.3% | - |
| borgo-r3-v54 | 8 | 1188 (all) | 3.63 mm | 107.7 mm | 2297 mm | 65.8% | 2.92 m |
| nevaio-r3-v54 | 7 | 837 (no contact) | 2.31 mm | 39.7 mm | 139 mm | 71.4% | - |
| nevaio-r3-v54 | 7 | 1031 (all) | 3.52 mm | 107.0 mm | 1734 mm | 65.3% | 3.26 m |

- borgo-r3-v54: recorded hull-vs-box violations 0 / 567955 samples
- nevaio-r3-v54: recorded hull-vs-box violations 6 / 470545 samples

Analytic smoke test (`python -m validate.movement_smoke static.json`, Nevaio): steady ak47 speed at input 0.75 = 4.0958 m/s
(0.75 * 5.461), jump apex 1.4475 m (v0^2/2g), stops exactly at the wall plane y = 8.3 (= wall 8 + hull 0.3), climbs the stair
ramp onto the 2.4 m floor (z = 2.4001).
```
{
 "steady_speed_ak_0.75": 4.0958,
 "speed_after_1s_release": 0.0,
 "jump_apex_m": 1.4475,
 "landed": true,
 "wall_stop_y": 8.3,
 "expected_y": 8.3,
 "stairs_top_z": 2.4001,
 "stairs_y": 99.7
}
```

**Dust2 / Mirage: not yet validated against recordings** - at the time of writing no Dust2/Mirage/Molo frames had been downloaded
(downloads run in Nevaio, Borgo, Dust2, Molo, Mirage order).  `python -m validate.movement <rec> --traces <other recs of the same map>`
will report the same tables for them (floor from other games' traces, no leakage) plus a `collision_check` that counts recorded
players standing inside our wall voxels.  GridWorld mechanics were tested on Borgo with the kit's mapdata only (`--grid`, 3 games, no floor
traces): free-moving 99.4 % of steps < 1 cm, run 98.9 %, walk 99.3 %, 1 s no-contact drift comparable to BoxWorld - i.e. the
approximate-world code path does not itself add error; the dominant risk on Dust2/Mirage is the coarse voxel walls and sparse floor data.

## Evaluation caveats (read before trusting the numbers)
* Held inputs are not in the recordings.  Every number above is therefore **inverse-dynamics consistency**: the model is asked "is there
  any legal input that explains this block?" (2 free parameters against 2 velocity + 2 position observables) rather than a blind
  forward prediction.  The strongest evidence for the *structure* is that the inferred input magnitudes land on agents' 0.05 grid and
  that the parameter scans have sharp optima (accel 5.5, friction 5.2, walk 0.45, gravity 20.32, jump 7.6708, yaw 3.0 rad/s).
* 1 s rollouts chain 24 recorded intervals (2-3 ticks each) with an input re-inferred per interval from the *teacher* state; the model state
  is never resynced.  Intervals that straddle a 20 Hz decision boundary get one averaged input, which costs centimetres - the rollout
  numbers are an upper bound on the true integration error, and are dominated by player-contact pins.
* Ground-truth mesh offsets: floor contact z has a +0.00011 skin (see table) - already applied.

## Known gaps / not modelled
1. Player-player contact: pin/release rule is approximate (see above); sequential-vs-simultaneous resolution and the release condition are unknown.
2. Dust2 / Mirage: no analytic geometry; floor heights come from kit cells + nav nodes + recorded grounded traces; walls are 1 m voxels
   with merged height envelopes.  Real step/ramp/crouch-under geometry will deviate.  (Measured on whitebox maps the GridWorld
   machinery itself costs nothing in free movement: Borgo with kit data only gives 99.3 % of steps < 1 cm, i.e. the representation is
   only as good as the voxel/floor data.)
3. step_height 0.45 and ladder attach reach (>=1.43 m seen) are lower/upper bounds, not identified.
4. Sprint, lean, ADS-walk transitions, stamina: never exercised by any recorded agent -> unknown (modelled as no-ops).
5. Crouch / crouch+walk factors (0.4773 / 0.344) are the values consistent with the agents' 0.75 input; if some agents used other
   inputs the true factors could differ (only products with input are observable).  Crouch/stand transition is modelled as instantaneous
   (`height` only takes 1.8 / 1.1 in frames; sub-frame latency unobservable at 24 Hz).
6. Falling damage: none observed (landing speeds up to ~13 m/s without hp change) -> not modelled here.
7. Rare global stalls (all positions frozen for ~10 frames) in the recordings are platform artefacts, not simulated.
8. Knife max speed 6.0 is a guess from steady speeds (the catalogue lists no knife speed).

## Files
* `fpssim/collision.py`  BoxWorld (whitebox analytic), GridWorld (Dust2/Mirage approx), `make_world`, `sweep_axis`.
* `fpssim/movement.py`   `Mover.step(state, held_action, max_speed, world, others, tick, objective_locked)`, `step_all`, `MoveParams`, `max_speed`, `eye_z`.
* `validate/movement.py` (teacher-forced block/rollout report, `--grid` forces GridWorld on a whitebox map), `movement_report.py` (markdown tables),
  `movement_smoke.py` (analytic sanity), `tools/movefit.py`, `steady_speeds.py`, `ladder_scan.py`, `ladder_attach.py`, `build_floor.py`.
