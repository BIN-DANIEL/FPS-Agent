# Utilities / grenades (fpssim/grenades.py)

Port of the frozen cs2-web (`apich/cs2-web` @ e0e7e858) `server/grenades.js` plus the throw, HE, fire and flash
code of `server/game.js`, re-timed to the platform's 60 Hz tick.  Validated with `validate/grenades.py` against all
26 recorded games (145 throws, 136 with projectile world records, 334 bounces, 133 detonations, 90 smokes,
15 fires, 54 fire hits, 6 HE hits, 62 flash events).

Reproduce (server):
```
python3 tools/grenade_extract.py ../data/rec ../tmp/gren          # projectile paths, smokes, player states
python3 -m validate.grenades --rec ../data/rec --ext ../tmp/gren_ext --assets ../ref/assets --out ../tmp/gren_val.json
```
(`gren_ext` = symlinks to the `gren/*.json` whose game has `events.jsonl`.  The game 10015f40 only has a truncated
`frames.jsonl.gz.part`; the extractor reads it up to the cut, so 9 of its 19 throws have no world record.)

## Status

| item | status | evidence |
|---|---|---|
| coordinate map | **exact** | platform runs cs2-web with world = (-z_cs, x_cs, y_cs), no translation, also on Dust2 (fire RNG seed + cell offsets, 15/15 fires) |
| throw spawn point and velocity | **exact** | 59/59 throws whose throw tick has a frame: spawn, velocity and position after the first tick all have error 0.0; interpolated thrower state (77 throws): median 0, p90 4.7 mm, max 8 cm (interpolation error only) |
| throw formula | **exact** | pitch clamp +-1.48, +10 deg x (1-\|p\|/(pi/2)) lift, speed 19.05x0.9x(0.3+0.7s), s = full 1 / lob 0.5 / drop 0; origin at eye (1.62 / 0.95 crouched) - 0.3(1-s); 7-ray 0.4 m sweep, offset 0.35 m; + 1.25 x thrower velocity (incl. vz) |
| throw timing | **exact** (what is observable) | all 145 throws on tick = 1 mod 3 (first tick after a decision); thrower state is the post-movement state of that tick; projectile is advanced in the same tick; `throw_ready = T+24` in 136/136 |
| prime/release semantics | **assumption** | the recordings contain no actions; see below |
| projectile physics (gravity 8.128, 2 x 1/120 s sub-steps, 7-ray sweep r=0.06, reflect x0.45, rest if n_z>0.7 and \|v\|<1.2, +0.002 normal push) | **exact** | teacher-forced from the first world record: 135/136 trajectories match every recorded 120 Hz path point to < 1e-6 m (p99 7.6e-14); bounce events 334/334 with identical count, 332/334 tick- and position-exact; detonation tick 133/133 exact, position 132/133 exact |
| end to end (thrower state -> detonation) | **exact** | 59/59 exact-state throws: detonation tick 59/59, bounces 138/140 exact, position 58/59 exact |
| bounce events | **exact** | emitted when \|v.n\|>1 and the last event is > 90 ms old (=> >= 6 ticks apart; min recorded gap 6) |
| whitebox collision | **exact where observable**, 1 known gap | boxes at float32 coordinates + stepped ramps (step i top = z0+(i+0.5)(z1-z0)/n) + ground plane at float32(-0.002) inside map bounds; 1 nevaio trajectory (0c9e61dc item:93) touches a surface 6 cm from the box corner (38, 42) that is not in the analytic boxes: the authoritative mesh ("visible-world", facade trim etc.) is not public |
| Dust2 collision | **exact** | TriMesh of the platform's `dust2-positions.f32` (`ref/assets/map_positions.f32`), double-sided first hit, normal flipped to face the ray |
| smoke | **exact** | detonates only when resting and tick >= born+120; centre = rest point + 1.3 z; expires created+1080 (90/90); bloom radius 4.5(0.15+0.85(1-(1-a/1.8)^3)); removed if still flying after 720 ticks |
| smoke holes (bullet carves) | **exact** | carve on every bullet whose segment passes within 4.5+0.24 of the centre: 52/52 recorded carves predicted, 0 extra (a shot in the smoke's creation tick does not carve: shots run before the grenade tick) |
| `smoke_blocks` | consistent | cs2-web segmentIntersectsSmoke (bloom, explosion/bullet carves, 5 samples).  Against the recorded visibility bitmask: when the segments from the eye to all 8 body sample points of an enemy are smoke-blocked, the enemy was visible in 0 / 164 734 pair-frames |
| HE explosion carves | ported, **unverified** | no HE detonated near a smoke in the recordings |
| fire cells | **exact** | seeded LCG rings, floor probe 1.3 m (n_z>=0.7), +0.025, clear sight; 15/15 fires identical cell count and positions (max err 3.6e-15), expiry 15/15 |
| fire damage | **exact** | 8 HP every 12 ticks starting the tick after ignition, armor bypassed, |dxy|<0.75, z in (c-0.4, c+1.3), clear sight cell+0.2 -> feet+0.5: 471 damage ticks, 54/54 hits predicted, 0 false positives |
| fire vs smoke extinguish | ported, **unverified** | no fire overlapped a smoke |
| HE damage | **exact** (6 samples) | 99(1-d/8.9) to feet+0.9 with clear sight, 6/6 hits, amount/hp/armor exact; **armor is bypassed** (one sample with armor 91.7 absorbed 0, cs2-web would use armor: `HE_BYPASS_ARMOR=True`) |
| HE / fire team filter | rule text + cs2-web | only enemies and the thrower; all 60 recorded utility hits are self-damage, so the enemy path is untested by data |
| flash | **exact** | all alive players incl. teammates and the thrower (62 events: 39 team, 19 self, 4 enemy); eye-to-grenade clear sight, d<30, dot/hold/fade table of cs2-web; event `duration = ceil((hold+fade)*60)` 62/62; 36/36 exact-state events identical (duration, hold, fade, alpha), affected set 59/59 with no false positives |
| blind_until / blind_start | **exact** | blind_until = T+duration, blind_start = T (59/59 frames); during [start, until) the recorded visibility shows no enemy in 1 686/1 686 blind frames |
| decoy | ported, **unverified** | never thrown in the recordings (pulse every 54 ticks, 5 dmg r=2 explosion after 900 ticks) |
| round handling | **exact** (observed) | utilities only tick while live: in `post` projectiles freeze (seen in frames), fires stop; everything is cleared at round start |

Numbers: `tmp/gren_val.json` on the server (sections throw, traj, e2e, smoke, fire, he, flash).

## Throw state machine (assumption)
The recordings have no actions and no visible "primed" state (`activity` jumps from idle to throw at the throw tick),
so the following is modelled after cs2-web and the rules text ("先拉烟雾弹，再在后续决策释放"):
* `prime` with `throw=<kind>` (count > 0) stores the prime; repeating it keeps it (mode updated); priming another kind
  replaces it; `cancel` drops it; death drops it.
* `release` (throw = the primed kind or `none`) throws on the first tick >= `throw_ready` with the release's
  `throw_mode`; a release without an earlier prime does nothing (`REQUIRE_PRIME = True`).
* No minimum prime duration (cs2-web's 200 ms `readyAt` is not visible in `throw_ready`, which stays 0 until the
  throw).  After a throw `throw_ready = T+24`.
* Inventory (`nades[kind]`) is decremented by `handle_throw`; per-round purchase limits live in the Arena/economy.
Whether the thrower can fire while primed, and whether `prime` must be in a strictly earlier decision, are not
observable here.

## Interface
```python
from fpssim.grenades import GrenadeSystem
gs = GrenadeSystem(geom, mesh=None, damage_cb=None, item_id_fn=None)
#   whitebox: geom = MapGeom (its .static) or the static map dict;  Dust2: mesh=TriMesh(map_positions.f32, basis, offset)
#   damage_cb(victim, attacker_seat, hp_damage, armor_absorbed, weapon) applies each utility hit immediately
#   item_id_fn(player, kind) -> projectile item id (e.g. the player's throwable handle)
ev  = gs.handle_throw(player, held_action, tick)   # each live tick after movement; returns [throw event] (emit + consume)
ev += gs.step(tick, players)                       # each live tick; bounce/detonate/flash/hit/decoy_pulse events
gs.smoke_blocks(eye, target, tick)                 # visibility; gs.smoke_spheres() for a coarse sphere list
gs.carve_bullet(origin, trace_end, tick)           # every bullet, before step() of that tick
gs.blind_until(seat), gs.blind_start(seat)         # also written to player.blind_until / blind_start
gs.is_primed(seat); gs.cancel(seat); gs.clear()    # clear() at round start; do not call step() in buy/post
```
Players may be objects (fields read from the object, then `.ps`) or dicts: seat, team, alive, x, y, z, yaw, pitch,
vx, vy, vz, crouch, armor, nades, throw_ready (optional protection_until).  Events use the recording format
(`throw`, `bounce` with effect grenade_bounce, `detonate` with `path` (last 36 ticks at 120 Hz), a second `detonate`
with effect `fire_started` + `cells` + `expires`, `flash` with target/duration/hold/fade/alpha/exposure, `hit` with
kind explosion/fire, part chest).  Extra events not seen in the recordings: `fire_failed`, `fire_extinguished`,
`decoy_pulse`.

## Known gaps
* Whitebox decoration geometry (trim / facade frames of the non-public "visible-world" mesh) is missing: 1 of 89
  whitebox trajectories deviates (2 m at detonation).  Expect similar rare deviations near building corners.
* Prime/release timing rules are assumed (see above).
* Untested by data: enemy HE/fire damage, HE with armor on a non-thrower, fire extinguished by smoke, HE smoke
  carves, decoy, overlapping flashes (`blind_until` uses max, blind_start set only when extended), Mirage (no games).
* float: positions use float64 with the mesh in float32-derived coordinates; trajectories matched to 1e-13 so this is
  not a practical issue, but `Math.hypot` vs `math.sqrt` could in principle flip a threshold.
