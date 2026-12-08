# Weapons (full state machine), hit volumes, knife, shotguns, scopes

Owner: weapons agent.  Code: `fpssim/weapons.py`, `fpssim/combat.py`, `fpssim/melee.py`.
Validation: `validate/hitbox.py`, `validate/weapons_full.py`, helpers `tools/weap_*.py`.
Data: 25 complete recordings in `data/rec/*` (all that had frames + events on 2026-11-17).
Reference: cs2-web commit e0e7e858 (`shared/melee.js`, `shared/aim.js`, `shared/reload-profiles.js`, `server/game.js`).

## Summary

| Item | Status | Numbers |
|---|---|---|
| Hit volumes (`combat.ray_hit_player`) | **exact** | 4226 single-bullet hits at frame ticks: 0 misses (was 72), part 100% (was 97.9%), implied damage distance exact (<1e-4 m) for 4047/4047 non-wallbang hits (3970 directly, 77 after the 0.55^k player-pierce scale) |
| fire timing, ammo, shots, last_shot | **exact** | 20.26 M weapon-slot comparisons, 100% (step and free-run) |
| switch (`switch_until`, `active_slot`) | **exact** | 7.24 M player comparisons 100%; 39 872 draws legal |
| magazine reload (`reload_until`, commit tick, transfer, cancel) | **exact** | 343/343 reload_state commit/finish ticks; reload events 285/285 commit, 250/250 finish, 116/116 cancel at the same tick |
| trigger_state.last_tick | exact | step 99.9999% (21 misses at phase resets), run 100% |
| zoom / ads / fov consistency | consistent | 7.25 M frames consistent; 115 zoomed frames (awp, ssg08) |
| scoped accuracy index 1 | consistent | 6/6 analysable awp/ssg08 shots within the index-1 bound (index-0 bound is 10-40x larger) |
| unzoom after shot | consistent | 3/3 frames at an awp/ssg08 fire tick show zoom 0, the next frame (held request) zoom 1 |
| aim punch / inaccuracy (`recoil.py`, not changed) | statistical | step: ap 99.60%, inaccuracy 99.66% within 1e-4 rel |
| knife (`melee.py`) | **unverified** | literal port, no knife hits in recordings |
| shotguns (pellets, shell reload) | **unverified** | literal port, no shotgun shots in recordings |

## 1. Hit volumes - the residual was the box orientation

The cs2-web boxes (head sphere r 0.23 at h-0.16; upper box +-0.38 x +-0.22, 0.75 (crouch 0.45) .. h-0.18;
lower box +-0.30 x +-0.22, 0 .. 0.85 (crouch 0.50); h = 1.80 / 1.10) were right; the previous port oriented them with
the platform forward (cos y, -sin y).  cs2-web's `rayHitPlayer` rotates by `-yaw` in its own axes, which in platform
axes is a *mirrored* frame: depth axis (cos y, sin y), lateral axis (sin y, -cos y), head centre 0.02 m along
-(cos y, sin y).  `tools/weap_hitdiag.py` tested pose timing (frame pose vs previous-tick extrapolation, seat order),
stance and orientation variants; only the orientation matters:

| variant (4047 hits without wall materials) | misses | part agree | distance exact <1e-4 m |
|---|---|---|---|
| old: platform forward | 71 | 97.96% | 12% |
| old + target pose 1 tick back | 77 | 98.0% | - |
| **new: cs2-web literal (mirrored)** | **0** | **100%** | **98.1% (+1.9% = 0.55^k)** |
| head offset 0 / +0.02 instead of -0.02 | - | - | head hits 0.1% / 0.3% |

* Target pose = the frame at the hit tick (post-tick state of the target).  Seat order (target moved before/after the
  shooter) makes no difference; previous-tick extrapolation is worse.  Stance: frames carry only `crouch` (height is
  exactly 1.8 / 1.1, no duck transition), boolean crouch is exact.
* The remaining 1.9% distance residuals are all exactly `0.55^k` damage scales: the bullet passed through k other
  players first (cs2-web `bullet-penetration.js`, `fpssim.penetration.trace_bullet`).  Wallbang hits (179) agree on
  part; their distance includes the wall loss (validated by validate/penetration.py).
* `validate/hitbox.py` (new) prints both orientations.  Run: `python3 validate/hitbox.py <rec>...`

## 2. Weapon state machine (`WeaponSystem`)

Per tick: `advance` (recoil decay of all slots, reload commit / shell insert / finish) -> switch -> zoom ->
reload request -> fire.  All rules below are exact on the recordings unless marked.

* **fire**: allowed iff `t >= shot_ready`, `t >= switch_until`, not reloading (shell reload with ammo > 0 is
  interrupted by the shot), ammo > 0, automatic or rising edge.  `shot_ready = t + ceil(fireInterval*60 - 1e-6)`,
  `last_shot = t`, `shots += 1`, `trigger_state.last_tick = t`.  `punch_at_shot` = pre-kick (pitch, yaw, penalty).
  All 22 111 recorded shots were legal under these gates.
* **switch**: `switch_until = t + 11` (cs2-web 180 ms) for every weapon (incl. awp, ssg08, knife: 39 872 draws).
  Cancels a running reload (`reload_cancel`, ammo committed earlier stays), zoom -> 0, trigger_state of the drawn
  weapon resets to `{'pressed': False}` (the holstered one keeps its last_tick).
* **reload** (magazine): request needs `ammo < magazine`, `reserve > 0`, not reloading, `t >= switch_until`
  (a reload may start before `shot_ready`).  Start tick t (the reload_start event tick):
  * `reload_until = t + ceil(reloadTime*60 - 1e-6)` (note float fuzz: 2.266667 s -> 137, 2.466667 s -> 149 ticks).
  * commit (magazine enters, `reload_commit` event, `reload_state.committed`) at
    `t + round(frac * reloadTime * 60)`, frac = cs2-web `reload-profiles.js` commitFraction: the `reloadEmpty`
    profile when ammo == 0 (pistol, usp, p250, fiveseven, deagle, scar20), the `reload` profile otherwise, and
    **0.5 for an empty reload of a weapon without a reloadEmpty profile** (ak47 74, m4a1 92, galilar 91, mac10 77,
    mp9 64 ticks).  343/343 recorded reload states.  Replaces the old per-weapon fitted fractions.
  * transfer: standard `ammo += min(magazine - ammo, reserve)` (cs2-web's clip rule that discards the rest of the
    magazine is NOT used by the platform: 285/285).
  * `reload_until` clears (`reload_finish`) at the finish tick.
  * objective start (`plant_start` / `defuse_start`) cancels the reload at the same tick: **Arena must call
    `ws.cancel_reload(t)` there** (2 recorded cases).
* **shell reload** (nova, xm1014, sawedoff) - UNVERIFIED: one shell per `ceil(reloadTime*60 - 1e-6)` ticks
  (`reload_commit` per shell), `reload_until` = next shell tick, `reload_state = {commit: next, finish: next,
  committed: False, shell: True}`; finishes when full or reserve empty; a shot with ammo > 0 interrupts (cs2-web).
* **zoom**: `zoom_level` = requested level each tick clamped to `len(zoomFovs)-1`, forced 0 while reloading;
  `unzoomsAfterShot` (awp, ssg08) sets 0 right after the shot, re-zoom on the next tick if still requested.
  `zoom_fov = zoomFovs[level]`, `ads_progress = 1.0 if zoomed else 0.0` (every recorded zoomed frame has ads 1.0;
  a ramp shorter than one frame (2-3 ticks) cannot be excluded).  Speed cap `scopedMaxSpeed` when zoomed.
  Accuracy uses index 1 when zoomed for multi-zoom weapons (`accuracy.mode_index`), the shot uses the zoom before the
  after-shot unzoom.  SCAR20 / SG553 zoom: no recorded zoomed frame, rules from code.
* **knife cadence**: light (`fire`) 30 ticks, heavy (`fire2`) 60 ticks; `knife_first` = more than 60 ticks since
  the previous swing.  UNVERIFIED.

### validate/weapons_full.py

Streams frames.jsonl.gz (all three slots) + events.  Inputs taken only from events: fire (pellet 0) -> `do_fire`,
draw -> `do_switch`, reload_start -> `do_reload`, plant/defuse_start -> `cancel_reload`; everything else (commit,
finish, decay) is produced by our model.  Modes: **step** (resync at every frame, compare at the next) and **run**
(sync once per life/inventory, then free-run until an inventory change).  Results, 25 games:

| field | step exact | run exact |
|---|---|---|
| ammo, reserve, shots, last_shot, shot_ready | 100% (20 259 133) | 100% (20 240 670) |
| reload_until, reload_state.commit/committed | 100% | 100% |
| active_slot, switch_until | 100% (7 242 792) | 100% |
| trigger_state.last_tick (= tick of last shot, reset on draw) | 99.9999% | 100% |
| aim punch (5 comps, 1e-4 rel) / pitch-yaw within 1e-4 rad | 99.60% / 99.67% | 94.9% / 99.40% |
| inaccuracy (1e-4 rel) / within 1e-3 | 99.66% / 99.74% | 99.41% / 99.70% |

Reload events at the same tick: commit 285/285, finish 250/250, cancel 116/116, none extra.
The ap / inaccuracy residuals come from `recoil.py` (owned elsewhere, unchanged) and from using the next frame's
crouch / airborne state for every tick of a 2-3 tick window.

## 3. Shots, shotguns (`combat.py`)

* `combat.pellet_directions(...)`: cs2-web `fire()`: accuracy once per trigger pull (`accuracy.accuracy` with the
  pre-kick penalty, zoom index), fire angles = view + 2 * pre-kick punch (pitch clamped to +-1.48), then per pellet
  `accuracy.sample_direction` driven by `combat.shot_rng(shot_id, pellet)` (exact port of cs2-web `shotRng` LCG).
  The platform's shot ids / seed are hidden; `combat.new_shot_id(rng)` draws one from our seeded `random.Random`.
* `combat.shoot(w, st, targets, geom, rng, mesh=None)` resolves all pellets: cs2-web hit volumes, penetration trace
  (`fpssim.penetration`) when a mesh is given (incl. multi-player 0.55 scaling), otherwise first hit vs the geometry
  raycast; pellets of one shot share a temporary armor state (cs2-web).  Enemies only.
* Multi-pellet behaviour is UNVERIFIED (no shotgun shots recorded).  Whether the platform emits one `hit` event per
  pellet or one aggregated hit per victim (cs2-web aggregates) is unknown; `shoot` returns per-pellet results.

## 4. Knife (`melee.py`, `combat.knife_attack`) - UNVERIFIED

Literal port of `traceKnife` / `knifeDamage` / `knifeInterval`: swept box (player AABB x/y +-0.28,
z +0.06..1.1/1.8, expanded by 0.4064 m) along the view ray, range 1.2192 m (light) / 0.8128 m (heavy), not behind the
attacker (horizontal dot <= 0.02 skipped), line of sight to the contact point, nearest target.  Damage
`floor(raw * 0.85 if armor > 0)`, raw: light 40 first / 25 repeat, heavy 65, backstab 90 (light) / 180 (heavy);
backstab if the victim's forward . (victim - attacker)_unit > 0.475.  Armor is not reduced (`armor_absorbed = 0`).
`knife_attack(st, targets, secondary, first, raycast)`: st may carry `pitch` (default 0) and `team` (else taken from
the shooter's own target entry).  Arena should pass `first=p.ws.knife_first` and a raycast.

## 5. Interface changes (backwards compatible)

* `combat.ray_hit_player(o, d, pos, yaw, crouch, tmax)`: same signature, orientation fixed (see 1).
* `combat.shoot(..., mesh=None)`: now uses cs2-web accuracy + shotRng pellets + `punch_at_shot` + ray_hit_player
  (Arena currently has its own `_do_shot`; it can switch to `pellet_directions` for shotRng pellets).
* `combat.knife_attack(st, targets, secondary=False, first=True, raycast=None)`: cs2-web port; result adds `heavy`,
  `point`; `armor_absorbed` is 0.
* New: `combat.shot_rng`, `new_shot_id`, `fire_angles`, `pellet_directions`; `fpssim/melee.py`.
* `WeaponSystem.tick(..., fire2=False)` (heavy knife), `cancel_reload(t)` (call on plant/defuse start),
  properties `zoom_fov`, `ads_progress`, attributes `knife_heavy`, `knife_first`, event primitives
  `advance / do_switch / do_reload / do_fire / can_*`, constructors `Weapon.from_state`, `WeaponSystem.from_frame`.
* `Weapon.state()` now includes `reload_state = {commit, finish, committed, shell}` and
  `trigger_state = {'pressed', 'last_tick'}` like the frames.  `Weapon.reload_commit` is an absolute tick.

## 6. Known gaps

* Knife and shotguns unverified (no data).  SCAR20 / SG553 scope never recorded.
* ads_progress modelled as instantaneous.
* `trigger_state.pressed` depends on the (hidden) input; not validated.
* Round-start reset of retained guns is done by Arena (new `Weapon`), which also clears `trigger_state.last_tick`;
  the platform sometimes keeps last_tick across the round reset (cosmetic, not used by any rule).
* Hit events for multi-pellet shots (per pellet vs aggregated) unknown.

## 7. Arena smoke test

`tools/selfplay.py --map nevaio-r3-v54 --max-steps 1000` on node 3823 with these files: no errors, faults 0
(156 fire, 49 hit, 7 reload_start / 6 commit / 4 finish).  `tools/weap_smoke.py` (random buys incl. awp / shotguns)
was too slow on the shared Arena to finish within the time box; shotgun / knife / scope paths were exercised by
direct WeaponSystem / combat unit calls only.
