# Weapons and combat alignment (worker B)

Code: `fpssim/weapons.py` (state machine), `fpssim/combat.py` (damage, hit volumes, spread, tracing, knife),
`fpssim/weapon_fit.json` (fitted constants, produced by `tools/fit_weapons.py`), validation in `validate/shooting.py`,
`validate/kills.py`, `validate/hitrate.py`; raw reports in `docs/combat_*_report.json`.
Data used: probe game + 9 downloaded games (Nevaio/Borgo/..., 12.3k fire events, 4.9k bullet hits). All numbers regenerate
with `python3 tools/fit_weapons.py out.json <game dirs>` and the three validate scripts (cs2-web was not found; formulas are CS-style fitted to recordings).

## Status table
| Item | Status | Numbers |
|---|---|---|
| Damage amount / hp_damage / armor_absorbed | exact formula | 4954/4954 hit events reproduce hp_damage and armor_absorbed exactly given `amount`; `amount` from our own ray-vs-hitbox distance: median rel. err 2e-4, p90 1.7e-3 (4806 hits) |
| hp bookkeeping | exact | frame hp drop == sum of hit hp_damage: 3681/3681 |
| Kill reward per weapon | exact | 1231/1231 kill_reward events == catalogue killReward (17 kills have no reward event: not analysed, probably team/bomb/world kills) |
| shot_ready / fire interval / ammo | exact (99.4%) | shot_ready = tick + ceil(fireInterval*60-1e-6); 1461 replayed windows; the 0.6% misses are window edges (switch/death/round end) |
| Reload timing | exact for rifles, per-weapon fraction for pistols | reload_until = start+1+ceil(reloadTime*60); magazine commit at 0.5*dur (rifles/SMG), 0.559 pistol, 0.462 usp, 0.529 p250, 0.470 deagle (all fitted from reload_commit events); shell reload (nova/xm1014/sawedoff): APPROX, not in recordings |
| Draw / switch time | exact for observed weapons | 11 ticks for every observed weapon (incl. knife); awp/scar etc. unobserved, default 11 |
| Aim-punch velocity kick | exact (deterministic table) | per (weapon, shot idx) kick is deterministic (std 1e-3) and periodic with period 64 shots. Entries known: ak47 64/64, pistol 64/64, galilar 59, mp9 60, m4a1 44, mac10 34, usp 36, p250 33, deagle 10, m4a4 9, others fallback 17*recoil pitch, 0 yaw (unseen entries filled with the mean pitch kick) |
| Aim-punch position (ap) and inaccuracy decay | statistical / approximate | replay of 1461 windows: ap_pitch mean abs err 1.5e-3 rad (p50 4.5e-4, p95 6.3e-3; ap peaks ~0.11), ap_yaw mean 1.1e-3 (p50 7e-5), inaccuracy mean 8.9e-4 (p50 2.8e-4, values 0.005-0.07); vel kick/decay (0.9284/tick) good, ap integrator is an empirical fit (see below) |
| Inaccuracy add per shot | exact per weapon (grounded) | ak47 .00806 m4a1 .00682 m4a4 .00688 galilar .00749 mac10 .00443 mp9 .00324 pistol .05499 usp .05127 p250 .05209 deagle .05336 ssg08 .0212 ; airborne about +35% (unmodelled) |
| Bullet direction | approximate | dir = view + 2*aim_punch(pitch,yaw) (verified: m4a1 spray, deviation 0.1157 vs 2*0.056) + gaussian per-axis sigma = 0.4*stanceSpread + 0.1*inaccuracy + 0.25*movingSpread*min(1,speed/maxSpeed); ML fit on 625 still shots, 99 moving shots (weak) |
| Hit volumes / parts | approximate | recorded parts are only head/upper/lower (chest/abdomen/arms merged into `upper`); part by hit height fraction: lower < 0.75/1.8 H, head >= 1.55/1.8 H (H=1.8 stand, 1.1 crouch; eye 1.62/0.95) - agrees with recorded part in 4473/4806 (93.1%); radii head .25, upper .42, lower .34 are upper bounds from hit points |
| Hit rate vs recordings | statistical | over 9860 shots with an enemy visible: predicted .339 vs observed .365; by distance within +-0.08 (0.89/0.92 at <10 m ... 0.18/0.19 at 80+ m); moving .307/.389; air .075/.140 (model under-predicts air/moving) |
| Knife | approximate | no knife hit/kill in recordings; slash 40/25, stab 65, back 90/180, armor_scale 0.85 (hp = dmg*0.85, absorb = (dmg-hp)/2), ranges from the catalogue; unverified |
| Shotguns (pellets, 6-9 per shot) | approximate | no shotgun fire in recordings (only pellet 0 seen); same damage formula per pellet, gaussian sigma from catalogue spread |
| AWP/scoped weapons, ADS | approximate | zoom level just capped by zoomFovs, unzoom after shot / reload, scopedMaxSpeed exposed; unobserved |
| Wall penetration | not done | 28+2 recorded fire events have `materials` entries (thickness ~0.01 m concrete); see below |
| HE/molotov damage | not done (grenade worker) | recorded: `fire` hits 8.0 hp every 12 ticks, HE amount 35-89 on self hits |

## Damage formula (exact)
```
amount = damage * rangeModifier ** (min(dist, range) / 12.7) * part_mult      # 12.7 m == 500 source units
part_mult: head = headMultiplier, upper = 1.0, lower = 0.75
armor applies to upper if armor>0, to head only with helmet and armor>0, never to legs
hp_damage = amount * armorRatio * 0.5 ; armor_absorbed = (amount - hp_damage) * 0.5
if armor_absorbed > armor: armor_absorbed = armor; hp_damage = amount - armor_absorbed / 0.5
```
`dist` is eye -> hit point (hit point on the hit volume surface); implied-from-amount distance minus our ray distance:
p5 -0.017 m, median +0.041 m, p95 +0.43 m (mismatch tail is position interpolation at 24 Hz and hull radii).

## Weapon state machine (per tick, `WeaponSystem.tick`)
Order inside a tick: decay (inaccuracy, punch) -> slot switch (draw event, switch_until = t+11) -> reload progress/commit ->
reload request (start tick+1) -> fire. A shot sets `last_shot=t`, `shot_ready=t+ceil(interval*60)`, adds the kick to the punch
velocity and `inaccuracy_add`. The recorded frame at the fire tick still shows the pre-kick punch position: the visible effect
of the kick starts the next tick, so the shot direction uses the punch value *before* the kick of that shot (`combat.shoot`).
`shots` (= aim_punch.index) counts shots of that weapon item and is reset by the round logic (retained guns refill, recoil reset).
Semi-automatic weapons need a trigger edge (`trigger_state.pressed`), automatic ones fire while held.

## Aim punch model
* velocity: `vel *= 0.9284` per tick (exact enough: vel mean abs err 0.011 over sprays with |vel| up to 1.4), kick table above.
* position (APPROX): `ap += 0.4988*vel/60 - (0.139 + 6.5076*|ap|)/60*sign(ap)` per tick, recovery term only >1 tick after a shot,
  never crossing zero. Fitted by random search on 167 windows; the true integrator is not identified (isolated shots give a
  universal impulse response h(tau) = ap/kick that falls from 0.0163 at 1 tick to 0 at ~40 ticks for all weapons, sprays accumulate
  non-linearly up to ~0.11 rad for ak47). If exactness matters, replace by a lookup on (kick history).
* inaccuracy: decays geometrically per tick with a per-(weapon, crouched) factor (table in weapon_fit.json: ak47 .927/.913, m4a1 .921/.891, pistol .890, usp .896/.877, deagle .958/.947, mp9 .862/.812 ...; default .92 stand / .894 crouch), gets +inaccuracy_add per shot. Moving does not change `inaccuracy` itself (movement enters the spread via movingSpread).

## Known gaps / assumptions
1. Spread combination (base/inaccuracy/moving) is a gaussian fit, not identified from the engine; moving/air shots are few (99/228) and under-predict hit rate.
2. Hit-volume geometry is cylinders by height band; arms/chest/abdomen are not separated by the platform in `hit.part` (only head/upper/lower), but the observation contract lists 7 visible part names - how upper maps to chest/abdomen/arms for visibility is not derivable here.
3. No data for: knife, shotgun, AWP/SSG scoped fire, scar20, bizon, fiveseven/elite/tec9, wall penetration (fire events show `materials` with ~1 cm thickness when the bullet crossed thin geometry; the bullet then continues: damage after penetration not observed - `hit` after penetration would need material tables).
4. Friendly fire not observed (no hit with same-team target); `combat.shoot` leaves a hook.
5. `ap`/`vel` windows: 'shots' mismatches in the replay report are round resets/weapon drops at window ends, not model errors.
6. Frames are 24 Hz, so intra-tick ordering (view update vs shot) is only constrained to ~0.5 tick: regression of direction residual on turn rate gives offsets of -0.5 (yaw) / +0.26 (pitch) ticks around the post-update view.
