# Legal observation, event views, sounds (fpssim/obs.py)

Owner: obs worker. Validation: `validate/obs.py {views|state|schema|agent|audio}` (server, from `sim/`), needs the
sidecars made by `tools/obs_extract.py` in `tmp/obs/`. Exploration tool: `tools/obs_views_stats.py`.

## Interface

- `build_observation(arena_or_view, seat_or_player, visible, first=False) -> dict`
  - `arena_or_view`: the Arena itself (adapter `view_from_arena`, cached per tick), or an **ArenaView** dict in
    the public `frames.jsonl` row format plus a few optional keys: `static`, `los`, `vis`, `loss_level`,
    `receipts{seat:[]}`, `messages{team:[]}`, `audio_events`, `world_item_visible`. The full key list is in the
    module docstring. Because the format is the platform's own frame format, the builder runs unchanged on
    recorded frames (that is how it is validated).
  - `visible`: `[(enemy_seat, parts)]` from `Arena.visible_enemies()[seat]`.
  - Arena calls it only when `FPS_OBS=1`. Tested on a real Arena (nevaio and dust2, 300 steps each, 3000
    observations): 0 schema errors. `FPS_OBS=1 tools/selfplay.py --max-steps 500` ran with 0 agent errors and 0 faults.
- `event_views(event, EventWorld) -> {seat: True | redacted dict}`. An absent seat does not receive the event.
  `EventWorld(vis, alive, point_fn, proj_fn, alive_post)`:
  - `vis`: 10 bitmasks of **mutual** visibility, teammates included (the frames' `visible` lists include teammates).
    Take them at the start of the event tick: a lethal hit still counts the victim as seen and seeing.
  - `point_fn(seat, xyz)`: the point is inside the 55°/45° cone and unoccluded.
  - `alive_post`: alive after the tick. A player who dies this tick is no longer "seen", e.g. for a death drop.
  - `VisModel(los, smokes)` supplies `mutual()`, `parts()` and `point_visible()`.
  - `deliver_events(events, world_at, seat)` turns them into a per-seat list.
- `sounds_for(view, seat, los)` turns `view['audio_events']` (emitters accumulated since the last decision) into
  `{type, direction, distance_band}`.
- `AudioEmitter.step(prev_players, players, events, tick)` / `.bomb_beep(pos, fast)` / `.flush()` produce
  platform-style emitters. The Arena has to call them; it does not yet (`arena.audio_events` is absent, so
  `sounds` is currently always empty in self-play).
- `bomb_view`, `visible_world_items`, `policy_map` (static map minus `render`).

## Event view rules (from `views` in 26 public games)

Redacted views only ever **drop keys**: no value is ever changed. `type,event_id,match_tick,round_index` are always kept.

| class | events | who gets what |
|---|---|---|
| global | kill, round_start/end, plant_complete, bomb_explode, defuse_complete, side_swap, match_end | all 10, full |
| team | cash, item_create, buy, consume, economy drop/pickup (`seat` key) | the 5 seats of `seat`'s team, full |
| hidden | item_destroy, kill_reward, economy_round_start, round_economy | nobody |
| self | flash (target), fault (seat) | that seat |
| actor | draw, reload_commit/finish/cancel, pickup, plant_start/cancel, defuse_start/cancel, defuse_complete_detail, throw | the actor + every living seat that sees the actor, full. reload_start: the same seats, always without `duration` |
| fire | actor part `player,weapon,from,pellet` if seat is the shooter or sees the shooter; point part `to,pellet` if `to` is in the seat's cone with LOS (also applies to the shooter: a wallbang impact is hidden from them); both → full (adds `materials`) |
| hit | `player,kind` if self/sees attacker; `target,part,kind` if seat is target/attacker or sees target; `amount,armor_absorbed,hp_damage` only to the target; everything → full |
| drop (player variant) | `player,item_id` if sees the (surviving) dropper; `position` if point visible |
| plant_complete_detail | `player,item_id,site` if sees the planter; `position,site` if point visible |
| bomb_explode_detail | `position` if point visible |
| bounce, detonate | full if the projectile is visible (frames `projectile_visible`), else point visible |

Point visibility: |horizontal| ≤ 55°, |vertical| ≤ 45° from the eye (stand 1.62 m, crouch 0.95 m), LOS to the point
pulled back 3 cm, smoke spheres block. Fitted on whitebox maps: the 50–60° bin is 50/50, so the cut is 55°.

### Agreement numbers

25 games, 142,393 events × 10 seats. Visibility comes from the 24 Hz frames: `mix` uses the next frame for living
pairs and the previous frame when someone dies in between. Dust2 uses the exact mesh; Mirage uses the voxel approximation.

| | seat agreement | event exact | seat agreement where vis is stable across the two frames |
|---|---|---|---|
| ALL | **0.9965** | 0.9735 | **0.9976** |
| fire (22.5k) | 0.9820 | 0.8681 | 0.9855 |
| hit (10.7k) | 0.9969 | 0.9709 | 0.9990 |
| draw (40k) | 0.9994 | 0.9943 | 1.0000 |
| drop | 0.9983 | 0.9877 | 1.0000 |
| global/team/hidden/self classes | 1.0000 | 1.0000 | 1.0000 |
| bomb_explode_detail (111) | 0.9495 | 0.5946 | 0.9495 |

The residual is mostly 24 Hz timing: the platform evaluates visibility at the exact tick, and frames bracket it by
±2.5 ticks. Fire `to` errors also come from the approximate geometry on Mirage and at edges. bomb_explode_detail is
the one real gap: 55 seats got `position` while we predict full. `player` is null there, so `_full_or` treats the
event as fully unlocked. The fix is to treat a null player as a missing actor component. This is not done yet; it is minor.

## Bomb and world items (vs frames `bomb_views` / `world_item_visible`)

- Attack side: `state, fuse_end_tick, id, carrier, position, site`, always. Held → position is the carrier's feet.
  Defend side: `unknown`/null while held, unless the carrier is visible. world/planted/defused/exploded → state + fuse,
  plus id/position/site when the bomb point is visible. `plant_progress` goes only to the planter; `defuse_progress/duration`
  go only to the defuser.
- Measured **before** the held-position fix: bomb agreement 0.678. 97% of the misses were the held-bomb position
  value (now fixed, not re-measured). Real remaining misses: defenders shown a world/planted bomb we call hidden (~3.8k of 782k).
- World items: agreement 0.965, precision 0.971, **recall 0.659**. Items close to the feet are visible outside the
  45° vertical cone (h > 55°, v < -60° → ~95% visible), so the platform probably has a proximity rule. Not
  implemented yet; suggested: also visible if within ~1.5–2 m with LOS. When the Arena supplies
  `world_item_visible` it is used directly.

## Schema

- The published `docs_schema_fps.observation.schema.json` predates rsi-fps-5.5: 16-round limits, 2 weapon slots,
  an old whitebox map format, no `sounds`, `additionalProperties:false` everywhere. 0% of real-contract observations
  pass it. Every violation is one of the documented contract changes:
  - `sounds, period, overtime_number, win_target, buy_deadline_tick, loss_level`
  - `me.walk/quiet/duck/zoom_level/shot_ready`
  - weapons ×3 with `aim_punch/inaccuracy/trigger_state/reload_state`
  - `active_slot` 2, `round_index` > 8, `round_wins` > 5
  - the fps54 map format (nav nodes/edges as objects, `sites`), which the official agent requires
- `validate/obs.py:current_contract_schema` = the legacy schema with exactly those patches. Everything else stays strict.
  Result: **1.000 valid** on 1,130 recorded-frame observations (4 maps, all seats) and on 3,000 real-Arena observations.
- Official `kit/agent/agent.py`: 120,000 `act()` calls (4 games × 10 seats × 3,000 frames, through a JSON round
  trip). 0 exceptions, 0 illegal actions, max 4.4 ms per call.

## Sounds (not verifiable without training.jsonl)

Emitter source of truth: the frames' omniscient `audio_events`. Per-kind configs were measured: radius, curve,
`local_only/remote_only`, `directional`, `occludable`.

- Footstep has 2 copies: remote (radius 25, directional, occludable) and local (self only). Silent when
  `walk` or `crouch` (`quiet`) or speed < ~2.5 m/s; cadence about every 1.9 m of `step_distance` (matches cs2-web).
- Other kinds:
  - jump r16; land_soft r25; land_hard r30
  - gunshot: no radius (map-wide), directional
  - draw/reload: local only
  - bomb_beep(_fast): positional, non-directional
  - bomb_plant/planted/defuse_start/defused/exploded and grenade_thrown: no position (unknown/unknown)
  - grenade_bounce: positional, source null
- Listener rule (`_audible`):
  - local_only → the source only; remote_only → others only; own sound → self/self
  - no position → unknown/unknown; beyond radius → not heard
  - direction from the stereo pan (left/right; |pan| < 0.25 → center); non-directional → unknown
  - band near < 8, mid < 20, else far
  - occluded and occludable → distance `unknown` (our reading of "filter-only cue")
  - banks of one physical sound are merged; dead seats hear nothing
- AudioEmitter vs recorded emitters (frames keep only ~40% of 60 Hz emitters, so precision is meaningless):
  - recall ≈ 1.0 for draw, gunshot, plant/defuse/explode, grenade_bounce/thrown; ~0.92 for jump/land
  - footstep recall only 0.22: per-tick cadence vs 24 Hz sampling, not fitted further
  - bomb beeps: the Arena must call `bomb_beep` on a schedule, which is not fitted
  - reload kind not matched (recall 0)

## Uncertain / needs our own training.jsonl

1. `sounds`: the whole listener mapping. The center threshold, whether occluded means unknown distance, whether
   radius-less gunshots are always heard, whether dead seats hear, and dedupe/aggregation per decision window are all
   assumptions. `type` = emitter `kind` is also assumed.
2. `teammates.zone` (we use the nearest `route_landmarks` key) and `teammates.equipment` (we use weapon ids,
   throwables, armor, helmet, defusekit) are guesses.
3. Assumed values: `me.weapon_status` (always null), `me.weapons[].last_update_tick` (= match_tick),
   `static_schema_hash` (= "current", as in the doc example), `decider` (always true), `slots` values (item handles; knife omitted).
4. Whether the observation's `events`/receipts carry the redacted event dicts. The contract has no `events` field;
   receipts carry economy events. `deliver_events` is ready if needed.
5. World-item proximity rule; bomb visibility details for defenders.
6. `visible[].parts` naming and set (head/chest/abdomen from Arena; no limbs) and whether teammates appear in `visible`.
   We output enemies only.
7. The exact visibility instant (tick start vs decision boundary). Recordings only bound it to ±2.5 ticks.
