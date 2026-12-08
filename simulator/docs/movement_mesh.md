# Triangle-mesh movement (Dust2, later Mirage): fpssim/meshmove.py

Status: **Dust2 is mostly aligned**. Free running, slopes and stairs, standing still and crouching reproduce the
recordings exactly in 92–96 % of 3-tick blocks, and 98–99 % come within 1 cm. Sliding along a wall and landing on a slope
are only approximate (sub-mm to a few cm off, see "Known gaps"). Mirage has not been validated: its mesh is missing.
Speed: about 0.4 ms per player per tick on one core (local ARM box, mixed run/jump/turn). Loading the world takes 0.3 s
once the BVH order is cached, and about 2.5 s the first time.

## Usage / interface
```python
from fpssim.meshmove import MeshMover, make_mesh_world
world = make_mesh_world(static_map, './fps_data/ref/assets', cache_dir='./fps_data/tmp/meshcache')
mover = MeshMover()
mover.step(state, held_action, M, world, others, tick, objective_locked)   # same signature as movement.Mover.step
```
`state` is the usual `movement.PlayerState`, in platform world coordinates. One extra attribute, `jump_buffer`, is added
on first use. `make_mesh_world` reads `static_map['collision'][0]` (positions path, basis and offset). For Dust2 the file is
`ref/assets/map_positions.f32`; its sha256 matches the platform's. Arena does not use this yet: `arena.py` is not my file.
To switch it over, `_load_map` should do `if not static.get('boxes'): self.world = make_mesh_world(...)`, and use a
`MeshMover` for those maps.

## Model
This is a direct port of cs2-web `shared/physics.js` `stepPlayer`, `MapCollision.hullIntersect` / `sweepDown`,
`collide`, `updateCrouch`, and `hull-collision.js` (13-axis triangle/AABB SAT, contacts pushed out in order).
It covers:
* 3 substeps of 1/180 s per 60 Hz tick, with half-step gravity per substep.
* Step-up of 0.46 m (stepped box, then sweepDown of 0.52 m).
* Snapping down to the ground with sweepDown(0.46).
* Per-contact velocity projection; walkable contacts set vy = 0.
* Horizontal speed clamps (per substep and end of tick).
* A crouch-stand test with a 0.0003 penetration tolerance, and a 0.4572 m leg lift for crouching in the air.
* The 0.05 s jump buffer.

All physics runs in the mesh's own cs2-web coordinates (y up). Platform world = `basis @ raw + offset`. For Dust2,
world = (100 - rz, 100 + rx, 20 + ry) and the platform yaw equals the cs2-web yaw. Working in raw coordinates keeps the
SAT axis order, the tie-breaks and the triangle normals bit-identical to cs2-web. The resting skin heights also match the
data: 0.00011 after a collide push and 0.0001 after a sweepDown snap.

**Triangle visit order matters**, because each contact pushes the box before the next triangle is tested. Candidates are
visited in three-mesh-bvh shapecast order. That order comes from replicating the 0.9 build: CENTER split, float32 triangle
bounds, Hoare partition, left child first. A leaf size of 16 (cs2-web passes `targetLeafSize:16`) fits better than the
default 10: 95.1 % vs 89.6 % of static blocks are exact on slopes, where players creep slowly. The order is cached in
`meshbvh_<sha>_16_32.npz`.

Platform settings, measured on the recordings (* means it differs from cs2-web):
| item | value |
|---|---|
| ground accel | `5.5*M*dt`, wish = factor*M*min(1,|input|) (cs2-web with speedScale = M/6) |
| crouch factor | 2.15/6 = 0.3583 (cs2-web). The whitebox 0.4773 assumed agents use input 0.75. Crouch takes priority over walk |
| walk factor | 2.7/6 = 0.45 |
| air accel * | `12*wishspeed*dt` (Source formula), not cs2-web `12*M*dt`. Jump and air blocks with sideways input show this clearly (e.g. 2.8 cm off becomes 2.8 mm) |
| jump | cs2-web order (jump before friction; friction is skipped on the jump tick). The whitebox "friction then jump" order was no better |
| objective lock | velocity is zeroed and crouch is forced on (100 % of recorded locked frames are crouched) |
| position | substep integration, i.e. `pos += v_new*dt` on the ground and the average velocity for z in the air (same as the whitebox finding) |

Player-vs-player contact uses the whitebox pin/separate rule taken over from `movement.Mover` (approximate). Ladders go to
the `Mover` ladder code (Dust2 has none).

## Validation (`python -m validate.movement_mesh <rec>... --blocks 3000 --procs 60`)
The method is teacher forcing on aligned 3-tick blocks (t%3==0, t+3, live phase), starting from full-precision float64
states. `tools/meshmove_extract.py` writes these to `<rec>/move64.meshmove.npz`; frames.npz is float32 and too coarse.
walk, crouch, jump (`last_jump` at t+3) and the yaw/pitch rates are read from the recording. (move_forward, move_right) is
inferred in two steps: a closed-form free-motion velocity model on a 161×161 grid with local refinement, then a compass
search on the full mesh simulation. "exact" means position < 0.1 mm and velocity < 1 mm/s.

Dust2, all 8 games, 3000 random blocks each (24 000 blocks):

| scenario | n | exact | pos med | pos p90 | pos p99 | <0.1mm | <1mm | <1cm | vel p99 (mm/s) |
|---|---|---|---|---|---|---|---|---|---|
| moving (no contact/frozen) | 12953 | 86.7% | 0.000 mm | 0.40 mm | 22.0 mm | 87.2% | 92.0% | 98.3% | 424 |
| flat | 2270 | 94.8% | 0.000 | 0.00 | 5.0 | 95.1% | 97.9% | 99.3% | 6 |
| slope / stairs | 7268 | 92.2% | 0.000 | 0.00 | 7.6 | 92.4% | 95.0% | 99.2% | 75 |
| static | 8481 | 94.2% | 0.000 | 0.04 | 0.6 | 94.8% | 99.5% | 100% | 0 |
| crouch | 125 | 96.0% | 0.000 | 0.00 | 12.9 | 96.0% | 96.8% | 98.4% | 0 |
| wall (hull within 5 cm of a wall) | 673 | 28.7% | 0.34 | 4.45 | 23.4 | 29.4% | 62.4% | 97.2% | 144 |
| jump (takeoff) | 315 | 84.8% | 0.000 | 1.09 | 14.8 | 85.4% | 89.8% | 98.1% | 476 |
| air | 2071 | 80.5% | 0.000 | 2.25 | 39.5 | 81.6% | 86.6% | 95.5% | 1016 |
| land | 231 | 58.0% | 0.013 | 8.71 | 27.2 | 64.5% | 72.7% | 90.5% | 1069 |
| player contact (<0.9 m) | 1959 | 56.4% | 0.08 | 123 | 459 | 59.2% | 78.4% | 80.8% | 3951 |
| frozen (not stepped by platform) | 607 | – | | | | | | | |

Grounded flag agreement is 99.6 %. For comparison, the whitebox maps gave near_wall 91.6 % < 1 mm and air 77.7 % < 1 mm.

## Platform vs cs2-web differences found
1. Air acceleration scales with wishspeed (above).
2. Wish and accel use the weapon's M directly (speedScale·6).
3. Global stalls happen, where every player's state is identical across frames (~2.5 % of blocks), as do long single-player
   freezes with the velocity kept. These players were not stepped. They are reported as `frozen` and not simulated.
4. Everything else tested matches cs2-web: SAT, skin, step 0.46, the crouch test, objective-lock crouch, the jump order,
   and the speed clamps (turning them off changed nothing in the tests).

## Known gaps (not done, in priority order)
1. **Wall sliding** (sub-mm to 2 cm). Players pressed against slightly tilted Dust2 walls touch the wall earlier or later
   in the platform than in the model. In one example the velocity matches exactly but the position along the wall is
   0.5 mm short. The BVH order (leaf 10/16, original or reversed index) and the step-up variants were tried and do not
   explain it. Suspects: contacts with stair risers at step edges, or a different visit order inside BVH leaves.
2. **Landing** (cm level, velocity up to 1 m/s). Landing on Dust2 ramps gives a horizontal speed *gain* in the recordings,
   e.g. 2.74 to about 3.9 m/s with zero input. Projecting the landing velocity onto the surface (`land_mode='project'`)
   did not reproduce it.
3. **Air/jump tails** (p90 1–2 mm). This is partly the same unknown, and partly player contact during the block.
4. Player contact uses the approximate whitebox rule (pins and boosting on heads are not modelled).
5. The jump buffer is kept as in cs2-web; the recordings never show a non-zero buffer, so it is unverified.
6. Mirage has not been validated (no mesh). The code is generic: `make_mesh_world` takes any `collision[0]` with an
   orthogonal basis.
7. Speed: Python per tick with numpy per query. One tick of a 10-player game is about 4–5 ms. For large-scale self-play
   use one process per game. Porting the inner SAT loop to numba or C would give roughly 10×.

## Files
* `fpssim/meshmove.py`: `MeshWorld` (BVH-ordered triangles, precomputed SAT axes and projections, XZ grid broadphase),
  `Local` (vectorised hullIntersect / sweepDown), `MeshMover`, `make_mesh_world`, `build_bvh_order`.
  Variant knobs on `MeshMover`: `air_accel_base`, `jump_mode`, `land_mode`, `step_mode`, `clamp`, `crouch_factor`.
  Debug: set `mover.trace = []` to get per-substep contacts.
* `validate/movement_mesh.py`: teacher-forced report (`--variant k=v`, `--leaf`, `--order`, `--oversample`).
* `tools/meshmove_extract.py`: float64 movement columns from frames.jsonl.gz (already run for the 8 Dust2 games).
