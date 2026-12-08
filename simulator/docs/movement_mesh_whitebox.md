# MeshMover on triangulated whitebox maps, and notes for the GPU port

**Conclusion: MeshMover is as good as or better than the old axis-sweep Mover on every whitebox scenario.**
On borgo, molo and nevaio, 97–98 % of moving blocks are exact, versus 95–96.5 % for the old model.
Takeoff blocks are the clearest difference: 95–97 % exact versus 68–74 %. The old model applies friction before the jump;
the platform behaves like cs2-web, where the jump is set first and friction is skipped on the jump tick.
The GPU version can therefore implement a single algorithm: MeshMover (cs2-web hull/triangle SAT). Whitebox maps go
through it as triangle meshes.

## Setup (`tools/meshmove_wb_validate.py`)
* **Geometry**: the same as `grenades.BoxContact`.
  * float32 boxes.
  * Ramps cut into their stairs' steps. Step i has top `z0+(i+0.5)(z1-z0)/n` and bottom at ground-0.002.
  * A ground plane at `ground.z-0.002`, made of two triangles covering bounds+20 m.
  * Each box becomes 12 triangles, wound outward (`(c-b)x(a-b)` points out of the box).
* **Coordinates**: cs2-web raw coordinates (y up), using the same basis as Dust2: `[[0,0,-1],[1,0,0],[0,1,0]]`, offset 0.
  So world = (-rz, rx, ry), and the yaw and forward conventions are identical to Dust2. Triangles are visited in the
  replicated BVH order (leaf 16), as on Dust2.
  * There is a skin of +0.00011 above box tops in the recordings. The old BoxWorld hard-coded it as `SKIN`. In the mesh
    version it falls out of the collide push (depth + 1e-5 + 1e-4).
* **Comparison**: `--model old` runs `movement.Mover` + `collision.BoxWorld` through the same block selection,
  input search and scenario classifier. Its parameters are walk 0.45, crouch 0.4773 and air acceleration on wishspeed.
* **Search fix**: `validate/movement_mesh.py` seeds the input search with an all-air free-motion model whenever the
  block starts in the air. For landing blocks the player is on the ground for ticks 1–3, and the 80-evaluation compass
  search could not reach the right input. The tool seeds with both ground and air (`infer_both`).
  * This means **the "landing gives a horizontal speed gain" gap in docs/movement_mesh.md was largely a search artefact**.
    Dust2 landing goes from 58 % to 78 % exact with the same model (table below).
* **Sample**: 3000 blocks per game, with non-flat blocks drawn 5× more often (`--oversample 5`). Borgo 3 games, nevaio 3,
  molo 1 (the only molo game with frames).

## Results (exact = position < 0.1 mm and velocity < 1 mm/s)

| map | model | moving exact | <1mm | <1cm | air | jump | land | slope/stairs | wall | crouch | static |
|---|---|---|---|---|---|---|---|---|---|---|---|
| borgo (3) | **mesh** | **97.9%** | 99.0% | 99.7% | 93.8% | **97.2%** | **90.9%** | 100% | 29.7% (n=37) | 100% | 100% |
| borgo (3) | old | 96.1% | 98.8% | 99.6% | 90.6% | 73.5% | 83.5% | 99.4% | 27.0% | 100% | 100% |
| nevaio (3) | **mesh** | **97.0%** | 98.0% | 98.9% | 89.9% | **96.3%** | **86.0%** | 99.4% | 48.1% (n=77) | 100% | 99.9% |
| nevaio (3) | old | 95.4% | 97.9% | 98.9% | 87.7% | 68.2% | 84.0% | 99.4% | 40.3% | 100% | 99.9% |
| molo (1) | **mesh** | **98.3%** | 99.1% | 99.8% | 95.4% | **95.3%** | **90.1%** | 98.8% | 66.7% (n=9) | 98.3% | 100% |
| molo (1) | old | 96.5% | 98.6% | 99.7% | 92.3% | 74.4% | 84.0% | 97.7% | 66.7% | 96.7% | 100% |
| dust2 (8) | mesh, BVH leaf-16 order | 88.9% | 93.1% | 98.6% | 83.1% | 81.1% | 78.3% | 91.8% | 30.0% (n=277) | 97.5% | 94.8% |
| dust2 (8) | mesh, triangle-id order | 87.8% | 92.8% | 98.5% | 82.5% | 80.2% | 57.1% | 91.0% | 28.9% | 97.5% | 92.1% |

* Flat ground: 99.7–99.8 % exact for both models on all three maps.
* Player contact: about 58–67 % for both models (same approximate pin rule).
* The remaining whitebox errors are concentrated in walls, air and player contact:
  * The wall sample is small. Walls on these maps are axis-aligned, so the residual is the same as on Dust2: velocity
    exact, position 0.3–3 mm off, cause unknown.
  * Air p99 on nevaio is 275 mm, and the old model shows it too. These are contacts or ladders that the scenario filter
    does not catch.
* The real whitebox mesh (`fps_v54_<map>.positions.f32`, about 29.6k triangles including trim) is not public. Even with
  this BoxContact approximation, the mesh model does not lose anywhere.
* Raw JSON: `./fps_data/tmp/meshmove/wb_{borgo,nevaio,molo}_{mesh,old}.json`,
  `wb_d2_{bvh16,orig}.json`, `wb_nevaio_orig.json`.

## Triangle order: can a fixed id order replace BVH traversal?
* **Whitebox**: order makes almost no difference. Nevaio with triangle-id order equals BVH order except wall
  (46.8 % vs 48.1 %). The boxes are convex and well separated, so a box rarely touches two triangles that disagree.
* **Dust2**: order matters at seams and in multi-triangle contacts. Id order costs 1.1 points of moving exact,
  2.7 points of static and **21 points of landing** (57 % vs 78 %). It still gives <1 cm at 98.5 %, essentially unchanged.
  The loss is mm-level: slow creep on slopes, and sideways pushes from the edges of adjacent triangles at landing.
* **Recommendation**: precompute the BVH leaf order once on the CPU (`meshmove.build_bvh_order`, leaf 16, maxDepth 32)
  and **renumber the triangles by it**. "Sort by id" on the GPU then *is* the BVH order, at zero cost. No traversal stack
  is needed: a uniform-grid broadphase whose cells list triangle ids in ascending order, plus "visit candidates in
  ascending id", reproduces the shapecast order exactly.
  * Proof sketch: shapecast visits leaves in DFS left-to-right order, i.e. ascending slot index. Node pruning only skips
    triangles that cannot touch the box, so testing every candidate in ascending order gives the same contacts.
  * The one exception is support contacts after the box has moved by more than 2 mm. cs2-web prunes these by leaf
    bounds; mimic this with per-triangle leaf AABBs (`MeshWorld.llo/lhi`) or ignore it (very rare).

## Notes for the GPU kernel
**Parallel structure**
* Players are independent within a tick: the player-contact rule uses a start-of-tick snapshot. Use one thread group per
  player.
* Within a player, the steps are sequential: 3 substeps → each substep {hullIntersect → optional step-up
  (hullIntersect + sweepDown) → collide (≤3 × hullIntersect) → optional sweepDown snap}.

**hullIntersect has an order dependency**: each contact translates the box before the next triangle is tested.
Implement it as a loop over "first hit after index i":
1. Test all remaining candidates against the current box in parallel (13-axis SAT, early-out on the first separating axis).
2. Take the lowest-index overlapping triangle (warp ballot / min-reduction). Before it, collect the walkable "support"
   contacts among the skipped triangles; these are tested against the *original* box and get depth 0.
3. Push by `normal*(depth+1e-5)`, then repeat from that index + 1.
* Typically 1–3 rounds. `meshmove.Local.hull_intersect` is exactly this algorithm in numpy.

**Inside the SAT**
* The per-triangle axis choice is sequential over the 13 axes: take the first axis with `overlap < best - 1e-7`, in the
  order face normal, y, x, z, then the edge crosses. This is a cheap per-thread loop. The **1e-7 tie rule decides face
  vs edge axes** and therefore which way players creep on slopes. Keep it, and keep the axis order.
* `sweepDown` has no real order dependency: it is a min-reduction over triangles, with "walkable" OR-ed within a 1e-5
  window of the minimum. Order only matters for 1e-5 ties.

**Precision (most important)**
* cs2-web runs in float64 on map coordinates up to about 100 m, where the float32 ulp is about 7.6e-6 m. That is the same
  size as the 1e-5 push epsilon, the 1e-4 skin and the 1e-8 / 1e-7 SAT thresholds. Naive float32 would change contacts.
  Either:
  * work in float32 **relative to the player** (store the mesh as tile origin + float32 local vertices, subtract the
    player position in float64 or with int+frac, then do the SAT in float32 on numbers of order 1 m), or
  * use float64 for the SAT / push arithmetic.
* Keep the player state in float64, or as a tile index plus float32 offset.
* The edge axes and face normals can be precomputed per triangle in float32. Only the projections need the relative frame.

**Other details**
* `collide`: up to 3 passes; the velocity is projected per contact (walkable contacts set vy=0, others remove the normal
  component); then `translate(normal*(depth+1e-4))`.
* Step-up: only when grounded, the move is horizontal (>1 mm), and the hit has a horizontal component (`depth*|n_h|`
  > 1e-4). The stepped box must be free; then sweepDown(0.52), accepted only if it lands no lower than 1 mm below the
  starting feet.
* Speed clamps per substep and at end of tick.
* Air accel = `12*wishspeed*dt`; ground accel = `5.5*M*dt`. The jump is set before friction, and the jump tick uses
  air acceleration.
* Static data per triangle: 13 axes × 3, plus 13 min/max projections (only valid in a fixed frame; recompute relative
  projections per query instead). Dust2 is 240k triangles. The whitebox maps are about 1–2k triangles: broadphase is
  trivial and can be brute force.

**Not covered**
* Ladders (Mirage and the whitebox maps have them): keep the existing rail logic.
* Player-vs-player contact: approximate rule, unchanged.
