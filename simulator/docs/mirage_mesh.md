# Mirage exact mesh (Awpy -> cs2-web positions.f32)

Status: the **geometry is byte-identical** to the platform's. The penetration materials are **reconstructed from
recordings**: they reproduce 99.9 % of recorded no-hit bullets exactly, but the file is not byte-identical.

## Files (server `./fps_data/ref/assets/`)
| file | sha256 | notes |
|---|---|---|
| `mirage_positions.f32` | `3d6ce1fd…3372ff64` | 73152 triangles. Equals the platform `mirage-positions.f32` (static.json `map.collision[0]`) |
| `mirage-positions.f32` | same | Copy under the platform's name. `meshmove.make_mesh_world` looks up `collision[0].positions.path` first and **falls back to `map_positions.f32` (Dust2!)**, so this copy must stay, or pass `positions_name` |
| `mirage_penetration-materials.u8` | `1267a43f…6cb9eef` | Reconstructed (0 concrete / 1 wood, 3505 wood triangles). The platform has `68d1dc67…` and cs2-web has `7ca8aea8…`; neither is public |
| `../awpy/de_mirage.mesh`, `de_dust2.mesh`, `manifest.json` | mesh `0e320dbe…`, `a21f26cb…` | Awpy source data: awpy-data release 2000905 (build 25175329), `geometry.zip` |

Arena hook (one line in `fpssim/arena.py`):
```python
MESH_FILES = {'dust2-cs2-v54': ('map_positions.f32', 'map_penetration-materials.u8'),
              'mirage-cs2-v54': ('mirage_positions.f32', 'mirage_penetration-materials.u8')}
```
Tested with a monkeypatched `MESH_FILES`: `Arena().reset('mirage-cs2-v54')` loads in 0.75 s and gets a `TriMesh`, a
`MeshWorld` (same triangles) and a `MeshMover`. 600 random steps run fine. To be safe, `_load_map` could pass
`positions_name=pos` to `make_mesh_world` so the Dust2 fallback can never be picked.

## Pipeline
1. `pip download awpy --no-deps` (awpy 3.3.0, read only, never installed). `awpy/data.py`: assets come from
   `https://github.com/pnxenopoulos/awpy-data/releases/download/{version}/geometry.zip`, member `<map>.mesh`.
   cs2-web pins release `2000905` (`scripts/map-fetch.py`, `shared/maps/mirage.js`).
2. `tools/mirage_awpy_fetch.py OUT de_mirage de_dust2`: fetches only the two members, using HTTP range reads of the zip.
3. `tools/mirage_build_mesh.py <map>.mesh OUT`: an exact port of the collision part of cs2-web `scripts/map-build.py`.
   The `AWMH` v1 format is a header `<4sIII` (magic, version, nv, nt), then f32 vertices, then u32 indices. Vertices are
   reordered `[:, [0,2,1]]`, scaled by 0.0254, and z is negated. Triangles with |cross| <= 1e-5 are dropped (Mirage:
   73286 -> 73152; Dust2: 239917 -> 239733). Values are rounded to 4 dp (Python round on a float64 list), then written as `<f4`.
   * Dust2 -> `bc627e75…` = `map_positions.f32` (**byte-identical**)
   * Mirage -> `3d6ce1fd…` = platform sha (**byte-identical**). So there is no geometric difference to report.
   It also writes cs2-web's normal/island heuristic `materials.u8`. That file is not the penetration file, and it is unused.

## Penetration materials (`tools/mirage_materials.py`)
cs2-web builds `penetration-materials.u8` from Source 2 Viewer render material names (`scripts/build-penetration-materials.mjs`):
it takes the nearest wood/metal/glass render surface within 0.16 m of each collision triangle's centroid. That needs the game files.
The platform's own rebuild is not published either. For Dust2 the platform uses cs2-web's file unchanged (`9a670d87…`).

Reconstruction from all 77 mirage-cs2-v54 recordings (events.jsonl only, `tools/mirage_dl_events.py`), using no-hit fire events:
* Trace each recorded ray with `fpssim.penetration.surfaces`. Every recorded segment's entry and exit distance matches a
  mesh crossing to within 2 mm (0 unmatched out of 2250 segments). Each matched triangle gets a vote for the recorded material.
  932 triangles get votes and none of them is contested. Only `wood` and `concrete` ever occur on Mirage (no metal or glass in 11.5k shots).
* `--islands 2000`: a vertex-connected island of <= 2000 triangles whose votes are all one non-concrete material takes that
  material (crates, doors, boxes). The exception is a triangle where a recorded stop would then have penetrated.
* `--spread`: labels flood into edge-adjacent coplanar triangles under the same stop constraint.
* Everything else is concrete (0).

Holdout (train on 3/4 of the games, test on every 4th game: 632 penetrating + 2858 non-penetrating shots):
| variant | penetrating shots exact | non-penetrating exact |
|---|---|---|
| votes only | 564/632 (89.2 %) | 2857/2858 |
| + coplanar spread | 580/632 (91.8 %) | 2857/2858 |
| + islands <= 2000 | 615/632 (97.3 %) | 2857/2858 |
| islands + spread (used) | 617/632 (97.6 %) | 2857/2858 |
| islands <= 20000 + spread | 617/632 | 2857/2858 |

So a triangle that was never shot in the recordings is right about 97–98 % of the time when a shot hits it. Triangles in
places nobody shot are concrete by default. Wood regions with no recorded bullets are under-labelled, and on those the
simulator stops bullets that the platform would let through.

Residual on all 77 games (in-sample): 11 of 11529 shots differ (`validate/mirage_mesh.py`, see below). They are all at
**double-sided duplicate triangles**: the same three vertices with opposite winding, hit at the same distance. cs2-web keeps
whichever comes first after `bvh.raycast` + stable sort, and the normal of that twin decides the validity test.
`fpssim.penetration.surfaces` orders twins arbitrarily. I tried ordering ties by the three-mesh-bvh slot order
(`tools/mirage_surfaces.py`, `--bvh-ties`), using the BVH replica from `fpssim.meshmove`. It was slightly worse (15 vs 11
mismatches), so the platform's tie order is something else, possibly float-level differences in the three.js distance.
Not resolved. The effect is 0.1 % of shots.

## Validation against the recordings (`validate/mirage_mesh.py`)
`python3 validate/mirage_mesh.py ../ref/assets/mirage_positions.f32 ../ref/assets/mirage_penetration-materials.u8 <rec>... --procs 40 [--vis-step N]`

| check | result | (approx. kit geometry, `tools/approx_geom_err.py`) |
|---|---|---|
| bullet end, no hit and no penetration (77 games) | **9675/9675 exact** (error 0.0000 m) | median 8.7 m |
| penetration, shots with recorded wall penetration (77 games) | 1850/1854 end + segments exact (2244/2250 segments) | – |
| penetration, shots with no penetration | 9668/9675 exact | – |
| visibility, enemy pairs, every frame of games 1–4 (smokes from `tools/grenade_extract.py`) | see below | recall 6.8 % |

Visibility with every 12th frame and no smoke: 581 216 pairs, TP 1148, FN 1, FP 22, so recall 0.9991, precision 0.981 and
pair accuracy 0.99996. Results with smoke and every frame: VIS_RESULT

## Movement (`validate/movement_mesh.py`, games 1–4, 3000 blocks each)
`fpssim/meshmove.py` runs unchanged on Mirage. `tools/meshmove_extract.py` writes `move64.meshmove.npz`, and the BVH order
is cached as `tmp/meshcache/meshbvh_3d6ce1fd21fa8df9_16_32.npz`.
"exact" means position < 0.1 mm and velocity < 1 mm/s. Dust2 figures are in parentheses (docs/movement_mesh.md).

| scenario | n | exact | pos p90 | pos p99 | <1 cm |
|---|---|---|---|---|---|
| moving (no contact/frozen) | 6407 | 86.3 % (86.7) | 0.63 mm | 17.0 mm | 98.3 % (98.3) |
| flat | 2866 | 87.5 % (94.8) | 0.56 mm | 8.6 mm | 99.3 % |
| slope / stairs | 2063 | 93.9 % (92.2) | 0.00 | 4.6 mm | 99.4 % |
| static | 3445 | 88.1 % (94.2) | 0.55 mm | 0.6 mm | 100 % |
| crouch | 103 | 98.1 % | 0 | 1.0 mm | 100 % |
| wall | 264 | 41.3 % (28.7) | 4.4 mm | 40 mm | 97.3 % |
| jump | 161 | 80.1 % (84.8) | 3.7 mm | 61 mm | 93.8 % |
| air | 820 | 82.1 % (80.5) | 3.3 mm | 18.7 mm | 95.2 % |
| land | 130 | 53.8 % (58.0) | 23 mm | 27 mm | 83.1 % |
| player contact | 1001 | 58.9 % (56.4) | 178 mm | 607 mm | 75.5 % |

Mirage is at Dust2 level. Flat and static are a few points lower in "exact" but stay within 1 mm in 92–99 % of blocks;
the sub-mm differences are the same kind as on Dust2. Ladders are not covered: Mirage ladders go through the `Mover`
ladder code, as on the whitebox maps.
Full output: `tmp/mirage_mesh/movement_mesh_mirage.json`.

## Assumptions
* awpy-data release 2000905 is the one cs2-web pins. The later releases may differ, and the byte match confirms 2000905.
* Material ids follow `fpssim.penetration.SURFACE_RULES` (0 concrete, 1 wood, 2 metal, 3 glass), the same as cs2-web.
* Recordings used: all 77 `mirage-cs2-v54` games in `data/maps.json` (events). Only games 1–4 have frames (visibility, movement).
