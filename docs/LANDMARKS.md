# Landmarks

Hand-made models of single buildings: `blender/landmarks/<script>.py` -> `public/assets/landmarks/<name>.glb`, all in one `manifest.json`.
Build all: `blender/landmarks/build_all.sh [--sheet]`; one: `blender -b -P blender/landmarks/salesforce.py -- [--sheet]`.

## Placing

Use `x`, `z`, `heading` (radians) and `base_y` of the **landmark manifest**, not the centre in `public/data/landmarks.json`: that one is the
centre of the outline, these are the origins of the models. The names are the same, so join the two by name to get `replaces`
(the footprints whose generated building must be left out).

`matrix = Compose(1, RotationYawPitchRoll(heading, 0, 0), (x, base_y, z))`, after `__root__` is baked into the vertices as `src/props-dev/loader.ts` does.
Heading 0 = the front (+z) looks north, clockwise. Walls go at least 3 m below the origin. `footprint` is a ring x, z, x, z, ... in world coordinates.

| Name | Script | x | z | heading | base_y | Front | Height | l0 / l1 tris | State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| transamerica_pyramid | transamerica.py | 1156.45 | 1880.43 | 260.5 | 5.45 | Montgomery St | 259.5 | 51478 / 1080 | built, seen in Cycles and Babylon |
| 555_california | california_555.py | 1071.00 | 1540.00 | 350.5 | 14.80 | California St | 239 | 31536 / 860 | built, seen in Cycles |
| salesforce_tower | salesforce.py | 1676.32 | 1285.68 | 315.5 | 4.75 | Mission St | 326 | 69544 / 782 | built, seen in Cycles; crown emission changed after that |
| 181_fremont | fremont_181.py | 1817.00 | 1287.00 | 224.6 | 4.30 | Fremont St | 249 | 23276 / 209 | built, seen in Cycles |
| millennium_tower | millennium.py | 1740.00 | 1357.00 | 315.3 | 4.10 | Mission St | 195.6 | 19946 / 128 | built, seen in Cycles; night windows changed in the script, not built |
| 101_california | california_101.py | 1572.00 | 1636.00 | 350.0 | 3.70 | California St | 188 | 40399 / 703 | built, seen in Cycles; terrace fix in the script, not built |
| ferry_building | ferry_building.py | 1975.50 | 1924.50 | 233.4 | 3.00 | The Embarcadero | 73.6 | - | script only, **never run to the end** |
| sutro_tower | sutro_tower.py | -3224.20 | -2577.00 | 0 | 254.90 | none (three legs) | 297.8 | 44068 / 4383 | built, seen in Cycles |

Position, heading and size come from the USGS lidar of 2023 (each script says what was fitted). Heights are above `base_y`, without lamps.

## Forms, textures, materials

- Three forms, listed in the manifest: `<name>.glb` = the hull, loaded with the first picture (up to 5,000 triangles, own small textures `tex/<name>_far*`
  baked from the near form); `forms` = `<name>_near.glb` and `<name>_mid.glb` with the distance `to` which each is seen. `src/world/landmarks.ts`
  fetches them 250 m before they are needed and compiles them hidden; until a form is ready the coarser one stays. The middle form also throws the shadows
  of the near one. `B.fine = False` in a script is the middle form: leave out what nobody sees from 80 m on.
- The GLBs do not contain textures. They refer to `tex/*.webp` next to them, so load them by URL (not from a blob) and keep the folder together.
  Materials called `lm_*` have the same maps in every building (`sheets` in the manifest names them), but each building has its own copies because of its
  dirt sheet. All of them run on **one** shader program.
- `COLOR_0`: rgb = tint of the neutral sheets, baked occlusion and the dirt of small pieces; alpha = root of the floodlight on small pieces.
- `*_windows`: emissive texture of lit rooms, 0 by day to 1 at night. `*_glow`: lamps, neon, dials, beacons, the same way.
- `clock` in the manifest: centres and directions of the dials; `lm_hands` go by the hour of the game.

## Dirt and floodlight (`weather.py`)

`publish(..., wear=dict(...))` lays the large flat walls of the near form ("patches") into one atlas with a second set of UVs and bakes two pictures of it:

- `tex/<name>_w.webp`: 204 = clean. Rain streaks below sills, cornices and heads, from the depth and width of what sticks out above; a damp dark foot; soot
  in the corners (from the occlusion); 3-6 % between the blocks (`blocks=(length, height, joint, z0)`); patches of repair; bird dirt on ledges; pour joints and
  lime on raw concrete (`lifts=(height, strength)`). `strength` 1 is meant to be seen at 10 m and not at first glance at 80 m.
- `tex/<name>_l.webp`: root of the illuminance over `lux`. The lamps stand in the script (`night()`: positions, candela, cone, area panels in lumen) and are
  rendered once in Cycles with the real shadows of cornices and columns. In the game: albedo x light x `env.night`, 1 lux = 0.0031 (`accents.ts`). No light sources.

`src/world/landmarkWear.ts` is the material plugin that reads both. A building without `wear` runs on the same program with two white pixels.

## Shared code

- `lkit.py`: `Site`, `LM` (builder with tint), `Wall` (u, z, depth on a wall), `Cells` (window cells), `letters`, `publish` (AO, dirt, light, hull bake, GLBs, manifest, sheets), `look`.
- `classic.py`: columns with entasis and capitals, entablatures, balusters, sash windows, doors, rusticated stone, `Rooms` (lit and unlit rooms, pale blinds). `gothic.py`:
  pointed arches, tracery, pinnacles. `serif.py`: roman capitals. `weather.py`: above.
- `textures.py`: the shared sheets; `*_sheets.py`: those of one building. `rooms.py`: lit rooms for the window sheets, rendered once into the scratch folder.

## Looking at them

- `<script>.py -- --look 0,3 [--fast] [--night]`: the views in `EYES` in Cycles on the processor, with the game's ground around the site.
- `node tools/landmark-look.mjs "name=...&eye=...&at=..."`: the published files with the game's materials, on the processor.
- `tools/landmarks.mjs` through `tools/gpu.sh`: in the game. `--shots`, `--same` (near against middle form), `--drive` (toward a building: no hole, no stall),
  `--time` and `--shade` (card time of a building and of its shadows).
