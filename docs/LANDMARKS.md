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

## LODs, textures, materials

- `<name>.l0` near, `<name>.l1` from `lods[0].to` = 350 m on: a plain hull with textures baked from l0. Sutro Tower: from 900 m on, no baked textures.
- The GLBs do not contain textures. They refer to `tex/*.webp` next to them, so load them by URL (not from a blob) and keep the folder together.
  Materials called `lm_*` and `aviation_glow` are the same in every GLB: share one instance per name.
- `COLOR_0` tints the neutral sheets and holds baked occlusion; without it everything is light grey.
- `*_windows`: emissive texture of lit rooms, scale it from 0 (day) to 1 (night). `*_glow`: lamps, crown, beacons, scale them the same way.
  Both come out of the loader at full strength, so set `emissiveIntensity = 0` by day. No light sources in the files.

## Shared code

`lkit.py`: `Site`, `LM` (builder with tint), `Wall` (u, z, depth on a wall), `Cells` (window cells), `publish` (AO, LOD1 bake, GLB, manifest, sheets).
`textures.py`: the sheets. `rooms.py`: lit rooms for the window sheets, rendered once into the scratch folder.
