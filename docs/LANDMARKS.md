# Landmarks

Hand-made models of single buildings: `blender/landmarks/<script>.py` -> `public/assets/landmarks/<name>.glb`, all in one `manifest.json`.
Build all: `blender/landmarks/build_all.sh [--sheet]`; one: `blender -b -P blender/landmarks/salesforce.py -- [--sheet]`.

## Placing

Use `x`, `z`, `heading` (radians) and `base_y` of the **landmark manifest**, not the centre in `public/data/landmarks.json`: that one is the
centre of the outline, these are the origins of the models. The names are the same, so join the two by name to get `replaces`
(the footprints whose generated building must be left out).
A new model shows without a data run: `"replaces": {"105612": "painted_ladies", ...}` at the top of the manifest (id of the house in `public/data/buildings`:
name of the model) leaves these houses out, walls, steps, rooms and signs, at every distance (`tile.worker.ts`). Until the next run things at their doors, solid.png,
skyline.png and the lamp map still know the old house. The ground has a hole under its outline, and a neighbour's wall isn't built where the old house hid it.

`matrix = Compose(1, RotationYawPitchRoll(heading, 0, 0), (x, base_y, z))`, after `__root__` is baked into the vertices as `src/props-dev/loader.ts` does.
Heading 0 = the front (+z) looks north, clockwise. Walls go at least 3 m below the origin. `footprint` is a ring x, z, x, z, ... in world coordinates.

| Name | Script | x | z | heading | base_y | Front | Height | near / middle / hull, triangles | MB near + middle | near to / middle to, m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101_california | california_101.py | 1572.00 | 1636.00 | 350.0 | 3.70 | California St | 188.0 | 40399 / - / 703 | 1.02 | 350 |
| 181_fremont | fremont_181.py | 1817.00 | 1287.00 | 224.6 | 4.30 | Fremont St | 249.0 | 23278 / - / 209 | 0.59 | 350 |
| 555_california | california_555.py | 1071.00 | 1540.00 | 350.5 | 14.80 | California St | 239.1 | 31536 / - / 860 | 0.75 | 350 |
| castro_theatre | castro_theatre.py | -1633.24 | -1816.58 | 265.4 | 41.11 | Castro Street | 24.2 | 62981 / 16330 / 248 | 1.84 + 0.51 | 70 / 350 |
| city_hall | city_hall.py | -280.24 | 108.20 | 80.5 | 17.41 | Polk Street | 93.3 | 202962 / 63296 / 3394 | 6.06 + 1.91 | 95 / 420 |
| coit_tower | coit_tower.py | 883.04 | 2678.62 | 346.0 | 85.60 | the steps from the parking circle | 57.6 | 9007 / - / 796 | 0.27 | 600 |
| davies_symphony_hall | davies_hall.py | -405.41 | -71.85 | 80.6 | 17.98 | Van Ness Avenue | 41.5 | 32501 / 6392 / 822 | 1.04 + 0.19 | 85 / 420 |
| emporium_dome | emporium_dome.py | 847.90 | 685.80 | 314.8 | 42.39 | Market Street | 19.3 | 9714 / - / 1332 | 0.26 | 300 |
| ferry_building | ferry_building.py | 1976.22 | 1923.85 | 233.4 | 2.80 | The Embarcadero | 79.9 | 118377 / 33977 / 655 | 3.23 + 0.94 | 80 / 420 |
| flood_building | flood_building.py | 749.22 | 766.51 | 134.8 | 11.60 | Market Street | 68.3 | 123845 / 32669 / 1049 | 3.33 + 0.93 | 85 / 420 |
| grace_cathedral | grace_cathedral.py | 213.28 | 1514.98 | 80.4 | 87.13 | Taylor Street | 81.0 | 85827 / 31340 / 914 | 2.19 + 0.94 | 85 / 420 |
| hallidie_building | hallidie_building.py | 1139.59 | 1328.16 | 170.5 | 11.09 | Sutter Street | 36.5 | 91845 / 13449 / 150 | 2.24 + 0.39 | 85 / 420 |
| millennium_tower | millennium.py | 1740.00 | 1357.00 | 315.3 | 4.10 | Mission St | 196.4 | 19946 / - / 128 | 0.46 | 350 |
| old_mint | old_mint.py | 773.55 | 497.94 | 44.8 | 8.95 | Fifth Street | 32.7 | 59590 / 18356 / 902 | 1.54 + 0.53 | 85 / 420 |
| palace_hotel | palace_hotel.py | 1236.75 | 1080.58 | 314.8 | 6.17 | Market Street | 55.4 | 118865 / 29104 / 280 | 3.13 + 0.79 | 85 / 420 |
| salesforce_tower | salesforce.py | 1676.32 | 1285.68 | 315.5 | 4.75 | Mission St | 327.0 | 69544 / - / 782 | 1.85 | 350 |
| sfmoma | sfmoma.py | 1356.23 | 841.17 | 225.7 | 6.62 | Third Street | 67.5 | 42696 / 10089 / 342 | 1.08 + 0.29 | 85 / 420 |
| st_marys_cathedral | st_marys_cathedral.py | -823.92 | 655.21 | 350.5 | 57.06 | Geary Boulevard | 85.2 | 52512 / 7144 / 498 | 1.46 + 0.23 | 85 / 420 |
| sutro_tower | sutro_tower.py | -3224.20 | -2577.00 | 0.0 | 254.90 | none (three legs) | 298.3 | 44068 / - / 4383 | 1.09 | 900 |
| transamerica_pyramid | transamerica.py | 1156.45 | 1880.43 | 260.5 | 5.45 | Montgomery St | 259.8 | 51478 / - / 1080 | 1.56 | 450 |
| war_memorial_opera_house | opera_house.py | -428.44 | 28.85 | 80.7 | 19.25 | Van Ness Avenue | 48.0 | 92329 / 14051 / 1064 | 2.64 + 0.42 | 85 / 420 |

Position, heading and size come from the USGS lidar of 2023 (each script says what was fitted). Heights are above `base_y`, without lamps.

## Forms, textures, materials

- Three forms. The **hulls** of all buildings (up to 5,000 triangles each) are one mesh with one material, `hulls.glb` and `tex/hulls_{c,n,m,g}.webp`, made by
  `atlas.py` from the single `<name>.glb` after every publish: one binding for all of them in the picture and one in each shadow map. `hulls` in the manifest
  says which run of indices is whose, and its box in the world; `src/core/view.ts` (`Pieces`) leaves out what lies outside the picture or behind the
  horizon, `src/world/landmarks.ts` what shows a finer form. Glow strength and lamps are in the second UV (below zero, landmarkWear.ts).
  Before the first picture only `hulls_first.glb` and its sheets in a quarter of the size are fetched (0.4 MB instead of 1.5); once it stands, the good ones take their place: the mesh is exchanged, the material stays and
  gets the good sheets in the place of the small ones (`sharper`, src/core/net.ts), because new textures would cost a frame of 80 ms.
- `forms` = `<name>_near.glb` and `<name>_mid.glb` with the distance `to` which each is seen. `src/world/landmarks.ts` fetches them 250 m before they are
  needed (before the first picture: only within that distance) and compiles them hidden; until a form is ready the coarser one stays. The middle form also throws
  the shadows of the near one. Nothing is asked per frame while no such edge can have been reached. `B.fine = False` in a script is the middle form: leave out
  what nobody sees from 80 m on.
  Every change of form counts up `news`, so the hulls and near pieces keep their choice while the view stays in its room (docs/WORKING.md, "Room").
- **The hulls' own sheets.** `bake_far` (`lkit.py`) photographs the near form onto the hull: colour, normal, roughness and night. Three things went wrong here and are checked now:
  a hull face without an area in the sheet shows its corner texel (`flat_uv` gives every face one); a slot of one colour (red letters, plain glass) has to be marked as used, or
  the smaller sheets smear their neighbours over it (`atlas.py`); a night sheet at half size turns rows of windows into a smear and saves nothing, since the game loads only the
  sheets of all hulls together. `hulls_g` and the `_far_e` of a tower are therefore as large as the colour sheet.
- A picture (`hud=0` in the address) never has a street on the screen; `landmarks.ts` takes it as a finished visit (`PICTURE`) and swaps the first sheets for the good ones.
  Before that change every picture of the skyline at night showed the quarter-size sheets, a visit did not.
- `to` of the near form: 350 m for a tower is too near, its windows are told apart much further. The six towers have 800 m.
- The GLBs do not contain textures. They refer to `tex/*.webp` next to them, so load them by URL (not from a blob) and keep the folder together.
  Materials called `lm_*` have the same maps in every building (`sheets` in the manifest names them), but each building has its own copies because of its
  dirt sheet. All of them run on **one** shader program.
- `COLOR_0`: rgb = tint of the neutral sheets, baked occlusion and the dirt of small pieces; alpha = root of the floodlight on small pieces.
- `*_windows`: emissive texture of lit rooms, 0 by day to 1 at night. `*_glow`: lamps, neon, dials, beacons, the same way.
- `*_rooms_windows`: glass at eye height with a room behind it that has depth. The pictures are those of the houses (`facades/rooms.bin`, the scene's texture "facade
  rooms"), so they cost nothing more; `rooms` in the manifest's `sheets` gives size, four pictures and strength, and `landmarkWear.ts` draws them in the program all
  landmarks share. The whole part of u says which picture, lit or not, turned or not, and the colour of the light. In a script: `Hall` (offices, foyers) and
  `Store` (shops) in `classic.py`. The hull gets the mean colour of the picture times the colour of the lamp, room by room (`ROOM_MEAN`, `HALL_MEAN` in `lkit.py`), so a
  front keeps its look when the form changes. Windows higher up keep their painted rooms. `Lobby` in `classic.py` is a hall with pictures of its own (`halls.py`).
- Sheets of single buildings, all in the one program: `mission` (cast ornament of Mission Dolores, `churri.py` through `reliefs.py --mission`), `clay` (barrel tiles in the left
  half, weathered boards in the right one, `mission_sheets.py`), `copper`, `museum`, `lady_*`, `coit_*`, `grace_*`. `lm_precast` and `lm_engraved` take no dirt sheet: walls of
  towers and lettering cut in stone.
- `clock` in the manifest: centres and directions of the dials and the measures of the hands; the page makes the hands from them, by the hour of the game.
- Cloth (`double=True`) has a back of its own in the file. A material lit from both sides, or one with other maps, would need a second program, made while somebody walks up.
  `late.mjs` of the lead lists such programs.

## Dirt and floodlight (`weather.py`)

`publish(..., wear=dict(...))` lays the large flat walls of the near form ("patches") into one atlas with a second set of UVs and bakes two pictures of it:

- `tex/<name>_w.webp`: 204 = clean. Rain streaks below sills, cornices and heads, from the depth and width of what sticks out above; a damp dark foot; soot
  in the corners (from the occlusion); 3-6 % between the blocks (`blocks=(length, height, joint, z0)`); patches of repair; bird dirt on ledges; pour joints and
  lime on raw concrete (`lifts=(height, strength)`). `strength` 1 is meant to be seen at 10 m and not at first glance at 80 m.
- `tex/<name>_l.webp`: root of the illuminance over `lux`. The lamps stand in the script (`night()`: positions, candela, cone, area panels in lumen) and are
  rendered once in Cycles with the real shadows of cornices and columns. In the game: albedo x light x `env.night`, 1 lux = 0.0031 (`accents.ts`). No light sources.
  Floodlights stand low and near (10 to 15 m before a front), so that a wall is brightest near its foot and dim at the cornice; `under` (0.45) takes light off
  the undersides. The log lists the mean lux by side and height. City Hall 20-30 at the foot, 50 on the dome; Ferry tower 25; Grace 20.

`src/world/landmarkWear.ts` is the material plugin that reads both. A building without `wear` runs on the same program with two white pixels.

At night, look at every landmark from just outside its `to` next to the near form from the same spot: rows of windows, colour of the light and lettering have to stay.

## Open points for the map data

For the next common build of buildings, ground and lamp map (heights in the city's metres, coordinates x, z):

1. **St. Mary's Cathedral.** `replaces` in `landmarks.json` holds "147" alone; "942" (church, base 62.66, tile -4_2) is the podium of the same building and
   has to be in it too, or a plain block stands in the model. The model brings its own podium, so the ground needs a surface to walk on at **66.66** inside
   (-819.6, 747.2) (-859.1, 740.6) (-850.7, 690.1) (-869.5, 687.0) (-864.5, 657.3) (-881.6, 654.4) (-878.6, 636.9) (-861.6, 639.7) (-856.8, 611.2)
   (-779.9, 624.0) (-784.6, 652.5) (-766.2, 655.6) (-769.1, 673.2) (-787.6, 670.1) (-792.5, 699.8) (-811.2, 696.7), and at 67.42 in the square of
   70.6 m under the slab. The first two corners are the edge toward Geary Boulevard.
2. **War Memorial Opera House.** The mapped stair (surface `stairs`) with the corners (-371.3, 38.3) (-371.6, 40.5) (-376.9, 39.6) (-376.5, 37.4), from 18.88 up
   to 20.71, lies on top of the front steps of the model: leave it out, sidewalk instead. The steps are part of the model (top at 20.83).
3. **Castro Theatre.** Light of the neon sign on the pavement, for the lamp map, after dark only: red #ff2e1c round (-1658.3, -1811.3) and pink #ff5a6a round
   (-1657.9, -1817.1) under the marquee; 40 lux in the middle on the ground, half of it at 3 m, nothing beyond 9 m, and nothing behind the front
   of the theatre. The lamps hang at 46.4 (marquee) and 51.3 to 62.1 (sign).
4. **Emporium.** Round the dome (846.7, 685.6; radius 16.4 m) lies an open well with its floor at 42.3 m, out to about 20 m. Building 3705050 (845 Market Street)
   fills it with higher roofs, and its part of 55.47 m is the dome itself as a box: leave that part out and cut the well out of the others.

5. **Ferry Building.** Building ow1189071405 (387 m2, 11.2 to 12.0 m) stands inside the model: into `replaces` with it.
6. **Mission Dolores.** The ground has two terraces with walls (tops 1.1 and 1.9 m above 23.5) where the twelve steps of the basilica are: leave ground and walls out inside
   the model's outline, it brings its own floor.
7. **Embarcadero Center.** Building 734 stands inside number four, 477 is the Hyatt Regency.

The ground under a replaced house is open. A model brings a floor that has the height of the street at its edge: `open_ground` in `classic.py`.

## Putting things near a landmark: `pipeline/landmark_mask.py`

`inside(x, z, margin)` names the landmark whose walls, rooms or fences are at a spot; `floor(x, z)` is the height of its own steps, plinth or paving there; `over(x, z)` of
what hangs above. Everything that places trees, props, lamps or items asks it. Steps, the plinth of St. Mary's, passages and the yard of the Old Mint are not inside. The answers lie
in `landmark_mask.npz`; make it again when a landmark or the ground round it has changed (the first lines of the script say how).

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
