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
| 101_california | california_101.py | 1572.00 | 1636.00 | 350.0 | 3.70 | California St | 188.0 | 44433 / - / 703 | 1.11 | 800 |
| 181_fremont | fremont_181.py | 1817.00 | 1287.00 | 224.6 | 4.30 | Fremont St | 249.0 | 23802 / - / 209 | 0.60 | 800 |
| 555_california | california_555.py | 1071.00 | 1540.00 | 350.5 | 14.80 | California St | 237.2 | 36888 / - / 860 | 0.83 | 800 |
| asian_art_museum | asian_art_museum.py | -1.18 | 220.56 | 260.7 | 19.70 | Larkin Street | 33.6 | 119072 / 19869 / 520 | 3.20 + 0.54 | 85 / 420 |
| bill_graham | bill_graham.py | -112.30 | -24.40 | 350.6 | 18.75 | Grove Street | 36.6 | 83729 / 14356 / 632 | 2.00 + 0.41 | 85 / 350 |
| castro_theatre | castro_theatre.py | -1633.24 | -1816.58 | 265.4 | 41.11 | Castro Street | 24.2 | 62981 / 16330 / 248 | 1.66 + 0.44 | 70 / 350 |
| city_hall | city_hall.py | -280.24 | 108.20 | 80.5 | 17.41 | Polk Street | 93.3 | 217614 / 65948 / 3394 | 6.36 + 1.92 | 95 / 420 |
| coit_tower | coit_tower.py | 883.04 | 2678.62 | 346.0 | 85.60 | the steps from the parking circle | 57.6 | 9007 / - / 796 | 0.26 | 600 |
| davies_symphony_hall | davies_hall.py | -405.41 | -71.85 | 80.6 | 17.98 | Van Ness Avenue | 41.5 | 28505 / 6392 / 822 | 0.68 + 0.16 | 85 / 420 |
| dewey_monument | dewey_monument.py | 744.92 | 1075.80 | 170.5 | 23.75 |  | 30.2 | 45711 / 5185 / 458 | 1.20 + 0.16 | 70 / 360 |
| embarcadero_four | embarcadero_four.py | 1747.47 | 1873.63 | 350.6 | 3.20 | Clay Street | 173.7 | 112109 / 28431 / 264 | 2.33 + 0.76 | 60 / 800 |
| embarcadero_one | embarcadero_one.py | 1431.06 | 1828.14 | 350.6 | 3.40 | Clay Street | 173.7 | 123004 / 30356 / 333 | 2.54 + 0.79 | 60 / 800 |
| embarcadero_three | embarcadero_three.py | 1639.99 | 1857.10 | 350.6 | 3.20 | Clay Street | 126.1 | 122884 / 25694 / 217 | 2.55 + 0.68 | 60 / 800 |
| embarcadero_two | embarcadero_two.py | 1535.82 | 1841.98 | 350.6 | 3.30 | Clay Street | 126.1 | 132875 / 26745 / 265 | 2.71 + 0.70 | 60 / 800 |
| emporium_dome | emporium_dome.py | 847.90 | 685.80 | 314.8 | 42.39 | Market Street | 19.3 | 9714 / - / 1332 | 0.21 | 300 |
| fairmont | fairmont.py | 520.71 | 1573.65 | 260.3 | 66.50 | Mason Street | 102.1 | 147455 / 47975 / 1220 | 3.85 + 1.23 | 110 / 600 |
| ferry_building | ferry_building.py | 1976.22 | 1923.85 | 233.4 | 2.80 | The Embarcadero | 79.9 | 117253 / 32853 / 1883 | 2.80 + 0.77 | 80 / 420 |
| flood_building | flood_building.py | 749.22 | 766.51 | 134.8 | 11.60 | Market Street | 68.3 | 123918 / 32669 / 1049 | 3.01 + 0.86 | 85 / 420 |
| grace_cathedral | grace_cathedral.py | 213.28 | 1514.98 | 80.4 | 87.13 | Taylor Street | 81.0 | 100618 / 31340 / 914 | 2.53 + 0.91 | 85 / 420 |
| hallidie_building | hallidie_building.py | 1139.59 | 1328.16 | 170.5 | 11.09 | Sutter Street | 36.5 | 90166 / 11770 / 150 | 1.50 + 0.25 | 85 / 420 |
| hyatt_regency | hyatt_regency.py | 1769.58 | 1794.82 | 350.6 | 3.30 | the plaza side | 77.8 | 89693 / 38589 / 205 | 1.94 + 0.85 | 70 / 450 |
| millennium_tower | millennium.py | 1740.00 | 1357.00 | 315.3 | 4.10 | Mission St | 195.7 | 23034 / - / 128 | 0.54 | 800 |
| mission_dolores | mission_dolores.py | -946.55 | -1556.66 | 85.4 | 23.50 | Dolores Street | 41.5 | 141176 / 24453 / 1019 | 4.32 + 0.79 | 80 / 420 |
| old_mint | old_mint.py | 773.55 | 497.94 | 44.8 | 8.95 | Fifth Street | 32.7 | 59590 / 18356 / 902 | 1.45 + 0.50 | 85 / 420 |
| painted_ladies | painted_ladies.py | -1477.40 | -232.19 | 260.5 | 60.00 |  | 18.2 | 175767 / 22076 / 433 | 4.35 + 0.50 | 62 / 380 |
| palace_hotel | palace_hotel.py | 1236.75 | 1080.58 | 314.8 | 6.17 | Market Street | 55.4 | 118865 / 29104 / 280 | 2.69 + 0.70 | 85 / 420 |
| peace_pagoda | peace_pagoda.py | -1220.56 | 745.65 | 80.5 | 46.90 |  | 30.6 | 30070 / 9790 / 1512 | 0.85 + 0.30 | 90 / 420 |
| salesforce_tower | salesforce.py | 1676.32 | 1285.68 | 315.5 | 4.75 | Mission St | 326.0 | 74514 / - / 782 | 1.43 | 800 |
| sentinel_building | sentinel_building.py | 958.20 | 2030.55 | 0.0 | 9.80 | the round tower | 36.4 | 77808 / 10688 / 818 | 2.06 + 0.33 | 85 / 420 |
| sfmoma | sfmoma.py | 1356.23 | 841.17 | 225.7 | 6.62 | Third Street | 67.5 | 41901 / 10089 / 342 | 0.98 + 0.27 | 85 / 420 |
| st_francis | st_francis.py | 629.39 | 1056.25 | 80.5 | 21.00 | Powell Street | 66.8 | 159098 / 56478 / 468 | 3.91 + 1.44 | 85 / 420 |
| st_marys_cathedral | st_marys_cathedral.py | -823.92 | 655.21 | 350.5 | 57.06 | Geary Boulevard | 85.2 | 52608 / 7144 / 498 | 1.18 + 0.20 | 85 / 420 |
| sutro_tower | sutro_tower.py | -3224.20 | -2577.00 | 0.0 | 254.90 | none (three legs) | 298.3 | 44068 / - / 4383 | 1.09 | 900 |
| transamerica_pyramid | transamerica.py | 1156.45 | 1880.43 | 260.5 | 5.45 | Montgomery St | 259.4 | 53078 / - / 1080 | 1.56 | 800 |
| veterans_building | veterans_building.py | -436.87 | 137.37 | 80.7 | 19.25 | Van Ness Avenue | 34.5 | 85760 / 14789 / 1096 | 2.23 + 0.43 | 85 / 420 |
| war_memorial_opera_house | opera_house.py | -428.44 | 28.85 | 80.7 | 19.25 | Van Ness Avenue | 48.0 | 88947 / 14049 / 1120 | 2.27 + 0.41 | 85 / 420 |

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
  By day the room has its own light, 500 lux on the day's scale (`DAY_ROOM`), a fortieth of the plaza's or less, and the part `day` of its lamps at two thirds of
  their power (`DAY_LAMPS`; that part is most of what one sees of a lobby by day); the glass mirrors the sky and, with the houses'
  `mirrorCity` (`buildings/mirror.ts`, the city's light from the haze plugin), the houses, trees, cars and street across from it, and the room loses what it mirrors.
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
  lime on raw concrete (`lifts=(height, strength)`); rain thrown up from the pavement on plaster, a darker band with a ragged top and drops above it
  (`splash=(height, strength)`, Mission Dolores: 40 cm). `strength` 1 is meant to be seen at 10 m and not at first glance at 80 m.
- `tex/<name>_l.webp`: root of the illuminance over `lux`. The lamps stand in the script (`night()`: positions, candela, cone, area panels in lumen) and are
  rendered once in Cycles with the real shadows of cornices and columns. In the game: albedo x light x `env.night`, 1 lux = 0.0031 (`accents.ts`). No light sources.
  Floodlights stand low and near (10 to 15 m before a front), so that a wall is brightest near its foot and dim at the cornice; `under` (0.45) takes light off
  the undersides. The log lists the mean lux by side and height. City Hall 20-30 at the foot, 50 on the dome; Ferry tower 25; Grace 20.
  `floor=[(x0, y0, x1, y1, z)]` in what `night()` returns is a pale plane that throws the light of a canopy back up (Fairmont).
- **One hue** (`lighthue.py`). The dark parts of such a sheet lose their hue in the small packed picture and turn blotchy, green and red. So `lkit` measures whether all lamps of a building have
  about the same hue (`spread` below 0.2, 14 landmarks); then `one` and `color` stand under `wear` in the manifest, the shader takes only the brightness from the sheet, and `lux` is scaled to fit.
- **On the ground** (`groundlight.py`). The same lamps, the light of open shops and what comes through glass, thrown on the pavement cell by cell with the building's own shadows: `<script>.py -- --ground`
  writes `ground/<name>.npz`, `pipeline/landmark_light.py` puts all of them into one file, `pipeline/nightlight.py` adds it to the lamp map as light of houses. A landmark's own walls take from the
  map only the light of the street (`ownLight` in `landmarks.ts`, `haze.ts`): their own lamps are in the sheet already.

`src/world/landmarkWear.ts` is the material plugin that reads both. A building without `wear` runs on the same program with two white pixels.

Faces that are not flat, and those too small for a patch, carry the light on their corners. The corners of a warped face lie on or below its triangles: there
the light is read a few centimetres above the surface (`warped()`), and on a curved surface neighbours share one value (`joined()`). Engraved letters are taken off the
sheet and moved with the whole letter while it is baked (`sunk()`), or their marks end up on the wall around them.

The middle form reads the sheet of the near form, for faces that lie in one of its patches where the patch is painted (`Patches.cover`). Faces that hang over
the edge of their patch take the light of their corners instead; `publish` prints how many, and `<script>.py -- --cover` prints it (and the warped faces of
both forms) without publishing. A fault here shows at night as dark pieces from `mid` on.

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
3. **Castro Theatre.** The light of the neon sign on the pavement comes from `groundlight.py` now (202 lux under the marquee); nothing of it by hand.
4. **Emporium.** Round the dome (846.7, 685.6; radius 16.4 m) lies an open well with its floor at 42.3 m, out to about 20 m. Building 3705050 (845 Market Street)
   fills it with higher roofs, and its part of 55.47 m is the dome itself as a box: leave that part out and cut the well out of the others.

5. **Ferry Building.** Building ow1189071405 (387 m2, 11.2 to 12.0 m) stands inside the model: into `replaces` with it.
6. **Mission Dolores, Fairmont.** They bring no floor: the ground reaches their walls (`pipeline/ground_keep.json`). At Mission Dolores the twelve steps of the basilica are the
   model's, so no terraces there; its door on 16th Street has a step for a pavement at 24.5.
7. **Embarcadero Center.** Building 734 stands inside number four, 477 is the Hyatt Regency.

The ground under a replaced house is open, and the old outline is seldom the new one. Either the ground is filled up to the new walls, or the model brings paving:
`ground_gaps(name, area)` in `classic.py` finds the pieces of an area that have neither ground nor a neighbour's house, `open_ground` lays a floor over them that has the height of the
ground at its edge (Veterans Building; the Embarcadero and the Hyatt have their own, `apron`). It reads the ground round the site, `ctx/<name>.npz`, so build again when the ground changed.

Walls go at least 0.5 m below the lowest ground at their foot. A base that stands out of its wall needs its top and its corners (`plinth(..., back, ends)`), and what stands under a
window sill must not be cut with the window (`rustic(..., fill=True)`): backs of faces aren't drawn, so through a slit of 2 cm one sees the sky.

## Putting things near a landmark: `pipeline/landmark_mask.py`

`inside(x, z, margin)` names the landmark whose walls, rooms or fences are at a spot; `floor(x, z)` is the height of its own steps, plinth or paving there; `over(x, z)` of
what hangs above. Everything that places trees, props, lamps or items asks it. Steps, the plinth of St. Mary's, passages and the yard of the Old Mint are not inside. The answers lie
in `landmark_mask.npz`; make it again when a landmark or the ground round it has changed (the first lines of the script say how).

For somebody on foot the same mask goes into `assets/landmarks/walls.bin` (`SF_OUT=<public/data> pipeline/landmark_walls.py <assets/landmarks>`, right after the mask): the edges between where
the walker can go and where not as lines in world metres, and the heights of the models' own paving, steps and plinths as runs of 0.25 m cells. `src/player/walls.ts` fetches
it once, when one first comes near a landmark. The script's first lines describe the file. The ground it measures steps against is the walker's
(height.bin and the kerbs of surface.png, as `walkAt`), so the file belongs to the `public/data` of the round it ships with: build it again whenever height.bin changes.

## Shared code

- `lkit.py`: `Site`, `LM` (builder with tint), `Wall` (u, z, depth on a wall), `Cells` (window cells), `letters`, `publish` (AO, dirt, light, hull bake, GLBs, manifest, sheets), `look`.
- `classic.py`: columns with entasis and capitals, entablatures, balusters, sash windows, doors, rusticated stone, `Rooms` (lit and unlit rooms, pale blinds). `gothic.py`:
  pointed arches, tracery, pinnacles. `serif.py`: roman capitals. `weather.py`: above.
- `textures.py`: the shared sheets; `*_sheets.py`: those of one building. `rooms.py`: lit rooms for the window sheets, rendered once into the scratch folder.

## Looking at them

- `<script>.py -- --look 0,3 [--fast] [--night] [--mid]`: the views in `EYES` in Cycles on the processor, with the game's ground around the site. `--mid`: the middle form, with the sheet of the near one. `--at
  "x,y,1.7:tx,ty,1.0:75 ..."` instead: other eyes, places in metres of the model, 1.7 m above the ground, looking at a point, angle of view.
- `node tools/landmark-look.mjs "name=...&eye=...&at=..."`: the published files with the game's materials, on the processor.
- `node tools/landmark-writes.mjs <url> name,name`: what is written to the card after its first draw (dear on a Mac, WORKING.md). Meshes and index lists go there once and whole; only the
  hands of the clocks are written again, 4 kB every half minute of the game. The longest index list is City Hall's stone with 333,000 numbers; keep each material below 500,000.
- `tools/landmarks.mjs` through `tools/gpu.sh`: in the game. `--shots`, `--same` (near against middle form), `--drive` (toward a building: no hole, no stall),
  `--time` and `--shade` (card time of a building and of its shadows).
