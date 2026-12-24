# Architecture and data contracts

> This describes the map's data and the first version of the game (`src/`, Babylon.js). The game now runs on an engine of its own, `engine/` (WebGPU, no Babylon.js), which is fed from the
> same data: see `engine/CONTRACT.md`.

Goal: a **hyper-realistic**, drivable San Francisco from Corona Heights to the Financial District in
Babylon.js (WebGL2, runs in a normal desktop browser). Fast day/night cycle, working street lights and
traffic lights, stop signs and signals where they really are. Later: a playable character and a
Porsche-style coupe.

Quality bar: at street level, a still from the game should pass for a photo at a glance. When accuracy
and prettiness conflict on *where things are*, accuracy wins. Never invent the position of a signal or a
stop sign when the data has one.

## Frame

`pipeline/common.py` is the source of truth. World = UTM 10N (EPSG:26910) minus (551424, 4181376), metres.
`x` east, `z` north, `y` up (NAVD88). That is Babylon's default **left-handed** frame; do not flip.
Headings: radians, 0 = +z (north), clockwise seen from above (so +x is pi/2); this is Babylon's `rotation.y`.
Front faces: Babylon's default left-handed convention: **counter-clockwise as seen from outside** (on the ground,
seen from above with x right and z up; `CreateGround` does the same). Verified by rendering one triangle of each
winding with back-face culling on. Check with back-face culling **on**.

Core: x in [-3584, 2304], z in [-3328, 2560] (`pipeline/common.py` and `src/core/extent.ts`, the only two places that say so). Tiles are 256 m; tile `(i,j)` covers `[i*256,(i+1)*256)`,
i in -14..8, j in -13..9, id `"{i}_{j}"`, e.g. `-8_-6` is Corona Heights and `7_7` the Ferry Building.
Tile geometry is stored in **tile-local** coordinates for x and z (subtract i*256, j*256); y stays absolute.

Handy places (x, z), measured: Twin Peaks (-2747,-2784) and (-2772,-2975); Sutro Tower (-3224,-2577); Corona Heights summit (-1986,-1456); Castro & Market (-1675,-1742); Alamo Square (-1600,-230);
Painted Ladies (-1469,-234); City Hall (-282,108); Van Ness & Market (-281,-350); Union Square (745,1075); Fourth & Market (894,834);
Transamerica Pyramid (1157,1884); Salesforce Tower (1677,1285); Ferry Building (1976,1924).

## Layout and ownership

| Path | What | Owner |
| --- | --- | --- |
| `pipeline/common.py`, `heightfield.py`, `fetch_city.py` | frame, base heights, downloads | lead |
| `pipeline/ground*.py` | ground surfaces, bridges, backdrop terrain, aerial colour map | GROUND |
| `pipeline/streets*.py` | road graph, markings, signals, signs, lamps, trees, furniture placement | STREETS |
| `pipeline/buildings*.py`, `lidar*.py` | building shapes and attributes | BUILDINGS |
| `src/buildings/`, `blender/facades/` | building geometry generator, facade material and textures | FACADES |
| `blender/props/`, `blender/landmarks/` | street furniture, trees, parked cars, landmark models | PROPS |
| everything else in `src/`, `tools/`, configs | engine, sky, light, streaming, UI | lead |

Generated output goes to `public/data/` and `public/assets/` and is git-ignored: commit the scripts.
Raw downloads live in `~/scratch-ref/sf-drive/raw`, scratch output in `~/scratch-ref/sf-drive/work`.

## Binary mesh format `SFM1` (`.sfm`)

Little endian: `"SFM1"`, `uint32 jsonLength`, JSON (space-padded to a multiple of 4), then buffers.
```
{ "meshes": [ { "name": "road", "material": "asphalt", "vertices": 123, "indices": 456,
    "attributes": { "position": {"offset":0,"type":"f32","size":3},
                    "normal":   {"offset":..,"type":"i8n","size":4},     // normalised, 4th byte 0
                    "color":    {"offset":..,"type":"u8n","size":4},
                    "uv":       {"offset":..,"type":"f32","size":2} },
    "index": {"offset":..,"type":"u32"} } ], "bounds": [minx,miny,minz,maxx,maxy,maxz] }
```
Offsets are relative to the first byte after the JSON and are multiples of 4. Attributes are optional except
`position`. Writer: `pipeline/sfm.py`. Reader: `src/core/sfm.ts`. The dev server sends gzip.

Large files that are read in a worker have a small form (`pipeline/sfm_small.py`, `src/core/sfmSmall.ts`; `sfm.read` in Python unfolds it as well):
corners in the order of their first use, only differences are written, folded (zigzag) and with the low bytes before the high ones. It packs to a
quarter to a half of the plain form. Types: `z16` positions in steps of `step` metres after `from` (`z24` where the jumps are longer), `z8` bytes, `same` one value for all corners, `up` normals that never point down (x and z, y follows), `stretch`
the backdrop's UVs, worked out from x and z; index `z16` = distance behind the highest corner so far. A mesh with `blocks` instead of attributes holds
outlines of houses with foot and top, from which the reader builds walls and roofs.
The ground's tiles, paint and wear stay plain in `public/data`; `tools/squeeze_ground.py` gives them this form in every play copy (`tools/play.sh`), 4 mm exact, 2 mm in height.

## Outputs

### The data steps, in order
Many steps read what others write, and some change a file of another in place, so after a change run what follows it in this list, in this order. A `+` joins steps that can run at the same time.
On its own data: `SF_RAW`, `SF_WORK`, `SF_OUT` (and `ITEMS_OUT`) name the folders; copies of `work` and `data`, never the live ones. About an hour from step 2 on with 6 processes.

1. `ground.py` (all of it, or from the first step that changed): without its tiles nothing below knows its height.
2. `buildings.py --reuse`: tiles, and through `buildings_doors.py` `WORK/doors.json`, `driveways.json`, `lotline.json`, `shops.json`. If garages or steps have moved, the front yards and lowered kerbs no longer fit: `ground.py --from yards` again.
3. `lots_layout.py`: `WORK/lots.json`, before the cars park in it.
4. `streets.py`: road graph, signals, `props`, `markings`, lamps. It writes `props` and `markings` anew, therefore always followed by the next three.
5. `ground_extras.py`: puts the railings of public stairs and station wells back into `markings` (and stairs and pools into the ground).
6. `trees_clear.py`: once, it changes the trees in `props` in place.
7. `roadwear.py`, whole: the beds of soil follow the trees, the oil and the lines of the car parks `lots.json`. Writes `wear` and `roadmap.png`.
8. `occluders.py` + `wires.py` + `skyvis.py` + `billboards.py`.
9. `node tools/turns.mjs <data> <file> && turns.py <file>`: the curves through the junctions, from the new road graph.
10. `items_fixtures.py`, then `items_place.py` + `buildings_skyline.py`. New kinds of things need `blender/items/bundle.py` and `publish.sh` before.
11. `walks.py`: goes round everything that stands on the pavement, so after items and trees. It ends with `walk_things.py` (`walks/`, what single people step around); when only things have moved, that one alone is enough, half a minute.
12. `node tools/halts.mjs <data>`: after turns and walks.
13. `landmark_light.py`, `nightlight.py`: last of all, `streets.py` has written the lamp map without shops, homes and landmarks.
14. The player's `shops.bin` whenever `shops.json` has changed; `tools/squeeze.py <data>` on the copy that is played.

`billboards.py`, `buildings_skyline.py` and `walks.py` look for `assets` beside the data folder: put links there. The same input must give the same output on every run: no step may depend on the order of a `set`.

### GROUND
- **Heights for anything that lies or stands on the ground: `from ground_height import road_y, walk_y, ground_y`**
  (`pipeline/ground_height.py`; world x, z, arrays or numbers, NaN where there is no such surface, `normal=True` for normals too).
  They read the triangles of `public/data/ground/*.sfm`, so they are exact; run them after `ground_mesh.py`. `deck_y` is for the freeways.
- `pipeline/ground.py` runs all steps in order; its head says what each one reads and writes.
- `WORK/ground_h_final.npy`: 1 m grid, same shape as `ground_h.npy`, for uses that need no more than 3 cm on the street:
  roads with crown and gutters, the paving's level less `CURB_H = 0.15`, lots at their own level behind retaining walls.
- Cross-section (`pipeline/ground_profile.py`, a function of the plan): crown after the lidar, 1.5 to 5.5 % of the half width, none in
  junctions; the last 0.5 m a gutter 2 cm deep; kerb 15 cm high, its face leaning back 1 : 6 with an edge of 3 cm radius, so the kerb
  line in plan (`WORK/surfaces.pkl`, `kerbs`: segments with the block on the left) is the foot of the kerb and the joint with the sidewalk
  17 cm behind it; ramps (`WORK/ground_ramps.pkl`) 1.22 m wide, 1.83 m long, flared, with a lip of 6 mm.
- `public/data/height.bin` + `height.json`: the final surface for the game (2 m grid, uint16 quantised).
- `public/data/surface.png`: 1 m/px, one channel, class of the ground at each point:
  0 other/lot, 1 road, 2 sidewalk, 3 island/median, 4 park grass, 5 bare rock/dirt, 6 water, 7 path/plaza/car park/alley, 8 building.
- `public/data/ground/{id}.sfm`: meshes by material: `asphalt`, `sidewalk`, `sidewalk_brick` (Market Street),
  `curb`, `tactile` (dome plates of kerb ramps), `lot`, `grass`, `dirt`, `rock`, `path` (also the mesh named `ramp`), `water`,
  `structure` (retaining walls, elevated freeway decks and columns).
  No ground inside the houses but for a rim of 0.4 m, and none at all up to 6 m behind the shops' windows (`under_houses()` in `ground_mesh.py`, from
  `public/data/buildings` and `WORK/shops.json`: run it again when those change). Car parks, alleys and service ways are asphalt (`parking` in
  `WORK/surfaces.pkl`), the strip in front of a shop is concrete; a lot has a lawn only where the picture from the air is green (`src/world/lawn.ts`),
  and one without is named `yard`, so that no blades are sown there.
  Conforming to the hills, vertices no more than about 4 m apart on slopes, no cracks between tiles or
  materials, normals from the smooth surface. Ground shaders use world x/z; UVs in metres exist on `sidewalk`, `sidewalk_brick`
  (along and away from the block side's kerb), `curb` (along the ring; up the face and over the top, 0 at the foot, 0.17 at the edge),
  `tactile` (from the plate's corner: 1.22 along the kerb, 0.61 up the ramp), `ramp` (from the middle of its foot: across, up) and
  `structure` (below). Numbers that the shader (`src/world/groundMaterial.ts`) reads from UVs:
  `asphalt` v = 1 + metres to the kerb, at most 5; `path` u = 0 concrete, 1 asphalt (parks, car parks, alleys, below freeways), 2 bark, 3 ivy, 4 gravel, 5 soil with weeds,
  6 slabs in panels (v = direction in radians + 4 * brightness 0 to 7), 7 brick (v the same way, variant 1 with bands), 8 stripes of setts (variant 1 wide, 2 sawn stone 60 x 40 cm in courses, 3 one course of darker stones);
  walls u along, v = height above the foot + 16 n, on level tops 8 + metres across + 16 n, with n = 1 + material + 8 * colour, materials 0 poured
  concrete, 1 the same with the marks of boards, 2 stucco, 3 brick, 4 stone (`pipeline/ground_walls.py`),
  5 granite in slabs (colour 0 grey, 1 tan, 2 dark), 6 a station's tiles (u = metres from the daylight; the shader makes it dark there and lit further in); decks u along, v = height on parapets,
  4 + height on girders, -1 - height on columns, on undersides u along and v across the roadway.
  Paving next to a lawn has an attribute `edge` (1 at the lawn, 0 from 12 cm on); the tile worker adds 0.4 of it to `kind`.
- `public/data/roadmap.png` (`pipeline/roadwear.py`, 2 m/px): red metres to the kerb, green to the next wall, blue age of the asphalt
  (more than 1.5 m off the road: how bare the ground is, 0 paving and lawns, 0.25 grass nobody waters, 1 soil; `src/world/lawn.ts` mixes by it),
  alpha 255 - 8 n with n = colour of the kerb (0 bare, 1 red, 2 yellow, 3 white, 4 green, 5 blue) + 8 where the gutter is a strip of concrete.
- Car parks: `roadwear.py --bays` puts lines, numbers, arrows and oil for the bays in `WORK/lots.json` (`items_place.py`) into the wear tiles, meshes `bays` with
  u = 1; run it again when that file changes. Every connected piece of park path has one surface (`trails` in `ground_mesh.py`, `WORK/ground_trails.pkl`).
- Texture layers of the ground: `tools/pack_ground.py`; `litter`, `marks` (gum, cracks, stains) and `ivy` are drawn by `pipeline/ground_marks.py`.
- `public/data/aerial.jpg` (or KTX2): USGS NAIP colour of the core, 5120 px (GPU memory), for tinting grass, lots and
  roofs. `WORK/aerial_big.jpg` and `WORK/aerial_core.npy` (0.3 m, row 0 = south) are for the pipeline.
- `public/data/ground/{id}_far.sfm`: the same tile with about 5 k triangles for 280 m and more: same mesh names (`ramp`, `tactile` and `median`
  are part of `sidewalk`), the kerb a plain step, walls plain steps, and a skirt of 1 m along the tile's border.
- Untended ground (`pipeline/ground_wild.py`, `WORK/wild.npy`): hills, woods and unpaved slopes of big lots, sorted by lidar and aerial colour into dry
  grass and scrub (mesh `meadow`, material `grass`, no lawn's edge), bare soil (`dirt`), `rock`, and the floor of the woods (`yard`, ivy or weeds).
  `pipeline/items_wild.py` puts bushes where the lidar has them, and tufts and ferns between. The smoothing of `ground_surface.py` leaves this ground alone.
- `python pipeline/ground_check.py [out.json]` after the meshes: compares them with the survey on every metre and lists where open ground stands more than
  0.8 m above or below everything the survey has within a metre. A few hundred places over the map are normal (retaining walls a step out of place,
  sunken squares, the first metre in front of a wall); a jump in the number means that a height was carried where it does not belong.
- `pipeline/ground_extras.py`, after the meshes and the markings: public stairs (mesh `stairs`; its rail is `stairs_rail` in `markings/`) and the water of
  pools and reservoirs (mesh `pond`, material `water`, at its own level).
- What only the sun's maps see isn't in `scene.meshes`, where every mesh costs time in every picture (`onlyCast` in `src/world/world.ts`): the hills (all of the map
  in one mesh, `src/core/land.ts`, the lowest ground within 16 m), and of each tile the freeways (all four maps), the walls (the two finest) and the kerbs
  within 30 m (the finest). The ground itself casts nothing.
- Where no detailed ground is loaded lies a coarse one with the aerial photo, a point every 16 m, one mesh for the whole map (`src/world/farLand.ts`). The worker that
  unpacks the heights makes it.
- Lawns (`pipeline/ground_lawn.py`): `grass` stands 2 to 4 cm above what is next to it, with a lip 3 cm wide and an edge that wanders 3 cm over
  the paving and 5 cm back from it; where it goes back there is a strip of `dirt`. Park paths run out to the sidewalk with rounded corners.
- Blades of grass and leaves of ivy (`src/world/scatter.ts`; `grass.ts`, `ivy.ts`): the tile worker spreads them per cell of 16 m, sorted into plots and
  by a number of their own; the buffer of a cell (24 bytes a plant) is written once. Drawn are only the plots in sight (asked again when the eye has moved 0.7 m or
  turned three degrees; from some distance on 2 x 2 plots at once), with the first n plants, n by distance; turning, size and growth are computed in the vertex shader. Rows along edges carry `4 + number` and the way out instead of the slope.
- Upright walls inside the lots (`pipeline/ground_drops.py`, steps `points` and `drops`): the survey's terrain of 1 m turns a wall into a ramp of three or
  four metres. The lidar's own points in cells of 0.5 m say where the ground makes a step; plots' borders are tried first, then straight pieces of
  the step itself. Each wall holds the ground's height above and below it (`WORK/ground_drops.pkl`: `walls` with `a`, `b`, `hi`, `lo`, `fence`), the ground
  runs flat up to it on both sides, and the mesh has its corners twice along the line. Streets keep their heights; only quays' pavements beside the piers are
  raised to the deck. Where a public stair goes through a wall beside the sidewalk (`pipeline/ground_ways.py`) wall and front yard have an opening.
  `WORK/ground_changed.npz` lists the cells of 1 m that moved by more than 5 cm (x, z, old, new, kind of ground): what stands on those has to be placed again.
- Front yards (`pipeline/ground_yards.py`): between a set-back house and the sidewalk the ground is level (at most 6 % along the street) or terraced
  behind `retaining` walls, flush where the ground is within 25 cm of the sidewalk. No wall is planned higher than 1.25 m: above it comes a second
  terrace or a planted bank. Doors, steps and garages of `WORK/lotline.json` get a walk with steps up to 17 cm below the sill, a gap for the house's
  own flight, or a drive (at most 1 : 3); garages outside every yard get a drive of their own. `WORK/ground_yards.pkl`: every face with polygon,
  kind and height function. Beds other than lawns are meshes `yard` of material `path`.
- Sunken places (`pipeline/ground_wells.py`, step `wells`): the stations' stairs at 16th Street, Civic Center and Montgomery and Hallidie Plaza, built from their plans
  (`Level`, `Stairs`, `Escalator` in a `Well`): granite walls, steps, escalators, a parapet or a railing round the hole, a dark passage with a door at its end. The survey is
  closed there and the ground cut out by the plan; the floors are in `height.bin`. The mouths of the street tunnels (edges `p` in `ground_levels.py`) come from there too, 45 m deep.
  `outlines()` gives the holes for everybody who puts things on the ground. No other stair to the underground belongs inside them.
- Squares (`pipeline/ground_plazas.py`): the paved squares and pedestrian streets of the city with their paving (slabs, brick, stripes) and its direction; those that matter by hand,
  the others from OpenStreetMap, brick where the aerial is reddish. `roadwear.py` puts an iron grate round the trees that stand on one.
- Single places by hand (`pipeline/ground_sites.py`): areas, paving, lowered kerbs, floors of landmarks' models that lie below our ground (no ground there) and `BARE`,
  where a model's own steps lie: no front yard, no wall, nothing planted, flush with the sidewalk.
- After the step `drops`, before `decks`, three more scripts work on the same heights, in this order: `ground_fills.py`, `ground_hand.py`, `ground_sunk.py` (the sunken floor of
  the Peace Plaza with its walls and steps, and `BARE`). `drops` starts from the survey each time, so all three belong after it.
- After every new run of heights: `ground_compare.py <older round>` lists each place that was set by hand (is it still as it was set?), the largest changes of
  streets and lots, and the tiles' triangles. Read it before the tiles are built.
- Lots (`pipeline/ground_lots.py`, run by `ground_mesh.py`): OpenStreetMap draws many car parks smaller than their plot, often only the way between the cars. A plot that
  is mostly car park is asphalt as a whole; beside a service way the asphalt goes one bay (5.5 m) further on both sides; yards of workshops and shops (the city's land use
  map) are asphalt too. Other wide yards are concrete in slabs along the plot's borders, nothing on slopes over 28 %. Only what the ground is made of changes, never its
  height. The direction of the slabs and of the asphalt's patches is in uv.y (`slabs()` and `lotWear()` in `groundMaterial.ts`).
- Kerb cuts (`pipeline/ground_ramps.py`) in front of the garages of `WORK/driveways.json`: ramps without dome plates, `drive` in `WORK/ground_ramps.pkl`.
- Freeways and footbridges (`pipeline/ground_decks.py`): meshes `deck` (top, `uv.x` 1 for asphalt), `parapet`, `girder`, `column`, all material `structure`,
  from the lidar's top decks. Lower decks (I-280, the Bay Bridge approach) are missing. The blocks below are `path` (asphalt), not gardens; the
  outline comes from the last run's `WORK/ground_decks.pkl`.
- `public/data/far_land.sfm` + `backdrop.jpg` (4608 px, `pipeline/ground_backdrop.py`): terrain and bay out to about 20 km (Twin Peaks, Marin, East Bay hills),
  world coordinates, one mesh per 5 km cell, materials `backdrop` (with `uv`; the middle of the texture has more pixels, the file says how it is stretched) and `water`,
  in the small form. The game joins the cells to one mesh per material and draws the pieces it sees (`src/world/backdrop.ts`).
  The hole for the core is 8 m smaller than the core and lies a metre under it. It sinks with the earth's curvature beyond 3 km from the core's
  centre. Simple blocks for the city buildings outside the core come from BUILDINGS.
- `public/data/bridge.sfm` (`pipeline/ground_bridge.py`): the Bay Bridge from the edge of the core over Yerba Buena Island to Oakland, joined to the core's own deck.
  Materials `bridge` (from everywhere), `bridge_fine` (within 900 m), `bridge_rope` (cables and hangers: `dir` along them, `uv` side and radius) and
  `bridge_lamp` (`lamp` radius and kind: 0 along the cables, 1 over the roadway, 2 red). Drawn by `src/world/bridge.ts`.

### STREETS
- `public/data/markings/{id}.sfm`: paint as geometry 1-2 cm above the road, materials `paint_white`,
  `paint_yellow`, `paint_red` (transit lanes), `paint_green` (bike lanes), `rail` (tram tracks and cable slot).
- `public/data/roadgraph.json`: `{nodes:[{id,x,z,control:"signal|stop|none",...}], edges:[{id,a,b,name,oneway,
  lanes:[{dir,offset,width,kind}],speed,points:[[x,z],...],clear?}]}` for traffic and for the HUD street name (`clear`: room beside the line up to what stands there, docs/PROPS.md).
- `public/data/signals.json`: per signalised intersection `{id,x,z,cycle,offset,phases:[{green,yellow,allred,
  approaches:[headGroup...]}]}` and `heads:[{group,x,y,z,heading,kind,mount}]`.
- `public/data/props/{id}.json`: `{ "<prop kind>": [[x,y,z,heading,scale,variant,...extra], ...] }` in tile-local
  x/z. Prop kinds are listed in `docs/PROPS.md` (PROPS and STREETS keep it in step).
- `public/data/lamps.bin`: Float32 x,y,z,kind per street-light head, world coordinates, and
  `public/data/lampmap.png`: 1 m/px over the core, illuminance on the ground at night (RGB = light, A = the share that falls out of shops, above 128, or homes, below,
  and stays low; the shops' share follows the hour, `SHOPS` in `src/core/env.ts`). `pipeline/nightlight.py` writes it from lamps, tree crowns, porch lamps, the shops of `WORK/shops.json` (as bright, as white and as
  late as the game shows them), windows and the landmarks' own lamps (`landmark_light.py`). A value q (0 to 1) is 32 q^2 (1 + 5 q^8) lux, up to 192: only `lampLux` in `cityLight.ts` may
  turn it into light. The alpha of the four corner pixels says so (64; 128: the plain root up to 32 lux, with shops; 255: without). `streets.py lamps` overwrites the file with street lamps only, so run `nightlight.py` after it, and after
  `buildings_doors.py`, new items or trees; `tools/squeeze.py` then makes the `.webp` that the page takes first.

### BUILDINGS
`public/data/buildings/{id}.json`: `{ "buildings": [B, ...] }`; a building is in the tile of its centroid. Tile-local x/z.
```
B = { id, use, style, year, stories, units, seed, name?,
      base,               // lowest drawn ground along the walls; walls are drawn down to 0.5 m below it
      parts: [ { ring:[x0,z0,x1,z1,...], holes?:[...], y0, y1,            // absolute elevations; ring counter-clockwise from above
                 edges:[{k:"street|side|party|rear", w:<front ground height>, d:<distance to the curb>}...],
                 roof:{type:"flat|gable|hip|shed|dome|pyramid", ridge?, axis?, parapet?} } ],
      color?, roofColor:[r,g,b], landmark?: "<glb name>",   // landmark set: skip generation, a model replaces it
      steps?: [[x, z, out, foot, bottom, porch], ...] }  // flights in front of doors, fitted to the drawn ground: x, z on the wall, reach in front
                          // of it, level of the foot, lowest point of the sides
```
Edge details: `w` is the ground height next to the middle of the wall; `street` edges also have `wa` and `wb`, the ground heights at
the start and the end of the edge (sidewalks slope), `d`, the distance to the curb, and `shop:1` where the ground floor is a shop front.
These heights are the drawn pavement or yard right in front of the wall (`ground_height.py`), kerb height included: add nothing. Where the ground between the ends is not
straight within 2 cm, `gp` lists the points in between: `[u, y, u, y, ...]`, u in metres from the start of the edge. `party` walls touch a neighbour and have no windows.
`use` is one of: `house`, `flats`, `apartments`, `mixed` (homes over shops), `hotel`, `retail`, `office`, `industrial`, `parking`,
`civic`, `school`, `hospital`, `church`, `shed`. `stories` counts the floors above the front sidewalk, with a garage or raised basement as one.
A missing `w` means about the height of `base`. An edge may have `lo`: the wall is hidden below that elevation by a neighbour or by a lower part of the same building, so start it there
(and skip it when it is above the wall's top, written as `lo:999`; a wall with `lo` has no ground floor). Parts of a building do not overlap: a tower on a podium is a part with a high `y1` next to (or inside a hole of) the
podium part. `y0` is above the ground only where a building spans a street or for canopies (OSM `building=roof`):
such a part needs an underside. Holes have `holeEdges`, one list per hole. Fronts are flat: bays and cornices were taken off, the wall stands on the lot line. `y1` is the top of a flat roof (the parapet rises above it) or the eaves.
`roof.ridge` is the elevation of the ridge (gable, hip), of the apex (pyramid, dome) or of the high side (shed). `roof.axis` is a heading in radians:
the direction of the ridge line (gable, hip), or the direction in which the roof falls (shed). `roof.parapet` is the height of the parapet above `y1`.
`year` 0 = unknown. `parts[0]` is the main body (the largest). `shops` lists the OSM names of the shops in the building: `[{n,k,x,z}]`, tile-local.
`style` is one of: `victorian`, `edwardian`, `marina`, `midcentury`, `modern_res`, `apartment_old` (brick or stucco,
3-8 floors), `commercial_old` (1900-1935 masonry), `warehouse`, `storefront`, `office_mid` (1950-80),
`tower_glass`, `tower_stone`, `civic`, `church`, `shed`.
`WORK/lotline.json` and `WORK/driveways.json` (`buildings_doors.py`): every flight of steps, door at grade and garage door at a street, taken from the code that draws them, without those that another wing hides.
`WORK/doors.json`: all of them with the steps as drawn. A front that a wing of the house covers has a door only where the roof of the wing is its terrace (`wingAt` in `facade.ts`).
`shut` in a building lists garages that are left out because no drive could reach their floor. `WORK/shops.json`: every shop front with its corners, floor, glass and kind of shop. On a slope the door is at the upper end
and its floor level with the pavement there. How bright it is inside at which hour: `shopLight.ts` (the same sums stand in `roomLamps()` in `window.ts` and in `pipeline/nightlight.py`: change all three). `signs` in a building holds invented
names for shops that would have had the trade of one of the next three fronts (`write_signs()` in `pipeline/buildings_doors.py`).
The ground comes first: rerun `buildings.py --reuse` after `ground_mesh.py`, then billboards and items.
`public/data/far_city.sfm`: plain blocks for everything in the 2.6 km ring outside the core, as outlines (`blocks` of the small form), one mesh with a piece per km².

### FACADES
`src/buildings/index.ts` exports `buildTile(json, lod, ask?): MeshData[]` (pure TypeScript, no Babylon import, runs in a worker
and in Node); `src/buildings/material.ts` exports `createFacadeMaterial(scene, env, sky)`, one material for all building meshes.
`src/buildings/houses.ts` holds and draws all houses. Their vertices lie in a few large buffers (walls and glass; near the camera, levels 1 to 3), their
indices in lists of 65,000 to 520,000 (`LIST`), and one call per list draws the parts that a pass sees (`byChoice` in `core/view.ts`): 40 to 80 calls for the city with its shadow maps, at most 45 in one
pass. The large buffers are made at the start (`ROOM`; `dev/room.ts` says how full they get over the city, `?room=0.4` makes them smaller for tests); if one is full, the houses farthest away go back
to a plainer form. Vertices are packed (`pack.ts`): 28 bytes near by, 24 from level 1
on, 12 more with windows. While one drives at most 0.9 MB a frame go to the card, and one list, and above 12 m/s no new joinery and level 0 only within 70 m.
No `bufferSubData` into anything the card draws from: on a Mac (ANGLE on Metal) each of them makes a new buffer of the full size and has the rest copied, and after one into an index buffer the next draw
waits until the card has nothing left to do, four or five pictures, and goes through the whole list. So vertices go into a small buffer that is free and the card copies them over (`Ferry`), and a list to
which something was added is sent whole, with `bufferData` (`Bundle`). The same holds for everybody else's buffers.
Script: nothing is looked at again before the eye has gone far enough to change the answer (`way`, `due`), houses are numbers in typed arrays, eight neighbours are one block with one box and
one piece of the index list that is sorted by where the triangles look, and each pass keeps its list until its view has moved out of the margin it was made with. `dev/cost.ts` measures it in Node without a compiler, as the player's browser
runs it: 0.3 ms a picture at 15 m/s, 0.03 standing. New per-house work in a frame has to go through the same doors. The page of a tile
(`data/buildings/{i}_{j}.json`) is all that is fetched, 9 MB for the whole city, the nearest first; the workers build the rest.
Before the first picture only the tiles come that it shows: near ones, and farther away those ahead that the horizon doesn't hide, whose height `solid.webp` tells beforehand (`Horizon.roofs`,
`Houses.first`); the street waits for them (`around`), so the skyline stands in the first picture. `Houses.release()` lets the others come. `?early` asks for all at once, as before.
Where a visit begins when nothing is said about it, the far ones of them come in one file, `data/buildings/first.bin` (`pipeline/buildings_first.py`; `tools/play.sh` makes it in every copy): two hundred
round trips less.
The pictures: `first.bin` holds every one of the walls and rooms with 256 pixels a side (0.9 MB); the large ones take their places one by one while one plays, walls first (`SHARP` in `material.ts`,
`core/finer.ts`), rooms out of `rooms.bin`. Run `blender/facades/bundle.py <folder>` whenever one of `a_`, `n_` or `w_` has changed; `?sharp` starts with the large ones. `dev/near.ts` tells how many
pixels a start at another place would need.
- joinery, to 27 m: `relief.ts` draws sashes, casings, sills, turned posts, panelled doors, cornices swept from real profiles, shop fronts. 20,000 triangles a house.
  `masonry.ts`: street floors of apartment houses, with a stone foot, cut blocks, quoins, window guards and a canopy; on their long side garages and a service door.
- level 0, to 120 m: bay windows, cornices, insets, doors, garages, stoops as geometry. 3,000 to 4,000 triangles.
- level 1, to 500 m: flat walls with the full facade shader, bays and roofs in shape. 340 triangles.
- level 2, to 1400 m, and level 3 beyond: one sheet per wall with its windows, on ever simpler outlines. 60 and 23 triangles.
Joinery and level 0 are built house by house (`ask.ids`, `ask.fine`); the tables that come with level 1 (`ask.rows`) say where each house lies in its tile,
so that it can be left out there. A change of level dissolves within 0.35 s: the shader compares the same noise with both forms, so each pixel shows one of them.
What looks away from the eye isn't drawn: half of all triangles, and near the camera, where large houses are cut up into parts of some 16 m and those beside the picture stay away as well, up to
two thirds. `facing.ts` sorts the triangles of each unit (a block of eight houses, a far tile, a house or a part of it) into 33 groups by where they face, in an order that makes what is seen at once
few pieces of the index list, and answers from ten numbers a unit which groups an eye may see that stays within so many metres; `houses.ts` keeps the answer until the eye has gone farther. Pieces with
less than 150 triangles between them are drawn as one (`?bridge`), because on a Mac each is a call of its own. The maps of the sun do the same with its direction. What stands in a shop counts as looking
where the shop's front looks. A vertex shader that moves corners has to be known to `kinds()`, or its triangles go missing. `?allfaces` (or `houses.allFaces = true`) draws everything, for comparing;
`dev/facing.ts` looks for triangles that are left out and could be seen, from random places.
The mirror of the cars and the widest shadow map see level 3. No program is new after loading: all levels share two, the shops' panes add two.
Shadows: the maps of the sun don't get what the picture shows. `sink.ts` sorts the triangles of the three finest levels by what they are for (`SEEN`, `NEAR`, `CAST`, `SHADE`):
whatever is too thin to throw a shadow (window frames, mouldings, dentils) is for the picture alone, a cornice or a post gets an outline of a few edges, a bracket a
plain shape of the same size, and the pieces of a wall are put together into as few rectangles as will do, with a plate 7 cm behind the glass. The first map (to 19 m) takes some 3400 triangles of a house
with joinery (of 23500), the second 1600, the third 160 (level 1, whose walls stand 15 cm back there, so that the windows of level 0 stay in the sun). A house or tile whose shadow
falls only on what is hidden from the eye is left out (`Houses.shade`). `?thick` puts the triangles of the picture back into the maps, for comparing;
`dev/tris.ts` counts, `dev/shade.ts` compares the shadow of both forms pixel by pixel. New geometry: small things are sorted by their size on their own; for anything
large made of many small pieces, wrap it in `s.only(SEEN, ...)` and give the sun a `wedge`, a `plate` or a coarse box.
Shops with joinery can be looked into: each pane is drawn twice, first the room, a picture that writes the depth of its walls and floor, then the glass over
everything that stands in the room (`facade_panes`, `createFacadeMaterial().panes`). Things behind the glass must be opaque.
What stands in a shop is geometry (`src/buildings/furniture.ts`, `public/assets/facades/furniture.bin`, all 19 rooms), its light by day and of the lamps baked into its corners; the room itself
is a picture without it (`s_{n}.webp`, `t_{n}.webp` the lamps' share, `e_{n}.webp` how far away). To make them again: `blender/facades/furniture.py` (light in the corners, what is left out
because it would touch the pane), `rooms.py <out> shell` (the bare rooms, on the card), `pack_rooms.py <rooms> <out> furniture <furniture.py's folder>`. `pipeline/buildings_furniture.py` tells ITEMS where it stands.
When the buffers are full the farthest houses go back to the plainer form, and their furniture with them (`Houses.full`); try it with `?room=0.4`. Each front's furniture shows only through that front (`FURNITURE_GLSL`, in the vertices): the rooms of a corner shop lie one in the other.
A house with joinery may have 250,000 corners at most. The 145 that would have more (long blocks full of shops) have it only within 36 m or less of whoever looks (`AROUND` in `index.ts`), and are made again
when he has gone 9 m (`Street.cut` in `houses.ts`); the old body stays until the new one is on the card. Cafe pavilions (`style: "pavilion"`, `pavilion.ts`) have glass and one room behind it on every side.
Tools for node in `src/buildings/dev/`: `budget.ts` (triangles per house and level), `fine.ts` (sanity of the joinery), `holes.ts` (gaps in a front that show the sky), `room.ts`, `cost.ts`, `doors.ts`, `shops.ts`; `facades.html` is a page with houses only.
Windows (`window.ts`): glass with a slope of its own per sash, behind it curtains, blinds or shutters, things on the sill and one of 36 rendered rooms (all panes of a shop look into one room), each with separate
layers for daylight, ceiling light, lamps, television and the hall (`blender/facades/rooms.py`, `sill.py`, `pack_rooms.py` -> `public/assets/facades/w_{i}.webp`; 19 rooms of shops as `r_{i}.webp`, five layers each, with distance and thickness of every thing in them: `roomFar()` walks through
them, so that tables and lamps stand in front of the wall; they are loaded after the first picture, `FacadePlugin.later()`). Who is up
and which lamp burns follows the clock: `roomLamps()`. The glass mirrors houses and trees from `public/data/skyline.png` (heights of roofs and crowns, 2 m per texel,
`pipeline/buildings_skyline.py`; rerun it when buildings or trees move). `paintStreet` (palette.ts) keeps neighbours from having the same paint.
A tile gives up to two meshes, `facade` (opaque) and `facade_glass` (everything with windows). Vertex attributes: `position` f32x3,
`normal` i8n x4, `fuv` f32x2 (metres, or 0..1 for atlas layers), `ftint` u8n x4 (sRGB tint, a = ambient occlusion), `fdat` u8n x4 (texture layer, seed,
height above the pavement in 0.1 m, dirt or window type); `facade_glass` also `ftrim` u8n x4 (sRGB trim, sash colour), `fwin` and `fwin2` u8n x4
(cell and window sizes, see `Sink.window`). The material picks the window shader when a mesh has `fwin`.

### PROPS
`public/assets/props/{family}.glb` and `public/assets/landmarks/{family}.glb`, one GLB per family because a family shares its
texture atlas, each folder with a `manifest.json` that says where every kind is:
```
{ "kinds": { "<kind>" or "<kind>.v<n>": {          // .v<n> only where the variant changes the shape
    "family": "street", "glb": "street.glb",
    "lods": [ { "node": "<kind>.v<n>.l<k>", "tris": 1234, "slots": ["street", "lens_red", ...] }, ... ],   // near to far
    "size": [x, y, z], "min": [x, y, z], "max": [x, y, z], ... } } }     // metres, in the game's frame; extra keys allowed
```
Models: origin at the ground centre (mounted parts: centre of the part), +z is the front, y up, metres, PBR metallic-roughness.
`slots` are material names. Those the engine drives keep fixed names: `lens_red`, `lens_yellow`, `lens_green`, `ped_walk`,
`ped_hand`, `ped_count`, `lamp_glow`, `head_light`, `tail_light` (emissive), `paint` (tint), `*_windows` (landmarks at night).
Babylon's glTF loader adds a `__root__` node that turns and mirrors; `src/props-dev/loader.ts` bakes it into the vertices, so that an
instance matrix is just scale, heading and position. Models carry no light sources. Kinds, sizes, origins: `docs/PROPS.md`.

### Traffic
- `src/world/traffic/network.ts`: lanes and turns as paths, from `roadgraph.json` and `signals.json`. `sim.ts`: the cars (following, lights, stop signs, right of
  way, never blocking a junction), no Babylon in it, so it runs in Node for tests. `traffic.ts`: their picture and headlight beams.
- Bodies come from the manifest: kinds `car.vN` with `wheels` (hubs: front left, front right, rear left, rear right), `radius`, and `car.vN.wheel`; until they exist, `parked_car.v0`.
- Things that move as a whole write their number into the picture's alpha (`src/core/movers.ts`: from 2 upwards; everything else 0..1, trees below zero). The averaging of
  frames looks up how they moved. A new kind of moving thing needs `movers.take()`, `movers.set()` every frame, the attribute `mover` and `MoverPlugin.on(material)`.

### Light from all around (`src/core/skyField.ts`)
What doesn't come straight from the sun: the part of the sky a spot sees, and what sunlit walls and streets throw on it. A block of 256 x 256 x 6 points,
6 m apart and at 1, 3, 7, 18, 42 and 96 m over the ground, moves with the viewer; the card works out 32 x 32 of them a frame, 64 rays each through a map
of all heights (`height.bin`, houses included). Trust ends at 470 to 570 m; beyond that, and with `field=0`, `skyvis` alone darkens the sky's light.
- A material takes part with `CITY_LIGHT_GLSL` (`src/world/cityLight.ts`): `finalIrradiance *= skyFactor(P, N, environmentIrradiance)`; what is rough and
  mirrors uses `fieldMirror(P, N, R)`. It costs one sampler (`cityField`, 3D); 16 is the most a program may have, counted in the finished one.
- Whatever changes where houses or ground are (a new `height.bin`) changes this light; nothing has to be baked.
- The sky's three colours aren't single wavelengths but numbers fitted to a model with 48 of them (`tools/skyspectrum.py`, `src/core/atmosphere.ts`): right
  from noon to nightfall, with the fine haze of a clear day by the sea. By day a small part of its light's blue is taken away (`SKY_CALM`), as walls and
  streets out of sight do.
- The grid of lamps (`streetLights.ts`) stays on by day with no lamp burning in it: the same programs serve day and night. A lamp is off while its
  intensity is 0 (`byIntensity`); nobody calls `setEnabled` on a light, or every program is made anew in the running game.
- Exposure (`src/core/meter.ts`) comes from 48 x 27 cells of the picture, on the card: the eye opens in the shade, a part of its blue is taken back, and
  the film evens out sun and shade a little (`even`). The blue sky counts for less and is never taken for shade. Judge brightness and colour in the finished
  picture, never by an albedo turned up to look right in one view.
- Whatever is made by hand on the card must bear a lost context (`getParameter` gives null): no loop may depend on such a number.

### Env (`src/core/env.ts`)
One object with time of day, sun and moon direction and colour, `night` 0..1, fog, wetness, and the lamp map.
Materials read it; nobody else computes day or night.

## Budgets

Target 60 fps at 1440p on a recent MacBook, better on a real GPU. Visible: under 2000 draw calls and about 8 M
triangles; first view under 60 MB of downloads; under 2 GB of GPU memory. Merge by material and tile, use thin
instances for repeated things, texture arrays instead of many materials.

## Working on this machine

- Heavy jobs: `taskset -c 0-11,24-35 nice -n 19 ...`. The other cores belong to someone else's benchmarks.
  The GPU is shared as well; render with it, but don't fill its 24 GB.
- Python: `~/scratch-ref/sf-drive/venv/bin/python` (add packages with `uv pip install --python <that>`).
- Blender 5.3.1: `~/scratch-ref/sf-drive/tools/blender-5.3.1-linux-x64/blender -b -P script.py -- args`; Cycles on OptiX.
- Browser: `node tools/shot.mjs` takes a screenshot of the running game on the RTX 4090 (see the file header).
- Look at what you made. Render it or screenshot it, open the picture, compare it with reality, fix it, repeat.
- Third-party assets: only CC0 or public domain, each listed in `docs/CREDITS.md`. Unpack downloads in their own
  directory and treat them as untrusted.
- Commit only your own paths: `git commit -m "..." -- <paths>`. Nothing gets pushed or published.
