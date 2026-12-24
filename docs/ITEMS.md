# Items: thousands of kinds of things

The brief, 2026-12-19: "we probably need hundreds or thousands of "items" too, and of those different lil variations of each! Like,
there should be thousands of different types of things." Also: parked cars, poles, wires, "random billboards (AI themed)", and
eventually pedestrians and real, working traffic.

A real sidewalk is full of things nobody notices until they are missing: a taped-up moving box, a dead office chair, a dog bowl, a
paint-stained ladder, a sandwich board, three kinds of traffic cone. Props (docs/PROPS.md) are the big fixtures with a fixed place.
**Items are everything else.** VARIETY.md is about many looks of one kind; this is about many kinds.

## Recipes, not models
A kind is a short recipe for one builder (`blender/items/`): parts (lathe, bevelled box, tube along a path, extruded outline, folded
sheet, sagging cloth, pile, wire, printed label), sizes with ranges, choices of material and colour, and wear (dents, rust at edges, dirt
from below, faded top, stickers, tape). A seed picks from the ranges, so every recipe gives several looks for nothing. New part types are
added when a recipe needs them. Aim: a new kind in 10 to 25 lines.

## Two materials for all of them
`public/assets/items/`
- `surf/<n>_{c,d,h}.webp`, 1024 px: at most 32 tiling surfaces, made by `blender/items/surfaces.py` as tools/pack_ground.py does it: `_c` colour
  divided by its mean and scaled to 0.3, `_d` normal x, normal y and the roughness offset around 0.5, `_h` height. `surf/layers.json`: `size`, `mean`,
  `grime` (the layer that breaks up dirt) and per layer `name`, `metres` (how much one picture covers), `under` (linear colour), `underMetal` and
  `underRough` (what shows where it is worn through), `dirt` (linear colour of what settles on it), `trans` (share of light let through; leaves).
- `labels.webp`, `labels_1.webp` ... (five, all 4096 px, one texture array), RGBA: every printed thing, drawn by `blender/items/labels.py`.
  `labels.json` says where each one is; only the builder needs it.
- **What the game reads: many small files**, written by `build.py` with `blender/items/itemlib.py` (the format is described there), read by
  `src/world/itemFile.ts`: `lib/<kind>.v<n>.l0.sfm`, one look, fine (about 90 kB, 35 kB sent), `lib/<kind>.l1.sfm`, all looks of a kind, coarse, and
  `lib/<kind>.l2.sfm`, the same for far away.
  Only cells the camera stands in or next to ask for `.l0`; if one is missing the coarse one is drawn. They hold the same meshes as the packs below in 16-bit
  steps (0.1 mm fine, 0.2 mm coarse, 1 mm far), 7-bit tints and 6-bit occlusion and wear, each value as the difference to the one before, which halves what gzip
  leaves. `check.py` compares every file with its pack, and refuses a coarse form that has fallen apart (under 12 triangles). Keep prints at least 0.4 mm in front of what they lie on (`decal` does it, and puts one that
  lies on another print on top of it).
- `lib/<pack>.sfm`, one per recipes file, only for the tools, not published: named `<kind>.v<n>.l<k>`. Each look and LOD is up to three meshes of the same name: material `item` (closed and solid, opaque,
  one-sided) and `item_cut` (single sheets and torn or cut-out labels: two-sided with the normal flipped on back faces, alpha TEST at 0.5).
  Which side of a piece is the front needs no care in a recipe: `_face_out` in itemkit.py sends rays out from both sides of whatever isn't closed and turns it, and `_backs` puts the triangles whose back can be seen (cloth,
  paper, the inside of a cup) into `item_cut`, so nothing is drawn twice. What it can't mend is an inner wall that sticks out of the outer one. `backs.py` looks at all looks and forms from 16 sides and names those
  through which one could see; run it after a build (15 s for all of them).
  Things that shine at night have a third one in the files, `glow` (lamp glass, bulbs, lit faces): the game draws it with `item`, and at night its colour is
  added as light. Many looks have only one of them. Origin on the ground in the middle, +z front, winding as in the ground files.
  Attributes: `position` f32x3; `normal` i8n x4; `uv` f32x2 (metres on a surface; 0..1 on label sheets and on the layers `leaf`, `blade`, `rug`,
  whose `metres` is 1); `itint` u8n x4 (sRGB colour, a = ambient occlusion); `isurf` u8n x4 (layer, or 255 - n for label sheet n; metalness;
  roughness; condition). All three corners of a triangle have the same layer.
- `isurf.a` is signed: 128 = clean, above = dirt lying on top, below = worn through to what is underneath.
- `catalogue.json`: `{ "<kind>": { "pack", "looks", "size": [x,y,z], "min", "max", "lods": [average tris...], "places": {"<place>": weight},
  "group": "<family>", "stack": bool, "lit": bool, "back": bool, "scale": [from, to], "half": [half the width of each look], "mount": [low, high]? } }`. `back`: it leans on or hangs against a wall, so items_place puts
  the plane z = `min[2]` on the wall. `min`, `max` and `size` cover all looks; every look is centred by itself.
  `mount`: it is FIXED to a wall. The origin is the point on the wall surface (z = 0 is the wall, +z points to the street), not on the ground, and stands
  `mount` metres above the pavement. Such kinds are not centred and `back` is always true. A mount with low = high reaches the pavement: keep that height.
- Kinds of the place `sidewalk_flat` lie in the paving: under 12 mm thick, painted ones are a single sheet 2.5 mm above it.

### Three forms
| form | in the game | a metre in pixels at 1440 lines | triangles |
|---|---|---|---|
| fine `l0` | squares of 16 m within 14 m | more than 60 | by the recipe, 200 to 8000 (`budget=`) |
| coarse `l1` | squares of 64 m within 45 m | 100 to 30 | 360 a metre of size, 110 to 1300, less than 30 % of the fine form (`coarse=` for less); half as many again for what stands fewer than some 2700 times in the city, `often.json` |
| far `l2` | things over 0.95 m: squares of 128 m to 330 m; the others: squares of 64 m to 95 m | 30 to 4 | 76 a metre, 28 to 280; plants 10 or 16 |

Things over 2.6 m (lorries, stands, stages) get more: 620 triangles a metre up to 5200 in the coarse form, 125 up to 1150 in the far one (`roomy`), or a lorry at 15 m looks like a box.

How a coarse form is made (`_coarser`, `_crush` in itemkit.py), after looking at them side by side with the fine ones (2026-12-21):
- It is measured how much of what one sees of a thing has nothing left within about 3 cm (8 cm in the far form). Over 4 % (10 %), or a row that lost half of its mugs, and it is made again with 1.4, 2 and
  2.6 times the triangles; how far that goes depends on how many of the kind stand in the city (`often.json`, from the last placement): from about 5000 on nothing more, under 900 all of it.
- A line of letters stays whole or goes whole (under 2.6 cm it goes, 10 cm in the far form); what is large (6 % of the surface) never goes; no piece may end further than 3 cm (8 cm) from its old surface.
- A coarse box has points at its edges only, so the wear of the edges would take the paint off whole faces: there it counts a third.
  For the same reason the light of a coarse face comes from its middle more than from its corners: a side with each corner in a joint would be black all over.
- Tyres, rims and round tops from 28 cm on are made with as many corners as keep the edge within half a pixel (`corners`) and are not thinned: the collapse tears rings to ribbons.
- Fruit in trays, pebbles, sweets: fewer and larger ones spread over the same place (`heap`), and between them the recipe lays a bed of their colour (`if k.lod`): an empty tray is what one sees first.
- What is written on stays as long as the writing (`sign`), and `detail=True` (gone in the coarse forms) is not for prints that give a box its colours.
- Flowers (`blooms` in recipes_flora.py) are smaller than any leaf and would be the first to go: of every flower of the fine form there is also a star of five triangles, and the coarse form takes at least two
  in five of those, half as large again (`_stars`). A bunch without its colour is no bunch.
- A print that is cut out (`alpha` in labels.json: a tear, a stain, a sticker) hides nothing of what is under it; else the face under it was taken for one that nobody sees, and left a black hole.
- Rows laid piece by piece (bricks round a tree, stones, logs) are laid again in larger pieces by the recipe for `k.lod`; with `own=1` nothing is left out of them.
- `own=(0, 3)`: only these looks. What is painted point by point (rings of a paper parasol, stripes of a hammock) needs it, for simplifying takes no notice of colours. In a coarse grid a point gets the mean of what
  is round it: with half as many points as before, four stripes in turn showed as two. Many small things of the same sort (houses on a stand, eggs, seedlings) are drawn simpler and all of them: larger ones in their place is
  what one sees change at 14 m. A recipe that draws fewer things for `k.lod` gives each its own `k.r`, or the ones after it come out as others.
- Flowers and leaves on cards go in turns, two flowers for a leaf, and each grow by what their own kind has lost; or the larger leaves would push all flowers out. What has no picture counts as a flower by its colour
  (`_bloomy`). A frond of a photographed plant keeps its bend (`_strip`): as a flat card it is a sword.
- A blade ends in one point, and that point is both of its edges there (`_strip`). Taken for one edge only, every tussock in the city wore a skirt of slanted boards.
- A coarse leaf has points at its margin only. It takes the colour of the leaf a third of the way in, or a striped flax turns pink and a snake plant yellow.
- All forms of a further look are painted by one `_repaint`: it gives its colours in the order in which the parts come, and what the coarse form leaves out would shift them (a red bicycle that turned cream at 14 m).
- Brick is laid brick by brick, one face each, over mortar (`bricks` in recipes_roof.py), louvres stay as fewer blades: on a roof nobody ever sees the fine form.
- `ITEMS_COARSE=1 build.py …` keeps the fine forms and makes only the other two again. `look.py -- pairs out_%d.png kind:look …` puts both forms side by side, 48 kinds a page, 40 s a page on twelve threads
  (`work/items/pairc.sh`). It shows small things small: what one can't see there, nobody will miss.

Cranes, the frames of new houses, ships and the boats of the harbours are seen from all over town. They aren't in the files of the tiles but in `data/items/tall.json` (x and z of the map), which `items.ts`
loads with two forms of its own: `tall`, the coarse form, squares of 256 m within 600 m, with a shadow; `sky`, the far form, always there. They have no fine form in the game.
Each square says how far away it is still worth drawing (docks and moored boats 2.4 km). `own=2` in a recipe: the far form is made by the recipe itself, too (`k.lod == 2`), instead of being thinned.
A vertex can say up to 16 m of texture, so `itemkit.add` squeezes the texture of what is longer than 11 m.

What would be under 3 pixels isn't drawn (`seen()` in `itemBuild.ts`; what lies flat counts for an eighth of its length). `itemkit._crush` makes `l1` and `l2` out of the
recipe: of the leaves a part goes and the others grow by what is lost, faces that nobody can see go, pieces that come in rows (louvres, pickets) get fewer and thicker,
all small pieces of a kind go together, and what is still too heavy (crates of wire) melts. `build.py` prints a line `THIN` for plants that lose too many leaves. Look at the
forms with `look.py close out.png kind:look:azimuth:form`.
`items_place.py` lets no part of 16 m hold more than 250 000 triangles of fine models: plants go first, here and there.

### How they get to the card
`src/world/itemBuild.ts` runs in the worker and copies all things of one square into meshes that go to the card as they are, `src/world/items.ts` says which squares there are and what of them is drawn.
- A square is built once and never again. Four sets of squares lie over each other (fine, coarse, small things far, large things far); they come and go by themselves. The indices of a mesh are sorted
  by parts of 16 m, so where a fine part is there, that part of the coarse mesh is left out, and where a coarse square is there, the far ones are: only lists change, nothing is uploaded.
- 20 bytes a vertex, short indices, at most 36 000 vertices a mesh (`STRIDE` says what lies where).
- At most 1 MB a frame goes to the card, the rest waits for the next frames. Above 12 m/s no new fine squares are made.
- Two materials, `item` and `item_cut`. What shines at night has a bit of its own in the vertex and is part of `item`, so nightfall needs no other shader and no other mesh.
Measured on 20 December, 8 s of driving from the hero view: 21 MB for the items instead of 186 MB, 1.0 MB in the largest frame instead of 12.3 MB.

### Shading
The Cycles pictures (`blender/items/look.py`) are made from the exported files with exactly this; the game has to match it.
```
s     = isurf.a * 255;  dirt = max(0, s - 128) / 127;  wear = max(0, 128 - s) / 128      (interpolate s, then split it)
uv'   = uv / metres[layer];  c, d, h = _c(uv').rgb linear, _d(uv').rgb, _h(uv').r;  g = _h of the grime layer at uv / 0.65
col   = c / 0.3 * tint         rough = isurf.b + d.b - 0.5        metal = isurf.g        tint = itint.rgb made linear in the vertex shader
labels: col = c * tint, rough = isurf.b, h = 0.5, flat normal, under (.6,.57,.52) 0 .95, dirt (.09,.078,.062)
W     = smoothstep(0, 0.15, wear * 1.15 - 0.45 * (1 - h) - 0.55 * (1 - g))        col, metal, rough = mix(.., under.., W)
D     = smoothstep(0, 0.60, dirt * 1.60 - 0.40 * h - 0.60 * g) * 0.85             col = mix(col, dirtColour * (0.6 + 0.8 * g), D)
rough = clamp(mix(rough, 0.95, D), 0.04, 1);  metal *= 1 - D;  sky light *= itint.a
normal from d.rg with the tangent frame taken from the derivatives of uv (parts are turned and mirrored freely)
```

`public/data/items/{tile}.json`: `{ "kinds": [names], "rows": [[kind, look, x, y, z, heading, scale], ...] }`, tile-local, written by
`pipeline/items_place.py`. The tile worker copies the geometry of all rows into one mesh per tile, LOD and material: two draw calls, however many
kinds there are.

### Making them
```
venv/bin/python -I blender/items/surfaces.py      venv/bin/python -I blender/items/labels.py        shared surfaces, label sheets
venv/bin/python blender/items/build.py [kind ...]                                                   recipes -> lib and catalogue, CPU only
venv/bin/python blender/items/check.py [--live]                                                     reads everything back
venv/bin/python blender/items/backs.py <built>/*.npz                                                through what one would see, because only its back is there
blender -b --factory-startup -P blender/items/look.py -- close out.png kind:look:azimuth ...        pictures; also sheet, wallsheet, looks
blender/items/publish.sh                                                                            check, then copy to the game
```
Everything is built into a staging folder (`ITEMS_OUT`, by default `~/scratch-ref/sf-drive/work/items/stage`) and looked at there; `publish.sh` runs
`check.py` and copies what has changed: labels, library, catalogue, in this order.
Recipes: `blender/items/recipes_<pack>.py`, one function per kind; builder: `itemkit.py`; shared pieces: `itemparts.py`. Labels keep their place on the
sheets when new ones are added; `build.py` rebuilds the kinds whose labels have moved. There are five sheets, the fifth is for plants. Labels of plants are in
`labels_plants.py` and `labels_twigs.py`, those of shops and sites in `labels_shop.py`. `scans.py` puts scanned plants (Poly Haven) into a recipe: the mesh is thinned,
its texture becomes the label `scan_<n>`. Inside `with k.rounded(fn)` leaves are lit as one round body instead of one by one, let light through and don't shine (items.ts, `i_leaf`).
Scanned leaves are photographed with light behind them and look lime green in the open: `LIVING` in labels.py takes them down to what leaves look like from the lit side. Sheets of a far form (`far_...`) let next to nothing
of that light through: a whole bush doesn't, and there is no shadow at that distance that would keep the sun from its foot. Flat pictures (`cut=True`) throw the shadow of the whole sheet, so nothing that lies on the ground may be one: `decal` makes spills from solid faces (`_blot`).
**Shrubs** are heaps of lobes (`heap`, `body`, `twigs` in recipes_scrub.py; `mound` in recipes_flora.py): a solid inside with the picture `scrub_mass_<n>` and on it hundreds of twigs, each modelled leaf by leaf and photographed
(`twigs.py`, headless Blender on the CPU). `grown=True`: the recipe makes the leaves of the coarse form itself.
**Far form of plants**: `farpics.py` photographs each look from the front, the side and above, from its finished fine form; `farform.py` hangs the photographs on eight sheets that stand in one another (16 triangles). So a
new or changed plant is built twice: `build.py kind`, `farpics.py kind`, `labels.py`, `build.py kind`.
The photographs have the shade between twigs and between boughs in them, but no light. Round bushes get an outline with boughs in it there, stiff plants (`STIFF`) keep theirs. The normals of the sheets lie in the sheet:
items.ts makes the round body from them for the side that is looked at, lets what is lighter in the picture stand out (`RELIEF`), and fades sheets that are seen from more than about 55 degrees aside, which would be drawn
out into stripes. To compare the far form with the coarse one in the same light, let `FORMS.coarse.reach` go to 260 m in a page of your own and take the same picture twice: the mean colours have to match, with the sun
behind you and in front of you.
On a slope only the foot of a bush follows the ground, its crown leans a third as much (`bush` in packs.json, `LEAN` in itemBuild.ts).
`AGAIN` in itemkit.py gives a kind further looks from the same recipe, with other random numbers and proportions; they come after the first ones, whose numbers never change. `with k.mirror()` swaps
left and right (put letters outside of it). `mat.but(fixed=True)` keeps a colour in the further looks (skin, enamel).
`k.letters()` with a depth of 4 mm or less gives flat single faces with simplified curves: far fewer triangles than solid letters, and good for everything that is painted on. Letters are never thinned; when a
recipe is over 1.6 times its budget (1.3 times for more than 9000) the heaviest other parts give way first, down to a third of their triangles at most; until 21 December everything over the budget was cut, and pots and plinths had five corners. A sign on a slope or a curved wall: write it inside `k.warp`, or give it 5 mm of air, else it sinks in.

## Places
Things lie where they belong, not at random: `stoop`, `sidewalk_home`, `sidewalk_shop`, `cafe`, `restaurant`, `grocery`, `kerb_bulk` (left out
for pickup), `alley`, `construction`, `street_work`, `tree_bed`, `bus_stop`, `encampment` (few, and with respect), `park`, `playground`, `yard`,
`driveway`, `roof`, `fire_escape`, `balcony`, `petrol`, `art`, `window_sill`, `loading_dock`, `parking_lot`, `waterfront`, `market`, `office_lobby`, `car_interior`.
On walls: `wall_door` (beside a door, 1.2 to 1.9 m), `wall_low` (0 to 1.2 m), `wall_high` (2.4 to 9 m). In the paving: `sidewalk_flat`.
On shop fronts: `shop_awning`, `shop_blade` (stands out from the wall), `shop_fascia` (over the door, `half` says how wide), `wall_shop`. Behind glass:
`shop_window` (stands on the floor of the display, front to the street) and `cafe_inside`. In front yards: `front_yard` (in the soil), `yard_edge` (hedges and
fences along the pavement), `wall_climb` (climbers, `mount` [0, 0]). On street lamps: `lamp_post`.
**Kinds that continue along x**: set them end to end with this pitch, or leave gaps: `hedge_low` and `hedge_tall` 1.0 m, `picket_fence` 2.0 m,
`split_rail` 3 m, `hoarding` 2.44 m, `covered_walk` 2.44 m, `scaffold` 2.13 m, `orange_net` 2.0 m, `court_fence` 3 m, `speed_bump` 3 m.
**Kinds that hang from a ceiling**: `pendant_lamps`, `paper_lanterns` and `canopy_light`; the origin is the ceiling, everything lies below it (`k.ground = False`). `menu_board` and `cafe_shelf` have a
`mount` and go on the back wall of a cafe.
### Who puts what where
- `pipeline/items_fixtures.py` (`src/buildings/dev/fixtures.ts`): walls and roofs, on the houses as they are drawn. Nothing hangs on a sign board. Kinds that came later draw from random numbers of their own at the
  end of `wall()`, so that what was there stays.
- `pipeline/items_place.py`: house fronts, shops, front yards, trees, kerb lids, litter; it calls `items_sites.py` first: building sites, street works, alleys, parking lots, parks, waterfront,
  rear yards. Try things with `items_place.py --out <folder> --near=x,z,r` and look at them with the game reading that folder.
- Street works and the boxes of builders stand only in stretches of the parking lane where no car stands, no garage opens and no hydrant or bus stop needs the kerb. Scaffolds only on fronts
  without bays, on level ground.
- Nothing stands in a doorway, on its steps or in front of a garage (`WORK/doors.json`). No kind twice within 30 m if the place has others, except what comes in numbers (`OFTEN`), and no
  look twice within 30 m if the kind has others. `ALONE` names kinds that are rare in the whole city, with the metres to the next one (street pianos: 900).
- `pipeline/items_courts.py`, called by items_sites.py: playgrounds, courts and fields with their fences, parking lots (`WORK/lots.json`: bays, which of them are taken, the way in), pens for the carts of
  supermarkets, petrol stations (under the roofs that are there; pumps between the posts, which `roof_posts` finds the way `canopy()` in building.ts sets them), works of art and park signs. The kinds for these places have no `places` in their recipes: nobody else picks them.
- `pipeline/items_banks.py`: plants on the steep pieces and strips of the lots that GROUND planted (`WORK/ground_lot_banks.pkl`: mulch = two shrubs in drifts and a low one, ivy = ferns and weeds that come through, weeds, meadow); for
  items_ground.py these pieces are soil, so nothing on wheels stands there. `tubs()`: a plant in a tub on each `man_made=planter` of up to 3 m2. The openings in the edges round play equipment (`WORK/play_edges.json`) stay free (items_courts.py).
- `pipeline/items_wheels.py`, called by items_sites.py: food trucks at the kerb (`food_truck`, hatch to the walk; near seven or more shops, 360 m apart), on a few large car parks a yard of them with picnic tables,
  cars under covers, trailers and campers in stretches of the kerb that are left over and on free bays, trailers of lorries in streets of works and depots, closed lots with containers and machines.
- The lorries of `recipes_trucks.py` stand at the kerb too (`Lorries` in items_wheels.py): what drives there depends on what is around, `LORRIES` = shops, homes, workshops, a building site within 70 m; no look twice within 700 m, no kind twice within
  330 m (vans of the trades 150 m), cones behind those that work. Fire engines stand before their stations and ambulances at hospitals if there is a free piece of kerb; movers come with a van, its ramp out. Their nose is at -x, the street is at the
  front. They are in `WHOLE` of check.py (up to 19 thousand triangles near by, 1600 from 14 m on).
- `recipes_buses.py` adds buses and big machines to the same table: `school_bus` before every second or third school (`calls()`), `tour_bus` and rows of up to five `scoot_car` at the sights (`SIGHTS` in items_wheels.py: x, z, how many of each;
  `visitors()`), `shuttle_coach`, `service_bus` (a library, a surgery, a dogs' bath, a donors' bus, showers), `backhoe`, `mobile_crane`, `pump_truck`, `asphalt_paver`. What a service bus opens towards the walk (`OVER`, metres per look) needs a walk
  that is free there, and blocks it. Look 2 of `mobile_crane` has its feet out on timber and is for sites only: nothing puts it down yet. An arch over a wheel is `hoop()`: a side that ends higher than the axle must not go down to the axle first, or the lip becomes a spike.
- `SHELVED` in items_place.py: kinds that are in the library but not placed. Dogs, cats, squirrels, raccoons, skunks and coyotes: seen from two metres their coat looks like the grain of wood, and they never move. Cats asleep only behind window panes
  and on balconies. Of the birds, herons, parrots and the flock of small birds; pigeons, gulls, crows, geese and ducks stay.
- `pipeline/items_numbers.py`: the numbers beside the doors are the real addresses of the city's parcels. fixtures.ts hangs up a `house_number`, this puts one `digit` for each figure in its place
  (look = 10 x make + figure, 14 makes; one make for a house). Doors without an address keep the old kind.
- `pipeline/items_poi.py`, called by items_sites.py: what belongs to one kind of address, at the city's own data (OSM): marquees and tall signs of cinemas and theatres (`marquee` and `theatre_blade` with the same
  look number bear the same name), canopies of hotels and of old apartment houses at their real door, luggage trolleys, notice boards of churches, pay phones, stands to repair bicycles, flags at car washes, garages and
  new apartment houses, scooters in rows, bicycles at the racks (`bike_rack` of the props) and at posts, grates round trees, what lies at bus stops, paper on wooden poles, and before homes chalk drawings, lemonade and yard
  sales. `P.bare` are pieces of wall that these cover: fixtures there are left out (`covered()` in items_place.py).
- Front yards (`yards()` in items_place.py): `LOW`, `MID` and `TALL` say what grows there; what is named twice is twice as frequent. `crack_weeds` (0.9 m along x, the wall 4 cm behind the origin) grow in the joint at the foot of a
  wall or behind the kerb.
- Litter (`recipes_litter.py`): `FALL` in items_place.py says what lies under each kind of tree (needles, sickle leaves and bark, ginkgo fans, figs, olives with their stains ...), `gutter()` lays `gutter_leaves` along the foot of the kerb
  where the ground really drops, in the colour of the tree above (look % 8), and hub caps, pieces of tail lamps and shreds of tyres here and there. Leaves, needles and berries of one patch are one part with a colour per point
  (`leaves()`, `lobed()`, `rods()`, `beads()`). Small rubbish (group `litter`) weighs a third when a place asks for any kind at all, because it has its own round along the kerbs.
- `pipeline/items_wild.py`, called by items_place.py: what grows on untended ground (ground_wild.py). The bushes of the hills stand where the lidar has something between .5 and 3.9 m, in that height, and besides at
  the feet of trees, in hollows and between others; `LIKES` says which kind likes sun, hollows, trees, the edge of streets or windy tops, and each has patches where it rules. Fences (one cell wide) and trails stay
  clear. The kinds of the group `scrub` have no `places`: nobody else picks them. The catalogue gives `each` = half width, half depth and height of every look, so that a bush is never scaled by more than .8 to 1.25.
  Heights are spread around what the lidar says, because it sees the mean of a square metre, and most bushes have one or two smaller ones of their kind grown into their side: one ball beside the other looks planted.
  Between them stand tufts of `bunch_grass` (wild oats, needlegrass, fescue, melic, rye). `grass_clump` and everything else that a nursery sells (blue, red, with plumes) belongs into gardens only.
  Nothing of it on paths, asphalt or pavement (`HARD` in items_wild.py): wild.npy counts what lies under the freeways as untended, and the ground draws most of that as asphalt.
- `pipeline/items_corner.py`, called by items_sites.py: bags of water and guards round young trees, birthdays and games on lawns, chairs that keep a parking space, open manholes, gardeners and window cleaners at work before homes and
  shops, tyres and engines before garages, platforms on ropes that hang from the edge of the roof of tall houses (`swing_stage`, origin = that edge: the top of the parapet of the part of the house whose wall it is, for a tower often stands back on its podium), a few coyotes. `roofing_job` lies on flat roofs (items_place.py).
- `pipeline/items_busy.py`, called by items_sites.py after items_corner.py: what a day brings. A dozen film crews in the city (`films`), surveyors, compressors, drums of cable and wood chippers behind cones in the
  parking lane (they lean with the road: `rest` of items_wheels.py), movers, the carts of those who sweep, bring the post and collect cans, cages from the vans of supermarkets and bakeries, tacos under a canvas roof
  (streets in `TACOS`), boxes for ballots at libraries and town halls, lockers for bicycles and somebody with drums at stations, barrels before bars, music, volleyball and geese on lawns, herons at ponds, parrots on
  wires (`PARROTS`: where the flocks live), and boards in the gutter before garages whose kerb isn't lowered (`gutter_ramp`: its back edge is the kerb, WORK/driveways.json and ground_ramps.pkl say where).
  Banners on side walls (`wall_banner`) are hung by `side()` in fixtures.ts.
- `pipeline/items_hills.py`, called by items_sites.py: boards, maps, guideposts, grills and picnic tables of the parks where OpenStreetMap has them, signs and split rails along trails, rock on the bare hills (`stone()`: red chert in the
  west, serpentine on Potrero Hill, sandstone in the north; `lodged()` sets it into a slope), trunks and stumps under old trees, beds in rows in allotments and community gardens, games painted in schoolyards, lunch tables, ramps of the
  skate parks, signs of the Slow Streets (`SLOW`) and speed panels near schools, sacks, red altars, lions and urns in Chinatown, dogs tied to meters before cafes, and along the quays piles, birds on piles and bollards, fishing rods and
  three floats with sea lions. Dugouts and scoreboards of ball fields: `pitch()` in items_courts.py. **Origins that matter**: the lead of a `dog` ends 0.62 m along +x of the recipe (a post stands there); `pile_cluster` begins 1.6 m above
  the water; `guardian_lion` looks 0/1 and 2/3 are pairs, the even one (ball) stands to the right of who looks at the door; `split_rail` goes end to end every 3 m; `fishing_rods` stand 0.6 m from the edge with their back to the water.
  Flags on homes (`house_flag`, origin = the bracket on the wall): fixtures.ts, beside the door, more of them round Castro Street. `crab_stand` stands among the tents of the market at the Ferry Building (its wharf lies outside of the map). `posts()`: `flex_posts` (three, 2.4 m apart, along x) beside those bicycle lanes of the city's class IV that have no `delineator` of the props. Without a place so far: `crash_barrels`.
- `pipeline/items_trades.py`, called by items_sites.py after items_busy.py: houses that are being done (`JOBS`: which tools and which material stand together between cones in the parking lane, and which looks of them), machines
  that wash the sidewalk, what shops of one kind put out (`giant_food`, `rice_sacks`, `seedling_table`, `pinatas`), carts with ices and tables for mahjong in parks, mounds of gophers in parks that have soil below them (`DIGS`), the
  stones of the churchyard of Mission Dolores, guns and anchors at the places where they are in the city, ducks on Mission Creek and Islais Creek and rushes in the marshes. `exit_warning` hangs beside the mouths of garages: `beside()` in
  fixtures.ts. Without a place so far: `lily_pads` and ducks for ponds, because the game draws only the bay and the two creeks as water, and every pond of the map as paving or lawn. When they become water, `water()` is the place.
- `pipeline/items_city.py`, called after items_trades.py: what only this city has, at the places of OpenStreetMap: a ring of brick with an iron lid over each cistern (`cistern_ring` is a 24th of the circle, `RING` = 4.45 m from
  its middle, which lies towards +y of the recipe; the ring moves up to 9 m until all of it is asphalt), `fire_alarm` boxes 0.55 m behind the kerb, `street_toilet` where a public one stands on a sidewalk, `street_kiosk` along Market
  Street and the Embarcadero (`WIDE`), `utility_cart` and `ride_mower` in the larger parks. `shore_power` stands on the walks of the harbours beside each finger (`harbours()` in items_over.py; y is the water, the deck lies 0.545 m
  above it). `old_appliance`, `camera_trailer`, `trash_compactor` and `farm_table` have weights like others.
- The plants of recipes_coast.py stand in front yards (`LOW`, `MID`, `TALL` in items_place.py), the beds of street trees, and wild (`TUFTS`, `LIKES` in items_wild.py: only what grows wild here: fennel, wild radish, monkeyflower,
  Douglas iris, naked ladies). `saucers()` there makes round petals for large flowers, `underlay()` the dark cushion under a low plant.
- Houses with a model of their own: `pipeline/items_lots.py` knows them from `replaces` in landmarks.json and in the manifest of the models, so a new model needs no data run. Nothing hangs on their walls (up to 1.6 m before them), stands on their
  plot between wall and pavement, on a step of the model (paving that rises more than 7 cm within 0.6 m) or on paving of the model with a roof over it (`Place.in_air`). What stands on the pavement stays. What should stand against a model's wall
  needs that wall's own surface.
- `forecourts()` in items_place.py: strips that are paved and level with the sidewalk before shops and offices (GROUND's `ground_yards_paved.pkl`) have a row of the same pots, a bench between two pots, a
  stand for bicycles or tables; no garden.
- Nothing stands inside a house: `P.put` refuses points inside an outline of a building, also for plants that come with a height of their own (front yards, yards behind). Test: count the rows of `placed/` inside the outlines.
- `OUTSIDE` in items_place.py: what a shop puts on the walk if its name says what it sells, by the same numbers as `SHOWS`. `kind:0,3` = nothing but these looks. Shops whose name says nothing (`VAGUE`) take a line of `LOCAL` (what a quarter is full of: souvenirs and trinkets in Chinatown, dyed shirts in the Haight, basins and shoes in the Mission) or else of `GOODS`: one line for each shop, so that what stands there belongs together. The racks, bins and barrels of `recipes_walk.py` have the weight 0 for `sidewalk_shop`: only these lists put them out.
- `pipeline/items_stalls.py`: rows along a front. `gaps()` = the stretches of a shop front that are free of doors and of what stands there already; `shop_front` puts its groups into those, never across the door. Grocers
  (`GROCER`, by the number of the name) fill every such stretch side by side with `WARES` (weights for Chinatown, the Mission and elsewhere), the herbalist of Chinatown with `DRY`, a baker has `pink_boxes` beside the door. Nothing is deeper than
  the pavement less 1.8 m for people and .4 m for what stands at the kerb; on a front that slopes by more than 8 % only narrow things, by more than 17 % none. `often()`: in Chinatown and the Mission more shops have something outside. On Stockton Street two in three general stores (`ANY` names) are markets with such rows as well. On Grant Avenue (`grant()`) every shop whose name allows it (`GIFTS`) has a row of `SOUVENIRS`: tins of umbrellas, trinkets, cards, parasols. `P.passage()`
  sees to it that no post, tree or bicycle narrows the walk to less than 1.75 m before such a thing, and keeps later things out of there; where a post stands, something flatter takes its place.
  The things are in `recipes_stalls.py`: `produce_tiers` and `produce_boxes` (cartons with greens, roots, fruit; `GOODS` = what there is, its price, how it is drawn), `pink_boxes`, `souvenir_tins`. They have rate 0 and are placed only from here.
- `pipeline/items_stories.py`: what people leave and use on residential blocks. A `face` is one side of a block (fronts of homes in one line). A third of all faces have hardly anything; each of the others leans to two things
  (children, garden, giving away, sitting, mending, sport, moving) and gets a handful out of `STORIES`, about one for 20 m: lemons to take, a table laid for a birthday, a bicycle upside down, a new slab behind its tape. One line of that
  text is one story: zone (`w` at the wall, `k` at the kerb), leanings, weight, and its parts with where they stand. A new story is a new line; it needs no other code. The same story never stands twice within 300 m and no look of a
  thing in a story either while there are others. `Teller.spot` keeps 1.8 m of the pavement free, nothing stands before doors, garages and stops, tables (`!`) only where it is level.
  Before that, `borders` puts `tree_border` round street trees (the trunk comes up through its middle; none where the walk would be narrower than 1.8 m), `bin_day` the bins of all houses at the kerb in one quarter out of nine, and
  `sleeves` knitted sleeves on the posts of a face here and there. The kinds are in `recipes_doorstep.py` and `recipes_pastime.py`; most have no `places`, for only the stories know where they go.
  `recipes_nook.py` has what stands on roofs and behind houses (walks, steps and rails over the roof, patches, weather stations, airers that turn, bean poles, corn, vegetable rows, sails against the sun, trees on wires, parts of cars).
  `cables` lays `ev_cable` (six lengths) from a house to its kerb. `recipes_steps.py` has what comes to a door and what a block keeps together, `recipes_sills.py` window boxes (`window_garden`: looks 2 i and 2 i + 1 are one
  sort of box, planted in two ways, and hang side by side on one house) and the signs beside doors and garages; those stand in `fixtures.ts`.
- `SWAP` in items_place.py: a lamp beside a door (`porch_lamp` in the fixtures) becomes one of the five kinds of porch lamp. All of them have their origin in the middle of the plate on the wall.
- `pipeline/items_over.py`, called by items_sites.py: garlands from house to house (`OVER`: which street, how far apart, which looks, how high; both houses must be higher and no tree in between), and on
  building sites with room the frames of new houses (at most three) with a crane beside the first. `water()`: the four harbours of `HARBOURS` with docks and fingers as the map has them, a boat on both sides of each finger, container
  ships at anchor in the south bay, sails north of the city, the floats and bridges of the Ferry Building's gates (`ferry_gate`, one look for each gate, because the bridges differ), ferries. The water lies at
  0.15 in the core and where the backdrop's mesh has it beyond; origin of everything that floats: y = 0 is the water, the bow is the front.
- `fleet()` in items_over.py (`recipes_fleet.py`): the map has the outlines of two old ships at the Embarcadero, which the buildings leave out (`building=ship`): `old_ferry` lies on that of the Santa Rosa, `paddle_boat` on that of the San Francisco Belle
  (made after what such ships look like, under invented names). `harbour_boat` (two tugs, the fire brigade's, the pilots', three for fish and crabs) ties up along the piers of `WORKBOATS`, 0.7 to 1.8 m from the pier's edge.
- `vendors()` in items_sites.py: people who sell things from a blanket, a rack or a cart (`recipes_hawk.py`) on wide pavements of a few streets (`VENDORS`: nine stretches, what is sold in each, how far apart). Bars before windows on the ground floor of homes (`window_bars`): fixtures.ts, `BARS`.
- Fire escapes (`fire_escape`): `escapes()` in fixtures.ts finds the decks in the mesh of a house by their front edge. Origin of the things for the rail (`recipes_escape.py`) = the top of the rail, which runs
  along x, the street is at -y. Pots stand where the deck is free (cells of 5 cm, marked with everything of the mesh above it). More of it in Chinatown.
- `pipeline/items_fair.py`, last in items_sites.py: what comes and goes with the day (`recipes_fair.py`): carts, photo booths and a ticket office along the Embarcadero, storage pods and racks full of bicycles at the kerb,
  bounce houses, small stages and the hurdles of a dog school in parks. `ALONE` in items_place.py says how far apart two of a kind are at least.
- `pipeline/items_walls.py`: the walls that hold up the gardens (GROUND's `WORK/ground_drops.pkl`; without it nothing happens). `Walls.clash`, asked by `Place.put` for everything that stands on the ground: nothing on a public stair
  or in a gap of a wall, no foot across a wall, what is longer than 1.2 m keeps half a metre away. `Walls.fill`, after the yards and the hills: what lives on them (`recipes_edge.py`: ivy, bougainvillea, rosemary, ice plant over the
  edge, ferns and drain pipes in the face, a rail on top; and pots, tools, ladders, compost bins, weeds of the other files at the foot). Each wall has a character, one plant runs along ten metres of it. Close to a street about one
  thing in 2.5 m, further in one in 6 m; on slopes and in parks only what grows by itself. What hangs has its origin on the upper front edge of the wall; `box` in the catalogue says
  how far each look reaches down.
- `KEEP` in items_place.py: polygons at landmarks where nothing of ours may stand (the Fairmont's marquee and drive, the steps of Mission Dolores, the foot of the Geary stair). A tree with more than nine numbers in data/props has
  a bed of its own with lifted slabs: nothing of ours within 0.62 m of it (`P.beds`), and no border, grate or bag. `HEDGES`: clipped hedges from here to there, drawn by hand along a landmark's walls; with a floor height they stand on it (the Fairmont's walls at 88.15), and the old block of the house (`in_air`) doesn't stop them, only the model's mask.
- `Steps` in items_place.py: nothing on GROUND's drawn flights (meshes `stairs` in `data/ground/<tile>.sfm`) or right before them: a ring round each thing, half its width plus 0.15 m for green, 0.55 m for small things, 1.1 m for larger ones, 2.6 m for art (`ART`); low weeds under 15 cm keep only 8 cm away (in the joints beside a flight, never on a tread). Mounted things and balcony rails are not asked.
- `pipeline/items_solid.py`, last in items_place.py: `data/items/solid/<tile>.bin`, a box for whatever stands on the ground and is stiff and heavy enough to stop a car (`GROUPS`, `NOT`); `Items.solids()` hands them to whoever drives.
- `pipeline/lots_layout.py` makes `WORK/lots.json`: where the bays of a lot lie. A car stands on a bay if its `taken` is below the `full` of the lot; everybody reads it the same way.
- `pipeline/items_windows.py`: what stands behind the panes (`WORK/shops.json`): displays .25 to 1.1 m behind the glass, tables of cafes and restaurants at 1.75 m, machines and mirrors with their backs
  at 2.75 m, lamps under the ceiling; nothing within 1.6 m of the door. A front that lies inside the room of another shop gets nothing (`behind()`). Off with WINDOWS=0. Rows of things in a shop have a tenth number, the byte of the shop's light (`src/buildings/shopLight.ts`):
  the game gives them the light of that room, by day and at night, and shows them only in the fine and coarse form, because beyond 27 m the panes are pictures.
  `SHOWS` in the same file says what the name on a sign promises: a shoe repairer shows shoes and boxes, a wool shop wool. The key is the 16th column of shops.json, the place of the name in `SIGNS`
  (blender/facades/build_textures.py); per name what stands on the floor, on a plinth and along the back, `kind:0,2-4` = only these looks. Without a name the kind of shop decides (`WINDOW`). `paper()` dresses empty
  shops: `window_paper` on the inside of the panes, origin = middle of the sheet's lower edge, and what was left behind. `TILL`: how often a counter with a till stands at the back; cafes get a bar with a machine.
  Try another file of rooms with `SHOPS=<file>`. Nothing is put where the furniture of the room itself stands (`pipeline/buildings_furniture.py`, `FURNITURE=` another furniture.bin).

- What only a window shows is in `recipes_panes.py` (hardware, wool, toys, kitchen, chemist, paper), `recipes_counters.py` (cleaners, bakers, restaurants, salons, bars, books) and `recipes_craft.py`
  (pizza oven, soft ice, bubble tea, meat and fish counters, spices, flowers behind glass, chairs of dentists and nail salons, potters, tailors, weavers, instruments, models of houses). They know one place, `shop_window` with rate 0, so a
  kind that no row of `SHOWS` or `WINDOW` names is never placed. A shop has each kind in `ONCE` only once; one that stands on its own table or stand must be at most 1.4 m deep, because the painted room begins 3 m behind the glass.
- Everything stands on the ground as it is drawn (`stand()` in items_place.py, five samples under its foot): low things follow the slope, tall ones stay upright with the lowest corner
  on the ground, and what would hang over a step or an edge isn't placed.
- What stands before a shop follows what the shop sells (`WORK/shops.json`, `FIRST`, `TABLES` and `OWN` in items_place.py).

- What the ground is under a point says `pipeline/items_ground.py`: `name(p)` is one of paved, road, sidewalk, median, park, soil, water, path, house (no ground there), asphalt (car parks,
  alleys, service ways), lawn, bed (a front yard's soil). `GREEN` kinds stand only on soil or lawn, `HARD` kinds never do; `python items_ground.py <folder>` counts what stands where.
  It has to say what is drawn, not what was planned: `ground_lots.py` turns some front yards into car park (asphalt), and hollyhocks grew out of the tar until `tarred()` knew.
- Shop fronts: a look can say something that isn't true of every shop. `fits` in the recipe (`fits={look: (shop kinds, ..., True)}`) goes into the catalogue as `{"for": [kinds], "own": 1}`; a look that isn't
  named suits every shop, `own` ones bear an invented name and hang only where the shop has no sign board. `fitting()` in items_place.py and `suits()` in fixtures.ts read it.
- Paint (`recipes_paint.py`, drawn by `paint.py` as flat shapes, so it needs no texture): tags, throw-ups, pieces, stencils, painted-over patches, murals. Origin = middle of the work on the wall,
  `box` in the catalogue = its outline per look. `GRIT` in items_fixtures.py says how much of it a neighbourhood has (0 to 3; Clarion Alley 3), `painter()` in fixtures.ts puts it on walls that can be
  seen from a street, an alley or a lot, no work twice within 45 m (murals 160 m). Everything lettered is invented. Such recipes are `plain=True`: they return the finished arrays for each form.
- Parklets: `parklets()` in items_sites.py puts them in free stretches of the parking lane before cafes, restaurants and bars. The deck is .33 m above the lowest point of the mesh and lies flush with the
  walk; -y of the recipe is the road's side. Tables and chairs on it are ordinary items with a height of their own.
- Two sets need no program of their own; `pick()` finds them by the names of the places in the recipe: what people have outgrown (`recipes_outgrown.py`: `kerb_bulk`, `sidewalk_home`, `driveway`, `yard`)
  and what comes and goes by the back door (`recipes_backdoor.py`: `alley`, `loading_dock`, `restaurant`, `grocery`, `cafe`, `street_work`, `construction`; raccoons and skunks in `alley`, `yard` and `park`).
- What crews leave in the street (`recipes_crew.py`, `recipes_mates.py`) stands only where `street_works()`, `sites()` and `renovations()` in items_sites.py put it. `JOBS` there says what belongs to one job (a trench for a
  main, a splice in a tent, a new kerb, trees to be planted, ...): a line is a weight and the names in their order, `name:look` for one look only. `JOB_ROOM` has the room along the kerb, look by look where they differ much.
- Landmarks are models with rooms and steps of their own: `landmark()` in items_place.py asks `pipeline/landmark_mask.py` for everything that is put down or comes from fixtures.json. Nothing stands inside one, over the edge of
  its steps or up through its marquee; on its paving and plinths things stand at the height of the model.
  Things that hang on a wall or come with a height of their own are asked, too: not under the paving of a model that was put there later.
- `engine/export/more.py`, called by the engine's exporter for each tile after the city's placement (`SF_MORE=0` leaves it out): window boxes by district and taste,
  climbers by doors, over garages and on blank walls, pots on the treads of stoops, litter and September leaves by district, street and the shops nearby (gum spots and
  puddles as `wear`), and 19 whole sites over the map: tower cranes on empty lots that land use and zoning allow, scaffolds with a covered walk, road works with plates.
  Everything is chosen by place hash from the city's data, so a tile comes out the same whichever others were made; what it did goes into `more.json` beside the stage.
- Streetcar tracks: `rails()` in engine/export/items.py moves what stands on OSM's surface tram and cable car tracks (1.7 m each side) or on their platforms
  the shortest way off them, up to 6 m, onto free ground that is not road, or drops it (the farmers' market by the Ferry Building stood on the F line's
  platform). Flat things, what is fixed to walls and what stands high above the ground stay.
- Slopes: `steep()` in engine/export/items.py takes pots and furniture (`STEEP_GROUPS`) off yard and lot ground (GROUND's kind 0) steeper than 30 %:
  the wild banks of steep lots. What stands on a stoop or a wall (more than 30 cm above the ground there) and what stands on pavements stays.
- High up: in a tile, what stands more than 4.5 m above the ground gets the coarse form (lod 1); window boxes and other plants on walls only above 9 m,
  since from the pavement below their leaves are seen from a few metres.
- `ROOMY` in items_place.py: let into the ground, so level soil all round it, no wall of a raised bed and no trunk close by. Wide doors without steps keep their place free, too.

Random numbers come from `rnd()` in `pipeline/items_rnd.py`, not from the one in streets_base.py: that is a bare checksum, whose draws for keys with the same end know of each other, so that whatever had chosen
the kind had half chosen its look too (tall hedges stood in one look of six). In `put()` a look is a share of all looks (0..1) or a whole number: that look of the recipe or one made of it later.

For trials: `ITEMS_OUT` = another library with its catalogue (build, check, bundle, items_place, items_fixtures, look), `FIXTURES` = another fixtures.json, `ITEMS_PLACED` = the placement whose
neighbourhoods decide which coarse forms share a pack (bundle).

### Files the game reads
`lib/<kind>.v<n>.l0.sfm` is the fine form of one look. Coarse and far forms under 35 and 20 kB (as sent) come in packs of kinds that stand in the same places (`blender/items/bundle.py`, run by
`publish.sh`): `near_<n>.l1.sfm` and `far_<n>.l2.sfm`; larger ones and those of kinds that nobody has placed are files of their own. `packs.json` tells the game which form is where, and how many
label sheets there are. The packs are cut by a placement (`ITEMS_PLACED`), so `bundle.py` runs once more when the whole map has been placed anew.

The first load must not grow. So, before the loading screen goes (`Items.early`), the game asks only for
- `first.<hash>.sfm`: all pictures small and in one file, the labels with 1024 px and the surfaces with 256 px, 1.9 MB instead of 33 (one by one, for a page that finds none, they are in `1k/` and
  `surf/1k/`); bundle.py makes them, and `first` in packs.json names them;
- the form `first` of the squares within 60 m (`RING`): things that take up more than .012 radians from where the camera is (`GLANCE`, some twenty pixels at 1440 lines), coarse up to 28 m, far beyond.
  Where a visit starts when the address says nothing (`STARTS` in bundle.py, the same place as in main.ts) all of it is one file, `lib/first_0.<hash>.l1.sfm`: the rows of the placement and the coarse forms of just the
  looks that stand there. It is as old as the last run of bundle.py: whoever places the map anew runs that too (publish.sh does; for a live library `ITEMS_OUT=public/assets/items bundle.py --first`), or things stand in the old
  places for the first second.
Then the coarse form takes its place in each square in one frame, then come the fine and far ones, then the large pictures: another thread unpacks them and what a frame leaves over takes them to the card in
squares of 256 px (`src/core/finer.ts`). Nothing larger than those twenty pixels may appear closer than 60 m after the screen has gone. With `hud=0` everything is there before the picture is taken, in full size.

Real data decides which place is where: OSM shops and restaurants, land use, bus stops, building types, roof area. Things come in groups
that make sense (moving day: boxes, lamp, mattress, taped mirror), with gaps between them.

## Numbers
First 150 kinds, judged on the hero block; then 600; then 2000 and more. Four looks per kind on average.

## Printed things
All companies, products, people and phone numbers are invented. No real brands, logos or badges.

## Billboards
Made by the lead, not as items. Structure (rooftop frame, wall mount, single pole, bus shelter panel) x artwork, at places where San Francisco really has them
(OSM `advertising=*`, SoMa, along the freeways). Artwork: invented AI start-ups with the deadpan copy the city's real ones are known for.
Lit from below at night.
