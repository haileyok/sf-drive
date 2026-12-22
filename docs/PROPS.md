# Street props: kinds, models and columns

STREETS places these (`pipeline/streets*.py`), PROPS models them, the engine instances them. The models come as one GLB per
family with `public/assets/props/manifest.json`; the format is in `docs/ARCHITECTURE.md` (PROPS). If you change a kind, change
this file in the same commit.

## Rows

`public/data/props/{tile}.json` holds `{ "<kind>": [[x, y, z, heading, scale, variant, ...extra], ...] }`.

- `x`, `z` are tile-local, `y` is absolute. All in metres.
- **Origin** of every model: the centre of its base at ground level, except the parts marked *mounted*
  (sign plates, blades, signal heads), whose origin is the centre of the plate or housing.
- **Front** of every model is **+z**. `heading` is `rotation.y`: 0 = +z = north, clockwise from above. So a prop
  with heading `h` faces `(sin h, cos h)`. With +z to the front, +x is on the *left hand of someone looking at the
  front* (left-handed frame, seen from above: +z up the page, +x to the right).
- `scale` is uniform. 1 unless a table says otherwise (trees).
- `variant` is an integer; the tables say what it means. Where a variant changes the shape, the manifest has one entry per
  variant, `<kind>.v0`, `<kind>.v1`, ... A model with one shape is just `<kind>`.
- `y` is the ground under the origin: the **top of the sidewalk** for things on sidewalks (road surface + 0.15), the
  road for things on the road. Poles and trees should run 0.3 m below the origin so that slopes show no gap.
- Props stay upright on hills, except `parked_car`, which has pitch and roll columns.

Materials: PBR metallic-roughness. Emissive parts (lamp lenses, signal lenses) must be separate materials with
the names given below, so the engine can drive them.

## Signals

`signals.json` places the heads; the poles are props.

| Kind | What it is |
| --- | --- |
| `signal_post` | The SF corner post: round steel, 114 mm (4.5 in) diameter, **3.4 m** tall, domed cap, cast base 0.35 m wide and 0.3 m high with four anchor bolts, galvanised grey (weathered, a few stickers up to 2 m). Front = the street it stands beside; no arm. |
| `signal_pole` | Taller post, 150 mm at the base tapering to 110 mm, **5.5 m**, for heads mounted over parked trucks on wide streets. Same finish and base. |
| `signal_mast` | Pole with mast arm: octagonal or round tapered steel, 250 mm at the base to 180 mm, **6.4 m** tall, arm leaving at **5.9 m** with a gentle rise, so the arm centre is at **6.1 m** at the tip. The arm runs along local **+x** (towards the middle of the road for a driver who looks at the front). Variant = arm length: `v0` 6 m, `v1` 9 m, `v2` 12 m. Base plate 0.5 m with bolts. |
| `signal_mast_lamp` | The same with a street light above: pole **9.1 m**, a 2.4 m lamp arm along +x with one LED cobra head (lens at local x 2.5, y 9.0). Same variants. Lens material `lamp_glow`. |
| `signal_cabinet` | Controller cabinet at one corner of each signalised intersection: aluminium (often painted dark green, or wrapped in art), 0.76 wide x 0.43 deep x 1.3 m high on a 0.15 m concrete plinth. Door = front. Variant 0 bare aluminium, 1 dark green, 2 art wrap. |

Heads (*mounted*; not in the props files but rows of `signals.json` `heads`, same model rules; `kind` there is the
model name). Origin = centre of the housing, +z = the lenses:

| Kind | Real thing |
| --- | --- |
| `signal_head_12` | Three 12-inch (305 mm lens) sections, housing 0.34 wide x 1.07 high x 0.20 deep, black (older ones a very dark green), cut-away visors 0.25 m deep. Main far-side heads. |
| `signal_head_12bp` | The same with a black louvred backplate, 0.60 x 1.33 m, with a 50 mm yellow reflective edge. On mast arms and on rebuilt streets (Van Ness). |
| `signal_head_8` | Three 8-inch (203 mm lens) sections, housing 0.25 x 0.76 x 0.17, black. Near-side and secondary heads on older corners. |
| `signal_head_arrow` | As `signal_head_12`, but the lenses are left arrows (`variant` 0) or right arrows (1). Protected turns. |
| `signal_head_ped` | Pedestrian countdown head: one housing 0.47 wide x 0.42 high x 0.20 deep, black, egg-crate visor. Left half: walking person (white) or upraised hand (Portland orange); right half: two-digit countdown (orange). |
| `signal_head_bike` | Three 8-inch sections with bicycle symbols, black. Only where separated bikeways have their own phase. |
| `signal_head_transit` | Muni bar signal: three 8-inch sections with white bars (vertical = go, horizontal = stop) on black. Van Ness BRT and the rail lines. |

Lens materials, from the top: `lens_red`, `lens_yellow`, `lens_green`; for `signal_head_ped`: `ped_hand`, `ped_walk`,
`ped_count` (a plane with UVs 0..1, for the engine's digits). Unlit lenses are dark tinted glass, not black.
Every head has a mounting bracket: a 40 mm pipe loop out of the back that reaches **0.22 m** behind the housing's
centre (that is how far heads stand off their pole). On mast arms the bracket is a clamp behind the head.

Typical mounting heights (centre of the housing): `signal_head_8` 2.95 m, `signal_head_12` 3.2 m on a post (top of the
housing just above the post) and 4.7 m on `signal_pole`, mast arm 6.1 m, pedestrian heads 2.45 m.

## Signs

Signs are plates; the post is a row of its own (`sign_post`), so one plate model works on posts, light poles and signal
poles alike. This follows the city's inventory, which says what each sign hangs on.

`sign` (*mounted*, origin = centre of the plate, front = the printed side; `y` is the plate's centre): row
`[x, y, z, heading, 1, variant]`. Aluminium, 2 mm, retro-reflective face, bare grey back with two bolts. The variants, with
width x height in metres:

| v | Sign | Size |
| --- | --- | --- |
| 0 | STOP (R1-1), octagon, white on red | 0.76 x 0.76 |
| 1 | ALL WAY plaque (R1-3P), white on red | 0.46 x 0.15 |
| 2 | YIELD (R1-2), triangle, point down | 0.76 x 0.66 |
| 3 | ONE WAY, arrow to the reader's right (R6-1R), white arrow on black | 0.91 x 0.30 |
| 4 | ONE WAY, arrow to the left (R6-1L) | 0.91 x 0.30 |
| 5 | DO NOT ENTER (R5-1) | 0.76 x 0.76 |
| 6 | No left turn, symbol (R3-2) | 0.61 x 0.61 |
| 7 | No right turn, symbol (R3-1) | 0.61 x 0.61 |
| 8 | No left turn and no U turn, symbol (R3-18) | 0.61 x 0.61 |
| 9 | No U turn, symbol (R3-4) | 0.61 x 0.61 |
| 10 | No right turn on red: symbol with "ON RED" (R13A CA) | 0.61 x 0.76 |
| 11 | No left turn on red, the same mirrored (R13B CA) | 0.61 x 0.76 |
| 12 | SPEED LIMIT 15 (R2-1) | 0.61 x 0.76 |
| 13 | SPEED LIMIT 20 | 0.61 x 0.76 |
| 14 | SPEED LIMIT 25 | 0.61 x 0.76 |
| 15 | SPEED LIMIT 30 | 0.61 x 0.76 |
| 16 | SPEED LIMIT 35 | 0.61 x 0.76 |
| 17 | NO PARKING ANY TIME, red on white, double arrow (R26 CA) | 0.30 x 0.46 |
| 18 | TOW-AWAY NO STOPPING with hours, red on white, tow-truck symbol (R30, R32) | 0.30 x 0.46 |
| 19 | Street cleaning: NO PARKING 8AM to 10AM TUES, broom symbol, red on white | 0.30 x 0.46 |
| 20 | 2 HOUR PARKING 8AM to 6PM MON THRU FRI, EXCEPT VEHICLES WITH AREA PERMITS, green on white | 0.30 x 0.46 |
| 21 | Disabled parking only, blue and white (R99C CA) | 0.30 x 0.46 |
| 22 | Passenger loading only, 5 minutes, white (R38 SF) | 0.36 x 0.53 |
| 23 | PARK AT 90 DEGREES, green on white | 0.30 x 0.46 |
| 24 | Pedestrian crossing, yellow-green diamond (W11-2) | 0.76 x 0.76 across the corners 1.08 |
| 25 | School, yellow-green pentagon (S1-1) | 0.76 x 0.76 |
| 26 | Stop ahead, symbol, yellow diamond (W3-1) | 0.76 (diamond) |
| 27 | KEEP RIGHT, symbol (R4-7) | 0.61 x 0.76 |
| 28 | RIGHT LANE MUST TURN RIGHT (R3-7R) | 0.76 x 0.76 |
| 29 | LEFT LANE MUST TURN LEFT (R3-7L) | 0.76 x 0.76 |
| 30 | BUS TAXI ONLY lane (SF, black and red on white) | 0.76 x 0.91 |
| 31 | Bike route or wayfinding, white on green (D11-1) | 0.61 x 0.46 |
| 32 | DEAD END, yellow diamond (W14-1) | 0.76 (diamond) |
| 33 | SPEED HUMP, yellow diamond (W17-1) | 0.76 (diamond) |
| 34 | Muni bus stop flag: blue with the white worm logo and route numbers | 0.46 x 0.61 |
| 35 | Turning vehicles yield to pedestrians (R10-15) | 0.76 x 0.76 |
| 36 | SCHOOL / SPEED LIMIT 15 / WHEN CHILDREN ARE PRESENT, yellow-green and white | 0.61 x 1.14 |
| 37 | 49 Mile Scenic Drive: white seagull on blue | 0.61 x 0.61 |
| 38 | EXCEPT BICYCLES plaque, black on white | 0.61 x 0.30 |
| 39 | Down-pointing arrow plaque, yellow-green (W16-7P) | 0.61 x 0.30 |
| 40 | Parking: "P", white on blue | 0.46 x 0.46 |
| 41 | NO TRUCKS OVER 3 TONS | 0.61 x 0.61 |
| 42 | Other regulatory: black on white, small text | 0.46 x 0.61 |
| 43 | Other warning: yellow diamond, small symbol | 0.76 (diamond) |

Best as one unit-quad-with-thickness mesh per outline and one atlas texture; a diamond's size is the side of the square.

`street_blade` (*mounted*, origin = centre, both sides printed): row `[x, y, z, heading, 1, variant, text, block]`. San
Francisco's own: **black letters on white**, 0.20 m high, 0.61 to 0.91 m wide by the length of the name, 3 mm
aluminium with a thin black border, the street name in capitals (`text`, e.g. `"CASTRO"`), a small block number with an
arrow (`block`, e.g. `400`, 0 = none). `heading` = the direction the printed face looks at; the blade runs along local x, parallel
to the street it names. `variant` 0 = small blade on top of a post, 1 = large version (0.30 high, 1.2 to 1.8 wide)
on signal poles and mast arms. The text is drawn by the engine (canvas atlas); the model is a blank blade with UVs 0..1.

`sign_post`: the city's 2-inch (60 mm) round galvanised post straight into the sidewalk. `v0` 3.05 m, `v1` 3.66 m (carries a
stop sign with two street blades on top), `v2` 2.4 m. Front does not matter.

A **stop sign** is therefore: `sign_post` v1, `sign` v0 with its centre 2.55 m above the sidewalk, facing the driver it controls, `sign` v1 0.48 m
below that at all-way stops, and two `street_blade` near 3.4 and 3.62 m, at right angles.

**One pole, not two** (`pipeline/streets_tidy.py`, near the end of `streets.py`; alone it does the same to finished tiles): the sources give a sign its own post although it hangs on the lamp
half a step away. Such posts go, their signs and names hang on that pole, in front of it and not inside it, none over another; rows that are there several times stay once. Of two lamps of a kind within 4.5 m
that light the same street (1136 of 18,851: the city's list of signs has their pole twice) one goes.

**Lanes are free** (`pipeline/streets_lanes.py`, after that step, alone too): what stands on the road came from other lists than the lanes. Bicycle docks in a lane move onto the sidewalk, a station at a time,
as near to the kerb as most of them find room and 1.1 m stay free between the bicycles and the wall behind them (258 docks of 16 stations; two stations find no such place and go, as do docks with a tree or a pole in the way),
parklets into the parking lane, parked cars that reach into a lane go (1142 of 71,552). An edge of `roadgraph.json` gets `clear: [right, left]`, the metres from its line to what stands along that side,
where that is nearer than the edge of the outer lane and 0.75 m; bicycles keep 0.6 m from it (`riders.ts`), in a painted lane where the thing reaches into that from outside. After either: `wires.py` (wires hang on those poles) and
`nightlight.py` (lamps).

**On new ground** (`pipeline/streets_walls.py <ground folder the rows were made on>`, whenever `data/ground` has new heights or walls): everything takes the height of the ground it stands on now. No trunk stands within
0.6 m of a retaining wall (`WORK/ground_drops.pkl`) or on stairs: it moves to the nearest free place of its lot, and goes where there is none (39 of 98,651). The cars of the parking lots are parked anew from `lots.json`.
Trees on uneven ground get three more numbers, `[x, y, z, h, s, variant, slope east, slope north, metres to the next wall]`, 0 metres = nothing fits at its foot. `Props.foot` goes by them: a paved bed only on
ground of less than 15 degrees with room round it, plain earth otherwise, nothing where it is steeper than 32. Afterwards `wires.py`, `nightlight.py`, `buildings_skyline.py` (crowns) and `tools/woods.mjs` (trees far away).

**By hand** (`pipeline/streets_hand.py`, near the end of `streets.py`; alone it puts them into finished tiles): what no list has and everybody knows, so far the four floodlights of Kezar Stadium, `stadium_mast`: 30.6 m, three arms
with six lamps each that look down to the front (+z), a ladder in a cage behind. 16,800 / 4,200 / 960 triangles, seen up to 1,400 m. The lamps don't burn.
Trees named there move to a place typed by hand; it is looked up first, and the script stops if that place is on the roadway or in a wall. `pipeline/feet/road.py` looks at all trees of the finished tiles
and ends with 1 if one stands on the asphalt: run it last, after every change by hand.

**What stands wrongly on its ground** (`pipeline/feet/run.sh <folder for lists> <trees.<hash>.json>`, after `streets_walls.py`, before `walks.py`; needs GROUND's finished tiles, `ITEMS_OUT` and about 20 minutes): things over the edge
of a wall step back onto it; no car on a bed of a front yard, a planted bank or a yard's path; no tree in a playground's patch, a court or beside a tub, a bench or a basin on a square; and nothing grows straight out of
the pavement: where neither `roadwear.py`'s bed nor the game's own fits, the tree takes a step of up to 1.2 m along or across the sidewalk to where one does, or up to 3 m onto soil, and goes where there is neither (234 of 98,600). No crown
reaches into the marquee or the cornice of a landmark (`canopies.py` asks `landmark_mask.over` for the whole crown of the look that the game picks, from `woods.bin`).
**Trees on squares** have the three numbers of uneven ground with 0 metres: the game lays nothing at their foot, and `roadwear.py --beds` a steel grate in the paving. Where no grate fits (`no_grate.py`: uneven, or a sunken floor)
the last number is 3 and the game's bed lies there. Afterwards `walks.py`, `tools/woods.mjs`, `roadwear.py --beds`.

## Street lamps

`heading` = across the road from the pole: the arm reaches along **+z**. Lens material `lamp_glow` (emissive, driven by `night`).
"Lens" is the light's local position; `lamps.bin` uses the same numbers, so keep to them.

| Kind | Real thing | Lens (x, y, z) |
| --- | --- | --- |
| `lamp_cobra` | The normal SF light. LED cobra head, 0.65 x 0.35 x 0.12 m, on a 2.4 m curved bracket arm. `v0`: round tapered **concrete** pole, 0.25 m at the base, 8.5 m (older streets). `v1`: galvanised **steel** pole, 9.1 m. `v2`: steel **trolley pole** 0.27 m thick and 8.2 m tall with a ball cap, carrying the span wire (wide clamp at 6.6 m) and the lamp arm above. | 0, 8.6, 2.5 |
| `lamp_cobra_tall` | Wide arterials (Van Ness, Embarcadero side roads, SoMa): 10.7 m steel, 3 m arm. | 0, 10.4, 3.1 |
| `lamp_cobra_double` | On medians: 10.7 m, two arms, along +z and -z. | 0, 10.4, +-2.6 |
| `lamp_wood_arm` | Cobra head on a 1.8 m arm, *mounted* on a `utility_pole` (origin at the pole's axis, y at ground). | 0, 7.6, 2.0 |
| `lamp_path_of_gold` | **Path of Gold**, Market Street from the Embarcadero to 17th Street. Fluted cast-iron column on a tall sculpted base with the "Winning of the West" relief band, 10 m overall, painted brown-gold; three amber glass urns on a cross-arm (one high in the middle, two lower at the sides, along local x), and the trolley span wire is attached to it. | 0, 9.6, 0 and +-0.75, 8.9, 0 |
| `lamp_golden_triangle` | The ornate downtown standard around Union Square (Post, Sutter, Geary, Powell, Stockton, Grant, O'Farrell, Ellis): green-bronze cast-iron column, 5.3 m, two (`v0`) frosted ribbed globes on a scrolled cross-arm along local x. | +-0.55, 4.9, 0 |
| `lamp_dragon` | Chinatown, Grant Avenue from Bush to Broadway: 1925 lamp, 5.6 m, two gilded dragons climb a green pole and carry a six-sided red and gold lantern with a pagoda roof and bells. | 0, 4.9, 0 |
| `lamp_acorn` | Pedestrian-scale acorn or teardrop light, 4.0 m, fluted dark green pole, frosted globe with a cap: Hayes Valley, Valencia, Octavia, Castro, Civic Center, parks. `v0` acorn, `v1` plain sphere, `v2` modern flat disc on a slim grey pole. | 0, 3.8, 0 |
| `lamp_wall` | Wall lantern, *mounted*. Rare. | 0, 0, 0.3 |

Peace Plaza in Japantown has six `lamp_acorn` `v1` (warm globes, 4 m) along its edges, typed in `streets_hand.py`: at least 1.85 m from walls and other things, none in the middle or before the pagoda's steps.

`utility_pole`: PG&E wooden pole, 0.30 m at the ground to 0.20, 12 m tall, dark brown weathered fir with a 2.4 m crossarm along
local x at 11.2 m with four insulators, a steel ID tag, telecom cables at 6.5 m. `v0` plain, `v1` with a grey transformer can at 9 m.
`muni_pole`: trolley-wire pole without a lamp, 0.27 m steel, 8.2 m, ball cap, brown or grey, clamp at 6.6 m. Front = the street.

## Furniture

| Kind | Real thing, size, front, variants |
| --- | --- |
| `hydrant` | SF low-pressure hydrant: white cast iron, 0.80 m tall, 0.26 m barrel, two 2.5-inch and one 4.5-inch outlets, pentagon nut on a domed bonnet. Front (big outlet) = the street. |
| `hydrant_awss` | High-pressure (AWSS) hydrant: heavier, 0.95 m tall, 0.36 m barrel, three large outlets, white body. Bonnet colour by pressure zone: `v0` blue (Jones Street tank, low areas), `v1` red (Ashbury tank), `v2` black (Twin Peaks). |
| `meter` | Single-space IPS or MacKay meter: 1.5 m, 60 mm grey post, domed head 0.18 wide x 0.30 high with a small screen and card slot; the screen faces the **sidewalk** (-z), the back faces the street. Variant = cap colour: 0 grey (general), 1 yellow (commercial loading), 2 red (six-wheel trucks), 3 green (short term), 4 blue (disabled), 5 black (motorcycle), 6 brown (tour bus). |
| `paystation` | Multi-space pay station (LUKE or Strada): grey-blue cabinet 0.36 x 0.28 x 1.55 m, top falling towards the face. Front: screen deep in a frame under a peak, 12 keys and 3 buttons, card reader, coin slot, receipt chute, all raised from the panel. Back: service door with gap, lock, hinges, vents, P badge, number plate. Solar panel 0.34 x 0.24 m (no wider than the cabinet) on two posts, tilted 25° to the face. Screen faces the sidewalk (-z). 3,472 / 676 / 106 triangles. |
| `bus_shelter` | Muni shelter by Lundberg Design: 4.3 long (x) x 1.5 deep x 2.6 high, **rippled translucent red polycarbonate roof** with a photovoltaic film, slim grey steel frame, etched glass back with a map panel, bench. Open side = front = the street. `v0` with an illuminated ad box at the end on the +x side, `v1` without, `v2` short (2.9 m). |
| `bus_stop_pole` | Muni flag pole, 3.0 m, slim, with the round-cornered flag sign and solar lantern on top. |
| `bench` | Street bench, 1.8 m, dark green steel slats, with a back. Sitting person looks to +z. |
| `bin` | City litter can, 0.60 m diameter, 1.05 m: concrete-look round body with dark green steel slats and dome lid with an opening. `v1`: Bigbelly solar compactor, 0.65 x 0.65 x 1.25. |
| `news_rack` | Boxes for papers, front = +z. `v0` (3 looks): green row of eight doors on two posts, 1.93 long (x) x 0.45 x 1.35 m, an advertisement on its back. `v1` (8 looks): two or three loose boxes of sheet metal, at most 1.5 x 0.6 m, 0.93 (free) or 1.0 m (with a slot for coins) high, some chained to the stub of a sign post. Eight invented titles (`kerb/news_sheet.py`: `T`), each with its own skin, front page and card; `kerb/news.py` builds them. |
| `mailbox` | USPS blue collection box, 0.52 x 0.56 x 1.27 m. Front = the pull handle. |
| `bike_rack` | Inverted U, 50 mm galvanised tube, 0.86 high x 0.70 long along local x. `v1`: with a circle in it (Yerba Buena). `v2`: with one parked bicycle. |
| `bikeshare` | One Bay Wheels dock unit with a bike in it: dock 0.35 x 0.75, bike 1.7 m long along z, silver and blue. The front of the bike = -z. A station is a row of these 0.75 m apart. `v0` with a bike, `v1` empty dock, `v2` the kiosk (1.9 m panel). |
| `bollard` | Steel bollard, 0.15 x 0.95 m, dark. |
| `delineator` | White flexible safe-hit post, 80 mm x 0.90 m, two reflective bands, stands on the road. `v1` yellow. Along bike lanes and in painted corners. |
| `fire_alarm_box` | Red SFFD street call box on a 1.5 m post, 0.25 x 0.35 x 0.15 box. |
| `flagpole` | 9 m tapered aluminium pole with gold ball and a flag. `v0` United States, `v1` rainbow, `v2` California. The rainbow flag at Castro and Market is a landmark: `scale` 2.3 gives its 21 m. |
| `ad_column` | JCDecaux advertising column, 1.3 m diameter, 5.0 m, dark green, domed crown. |
| `street_toilet` | JCDecaux public toilet, green oval kiosk, 3.6 x 2.3 x 3.2 m. Door = front. |
| `subway_entrance` | BART and Muni entrance on Market: 1.1 m granite and steel parapet round an opening 3.0 wide x 9 long (z), stairs that go down towards -z, dark at the bottom, a blue pole sign. The person walking in faces -z. |
| `parklet` | Parklet in a parking lane, 6.0 long (x) x 1.8 deep: deck level with the curb, open side to the sidewalk (-z). Six looks: boards and a long bench, painted plywood under a clear roof with strings of bulbs, steel troughs and umbrellas. |
| `tree_grate` | *Not placed yet.* |
| `cone` | Traffic cone, 0.7 m. Few. |

## Trees

Row: `[x, y, z, heading, scale, variant]`. `scale` = wanted height / **reference height**; the variant is ignored, the game picks the look (see "Looks and files"). Trunks start as a single stem, bare up to about 2.5 m where the tree stands on a
sidewalk (at scale 1), because the city prunes them for people and trucks.
Height comes from the trunk diameter (`dbh`, city tree list) with a curve per class and a stable random part, and from lidar where the crown is free of buildings.

| Kind | Species it stands for | Ref. height | Crown | Look |
| --- | --- | --- | --- | --- |
| `tree_plane` | London plane, sycamores, big maples, tulip tree | 11 m | 8 m | Bark in scales of grey-brown, olive and cream; big lobed leaves, open round crown. Market Street. |
| `tree_brisbane` | Brisbane box, swamp myrtle, cajeput, bottlebrush | 8 m | 4.5 m | Dense upright oval, glossy dark green, reddish smooth trunk. |
| `tree_ficus` | Indian laurel fig, banyan fig, carob, camphor | 9 m | 8.5 m | Very dense dark round crown, pale grey smooth trunk. |
| `tree_ginkgo` | Ginkgo, sweet gum, poplar, linden | 9 m | 4 m | Narrow, upward branches, light green (gold in autumn). |
| `tree_magnolia` | Southern magnolia, bronze loquat, loquat | 7 m | 4.5 m | Large leathery glossy leaves, rusty undersides, pyramidal. |
| `tree_pittosporum` | Victorian box, mayten, privet, karo, bay laurel, myoporum | 7 m | 6 m | Low wide wavy evergreen, several leaning stems. |
| `tree_metrosideros` | New Zealand Christmas tree, red-flowering gum | 7 m | 6 m | Broad dome, grey-green, some dark red flowers. |
| `tree_plum` | Purple-leaf plum, Japanese maple, purple robe locust | 5.5 m | 4.5 m | Dark burgundy leaves, round vase. |
| `tree_cherry` | Flowering cherry, callery and evergreen pear, hawthorn, crape myrtle | 6 m | 4.5 m | Light green, vase or oval. |
| `tree_elm` | Chinese elm, ash, jacaranda, pistache, golden rain, locust | 9 m | 8 m | Airy, arching, fine leaves. |
| `tree_olive` | Olive, strawberry tree (red bark), oaks, acacia, Australian willow, pepper tree | 6 m | 5 m | Grey-green, small leaves, gnarled. |
| `tree_eucalyptus` | Blue gum, lemon-scented, ironbark, blackwood acacia | 18 m | 10 m | Tall, peeling pale bark, hanging leaves, clumped crown. |
| `tree_cypress` | Monterey cypress, juniper, yew | 13 m | 10 m | Dark, wind-shaped flat layers. |
| `tree_pine` | Monterey, Torrey, Canary Island and yew pine; fern pine | 14 m | 8 m | Rough brown bark, open needled clumps. |
| `tree_redwood` | Coast redwood and other narrow conifers | 20 m | 6 m | Straight cone, red bark. |
| `palm_canary` | Canary Island date palm: the Embarcadero, Dolores, upper Market | 11 m | 8 m | Trunk 0.8 m thick with diamond scars, "pineapple" under a dense head of arching fronds. |
| `palm_fan` | Mexican and Californian fan palm, windmill palm, dracaena (small) | 14 m | 3 m | Thin tall trunk, small round head of fans, on some a skirt of dead leaves. |
| `palm_queen` | Queen palm, king palm | 9 m | 5 m | Smooth grey trunk with rings, drooping feathers. |
| `tree_young` | Any tree with a trunk under 3 inches | 3.5 m | 1.6 m | Thin stem tied to two wooden stakes, small light crown. |

### Looks and files

`blender/props/trees_looks.py` grows 8 to 19 different trees per kind: `trees_looks_species.py` holds one base per species (leaves, bark, crown, trunk) and `HABITS`, what can become
of a street tree: broad, several stems, oval, veteran, topped below wires, bent by the wind, sick, a few years old, umbrella, V sawn out round wires, sawn along a house, clipped ball or box,
bushy, tall, beheaded, lost a limb, pyramid, forked at knee height, pruned hard. `look()` grows the base to the habit's height; leaves and bark keep their size, so an old tree has more leaves, not bigger ones.
Clipped crowns are never smooth: `dents`, `under` (uneven underside), `gaps` (holes) and `regrow` (shoots since the last cut) belong to every habit that is `sheared`. LOD1 has `cover1` times the leaf area of LOD0
on its cards; with less, the crown thins out where the forms change.
Palms come from `trees_palms.py` (species with `palm="feather"` or `"fan"`): trunk with leaf scars, bent fronds or folded fans, sawn leaf bases, dead leaves, skirts, fruit; everything after that is the same.

```
blender -b -P blender/props/trees.py -- --kinds tree_plane [--looks 0,2] [--sheets [row|scan]] [--no-impostor]     # with --looks: scratch folder only
blender -b -P blender/props/trees_foot.py -- [--sheets]                                                          # kind treefoot
blender -b -P blender/props/trees_bed.py                                                                         # kind treebed, doesn't need the graphics card
```

In parts, so that the graphics card is only needed for a minute or two: `--phase sheet` (leaf atlas, bark), `--phase grow [--looks 0,2,4]` (stems and leaves, minutes, processor only,
several processes at once), `--phase render` (far pictures, files, sheet). `--phase bark` paints the bark again and leaves the leaves alone. When a crown has changed, `--phase far` (seconds on the card, several kinds in one run: only the pictures of the far form) and then `--phase files` (processor only) instead of `render`; `files` says when the far pictures are older than the trees. When only LOD1 has changed, `files` alone. `trees_foot.py` without `--sheets` doesn't need the card either.

| File | Holds |
| --- | --- |
| `<kind>.far.glb` | LOD1 of all looks, about 7 k triangles each, one material: its bark is a strip inside the leaf atlas |
| `<kind>.v<n>.glb` (`near`) | LOD0 of one look, 0.4 to 1.2 MB gzipped, fetched when somebody comes near |
| `tex/leaves_<kind>_*`, `bark_<kind>_*` | shared by all looks; `tree_bits_*` (soil on the foot, sawn faces) and `tree_stake_*` by all kinds |
| `tex/impostor_<kind>_*` | the far form: a picture of every look from 8 sides, baked from its own LOD0 (`trees_far.py`) |

Full builds go to a staging folder (`work/props/trees/stage`), never straight to the game. Look at them there, then
`venv/bin/python blender/props/trees_publish.py tree_plane [...]` packs the files (`glbpack.py`, half the size) and lays them down under new names with a piece
of their hash; nothing that is there is ever changed, so running pages and other worktrees go on with theirs. The entries of all trees, palms and beds are in a list of their own, `public/assets/props/trees.<hash>.json`.
`TREE_FILES` in `src/props-dev/trees.ts` names it, and `withTrees()` lays it over `manifest.json`, whose entries for trees are the old ones: page and files change together, with the commit. After publishing put the name
it prints into `TREE_FILES`. Files that no list names any more can go once no copy of the page reads them.

**Size:** every entry has `height` (its own, metres) and `ref` (the reference height that a tile row's scale of 1 stands for). Wanted height = scale x `ref`; take a look whose own height
is within 0.8 to 1.25 of that and scale by wanted / `height`. Never stretch a young tree to an old one's height: stem, bark and leaves would be far too big.

**What the page needs besides** is worked out when a kind is published (`trees_outer.py`), so that a browser without a compiler has nothing to compute: the leaves of LOD0 in two meshes,
the outermost ones last; an odd phase (COLOR_0.b, one step in 255) for the leaf pads of LOD1 that cover sky seen through LOD0, as many as it takes for the same light through the crown; and in `<kind>.far.glb` a node `shade <look>`, the form that throws the shadow.

**Conifers** have habits of their own in `trees_looks_species.py`: `level` (a limb leaves the stem at the height of its leaves), `stem` (one stem to the top keeps its width), flat masses for the shelves of a
cypress. `calm` brings the sprays of the leaf sheet towards one colour: sprays that differ much read as single broad leaves from a few metres on.
**Plane bark** (`trees_sycamore.py`) is painted: three skins, grey-brown, olive and cream, that have come off in scales, with curled edges that throw small shadows.
**Gum bark** (`trees_gum.py`) is painted, not photographed: a rough stocking at the foot, streaks of new and old bark, strips that hang; `run` says how much of the picture belongs to the foot and what repeats above it.
**Round trunks:** the edges of trunks below 2.6 m are split where a straight line would lie more than 3 mm off the curve (`rounder` in `trees_kit.py`).

**Limbs of LOD1** (`rooted`, `reach` in `trees_kit.py`, in the phases `files` and `render`): they start inside the limb that carries them, and every clump of leaves that LOD1's thick limbs don't reach gets a thin
one along the limb that LOD0 has there. Before, a third of the looks had clumps in the air.

**`treebed`** (10 looks, `trees_bed.py`): the open bed of a tree in paving, soil with leaves or bark, broken concrete round it and slabs that the roots have lifted. In its entry `bed` = half length along the kerb,
half width across, reach along, reach towards the kerb (+z), reach towards the house; `bark` 1 = bark litter. Trees have `foot` (radius of the root flare) and `wide` (thickness at 1.3 m) at scale 1.
`Props.foot()` takes the bed that fits `foot`, turns it to the kerb and ends it 20 cm before the kerb. On a sidewalk only trees with a flare over 42 cm get one, the ground has small pits of its own; in plazas,
paths, car parks and the strip before the houses every tree does. The game's own heights (one for 2 m) don't say how the pavement lies at the slabs' edge, so each such tree carries its bed's plane in its row:
`pipeline/feet/lay.py <trees.<hash>.json> --write` fits it to the drawn ground along the outline (`[.., rise east, rise north, metres free, raised by, metres to the kerb line or 0, room for the bed]`). The outer edge
lies 1 cm over the paving and has a skirt that goes 10 cm down. Run it after everything that moves trees, last in `feet/run.sh`.
**Palms** (`trees_palms.py`): what is left of cut leaves clasps the trunk (`boots`), each base broad and flat over the feet of those above it, one turn of the golden angle after the other. Low down they are bark, close to the
trunk; the last ones under the head are longer, stand off and are brown (`fresh`: from where on). A date palm's trunk is one lattice of diamonds in the bark's own picture (`scars` round and up, the bases take single
diamonds of it), a fan palm's is smooth and ringed with a short jacket at the head (`split_base`). LOD1 has only the brown ones, two triangles each.
**Street trees are pruned** (`street` in the looks and in the entries). `clear()` in `trees_grow.py` is the surface below which nothing hangs: about 2.6 m over the walk, up to 5 m over the roadway, which lies at the
model's +z; no leaf is set below it, `prune` takes out low twigs and limbs and leaves up to three sawn wounds, `trim` drops or lifts what still hangs through. Trunks at 1.3 m are 30 to 45 cm thick in a tree of 9 m (`STREET`
in `trees_looks_species.py`), 2 to 4 limbs carry the crown. Bushy, many-stemmed and veteran looks, and the low conifers, stay as they are and belong in parks. Staked young trees have a small crown of their own from about 1.9 m.
**In paving, and less than 2.6 m from a roadway,** `Props.tree()` takes trees between 4.8 and about 12 m (14 m for gums and conifers; a quarter of what is above that stays), prefers looks with leaves no lower than 2.5 m on
that slope (`under` in the entry: the lowest leaf within 2, 3 and 4 m of the stem and beyond) and trunks under 45 cm, avoids those over 60 cm, and turns pruned looks with their high side to the roadway.

**`treefoot`** (8 looks): a low mound of bare soil with leaves, needles or chips, for the foot of trees in lawns, yards and soil. Same place as the tree, turned to the slope of the ground, scale = 0.5 + the tree's height / 16
(0.6 to 1.7). Looks 2 and 6 are needles: under pines, cypresses and redwoods. `Props.foot()` puts them there. Trees in lawns and yards have the height of the road in the rows; the game lifts
them by the kerb, or the flare of the roots is under the grass.

### How to draw them

**Call `setupTree(mesh)` from `src/props-dev/trees.ts` once for every mesh that `loadProps()` returns for a `tree_*` or `palm_*` kind, before its first frame.**
It does the four things below and adds `TreePlugin` to the material (once per material).

**Vertex colours are data, linear, not a colour:**

| Channel | Meaning |
| --- | --- |
| R | sway: 0 at the foot of the trunk, 1 at the edge of the crown |
| G | flutter of the leaf card: 0 on wood, up to 1 at the tip of a twig |
| B | phase: random per main limb (per frond on palms).  |
| A | crown occlusion: 1 = open sky, near 0 = deep inside the crown |

Where the bark of two limbs meets, corners are double. Both must have the same R and B, or the wind opens a gap there (up to 37 mm high in a redwood). `trees_publish.py` sees to it (`trees_seams.py`).

1. `mesh.useVertexColors = false` and `mesh.hasVertexAlpha = false`. Babylon otherwise multiplies them into albedo and alpha: G is 0 on wood, so **trunks turn blue and
   purple**, and the occlusion in A eats holes into the leaves' alpha test.
2. `material.twoSidedLighting = false`. The normals of the leaf cards point out of the crown on both sides of a card; flipping them gives confetti.
3. Light through leaves: Babylon's translucency for `leaves_*` (0.42), tinted by the albedo. Babylon adds the direct part without the albedo, which
   turns sunlit crowns lemon white; the plugin multiplies it in.
4. The plugin reads the `color` attribute itself: A darkens sky light fully and sunlight by half, R, G and B move the vertices. Set the exported `wind` object every frame:
   `x`, `z` = direction times the sway at the crown's edge in metres, `flutter` in metres (about a quarter of that), `time` in seconds.
   The shadow map does not see the wind; that would need a `ShadowDepthWrapper`.

**Wind and averaged frames (TAA):** with `wind.motion = true` every tree pixel writes how far it moved since the last frame into the scene's alpha, as a negative half float together with the share
of ambient light (`packMotion`, `unpackMotion` in `TREE_MOTION_GLSL`). The averaging must fetch the old frame from there. Without it leaves smear into felt.

**Materials:** Leaves are alpha TEST (`cutoff` in the manifest; never blend them), double-sided. The colour under the alpha is filled in, and alpha has a soft edge below the cutoff where the ordinary
box-filtered mips would thin the crown out: don't change the cutoff. The plugin reads one mip finer than usual for everything cut out by alpha.
`tone` in the manifest (`trees_tone.py`) is a factor on what a leaf throws back, which brings the mean of the atlas to the species' own reflectance (`LEAF` there: plane .055 .085 .028); what comes *through* the
leaf keeps the atlas' colour. Hue and lightness differ from twig to twig (`twigTint`) and tree to tree (`treeTint`), by the same rule near and far.

**Far form** (`src/props-dev/farTrees.ts`): one upright quad per tree, all trees of a kind in one draw. The atlas has one row per look and a column per 45 degrees. Colour picture: albedo, alpha.
Second picture: the normal in the plane of the view (r, g), openness of the crown (b), depth (a). A pixel takes one of the two nearest views and moves it by its depth, so the
tree turns without a jump: each clump of the crown (`clumps`) shows one of them, and on the way from one to the next they change over one after the other. By chance for each pixel, half of the crown was half transparent. Light, shadow and light through leaves are computed as for the near tree. `far` in the manifest: `[row, half width of the cell, half width, z0, z1, centre x, y, z, crown radius across, up]`.
Of two views a place takes the one that sees its side of the crown (each knows its own limb; the other one's is guessed), in the middle by clumps. How much sun reaches a leaf: five steps through the picture's depth towards the sun, each asks whether there is
crown in front of it (`thick`); for the trees of the whole city the way through the crown's ellipsoid. `farLight` and `farLeaves` hold the measured strengths, `farTones.ts` what each look's pictures lack of the light of its LOD1, and each kind of its hue.
**Before changing them, or after new trees, measure** with `tools/crowns.mjs` (runs under `tools/gpu.sh`) and `tools/crowns.py`: two rings of 32 trees high above the city, in every form and in the same light.
From near to far, because each form is matched to the one before it:
1. LOD1 against LOD0 at 16 m: `R=16 N=8 KINDS=... FORMS="none|l0|l1" node tools/crowns.mjs <folder> <url>`, `python tools/crowns.py <folder> low l0 l1`. Set `LEAVES.mid` and `LEAVES.cut` (trees.ts).
2. The far form against LOD1, all kinds: `node tools/crowns.mjs <folder> <url>`, `python tools/crowns.py <folder> low l1 far`. Set `farLight` and `farLeaves` for the mean, back to front light, contrast.
3. Every look: `LOOKS=0,1,2,3 TIMES="low=16.78;noon=12.5;morning=8.4" node tools/crowns.mjs <folder> <url>` (`LOOKS=0,1` and `2,3` in two jobs), then `python tools/crowns.py <folder> -w far src/props-dev/farTones.ts src/props-dev/farTones.ts low noon morning`.

Three things made far crowns look wrong while their mean was right: every leaf lit alike (now few in the sun among many in the shade, `leafGrain` with a skewed spread), gaps closed (now whole leaves are missing
where the crown is thin, and the sky shows as small sharp holes; a half-transparent veil turns the whole crown blue), and one light for all looks.
All far trees share one lumpy ellipsoid with holes (40 %) for their shadows in the two outer shadow maps. The pictures are too small for single leaves: `leafGrain` adds them by chance.
A far tree asks the shadow maps from where the sun enters its crown, so that its own blob doesn't shade it, but the house and the tree next to it do.

**Far crowns as bright as near ones:** `farTones.ts` is measured, not set. `tools/crowns.mjs` hangs every look of every kind in a ring above the city, once as LOD1 and once as the far form, in evening, noon and morning light;
`tools/crowns.py -w` writes what each look lacks, `-d` first how far a kind's leaves face all ways (`loose`). The far picture has one normal for a whole twig, so the half of a crown that looks away from the sun went black at a stroke; near by, some leaf of every twig
faces the sun. With `loose` above 0 the angle between sun and leaf is bent towards that (`farTurned` in `farTrees.ts`), not the normal itself: turned away from the eye, that would shine like water at a flat angle.
Only what is all leaf counts: in a thin crown half the pixels are part sky, and their mean says the crown is brighter than any of its leaves.

**Trees of the whole city** (`src/props-dev/woods.ts`): from 590 m on (dissolving until 690 m) every tree in `data/props/*.json` is a quad, up to the horizon; the props' own lists of trees end there. `data/woods.bin` holds twelve bytes
per tree (place to 12 cm, height to 1 cm, heading, scale, look) and goes to the card as it is. The vertex shader folds up those within 590 m, so there is no list to fill. The trees lie in blocks of 512 neighbours, and blocks beside the view are left out: a few draws of the same buffer, one of everything when more than 70 % is in view. The pictures are those of the far form at a third of the size and
with four views, all kinds in one atlas (`blender/props/woods.py`); light and colour are the same lines of shader (`TREE_WOODS` in `farTrees.ts`), and what a look has for itself lies in a small table of numbers. No depth, no single leaves, no wind: a tree is under 20 pixels high there.
All of it is fetched after the first picture, when nothing nearer than 200 m waits any more: 1.7 MB. **New trees or new places:** first `python blender/props/woods.py <folder with trees.<hash>.json> <out folder>` (only when the trees' own files changed; the name it prints goes into
`WOODS`), then `node tools/woods.mjs <data folder> <trees.<hash>.json>` (three seconds; whenever `data/props` changed), which picks looks and sizes with the game's own `Props.tree()`.

**Shadows of near trees** come from `treeShadow(lod1)`: one mesh per look of 1,400 leaf cards and 420 triangles of wood, picked from LOD1, for all shadow maps. Where a texel of the map
is larger than a leaf the light fades with the depth behind the first leaf instead of ending there, or crowns with the sun in one's back turn black.

**Leaves aren't blue:** much of what reaches a leaf comes from its neighbours, so the sky's light is mixed with light of the leaf's own colour (`leafSky`), near and far.

**One alpha cut:** Babylon writes `alphaCutOff` into the shader, so every tree material gets `ONE_CUT` and carries its own in `treeTone.w` or `farTone.w`. Otherwise each species needs programs of its own, and the picture stands still when the first one comes into view.

**Distances** (`TREE_LODS` in `trees.ts`): LOD0 to 25 m, LOD1 to 12 times the tree's height (115 m at least), the far form beyond. The outermost leaves of LOD0 (`Kind.fringe`) stay on top of LOD1 up to 57 m: they make
the crown's edge against the sky and the light on single leaves; the marked pads of LOD1 wait until they go, and the others
stand 35 cm further back along the line of sight, behind them, so that no outline and no gap moves. A close-up file that arrives joins at the start of a round, and the limits of the other forms change at its
end (`arrive`, `fresh`): the round is spread over several pictures, and in between a tree would be nowhere. Street lamps shine into a crown as weakly as the sky does (`surfaceAlbedo *= shade`).
From 90 m on trees of a kind that are about as tall and as wide throw the same shadow (`Kind.stand`): half the draws in the shadow maps. Neighbouring forms overlap in a band where one dissolves into the other,
each pixel by a threshold that runs through all its values in 16 frames, the length of the averaging, so a still picture stands still. A tree inside a band is drawn in both forms.
Kinds without `far` in the manifest switch hard, as before.

**Shadows, for every kind of prop** (`Props.fill` in `src/world/props.ts`): instances of a mesh are sorted, first those in the picture, then those that only the finest shadow map needs, then those for the coarser
maps; the count is set before each pass. Things beside or behind the camera are in the shadow maps alone. LOD0 throws its own shadow only into the finest map; there and beyond LOD1 stands in for cars (`Kind.fine`),
which have up to 90 k triangles near by. With four forms (cars) meshes of their own throw it: the middle form, 1 cm smaller, and the far form, 3 cm smaller (`shade.ts`).

## Parked cars

`parked_car`: row `[x, y, z, heading, 1, variant, color, pitch, roll]`. Front of the car = +z, origin on the road under the centre of the
car. `color` is an integer `0xRRGGBB` for the paint (material `paint`). `pitch` and `roll` in radians: rotate by
`heading` (y), then `pitch` (x, positive = nose down), then `roll` (z), Babylon's `rotation = (pitch, heading, roll)`; they lay the car on the hill.

| v | Body | Length x width x height |
| --- | --- | --- |
| 0 | Mid-size sedan | 4.85 x 1.84 x 1.45 |
| 1 | Compact hatchback | 4.30 x 1.79 x 1.47 |
| 2 | Compact crossover | 4.65 x 1.86 x 1.68 |
| 3 | Large SUV | 5.05 x 2.00 x 1.80 |
| 4 | Electric sedan, smooth nose, glass roof | 4.70 x 1.85 x 1.44 |
| 5 | Wedge-shaped hybrid hatchback | 4.58 x 1.78 x 1.47 |
| 6 | Pickup, crew cab | 5.80 x 2.03 x 1.95 |
| 7 | Delivery or trades van, high roof (mostly white) | 5.95 x 2.05 x 2.55 |
| 8 | City car | 3.65 x 1.65 x 1.50 |
| 9 | Older boxy sedan or wagon; two of its five looks are a rear-engine sports coupe and a plain coupe (`GUESTS` in `looks.py`) | 4.70 x 1.72 x 1.42 |
| 10 | Minivan | 5.10 x 1.98 x 1.75 |

No brand marks; every company, plate and notice is made up. Beyond the bodies the *looks* make the variety: wheels, trim, racks, dents, stickers, sun shades, cloth covers, cabs and
company vans (`cars/looks.py`; `COMPANY` says which looks belong to a company, `PLAIN` which look stands for the body in the distance).

`scooter`: parked motorcycle or scooter at right angles to the curb in motorcycle bays, 1.9 x 0.75 x 1.15; `v0` scooter, `v1` motorcycle (roadster, sport, cruiser, under a cover); column `color` as above.

### The four forms

| Node | Shown (parked / driving) | Triangles | Materials, parked | Has |
| --- | --- | --- | --- | --- |
| `.l0` | to 16 / 20 m | 60 to 107 k | `paint`, `car_parts`, `car_panes` | everything, seats and dashboard too; a file of its own (`near`) |
| `.l1` | to 45 m | 6 to 22 k | the same three | simplified, plain interior, wheels as separate kinds when driving |
| `.l2` | to 120 m | 2.6 to 4.1 k (bus 6.3 k) | `paint`, `car_parts` | the middle form: opaque glossy panes, painted spokes, wheels part of the body, closed underneath |
| `.l3` | beyond | 0.8 to 2.5 k (bus 4.7 k) | the same two | the outline |

The distances are in `src/world/props.ts` and `traffic.ts`. Driving bodies keep their lamp slots besides: all six near by, `head` and `tail` in `.l2` and `.l3`.

- **`car_panes`** is all glass and every clear lamp cover: one blended material, white, smooth as a mirror. Colour and opacity are in the vertex colours (`PANES` in `export.py`: clear, dark, red, tinted), so the
  window, the tinted rear pane and the lamp cover are one draw.
- The middle form also throws the near shadows: keep its outline inside that of `.l0` (within 1 cm; only the wheel arches differ more) and leave no gap one can look through. Behind panel gaps and arches it has a dark backing.
- The dark lining behind the skin of `.l1` and `.l2` sits 12 mm further in than that of `.l0`, because the simplified skin moves; a recess deeper than that (a roll door) needs `back_in` in the body's data.
- `build.py --mid` builds `.l1` and `.l2` only, a third of the time.
- `.l1` begins at 16 m, so what the eye finds first there must match `.l0`: the grey of the tyres (`RUBBER`), the ground of the lamps, amber and bulbs, a bright lip round alloy rims, the door handles, the far wheels seen under the floor.

### Where they stand

`pipeline/streets_cars.py`: along the kerbs (`Kerbs`: 16 to 33 cm from the edge of `road_polygons.pkl` and parallel to it, 6.1 m from painted crosswalks; `all --out DIR` places all cars again and leaves the other rows), and in the bays of the parking lots (`WORK/lots.json` from `lots_layout.py`; a car stands where `taken` is below `full`). In the lots 21 % have backed in, 6 to 46 % by lot; all stand up to
0.26 m off centre and 5° off angle. Left out: cars whose outline touches a kerb, a wall, a lawn or another car, and bays on ground that is not even. `python streets_cars.py lots` renews the cars of the lots alone.

### In the traffic

`car.v<n>` in the manifest, drawn by `src/world/traffic/traffic.ts`: 0 to 10 the bodies above, 11 the rear-engine sports coupe (the player's car), 12 to 14 cabs, 15 to 18 company vans, 19 the bus, 20 and 21 walk-in
vans, 22 a plain coupe.

- Origin on the ground between the axles, front = +z, the driver is part of the body. `size[2]` is the length.
- `wheels: [[x, y, z] x 4]` (front left, front right, rear left, rear right) and `radius`. The wheel is a kind of its own, `car.v<n>.wheel`: hub at the origin, axle along x, outer face +x.
- Lamps have slots of their own: `head`, `tail`, `brake`, `blink_l`, `blink_r`, `reverse`; the two far forms keep `head` and `tail`, or the streets would be dark at night.
- `share` (optional): how often it drives by, unless the table in `traffic.ts` names it.
- **Two files:** `glb` has the three forms from LOD1 on (in a bundle, see below), `near` has LOD0 (0.7 to 1.4 MB) and is fetched when one of these cars is close. Until the far file is here, another body of the same
  group (car, van, bus) drives in its place. Several kinds may name the same `glb`: it is fetched once.

The player's car (`cars/sport_body.py`, `cars/sport.py`, `cars/hero.py`) is seen from 5 m all the time, so it has parts that no other body has: rims cut from an outline with a turned face,
drilled discs in front of a shield and a damper, round lamps with a glass ball in a stepped, satin bowl and a frosted ring round it, a light bar from side to side, a black panel round plate and pipes, a full cabin with switches, vents, seams and belts, and doors that open.
Its paint comes from `src/game/drive.ts`.

- `helm: [x, y, z, tilt]` on `car.v11`: the middle of the steering wheel and how far it leans, in radians. The kinds `car.v11.steer` (origin = its middle, not tilted) and `car.v11.driver` lie in the `near` file only and are drawn with
  LOD0; the further forms have both in the body.
- `traffic.guest`: `turn` is the angle of the steering wheel (clockwise as the driver sees it; `traffic.ts` sets it from `steer`), `driven = true` leaves the generic driver out, for a figure of one's own.
- `doors: [[x, y, z], [x, y, z]]`: the hinges, left and right. `cars/doors.py` cuts the finished car along the gap of the door; `car.v11.door_l` and `car.v11.door_r` (origin = the hinge) lie in the `near` file only, the further
  forms are shut. `traffic.guest.door = { left, right }` opens them, radians, 0 = shut, about 1.1 at most.
- `build.py sport <out.npz> --look ... --drive` makes it, `export.py` packs it (`CAR_TEX` names another folder with textures), `bundle.py <folder> traffic` afterwards.

The drivers (`driver()` in `build.py`, about 12,000 triangles) come from the look's `seed`: tone, shirt with collar, band or hood, hair or cap. Their hair lies on the strands of the area `hair` of the car sheet (`tex.py`).

**Ways across a junction** (`network.ts`): the lanes on both sides are seldom in line, by up to several metres. A car follows its lane with both axles, so a short curve from one end to the other threw it to the side
(3,200 of 13,400 straight crossings with more than 10 m/s²). Where that is so the way begins before the junction and ends behind it (`Turn.lead`, `trail`: metres to the right of the lane's line, one number per metre;
`skip`: so much of the next lane belongs to the turn; at a stop line at most a third of it lies before the line). Lanes are smoothed (`smooth`, `round`) and have a speed for each bend that is still sharp (`Path.bends`),
2.2 m/s² to the side. Neighbours look at where a car really is (`Sim.spot`), not at the middle of its lane.

### People on bicycles

Ten looks (`LOOKS` in `kerb/rider.py`) on seven kinds of bicycle (`KINDS` in `kerb/bicycle.py`): road, city, mountain, share, e-bike, folding, cargo with its box. Seven of them wear helmets, two bring dinner in a box on the back. What they wear on top is white in the
file and gets its colour in the game. They are not in the manifest: all are in one file, `assets/props/riders.<hash>.bin` (9 MB, packed on the wire 4 MB), which `src/world/traffic/riders.ts` names and gets after the first picture.

- **The file** (`pack()` in `rider.py`): the length of a JSON text (uint32), the text, then corners of 20 bytes and triangles of each look. A corner says to which bone it belongs: body with frame, front wheel, rear wheel, thigh, shin and shoe of each side, cranks, pedal of each side, saddle with its post. The
  text holds the measures of each look for the game (`axle` of the cranks, `hip`, `thigh`, `shin`, `crank`, `foot`, `hubs`, `post`: the way the saddle slides) and three forms, each with the
  bicycle first and then who sits on it.
- **The picture** (`ridersShade.ts`): the card turns wheels and cranks, puts the feet on the pedals and finds the knees between hip and foot, leans the bicycle in curves, puts a foot on the ground at a red light, and lays down whoever fell. One draw for each look in each form; the script only says where each of
  them is and how the cranks stand (0.13 ms for 18 without the just-in-time compiler). The programs are made while the loading screen is there.
- **Better people** (`riderBodies.ts`, track PLAYER's make: 24 bones, clips, pictures, `docs/PEOPLE.md`): with `?riders=<folder>` that folder's `riders.json` says who sits on which bicycle; the plain figure then only
  shows beyond 42 m. `python rider.py <folder> --fit` writes for whoever poses them where seat, hands and feet go (`contacts.json`, the game's frame) and each bicycle alone as an `.obj`.
- **One look at a time**: a look is fetched when somebody with it comes nearer than 80 m, first its coarse form with pictures of 512 and its clips (0.27 MB), nearer than 32 m the fine form with pictures of 1,024
  (0.7 MB) and the cloths it wears. Until then the simple rider stands in. Two minutes at the busiest bicycle street fetch 93 files, 6.2 MB on the wire, 3.7 of them in the first seconds; it was all of them at once,
  110 files and 10.7 MB. `python blender/props/kerb/riders_split.py <people folder> <out folder>` makes the files for that from a `riders.json` whose looks share files; both kinds work.
- **Triangles**: 27 to 37 k up to 13 m, 7 to 10 k up to 42 m, 1.5 to 2 k up to 260 m.
- **Lamps**: white in front, red behind, lit at night.
- `python rider.py <npz folder> [number of a look …]`, then `python rider.py <npz folder> --pack <staging folder>` and the new name into `riders.ts`. A leg must reach its pedal: `up` in a look raises the saddle, metres.

They drive in a simulation of their own (`sim.ts` on a network of their lanes): in the painted bicycle lanes of `streets.json`, elsewhere between the cars that drive and those that park. At most 18 at once, fewer at night. Cars stay behind them until the way past is free, then keep a metre between
their side and the elbow (`keepAway()` in `sim.ts`), and wait for those who cross a junction. Whoever is run into falls over, sits up after some seconds and rides on (`meet()` in `riders.ts`, called by `src/game/drive.ts`); the car loses 3 % of its speed. Their network is made after the first picture, a little in each frame.


## Cable cars

`cable_car.v<n>`: `v0` to `v2` single-ended, 8.4 m (maroon 15, green 3, blue and yellow 22), `v3` double-ended, 9.2 m (maroon 52). `cable_table`: the wooden turntable. The railway is an invented one, the boards name the streets.
Row like a parked car's: `[x, y, z, heading, 1, variant, -1, pitch, roll]`, front = +z, origin on the street between the two trucks. The trucks are part of the body (no `wheels` entry); lamps `head_light` and `tail_light`, which burn at night.

| Node | Triangles (`v0` to `v2` / `v3`) |
| --- | --- |
| `.l0` | 29 k / 34 k |
| `.l1` | 12 k / 13 k |
| `.l2` | 1.4 k / 1.7 k |

`rail/cable.py` builds them, `rail/cable_sheet.py` paints the panels and boards (one sheet, 2048 x 1024), `rail/cable_export.py` writes the files. `pipeline/streets_cable.py` puts them on the 1067 mm tracks of
OpenStreetMap: one on the turntable at Powell and Market, two that wait behind it, one at the end of California Street. They are drawn to 420 m, and are solid.
At night four lamps in the grid of the street lamps (`props.lights`, `CABIN`) light the benches of the two nearest.

## How the props get into the game

| Folder in `blender/props` | Builds |
| --- | --- |
| `cars/` | all vehicles: `build.py <body> <out.npz> --look '{...}' [--drive]`, then `export.py`. Bodies are drawn as curves (`bodies.py`, `fleet.py`, `bus_body.py`, `step_body.py`), lettering is cut from vinyl (`livery.py`), covers are cloth (`cover.py`) |
| `poles/` | utility poles and everything of galvanised steel (lamps, signal posts and heads), street blades, stop signs |
| `rail/` | cable cars and their turntable |
| `kerb/` | what stands along the kerb: `kerb.py` (small things), `kerb2.py` (ornamental lamps, shelters, columns, flags), `kerb3.py` (parklets), `moto.py`, `rider.py`; `kerb_export.py` |

None of this needs the graphics card: numpy surfaces, `look.py` for a preview on the processor, `glb.py` for the files (quantised, packed with meshoptimizer; `glbpack.py` packs a finished GLB of anybody else).

1. Build into a private folder (`public/assets/_props_cars`) and start the game with `PROPS=public/assets/_props_cars`, or `OVERLAY=...` for single kinds (`game.config.ts`).
2. Look at it in the game, near, far, by day and by night.
3. `python publish.py <private folder> <kind prefix> ...` copies the files first and merges the entries into the shared manifest last. It drops entries of that prefix which the private folder
   does not have: name whole prefixes, and save the manifest first.
4. `python bundle.py <folder> [family ...] [--clean]` joins the far forms of a family into one file or two, so that the start asks for a handful of files (over the tunnel too many requests are
   refused). Exporting or publishing a kind takes it out of its bundle: run this again afterwards (of each file it keeps only the forms that the manifest names there). `--clean` deletes the files nothing names any more.

5. After new pictures: `python soft.py <folder>`; after new parked cars: `python bundle.py <folder> cars`. Both only add files and keys that an older page doesn't look at.
6. `python first.py <folder>` last, then `python finer.py <folder> <folder>/<that list>` (the large pictures as AVIF, 57 -> 41 MB; about 15 minutes), and the name of its list into `FIRST_FILES` (`loader.ts`). Until then what was published anew comes from the files of the manifest, larger but right.

**What comes first.** Until the first picture the page fetches only what stands near enough to be seen in it, the nearest first; the rest follows once somebody looks around, three files at a time.
Measured on a fast line until the street shows, packed: 11 MB in 35 files instead of 34 MB where the game starts, 13 instead of 32 MB between parked cars.
- `first.<hash>.json` (`first.py`) names smaller portions of the same forms and is laid over the manifest (`withFirst` in `loader.ts`; `?nofirst` leaves it out), kind by kind, as long as the kind is still what it was: far forms of trees
  one look a file, furniture as `light` (LOD2 of everything), `mid` (LOD1 by sort of thing) and `near` (LOD0 of each), all with fewer bits (`coarser.py`: 4 mm for what is 20 m away).
- `soft.<hash>.bin` holds every picture of the props small (3 MB instead of 58), as AVIF. Everything is drawn with these first; the large ones take their places later, the nearest first and those of far trees among them (`src/props-dev/soft.ts`; `?nosoft` switches
  it off), from the AVIF files that `finer.py` names behind the small copy, if there are such. The exchange happens inside the engine's texture, so no material changes and no program is made. At this size AVIF needs half the bytes of WebP for the same error.
- The forms of a tree are fetched when it stands within its LOD1's reach and 45 m more. If they come while somebody looks they spread outwards from the eye within 1.2 s, dissolving into the far pictures as they always do (`spread()` in `props.ts`).
- Close-up files and the finer far forms (`mid` of the parked cars) are ordered by how near their kinds stand (`Order` in `props.ts`). Until one is there the next coarser form is drawn, for trees their picture: never a hole.
- Kinds in `LATE` (`props.ts`) don't hold up the first picture at all.

**Looks:** `looks: {"<kind>.v<n>": count}`, entries `<kind>.v<n>.v<i>`. `src/world/props.ts` picks one by place, never the same as its neighbours at the kerb.
`share` in an entry says how many of those that fall on this look keep it (cabs .07, roof boxes .12, covers .14: `SHARE` in `cars/looks.py`); without it a row of cars has every look equally often. Far away all looks of a kind are
drawn as `v0`, unless the entry has `own: true` (covers, motorcycles): so `v0` is the most ordinary one.

**Few meshes in the scene.** The browser has no just-in-time compiler for this game, so every mesh the engine walks over costs time. `gang.ts` puts all kinds with the same material and the same kinds of vertex data
behind one leader mesh; the leader draws its members one after the other, each with its own buffers and matrices. Parked cars, furniture and traffic are all drawn that way.
On Market Street that leaves 67 meshes for the engine to walk over instead of 119, and 68 binds of a material instead of 120 (props 15, trees 3).
Without the compiler the script of a picture there takes a quarter less time than before (0.75 of it both standing and moving).

**Few materials.** Each material that is bound costs the processor some time, much more without the compiler. Materials that differ
only in their pictures and a few numbers therefore share a leader as well: each of them has a `Look` (`gang.ts`), two to four textures and the numbers that lie outside of the
material's block, and the leader puts it on between two draws. Leaves and bark of all trees (`TreeLook` in `trees.ts`), all far trees (`FarLook` in `farTrees.ts`), and the
materials of the manifest by their flags: plain, mirroring, paint, glass, lamps (`PlainLook` in `plain.ts`). A material with something else of its own (a cut-out, `emissive`,
the street names) stays alone. Not a texture array: that would hold every picture twice while the large ones arrive, and in one size only. `?nolooks` turns leaves, bark and the
plain ones back, for comparing.

**Programs.** While the loading screen is up `Gangs.ready()` asks for the programs of every gang, for the picture and for the maps of the sun, those of kinds in `LATE` too, and the screen waits for them. So none is made when somebody
drives up to the first of its things: `late.mjs` (lead's) names every program that comes later.

**Spread over pictures.** Which props are drawn at which form is worked out in rounds: `props.ts` begins one, goes on for about a millisecond per picture (`go`), and shows the result all at once (`commit`). Buffers are filled in place;
new ones are only made when a kind outgrows its own.

**No new shader while driving.** A shader program depends on which textures a material has, so all materials of the props have colour, normal and ORM; `loader.ts` binds one white, flat or
rough pixel where a file has none. `mirror: true` in the manifest (paint, glass, kerb furniture) makes a material mirror the street instead of the open sky (`streetMirror.ts`); at night the lenses of the street lamps within 80 m are in that mirror too. A material with another set of flags costs a freeze of 50 to 200 ms in the middle of a drive.

## Against the houses

The houses are drawn from their own data, the props from theirs, and the two don't always agree. `pipeline/feet/houses.py <data> [--write]` holds every row of `data/props` against the walls as drawn
(`data/buildings`: the parts of a house between knee and head height, not the outline of its plot and not a bay window above). A tree whose trunk is in a wall or within 0.12 m of one (its bark touches it; a tree that stands free in a garden stays), or anything else inside one:
- steps aside up to 3 m (a street lamp up to 10 m), onto ground of its own sort (trees on sidewalk, lot, grass or soil; posts also on paths; never road, water or a house), clear of the kerb, of walls,
  of other things and of small items, and no more than 0.8 m higher or lower;
- or goes, with its sign or blade, its bed and its row in `woods.bin`. Parked cars in a wall go.
- If the wall itself stands where the pavement should be (less than 1.3 m of it within 4 m), the thing stays and the house is listed in `houses_out.json`: the house stands wrong, not the lamp.
  Signals, subway entrances, flagpoles, toilets and stadium things are only named, never moved.

It prints the gaps that lamps that go would leave (no more than 45 m) and the streets that would lose more than three trees in a row. `pipeline/feet/heights.py <cells.csv> [--write]` puts the things
that stand in cells whose ground changed onto the new height. Order: ground tiles, then `heights.py`, `houses.py`, `streets_hand.py`, `feet/lay.py` (beds), `feet/road.py`, `wires.py`, `tools/woods.mjs`;
after them the stairs and hedges, the lamp map at night and the player's walk.

## Wires

`pipeline/wires.py` (after `streets.py`: it hangs the wires on the poles that stand there) writes `public/data/wires/<tile>.sfm`, material `wire`: ribbons a radius wide that the shader turns to the
camera. The contact wires of the trolley buses are one line from end to end: straight from span to span as a taut wire is, unless the street bends; where two blocks meet, one point; in a turn a bend
with a wire to the pole outside it; where the line ends, both wires run up to a pole or to a house. Of 77 ends, ten find neither (408 km of wire, two for each direction). Run it again when heights or poles change.
