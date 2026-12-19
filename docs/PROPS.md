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

`utility_pole`: PG&E wooden pole, 0.30 m at the ground to 0.20, 12 m tall, dark brown weathered fir with a 2.4 m crossarm along
local x at 11.2 m with four insulators, a steel ID tag, telecom cables at 6.5 m. `v0` plain, `v1` with a grey transformer can at 9 m.
`muni_pole`: trolley-wire pole without a lamp, 0.27 m steel, 8.2 m, ball cap, brown or grey, clamp at 6.6 m. Front = the street.

## Furniture

| Kind | Real thing, size, front, variants |
| --- | --- |
| `hydrant` | SF low-pressure hydrant: white cast iron, 0.80 m tall, 0.26 m barrel, two 2.5-inch and one 4.5-inch outlets, pentagon nut on a domed bonnet. Front (big outlet) = the street. |
| `hydrant_awss` | High-pressure (AWSS) hydrant: heavier, 0.95 m tall, 0.36 m barrel, three large outlets, white body. Bonnet colour by pressure zone: `v0` blue (Jones Street tank, low areas), `v1` red (Ashbury tank), `v2` black (Twin Peaks). |
| `meter` | Single-space IPS or MacKay meter: 1.5 m, 60 mm grey post, domed head 0.18 wide x 0.30 high with a small screen and card slot; the screen faces the **sidewalk** (-z), the back faces the street. Variant = cap colour: 0 grey (general), 1 yellow (commercial loading), 2 red (six-wheel trucks), 3 green (short term), 4 blue (disabled), 5 black (motorcycle), 6 brown (tour bus). |
| `paystation` | Multi-space pay station (LUKE or Strada): grey-blue box, 0.35 x 0.30 x 1.70 m, solar panel tilted on top, white-on-blue "P". Screen faces the sidewalk (-z). |
| `bus_shelter` | Muni shelter by Lundberg Design: 4.3 long (x) x 1.5 deep x 2.6 high, **rippled translucent red polycarbonate roof** with a photovoltaic film, slim grey steel frame, etched glass back with a map panel, bench. Open side = front = the street. `v0` with an illuminated ad box at the end on the +x side, `v1` without, `v2` short (2.9 m). |
| `bus_stop_pole` | Muni flag pole, 3.0 m, slim, with the round-cornered flag sign and solar lantern on top. |
| `bench` | Street bench, 1.8 m, dark green steel slats, with a back. Sitting person looks to +z. |
| `bin` | City litter can, 0.60 m diameter, 1.05 m: concrete-look round body with dark green steel slats and dome lid with an opening. `v1`: Bigbelly solar compactor, 0.65 x 0.65 x 1.25. |
| `news_rack` | Green pedestal newsrack, 1.9 long (x) x 0.45 x 1.35 m, eight boxes, on two posts. `v1`: three loose plastic boxes (yellow, blue, red), 0.45 x 0.45 x 0.95 each. |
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
| `parklet` | Wooden parklet in a parking lane, 6.0 long (x) x 1.8 deep x 1.1 m high: deck level with the curb, planters at the ends, benches; open side faces the sidewalk (-z). |
| `tree_grate` | *Not placed yet.* |
| `cone` | Traffic cone, 0.7 m. Few. |

## Trees

Row: `[x, y, z, heading, scale, variant]`. Each glb is modelled at the **reference height**; `scale` = wanted height / reference. Three
shapes `v0` to `v2` per class (the pipeline varies them). Trunks start as a single stem, bare up to about 2.5 m where the tree stands on a
sidewalk (at scale 1), because the city prunes them for people and trucks.
Height comes from the trunk diameter (`dbh`, city tree list) with a curve per class and a stable random part, and from lidar where the crown is free of buildings.

| Kind | Species it stands for | Ref. height | Crown | Look |
| --- | --- | --- | --- | --- |
| `tree_plane` | London plane, sycamores, big maples, tulip tree | 11 m | 8 m | Mottled cream and olive bark; big lobed leaves, open round crown. Market Street. |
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
| `palm_fan` | Mexican fan palm, windmill palm, dracaena (small) | 14 m | 3 m | Thin tall trunk, small round head of fans. |
| `palm_queen` | Queen palm, king palm | 9 m | 5 m | Smooth grey trunk, drooping feathers. Fall back to `palm_canary`. |
| `tree_young` | Any tree with a trunk under 3 inches | 3.5 m | 1.6 m | Thin stem tied to two wooden stakes, small light crown. |

### How to draw them

Built so far: `tree_plane`, `tree_ficus`, `palm_canary` (`blender/props/trees.py`, one GLB per kind, v0-v2 with three LODs each). The other 16 kinds have no model yet.
**Call `setupTree(mesh)` from `src/props-dev/trees.ts` once for every mesh that `loadProps()` returns for a `tree_*` or `palm_*` kind, before its first frame.**
It does the three things below and adds `TreePlugin` to the material (once per material).

**Vertex colours are data, linear, not a colour:**

| Channel | Meaning |
| --- | --- |
| R | sway: 0 at the foot of the trunk, 1 at the edge of the crown |
| G | flutter of the leaf card: 0 on wood, up to 1 at the tip of a twig |
| B | phase: random per main limb (per frond on palms). On LOD2 it marks the quad instead: 0, 1/4, 2/4, 3/4 |
| A | crown occlusion: 1 = open sky, near 0 = deep inside the crown |

1. `mesh.useVertexColors = false` and `mesh.hasVertexAlpha = false`. Babylon otherwise multiplies them into albedo and alpha: G is 0 on wood, so **trunks turn blue and
   purple**, and the occlusion in A eats holes into the leaves' alpha test.
2. `material.twoSidedLighting = false`. The normals of the leaf cards point out of the crown on both sides of a card; flipping them gives confetti.
3. The plugin reads the `color` attribute itself: A darkens sky light fully and sunlight by half, R, G and B move the vertices. Set the exported `wind` object every frame:
   `x`, `z` = direction times the sway at the crown's edge in metres, `flutter` in metres (about a quarter of that), `time` in seconds.
   The shadow map does not see the wind; that would need a `ShadowDepthWrapper`.

**Materials:** `bark_<kind>`, `leaves_<kind>`, `impostor_<kind>`. Leaves are alpha TEST (`alphaCutoff` in the GLB, 0.40-0.42; never blend them), double-sided. The colour under the alpha is filled in,
and alpha has a soft edge below the cutoff where the ordinary box-filtered mips would thin the crown out: don't change the cutoff.
**Translucency** is in the material (`KHR_materials_diffuse_transmission`, which Babylon loads as sub-surface translucency: factor, tint, the albedo as its colour) and as `translucency: {k, tint}` in the manifest;
there is no texture for it.

**LOD2** is an atlas of 8 views by 3 variants, albedo with alpha and normals in the plane of the picture. Column k shows the tree from the azimuth `k * 45` degrees, with the camera at local
`(-sin a, 0, cos a)`; k = 0 looks at the front (+z). Row n (from the top) is variant n. The mesh has four one-sided quads that cross in the trunk and carry the views 0, 2, 4, 6.
With the plugin, quad 0 turns about y to the camera and takes the nearest view (`u += k / 8`), the other quads collapse; views switch without a blend. Without the plugin the four fixed quads are drawn as they are.
Impostors have their own shade in the albedo: `receiveShadows = false` and no shadow casting.

**Distances:** `to` in the manifest's `lods`: LOD0 to 45 m, LOD1 to 120 m (palms 50 and 130), LOD2 beyond. Only the switches of `tree_plane` have been compared on screen, at 110 m.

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
| 9 | Older boxy sedan or wagon | 4.70 x 1.72 x 1.42 |

No brand marks. `scooter`: parked motorcycle or scooter at right angles to the curb in motorcycle bays, 1.9 x 0.75 x 1.15; `v0` scooter,
`v1` motorcycle; column `color` as above.

## Wires (bonus)

`public/data/wires.bin`, if present: Float32 `x0,y0,z0, x1,y1,z1, sag, kind` per span in world coordinates (kind 0 trolley contact wire pair,
1 span wire, 2 utility cables). Drawn by the engine as thin camera-facing ribbons.
