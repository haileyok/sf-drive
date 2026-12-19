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

## One material for all of them
`public/assets/items/`
- `surf/<layer>_{c,d,h}.webp`, 1024 px: about 32 tiling surfaces (painted, bare, galvanised and rusty metal, plastics, plywood, raw and
  painted wood, cardboard, paper, canvas, denim, leather, foam, rubber, glass, ceramic, terracotta, wicker, brick, tar...), packed as
  tools/pack_ground.py does it. `surf/layers.json` names them with their size in metres.
- `labels.webp`, 4096 px: every printed thing (shipping labels, stickers, posters, menus, warning signs, packaging).
- `lib/<pack>.sfm`: one mesh per look and LOD, named `<kind>.v<n>.l<k>`, material `item`. Origin on the ground in the middle, +z front.
  Attributes: `position` f32x3; `normal` i8n; `uv` f32x2 (metres on a surface, 0..1 on the label sheet); `itint` u8n x4 (sRGB colour,
  a = ambient occlusion); `isurf` u8n x4 (layer, or 255 for the label sheet; metalness; roughness; dirt).
- `catalogue.json`: `{ "<kind>": { "pack", "looks", "size": [x,y,z], "lods": [tris...], "places": {"<place>": weight}, "group": "<family>",
  "stack": bool, "lit": bool } }`

LOD0 200 to 6000 triangles by size, LOD1 about a fifth, and nothing beyond 90 m for things under half a metre.

`public/data/items/{tile}.json`: `{ "kinds": [names], "rows": [[kind, look, x, y, z, heading, scale], ...] }`, tile-local, written by
`pipeline/items_place.py`. The tile worker copies the geometry of all rows into one mesh per tile and LOD: one draw call, however many
kinds there are.

## Places
Things lie where they belong, not at random: `stoop`, `sidewalk_home`, `sidewalk_shop`, `cafe`, `restaurant`, `grocery`, `kerb_bulk` (left out
for pickup), `alley`, `construction`, `street_work`, `tree_bed`, `bus_stop`, `encampment` (few, and with respect), `park`, `playground`, `yard`,
`driveway`, `roof`, `fire_escape`, `balcony`, `window_sill`, `loading_dock`, `parking_lot`, `waterfront`, `market`, `office_lobby`, `car_interior`.
Real data decides which place is where: OSM shops and restaurants, land use, bus stops, building types, roof area. Things come in groups
that make sense (moving day: boxes, lamp, mattress, taped mirror), with gaps between them.

## Numbers
First 150 kinds, judged on the hero block; then 600; then 2000 and more. Four looks per kind on average.

## Printed things
All companies, products, people and phone numbers are invented. No real brands, logos or badges.

## Billboards
Structure (rooftop frame, wall mount, single pole, bus shelter panel) x artwork, at places where San Francisco really has them
(OSM `advertising=*`, SoMa, along the freeways). Artwork: invented AI start-ups with the deadpan copy the city's real ones are known for.
Lit from below at night.
