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
- `labels.webp`, `labels_1.webp` ... (at most 4, all 4096 px, one texture array), RGBA: every printed thing, drawn by `blender/items/labels.py`.
  `labels.json` says where each one is; only the builder needs it.
- `lib/<pack>.sfm`: named `<kind>.v<n>.l<k>`. Each look and LOD is up to three meshes of the same name: material `item` (closed and solid, opaque,
  one-sided) and `item_cut` (single sheets and torn or cut-out labels: two-sided with the normal flipped on back faces, alpha TEST at 0.5).
  Things that shine at night have a third one, `glow` (lamp glass, bulbs, lit faces): by day it is drawn exactly like `item`, at night its colour is
  added as light. Many looks have only one of them. Origin on the ground in the middle, +z front, winding as in the ground files.
  Attributes: `position` f32x3; `normal` i8n x4; `uv` f32x2 (metres on a surface; 0..1 on label sheets and on the layers `leaf`, `blade`, `rug`,
  whose `metres` is 1); `itint` u8n x4 (sRGB colour, a = ambient occlusion); `isurf` u8n x4 (layer, or 255 - n for label sheet n; metalness;
  roughness; condition). All three corners of a triangle have the same layer.
- `isurf.a` is signed: 128 = clean, above = dirt lying on top, below = worn through to what is underneath.
- `catalogue.json`: `{ "<kind>": { "pack", "looks", "size": [x,y,z], "min", "max", "lods": [average tris...], "places": {"<place>": weight},
  "group": "<family>", "stack": bool, "lit": bool, "back": bool, "scale": [from, to], "mount": [low, high]? } }`. `back`: it leans on or hangs against a wall, so items_place puts
  the plane z = `min[2]` on the wall. `min`, `max` and `size` cover all looks; every look is centred by itself.
  `mount`: it is FIXED to a wall. The origin is the point on the wall surface (z = 0 is the wall, +z points to the street), not on the ground, and stands
  `mount` metres above the pavement. Such kinds are not centred and `back` is always true. A mount with low = high reaches the pavement: keep that height.
- Kinds of the place `sidewalk_flat` lie in the paving: under 12 mm thick, painted ones are a single sheet 2.5 mm above it.

LOD0 200 to 6000 triangles by size (8000 for a few big or leafy ones), LOD1 about a fifth, and nothing beyond 90 m for things under half a metre.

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
venv/bin/python blender/items/check.py                                                              reads everything back
tools/gpu.sh blender -b --factory-startup -P blender/items/look.py -- sheet out.png [kind ...]      pictures; also wallsheet, close, looks
```
Recipes: `blender/items/recipes_<pack>.py`, one function per kind; builder: `itemkit.py`; shared pieces: `itemparts.py`. Moving a label on its sheet
changes uvs, so rebuild all kinds after labels.py.

## Places
Things lie where they belong, not at random: `stoop`, `sidewalk_home`, `sidewalk_shop`, `cafe`, `restaurant`, `grocery`, `kerb_bulk` (left out
for pickup), `alley`, `construction`, `street_work`, `tree_bed`, `bus_stop`, `encampment` (few, and with respect), `park`, `playground`, `yard`,
`driveway`, `roof`, `fire_escape`, `balcony`, `window_sill`, `loading_dock`, `parking_lot`, `waterfront`, `market`, `office_lobby`, `car_interior`.
On walls: `wall_door` (beside a door, 1.2 to 1.9 m), `wall_low` (0 to 1.2 m), `wall_high` (2.4 to 9 m). In the paving: `sidewalk_flat`.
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
