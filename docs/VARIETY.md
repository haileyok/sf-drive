# Variety: a thousand models, none of them noticed twice

The brief, 2026-12-19: "we probably are going to need hundreds or even thousands of models for things to look realistic. there should
be a ton of variation", and we should be making our own as well as using scans.

A real street never repeats a tree, a dented bin or a parked car. Copies are what the eye catches first.

## How we get there
1. **Generators, not single models.** Each kind has a Blender script that takes a seed and builds a different *shape* each time: other
   branches, other body, other wear. A model made by hand once is a part for a generator.
2. **Kits.** Many parts that combine: car bodies x wheels x roof racks x stickers x dents; pole x crossarm x transformer x cables.
3. **Scans are the detail and the yardstick**: bark, leaves, soil, rust, and finished models where they are good. Ours stand beside them and
   must not look worse.
4. **Per instance on top**, free of charge: scale, lean, heading, tint, dirt. This never replaces different shapes.

A look counts only if you can tell it from its siblings at 10 m by its outline or its parts. A new tint isn't a new look.

## Targets
| Family | Looks |
| --- | --- |
| Street trees, 17 kinds | 12 to 24 each, all ages: about 280 |
| Shrubs, hedges, flowers, weeds, grass, ivy, pots | 150 |
| Parked cars, vans, trucks, motorbikes, bicycles, scooters | 40 bodies, 200 with their kits |
| Poles, lamps, signals, sign posts (bent, stickered, repainted) | 100 |
| Hydrants, bins, mailboxes, meters, cabinets, racks, benches, shelters | 120 |
| Loose things: bags, boxes, cones, pallets, furniture on the kerb, leaves, papers | 150 |
| Roofs: vents, chimneys, tanks, air units, aerials, solar panels, skylights | 120 |
| Doors, stairs, gates, awnings, shop signs, window interiors (facade kits) | 250 |

Thousands of *kinds* of small things are a separate system: docs/ITEMS.md.

## Format (`public/assets/props/manifest.json`, extends PROPS in ARCHITECTURE.md)
```
{ "looks":     { "tree_ficus": 20 },               // the game picks v0..v19 itself; the variant in the tile files is ignored
  "materials": { "bark_ficus": { "color": "tex/bark_ficus_c.webp", "normal": "..._n.webp", "orm": "..._orm.webp",
                                 "cutoff": 0.4, "twoSided": true } },
  "kinds":     { "tree_ficus.v7": { "glb": "tree_ficus.far.glb", "near": "tree_ficus.v7.glb", ... } } }
```
- `looks` is only for kinds whose variants mean nothing (trees, cars, bins). A sign's variant is its legend: never list `sign`.
- `glb` holds LOD1 and beyond, for all looks of a kind together. `near` holds LOD0 of **one** look and is fetched when the camera
  comes close, then thrown away again. Without `near`, everything is in `glb`, as before.
- `materials` are loaded once by slot name and shared by all files. A GLB whose slot is listed there must carry no textures.
  New looks should reuse materials: a look costs geometry, not textures.
- Impostors (last LOD): one atlas per kind, up to 8 rows; look n uses row n % 8.

## Budget
LOD0 up to 60 k triangles for trees and cars, 15 k for small things. `near` file up to 1.5 MB gzipped. Shared textures up to 8 MB per kind.
GPU memory for all props together stays under 1.2 GB.
