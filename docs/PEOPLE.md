# People on the streets

Hundreds of people on foot around the viewer, all different, none of them costing anything in a picture that nobody looks at. Three parts that only meet in files:

| Part | Where | Who |
| --- | --- | --- |
| The net they walk on | `pipeline/walks.py` -> `data/walks.bin`; read by `src/world/people/net.ts` | lead |
| What they go round: every pole, bin, table and trunk beside the lines | `pipeline/walk_things.py` -> `data/walks/{tile}.bin` (`walks.py` calls it at its end); read by `src/world/people/things.ts` | PLAYER |
| What they do: a worker, ten steps a second | `src/world/people/sim.ts` (no Babylon, runs in Node), `people.worker.ts` | lead |
| Drawing them: one instance buffer, a few draws | `src/world/people/crowd.ts`, `crowdShade.ts` | lead |
| Bodies, clothes, faces, hair, their pictures, and the clips of motion | `blender/people/` -> `assets/people/` | PLAYER |

## Cost
- The page's own thread hands the worker's numbers to the card, ten times a second, and draws. It never touches a single person: no loop over people, no bones, no `Movers` number.
- The card moves them: an instance holds where a person was at the last step and where they will be at the next one (place, heading, phase of the stride), the vertex shader mixes the two by time.
- How they moved between two pictures goes into alpha (see `crowdShade.ts`): their speed over the ground, so that the averaging doesn't smear them.
- Draws: the coarse forms of ALL people are one draw (corners fetched from a texture by `gl_VertexID`), one more per map of the sun. Fine forms, within 9 m, are ordinary meshes, at most 8 at a time.

## Forms of a look
A **look** is one dressed person: body, face, hair, clothes, what they carry. Colours come on top (below).

| Form | Triangles | Seen from | File |
| --- | --- | --- | --- |
| `l0` | up to 16,000 | 0 to 9 m | `look/<name>.<hash>.bin`, fetched when somebody with that look comes near |
| `l1` | exactly 3,000 or fewer | 9 to 38 m | all together in `crowd.<hash>.bin` |
| `l2` | up to 600 | 38 to 120 m, and the near maps of the sun | the same |
| `l3` | up to 120 | beyond | the same |

Same silhouette, same place for a colour in all forms: nobody may notice the change. Loose hair, skirts, coats, bags count: the silhouette is what makes people different at 30 m.

### A corner: 16 bytes, for all forms
    u16 x, y, z      place in the resting pose: -1.1 .. 1.1 m for x and z, -0.1 .. 2.1 m for y (soles on y = 0, looks to +z, x to their right)
    u8  nx, ny       normal, octahedral around y: p = (n.x, n.z) / (|n.x| + |n.y| + |n.z|); if n.y < 0: p = (1 - |p.yx|) * sign(p); byte = (p * 0.5 + 0.5) * 255
    u16 u, v         place in the look's picture (v = 0 is the picture's top row)
    u32 bones        b0 | b1 << 5 | b2 << 10 | part << 15 | w1 << 19 | w2 << 26

`b0`..`b2`: bones (numbers below), heaviest first. `w1` (7 bits) and `w2` (6 bits): weights of b1 and b2 in 1/127, b0 has the rest; sorted, b1 has at most 63 and b2 at most 42.
`part`: 0 skin, 1 hair, 2 top, 3 jacket or coat, 4 trousers, skirt or legs, 5 shoes, 6 bag or thing carried, 7 eyes, 8 metal, phone, glasses. All little endian.

### Files, exactly
`assets/people/people.json`:

    { "files": { "crowd": "crowd.<hash>.bin", "moves": "moves.<hash>.bin", "cloth": { "denim": { "slope", "rough" }, .. } },
      "bodies": 2, "moments": 940,                      moments of all clips together, the same for every body
      "clips": { "walk_a": { "first": 0, "moments": 32, "seconds": 1.05, "stride": 1.42 }, ... },
      "looks": [ { "name", "body", "pictures": { "colour", "tint", "bump", "hollow" }, "tall", "kind", "share", "pace": 1.35, "shoes": "chelsea", "tint", "clips": { "walk", "stand": [...], "talk": [talking, listening] or nothing },
                   "forms": [ null or { "file", "corner": 0, "corners", "tri": 0, "tris" },  { "corner", "corners", "tri", "tris" }, {...}, {...} ] } ] }

`forms` = l0 to l3; `corner` and `tri` count corners and triangles from the start of their file's two lists. `crowd.bin`: u32 number of corners, u32 number of triangles, all corners (16 bytes each), all triangles
(3 u16 each, numbers within their own form). `l0` files the same, and `forms[0]` has `pictures` of its own: `{ "file", "corner", "corners", "tri", "tris", "pictures": { "colour", "tint", "bump", "hollow" } }`, all under `look/`. In a triangle (a, b, c)
`cross(b - a, c - a)`, worked out with these numbers, points INTO the body; the other way round it is not drawn, except hair and lashes in `l0` when the file says `"sides": 2`: there they have no triangles back to back and are drawn from both sides, the inside dark (hair is a shell with ragged edges). The four `pictures` of a look are
files of their own (WebP): `layers()` in `src/core/textures.ts` packs them on the card, the number of the look is its layer.
`moves.bin` has no head: `bodies` x `moments` rows of 24 bones x 3 rows of 4 half floats. A corner in the resting pose, `v = (x, y, z, 1)`, goes to `(dot(row0, v), dot(row1, v), dot(row2, v))`, in metres for somebody 1.72 m tall;
the game scales to `tall` afterwards. Whoever is 1.60 m tall is modelled at 1.72 m, with the proportions of a smaller person.

### Pictures
For `l1` to `l3`, a set for each look: `colour` 512 x 512, sRGB, **without** what the palette gives (grey folds and weave for cloth that is tinted, real colour for prints and skin's
reds); `tint` 512, grey: how much the palette colours here (the colour is `colour * mix(1, palette * 2, tint)`, so half grey under full tint is the palette's own colour); **on hair (part 1) it says how much hair is there**, 0 to 1: hair always takes its palette in full, and the shader leaves out points where this is below a fixed pattern of thresholds, a little fewer near the hairline. That gives thin ends, a soft hairline and the holes between curls without blending; `bump` 256: normal's x and y and the
roughness; `hollow` 256, grey: how much sky it sees. `l0` brings the four at 1024 with an unwrapping of its own; `l1` to `l3` share one. No picture with alpha (browsers multiply it in). All people together at most 70 MB on the card and 14 MB to load before the first one is seen.
The finest form is on the card for the 12 nearest looks only (`SEATS` in crowd.ts: 12 layers of 1024, 16,384 corners and 49,152 list numbers each, about 38 MB packed): it is fetched when somebody with that look comes within 24 m, one look
at a time, and whoever has no seat is drawn as `l1`. So a new look costs its `l1` to `l3` and their pictures (about 0.45 MB on the card, 0.15 MB to load), and as many draws and binds as before: none. For pictures, `crowd.show([looks])` seats those looks.

## Colours
`people.json` lists for each look what may be combined: `{ "name", "body", "tall": [m, m], "kind": ["office","street","tourist","home","sport","night","old"], "tint": { "skin": [[r,g,b],..], "hair": [..],
"top": [..], "jacket": [..], "legs": [..], "shoes": [..] }, "clips": { "walk": "walk_b", "stand": ["stand_a","stand_phone"] }, "share": 1 }`. Linear colours. The worker draws one of each per person.
`"shoes"` is the kind of shoe by its name in the table of looks, for the sound of the steps. Hard soles: boot, chelsea, dress, loafer. Soft: sneaker, runner, canvas, and every name the game does not know
(tell SOUND of new ones); "none" without shoes. A file without the field works.
`"cloth": { "top": "knit", "jacket": "wool", "legs": "denim", "shoes": "leather", "bag": "nylon", "skin": "skin" }` names what each part is woven of (left out: smooth). The pictures of a look are too coarse for threads, so the
structure of the cloth is one tiling picture for everybody: `files.cloth` = `{ "denim": { "slope", "rough" }, "wool", "knit", "jersey", "fleece", "nylon", "twill", "leather", "skin" }`, 512, 96 mm wide, slope = normal's x
and y, rough = roughness around .5 (WebP, about 0.5 MB for all). The shader lays it on from the side that a place faces, in the axes of the body as made, for l0 and l1 only. A file without the field draws no threads.

## Bones and clips
24 bones, this order: hips, spine, chest, neck, head, clavL, uarmL, farmL, handL, clavR, uarmR, farmR, handR, thighL, shinL, footL, toeL, thighR, shinR, footR, toeR, bag, tail, spare. `spare` is the cloth between the legs, of coats, dresses and long shirts: not a turn but a stretch to the front and to the back in the axes of the hips, as far as the two thighs reach, so its three rows are no rotation (for normals that is good enough: bring them to length 1 after). Fingers are
modelled in a relaxed curve, or around what the hand holds.

`moves.<hash>.bin`: matrices, ready to use (pose times the inverse of the rest, three rows of four), half floats, one texel a row: for every body type (`body`, at most 8) every clip, every
moment, every bone. `people.json` has `clips: { "walk_a": { "first", "moments", "seconds", "stride" } }`; `stride` = metres per cycle, so that no foot slides. Cycles close; a stride begins with
the left heel on the ground.

| Clips | |
| --- | --- |
| Walking, 32 moments | `walk_w` a woman calm, `walk_m` a man calm, `walk_rush` in a hurry, `walk_old`, `walk_phone` looking at it, `walk_cup`, `walk_carry`, `walk_strap` a hand at the strap of a bag, `walk_heavy`, `walk_pocket` a hand in the jacket |
| Running, 32 | `jog`, a stride of 2.18 m |
| Standing, 12 s at 4 a second | `stand_a` weight on one leg and then on the other, `stand_b` hip out over one leg, `stand_clasp` hands together before the belly, `stand_strap` a hand at the strap of the bag, `stand_phone`, `stand_old`, `stand_cup`, `stand_pocket` both hands in the jacket |
| Standing, 12 s at 8 a second | `stand_talk` and `stand_listen` |
| Not made yet | arms crossed, waiting at a kerb and looking left and right, sitting (seat 0.45 m) |

`stand_talk` and `stand_listen` are `stand_a` with hands and head added, nothing at the beginning and at the end: they follow on each other without a jump. A look with `clips.talk = [talking, listening]` uses them when
it stands with a friend, and the two take turns; whoever has no such field (a cup or a bag in the hand) stands as always. Eight bodies times 1024 moments are 8192 rows, as many as every card can take: new clips need a shorter old one (928 moments are taken).

Where they look is not in the clips: the worker says for everybody how far the head is turned (`Sim.look`: a friend, somebody who comes along, the cars while they wait), and the card turns head and neck round the head's joint
before the clip moves them, up to 63 degrees. The turn at the last step and at this one lie behind the point of the look's number in `cwWho` (value 18: look + (a * 256 + b) / 65536, 128 = straight ahead).

## On bicycles
`blender/people/riders.py` lists ten who ride, made by the same factory as everybody else, in files of their own (`riders.json`, read by `src/world/traffic/riderBodies.ts` with `?riders=<folder>`; which bicycle is which and how they are
drawn: `docs/PROPS.md`). `ride` in a line: the number of the bicycle, their size in metres, how far they lean, bend their arms, look up, and the seconds for one turn of the cranks.

- `python rider.py <folder> --fit` (track PROPS) says where saddle, grips and pedals are (`work/props/ride/fit/contacts.json`). `saddle.py` finds the body for it: the saddle is raised or lowered on its post until the leg reaches the
  pedal with a little bend, hands closed round the grips.
- `ride.py stand+sit+bake+look <name>`: dressed standing, then the clothes are lowered into the saddle in the simulation, so every fold follows bent hips, knees and elbows. The resting pose of a rider is that of riding with both legs half way,
  not standing: a corner's `bones` count from there.
- `acts.py`: clips of each rider's own, since everybody is of another size on another bicycle: `ride` 32 moments for one turn (at 0 the right pedal is behind, at a quarter on top), `stop` 48 moments of waiting with the right foot on the ground, `right` and `left` 63 moments of falling to that
  side, sitting up and getting on again. `ride` and `stop` are in the bicycle's frame, the falls in that of the ground. The matrices carry the real size: nothing is scaled afterwards.
- `saddled.py <folder> <name> ...` writes the files. Two forms: up to 16,000 triangles with pictures of 1024, up to 3,000 with pictures of 512. `part` 9 is the helmet; `cloth` as in `people.json`.

## Who they are
The city's people: grown-ups of every age, eighteen to eighty-five (no children: cars can hit people here), every skin and hair, thin and heavy, 1.50 to 1.95 m, about half women. Dressed for San Francisco: layers, hoodies, puffer vests, denim, fleece,
wool coats, leggings, office shirts, scrubs, a hi-vis vest, a chef's jacket, dresses with a jacket over them, beanies and caps, backpacks, totes, a rolling suitcase, coffee cups, headphones, canes. No logos, no
brands, nobody real. First 24 looks, then 60 and more. Nobody undressed, nobody mocked; people without a home are neighbours like everybody else.
