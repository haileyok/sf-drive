# People on the streets

Hundreds of people on foot around the viewer, all different, none of them costing anything in a picture that nobody looks at. Three parts that only meet in files:

| Part | Where | Who |
| --- | --- | --- |
| The net they walk on | `pipeline/walks.py` -> `data/walks.bin`; read by `src/world/people/net.ts` | lead |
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
    u8  nx, ny       normal, octahedral
    u8  b0, b1, b2   bones (numbers below)
    u8  w1, w2       weights of b1 and b2 in 1/255, b0 has the rest
    u8  part         what it is: 0 skin, 1 hair, 2 top, 3 jacket or coat, 4 trousers, skirt or legs, 5 shoes, 6 bag or thing carried, 7 eyes, 8 metal, phone, glasses
    u16 u, v         place in the look's picture
`crowd.bin`: u32 length of the head, head as JSON (padded to 4), then for each look and form the corners and after them the triangles as u16. `l0` files the same with one form.

### Pictures
One picture array for all looks, a layer each, 512 x 512 (WebP, no WebAssembly anywhere; `l1` to `l3` use it): red to blue = the colour **without** what the palette gives (so grey
folds and weave for cloth that is tinted, real colour for prints and skin's reds), alpha = how much the palette tints. A second array 256 x 256: normal's x and y, roughness, hollow (how
much sky it sees). `l0` files bring 1024 x 1024 of both. All people together at most 70 MB on the card and 14 MB to load before the first one is seen.

## Colours
`people.json` lists for each look what may be combined: `{ "name", "body", "tall": [m, m], "kind": ["office","street","tourist","home","sport","night","old"], "tint": { "skin": [[r,g,b],..], "hair": [..],
"top": [..], "jacket": [..], "legs": [..], "shoes": [..] }, "clips": { "walk": "walk_b", "stand": ["stand_a","stand_phone"] }, "share": 1 }`. Linear colours. The worker draws one of each per person.

## Bones and clips
24 bones, this order: hips, spine, chest, neck, head, clavL, uarmL, farmL, handL, clavR, uarmR, farmR, handR, thighL, shinL, footL, toeL, thighR, shinR, footR, toeR, bag, tail, spare. Fingers are
modelled in a relaxed curve, or around what the hand holds.

`moves.<hash>.bin`: matrices, ready to use (pose times the inverse of the rest, three rows of four), half floats, one texel a row: for every body type (`body`, at most 8) every clip, every
moment, every bone. `people.json` has `clips: { "walk_a": { "first", "moments", "seconds", "stride" } }`; `stride` = metres per cycle, so that no foot slides. Cycles close; a stride begins with
the left heel on the ground.

| Clips | |
| --- | --- |
| Walking, 32 moments | a woman calm, a man calm, somebody in a hurry, an old person, one looking at the phone, one with a strap over the shoulder held by a hand, a heavy person, one with a hand in the pocket |
| Running, 24 | a jogger |
| Standing, 8 to 14 s at 8 a second | weight on one leg and then on the other, looking at the phone, arms crossed, talking and listening (two that go together), waiting at a kerb and looking left and right |
| Sitting | on a bench or a cafe chair (seat 0.45 m) |

## Who they are
The city's people: grown-ups of every age, eighteen to eighty-five (no children: cars can hit people here), every skin and hair, thin and heavy, 1.50 to 1.95 m, about half women. Dressed for San Francisco: layers, hoodies, puffer vests, denim, fleece,
wool coats, leggings, office shirts, scrubs, a hi-vis vest, a chef's jacket, dresses with a jacket over them, beanies and caps, backpacks, totes, a rolling suitcase, coffee cups, headphones, canes. No logos, no
brands, nobody real. First 24 looks, then 60 and more. Nobody undressed, nobody mocked; people without a home are neighbours like everybody else.
