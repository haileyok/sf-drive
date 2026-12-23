# The engine's contract

Our own renderer on WebGPU (Chrome on macOS, Windows, Linux). Script in TypeScript, everything heavy in WGSL. First goal: one block of
Columbus Avenue as good as it can look. Speed comes after that, measured against the best picture, so that quality cannot slip.

Two pictures come out of the same scene and the same surface programs:

- **the reference**: a path tracer in a compute shader. Sun, sky and lamps light everything by real light transport, thousands of rays per pixel.
- **the live picture**: triangles by visibility buffer, shaded with the same surface programs, traced shadows and bounced light, few rays per pixel, cleaned up.

So light is never painted in: **no baked occlusion for things that are geometry, no glow quads, no painted shadows, no lamp maps, no fake reflections.**
Whoever exports gives shapes, materials and light sources; the engine does the rest.

## Where

- Branch `hailey/engine`; each track works in its own worktree `~/worktrees/sf-drive/engine-<track>` on `hailey/engine-<track>` made from it, and tells the lead the commit.
- `engine/export/<part>.*`: the exporter, runs on the CPU. `engine/wgsl/surfaces/<family>.wgsl`: the surface program, if the part needs one of its own.
- Output: `~/scratch-ref/sf-drive/engine/parts/<part>/` with `part.json`, `part.bin`, `tex/`. Write to `<part>.new`, then rename.
- Input: `~/scratch-ref/sf-drive/round7/{data,assets,work}` and the raw scans.

## Space

Metres, x east, z north, y up, left-handed, as everywhere in this project. All positions in a part are world coordinates **minus the scene's origin (830, 0, 2135)**.
The block is world x 700..960, z 2010..2260. Detail falls off with distance from it:

| ring | distance from the block | what |
|---|---|---|
| A | inside, and 25 m around | everything at its finest, seen from 0.5 m |
| B | to 120 m | near forms, seen from 25 m |
| C | to 400 m | middle forms, silhouettes right |
| D | beyond | whatever the skyline needs; the Transamerica Pyramid and the Sentinel Building always at their finest |

Budget for the first picture: 15 million triangles in memory without repeats, 6 GB of textures. Don't save where it can be seen.

## part.json

```jsonc
{
  "part": "houses",
  "bin": "part.bin",                    // little-endian, every array starts at a multiple of 16 bytes
  "meshes": [{
    "name": "house 1204",
    "verts": 41000, "tris": 24000,
    "pos": 0,                           // byte offset, f32 x3
    "nrm": 492000,                      // f32 x3 or, with "nrmFormat":"oct16", snorm16 x2 octahedral. Points out of the surface; this decides the front, not the winding
    "uv": 0,                            // f32 x2. v = 0 is the first row of the picture. Omit if unused
    "col": 0,                           // u8 x4: tint in sRGB, a = whatever the family says. Omit for white
    "x": 0,                             // u32, one word per vertex for the family (often the number of a record). Omit if unused
    "idx": 0,                           // u32 x3 per triangle
    "mat": 3                            // one material for all, or "mats": byte offset of u16 per triangle
  }],
  "instances": [{ "mesh": 0, "m": [1,0,0,0, 0,1,0,0, 0,0,1,0], "x": 0, "tint": [1,1,1] }],   // rows of a 3x4 matrix; x and tint reach the surface program
  "records": { "offset": 0, "count": 0 },   // optional u32 x4 table for the family
  "materials": [{
    "name": "stucco",
    "family": "pbr",                    // or the name of a surface program
    "flags": ["cutout"],                // cutout | thin | glass | lit | nocast | timed
    "when": "night",                    // optional, as with lights: at which hours `emit` counts
    "color": "tex/stucco_c.webp",       // sRGB, alpha = opacity for cutout
    "detail": "tex/stucco_d.webp",      // linear: r,g = normal x,y (0.5 = flat, x along +u, y along +v), b = roughness, a = metal
                                        // or from single pictures: { "normal": "tex/n.png", "gl": true, "rough": ["tex/arm.png", 1], "metal": ["tex/arm.png", 2] }
                                        // ([file, channel]; gl = green points up in the picture, as Poly Haven's nor_gl and Blender's do)
    "height": "tex/stucco_h.webp",      // optional, linear, one channel
    "emissive": "tex/sign_e.webp",      // optional, sRGB, times `emit`
    "base": [1,1,1], "rough": 1, "metal": 1, "bump": 1, "emit": [0,0,0],
    "p": [0,0,0,0, 0,0,0,0, 0,0,0,0]    // 12 numbers for the family
  }],
  "textures": [{ "file": "tex/a.webp", "use": "color" }],   // further pictures the family asks for by number: tex index = position here
  "lights": [{
    "kind": "point",                    // point | spot | rect
    "pos": [0,0,0], "dir": [0,-1,0], "radius": 0.06,
    "size": [0.4,0.2], "right": [1,0,0],  // rect only
    "angle": [30, 45],                  // spot: full inside the first, none outside the second, degrees from the axis
    "lumens": 9000, "color": [1,0.72,0.42],   // colour linear, brightest channel 1; or "kelvin": 2700
    "when": "night",                    // always | night | [17.5, 23.5] hours
    "inside": true,                     // in a room, behind glass: tells the engine which walls to ask first (nothing is lost if it is wrong, only noisier)
    "why": "street lamp"
  }]
}
```

- Pictures: PNG, WebP or JPEG, square or not; the packer scales each to the next of 2048, 1024, 512, 256 (up to 4096 for ground scans) and makes the smaller steps. Give
  the sharpest source there is, not the copy that was shrunk for the web. Real size on the wall matters: 1 mm per pixel for what one stands before.
- Tint and base are **reflectance**: fresh white paint 0.80, stucco 0.55, brick 0.25, asphalt 0.08 (worn) to 0.05, concrete 0.35, leaves 0.05/0.12/0.03 (linear). Nothing above 0.85 or below 0.02.
- `rough` is perceptual (GGX alpha = rough squared).
- **glass**: thin panes, one sheet. Light goes through it, so there must be something behind: real rooms, or a wall. `base` = tint of the pane.
- **thin**: leaves, paper, awnings, curtains: lets light through; `p[0]` = share that comes through.
- **lit**: glows and has a light in `lights` that stands for it, so that it is not counted twice. A glowing surface without `lit` lights its surroundings by itself (slower to settle, fine for small signs).
- **timed**: one material for many lamps with hours of their own: the vertex word `x` holds them, from | to << 16, in hundredths of an hour (17.5 to 23.25 = 1750 | 2325 << 16).
  What glows must go out with its light, or lamps burn at noon.
- `emit` in cd/m²: lit shop sign 300, neon tube 3000..8000, lamp lens 20000 and more, lit ceiling in a room 200, phone 300. `lumens`: street lamp 8000..14000, porch 800, room 1500..3000.
- Repeated things (props, items, cars, plants) are one mesh with many instances. Houses and ground are one instance each, and their matrix is the identity.

## A surface program

Only where `pbr` can't do it. One file `engine/wgsl/surfaces/<family>.wgsl` with one function `surface_<family>`; other names in it begin with the family's name.

```wgsl
struct Hit {
  p: vec3f,            // place, scene coordinates (add ORIGIN for the world)
  ng: vec3f,           // the triangle's normal, on the side one looks from
  ns: vec3f,           // smooth normal, same side
  t: vec3f, b: vec3f,  // directions of growing u and v on the surface, unit length
  uv: vec2f,
  ddx: vec2f, ddy: vec2f,   // how far uv moves from one pixel to the next: hand them on to the textures, scaled like uv
  px: f32,             // width of a pixel at this place, metres
  col: vec4f,          // vertex colour, already linear, times the instance's tint; a as given
  x: u32,              // the vertex word of the triangle's first corner
  ix: u32,             // the instance's word
  v: vec3f,            // unit vector towards the eye
  mat: u32, front: bool,
}
struct Surface {
  base: vec3f, n: vec3f, rough: f32, metal: f32,
  f0: f32,             // 0.04 unless you know better
  coat: f32,           // clear lacquer or water film on top, 0..1
  through: vec3f,      // thin things and glass: colour of what passes
  emit: vec3f,         // cd/m²
}
fn surface_brick(h: Hit, m: Material) -> Surface
```

What the engine offers (`engine/wgsl/lib.wgsl`): `tex_color(ref, uv, ddx, ddy) -> vec4f` (linear), `tex_detail(ref, uv, ddx, ddy) -> vec4f`, `tex_part(m, n, …)` for the n-th
of `textures`, `normal_from(h, nxy, strength)`, `record(m, i) -> vec4u`, `hash1/hash2/hash3`, `noise2/noise3/fbm3`, `env.hour`, `env.night` (0..1), `env.wet` (0..1), `env.time` (s),
`default_surface(h)`, `surface_pbr(h, m)`. No derivatives (`dpdx`), no samplers of your own, no discard: the program also runs for reflected rays.
Relief that one could see from 1 m as a step in the outline (boards, sills, kerbs, letters, cobbles) is geometry. Finer than that is `height` and `detail`.

## Things that move

Rays need a search tree for every shape, and one over all places. So a moving thing is a rigid mesh of the part that gets a new place in every frame. People bend: see below.

- In `part.json`: `"moving": ["taxi body", "taxi wheel", "w02 walk 0", ...]`: names of meshes that stand nowhere by themselves. They stay whole and keep a tree of their own.
  `"data": "moves.json"`: a file of your own beside it, handed to your program.
- `engine/src/moves/<part>.ts`: the program that moves them. No engine types but these, no libraries, runs in the page:

```ts
export interface Put { (slot: number, mesh: string, m: ArrayLike<number>, x?: number, tint?: number): void }   // m: 12 numbers, rows of a 3x4 matrix, scene coordinates
export interface Mover {
  slots: number;                                                     // the most places it fills at a time
  step(time: number, dt: number, eye: [number, number, number], put: Put): void;   // called once a frame; a slot that isn't put is empty
  lights?(add: (l: { pos: number[]; dir: number[]; lumens: number; color: number[]; angle: [number, number] }) => void): void;    // head lamps and the like
}
export default function start(data: unknown, clock: () => number /* hour */): Mover
```

- A slot is one thing for as long as it can be seen: the picture's memory follows the slot from its last place to the new one. Don't swap things between slots.
- All movers together: at most 1024 places (320 of them are kept for people) and 1 ms of script a frame **without a compiler** (some players' browsers interpret; that is about 20,000 simple steps). Simulate at 10 to 20 steps
  a second and glide between; only what is near the eye needs detail.

### People: bodies that bend

The card bends them itself, in every frame: clips, bones, corners, triangles and the search tree (`src/figures.ts`, `wgsl/figure.wgsl`). Script only says who stands where and which clips they are in,
so 85 people cost 0.25 ms of an RTX 4090 and half a millisecond of script without a compiler. Part `walkers` has them; what it needs:

- Two moving meshes for each person: `<name> body`, which bends, and `<name> head`, which is stiff and rides on its bone; long hair may be a third, `<name> tail`.
- The body's corner word holds its bones: bone a | b << 6 | c << 12 | weight of a << 18 | weight of b << 25, weights as shares of 127, c gets the rest. So no material of a body may read `Hit.x`.
  A tail keeps the hair's word in bits 0 to 23; bits 24 to 31 say how far down its three bones a corner hangs (0, 128, 255: wholly on the first, second, third).
- Its data: `{ bones: [{ name, parent, bend }], head, tail, people: [{ name, hip, offsets }], clips: [{ name, first, frames, loop, metres }] }`, and a file `.bin` beside it with every frame as Int16: place of
  the hips by hip height (/8192), then a turn for each bone relative to its parent (quaternion, /32767). One skeleton for all, rest pose without turns, at most 64 bones.
- The call: `put.figure(slot, name, m, tint, { clip, at, share, lean, look })`: up to three clips at a time, `metres` per cycle tells how fast one has to go so that no foot slides.

## Levels of detail

You write everything once, as good as it looks from as near as one can stand. `engine/tools/cells.ts` makes the coarser levels: cells of 32 m near by, up to 2 km far off, each level made
for a distance (0, 16, 40, 80, 160, 400, 1200 m) and allowed to be off by one to two pixels there. What stands in many places (an instance's mesh used more than twice) keeps levels of its own;
from 40 m on small things are built into their cell. What this asks of you:

- **Leaves** need "leaves", "leaf", "twig", "frond", "fern", "grass" or "needle" in their material's name and one of the flags `thin` or `cutout`. Then they thin out with distance and those that stay grow;
  without it a crown goes bald. Each leaf hangs together by its own corners.
- **Ground** (materials `ground/asphalt`, `walk`, `lot`, `terrain`, `kerb`, `grass`, `gutter`, `yard`, `deck`, `concrete`) keeps its borders up to 160 m, so neighbouring materials don't gape.
- `Hit.x` may mix along edges where shapes merge from 40 m on, except for `timed` materials. So don't let a wrong word there look broken from afar.
- Far versions of your own are only worth it for what moves (fewer slots).
- Car paint keeps every triangle up to 40 m, since it mirrors the street.

Pictures are there in 128 px from the start; the card asks for them in the size it needs. So a large picture costs nobody anything until somebody stands before it.

## Tiles of the city

The city grows in squares of 256 m. Tile (i, j) has its middle at scene (256 i, 256 j), world (830 + 256 i, 2135 + 256 j), and covers from 128 m before it to 128 m behind it in x and z.

- A part for one tile lies in `parts/<part>@<i>_<j>/`, same contract. In it is only what lies in that tile, good enough to stand beside (what ring A was). A thing belongs to the tile where its origin is.
- The ground is cut exactly at the tile's border, and both sides have the same corners there, bit for bit.
- What lies outside all tiles stays in `parts/<part>@far`.
- Heights for whoever walks (`ground.bin`) and other data come per tile.
- Budget before slimming: ground 4 M triangles, houses 6 M, things 4 M, props 3 M, trees 3 M a tile. Meshes that several tiles use have the same name and content in each, so that they come over the line once.

The first goal is 3 x 3 tiles, i and j from -1 to 1: world x 446 to 1214, z 1751 to 2519, Columbus from Washington Square down to the Pyramid.

## Checking your part without the card

`node engine/tools/check.mjs <part>`: sizes, offsets, normals, values out of range, lights inside walls; writes `check.txt`. `node engine/tools/look.mjs <part> --at x,z --yaw … --hour …`:
a small picture traced on the CPU (slow, a few minutes). The graphics card belongs to the lead for now.

## Drawing and tracing

What a pixel shows is drawn, what lights it is traced. `src/raster.ts` draws every pixel of the finished picture: blocks of 128 triangles (their boxes are made when a unit is unpacked, `bound` in `wgsl/unit.wgsl`), without
those outside the picture or behind others (`wgsl/cull.wgsl`, in two rounds), into one number a pixel: which triangle (`wgsl/draw.wgsl`). `wgsl/fill.wgsl` then gives each pixel its own surface program, in the light that
the traced pixels round it found; these begin at what was drawn, too (`wgsl/drawn.wgsl`). `join` in `wgsl/clean.wgsl` gathers the edges over time. `?splat` goes back to tracing everything.

- Triangles that lie side by side in a part should lie side by side in space: a block whose triangles are strewn about is never hidden.
- No ray looks at more than 4,000 nodes, and one with numbers that are none ends at once (`wgsl/rays.wgsl`). A sliver without a normal once held up the whole card.
- Never let two threads write parts of one vector (`list[i >> 2u][i & 3u] = x`): Apple's cards write the whole of it, and neighbours wipe each other out. A list of single numbers is an `array<u32>`.

## The whole map

The city grows to the old map's extent: tiles i -17..5, j -21..1 (529 of them; tile (i, j) has its middle at world 830 + 256 i, 2135 + 256 j and reaches 128 m each way). Everything that says "nine tiles", "3 x 3", "ring" or
"block" in an export is history: an export makes any tile, alone, in any order, and what it makes doesn't depend on which others were made.

**Two finishes.** `fine` is what the first nine tiles have (good enough to stand beside). `plain` is what the whole map gets first: good from 6 m on, about the old game's near form, in the new engine's materials and light.

- `SF_TILE=i,j` one tile, `SF_TILES="i,j i,j ..."` several in one process (where loading takes long, this is the way). `SF_FINISH=plain` or `fine` (the default). Fine parts go to `parts/<part>@<i>_<j>`, plain ones to
  `parts_plain/<part>@<i>_<j>` (what `SF_PARTS` names stays in force). The build takes a tile's fine part where there is one, else the plain one.
- A tile where there is nothing of a kind (water, a hill without houses) gets no part, and that is no error.
- Plain, for one tile, before anything is slimmed: ground 0.5 M triangles, houses 1.5 M, items 0.4 M, props 0.4 M, trees 0.6 M. On average at most 60 seconds of one thread and 100 MB on the disk for a part of a tile, at
  most 8 GB of memory a process, so that ten can run side by side.
- What several tiles use is the same mesh in each, by name and content, bit for bit, and materials and pictures too: the city keeps one list of them, by content. Never choose looks "over all tiles made now"; choose by the
  place (a hash of its world coordinates) from a library that is fixed.
- Pictures: a tile may bring at most some 30 of its own (signs, numbers), none larger than 512 in plain. All else comes from the library.
- Borders: neighbours may have different finishes. The ground closes with a skirt 40 cm deep at the tile's border; anything else that crosses it belongs to the tile of its origin and may hang over.
- Coordinates stay scene coordinates (world minus (830, 0, 2135)), 32-bit floats; keep corners of one thing relative to its own origin where it stands more than once.
- Data for whoever walks and drives (`ground.bin`, walls, lanes, signals, crossings, the crowd's net) comes per tile too, one small file each, for the page loads what is near and forgets the rest.
