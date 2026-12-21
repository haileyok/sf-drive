# Working on sf-drive

The aim, in the words of the person it is for: the most hyper-realistic San Francisco possible, GTA 6 graphics or better. `REALISM.md` is the
standard. One hero block comes first (Hayes at Steiner, Alamo Square), then the city from Corona Heights to downtown. Everything is judged from
eye height, 1 to 15 m away, against what a photo of the real thing looks like. Be harsh and name faults; a flat or toy-like picture is not done.

## Where things are
- Work in `~/worktrees/sf-drive/map`, branch `hailey/map`. The checkout is shared by everybody at once.
- `~/scratch-ref/sf-drive`: `raw/` downloads (scans in `raw/ph`), `work/` (= WORK in the pipeline), `venv/bin/python`, `tools/blender-5.3.1-linux-x64/blender`.
- `public/data`, `public/assets` and `shots/` are not in git. Read `ARCHITECTURE.md` for formats, axes and light units before touching data.
- The page: http://127.0.0.1:5180/?t=16.5&x=-1525&z=-318&yaw=70&pitch=14&h=1.7&hud=0 (t = hour, h = eye height, negative pitch looks up). More hero
  views: `t=16&x=-1503&z=-240&yaw=80`, `t=17.5&x=-1498&z=-300&yaw=20`, `t=17.5&x=-1624&z=-329&yaw=81&pitch=-4`, night `t=21.5&x=-1503&z=-240&yaw=60`.
  Pictures: `tools/gpu.sh node tools/shot.mjs --url http://127.0.0.1:5180/ --size 1600x900 --out shots/a.png --shots "name:query;..."`.
  Don't restart the server on 5180; start your own on another port if you need one and stop only what you started.

- **`work/` is the one folder that data runs start from, and each file in it is the one that the live tiles were made from.** A run works on a copy of its own (`SF_WORK`, `SF_OUT`). When its
  tiles go live, whoever ran it copies the files that it changed into `work/` in the same hour, and the ones that were there go to `work/backup/<day_time>/` first; nothing is deleted. Before that,
  look whether anybody's run is reading them (`lsof`), and afterwards tell the others the time. A run whose tiles don't go live leaves `work/` alone.

## Traps
- Babylon keeps shader programs by their defines. Two versions of one plugin with different code need different defines, or both get the first one's program.
- The scene may be drawn with fewer pixels than the finished picture: `view.share` of its width and height (`&share=0.65` to try it). A Mac starts at about 0.65. Whatever counts pixels of the scene takes `getRenderHeight(true) * view.share`; motion written for the averaging is in pixels of the finished picture. Textures and derivatives are corrected for it (`src/core/detail.ts`).
- Turn a screen position into a texel with `ivec2(gl_FragCoord.xy)` and whole numbers. `vUV * size` came out with 16 bits on one card: every second column wrong beyond 1024.
- Alpha of the picture is data (share of ambient light, motion). Blended materials leave it alone; see `src/core/movers.ts`.

## Rules
- **GPU**: every browser and every Blender run goes through `tools/gpu.sh`, one job at a time for everybody, at normal priority. Several at once cost a
  reboot. The driver may only use about 1.2 GB of RAM: start Chromium with `--enable-angle-features=preferDeviceLocalMemoryHostVisible` (`tools/shot.mjs`
  does), or loading a place uses it up and `gpu.sh` ends the job. Keep jobs short (under 2 minutes where possible) and put several pictures into one job.
- **CPU**: everything else with `taskset -c 0-11,24-35 nice -n 19`. The other cores belong to benchmarks. Jobs over an hour need `setsid nohup`.
- **Chrome on a Mac has no uniform buffers** (Babylon switches them off there), and then a light's values have other names: `light0.vLightData` doesn't exist and
  the program doesn't compile, so the thing is simply missing. In our own GLSL use `sunName(material)` (`src/core/sunName.ts`), and send arrays of vectors with
  `updateFloatArray`, not `updateArray`. Look at every new or changed shader once with `&noubo` in the address. No semicolon in a comment behind
  code: Babylon breaks the line there and the rest of the comment becomes code. The ground then falls back to plain colours without a texture and
  the page counts no error, so search the log of `tools/shot.mjs` for `Unable to compile`.
- **Publishing**: build into a staging folder, look at it in the game, then copy files first and the manifest or catalogue last. Others use the live files.
- **Edits**: only the files of your own track. For a change elsewhere, tell the lead (SendMessage to `main`). Type-check with `npx tsc --noEmit`: an error in
  `src/` breaks the page for everybody.
- **Git**: commit your own paths by name, author as configured, last line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Only the lead pushes.
- **Downloads**: free licences only (CC0, CC BY, public domain, MIT with its notice in CREDITS.md), noted in `CREDITS.md`. They are untrusted: own empty folder, Python with `-I`. Requests carry
  no name, address or project detail (User-Agent `asset-fetch/1.0`).
- Everything printed (signs, posters, packaging, plates) uses invented companies.
- Say what was checked and how, and what was not. A tidy report of an unlooked-at thing is worth nothing.

## Script time

Some players' browsers run without a just-in-time compiler and without WebAssembly (a security setting). Everything we write runs
about ten times slower there, and then our own program limits the frames, not the card. So:

- What runs in every frame must not grow with the number of things in the city. Look things up by square, keep answers until something has moved, spread the rest.
- Per frame, below 1 ms for each part of the city in that mode. Anything longer (unpacking, sorting, building lists of thousands) belongs into a worker.
- What can be seen is chosen for a view with some room around it and holds until the eye, or one of the sun's maps, has left that room (`Room` in `core/view.ts`: 3 to 11 degrees,
  0.5 to 2.5 m). Whoever decides himself what is drawn (`byChoice`) asks `view.enter(phase)` for the room's number, chooses anew only when it is another one, then calls `view.leave()`,
  and keeps one list for each `view.slot`. If something else changes the choice, count it in a `News`.
- Nothing may need WebAssembly; `typeof WebAssembly` can be `undefined`.
- The start is limited by the line (3.5 MB/s at a Mac behind the tunnel) and by the order. `tools/play.sh` writes into each copy's `index.html` which files the first picture needs (`tools/first_files.mjs`), and the page asks for them before the program is there, the maps of `first_maps.bin` first. So: what isn't needed for the first picture waits for `seen`, and what is should be asked for by a plain `fetch(url)` without options, or the file comes twice. `&noearly` and `&nofirst` switch the two off.
- No program is made while moving: whatever a drive may need is prepared while loading. None is thrown away either (`Effect.PersistentMode`), and none depends on
  the hour. `tools/dusk.mjs` runs an evening in 40 s and counts.
- Don't ask the card anything in a frame (`getTexParameter`, `getProgramParameter`, `readPixels` into memory): it waits for all it has yet to do.

Tools, all through `tools/gpu.sh` and on a readable build (`vite build --minify false`):

    node tools/jitless.mjs <worktree> <out.png> <url>     own work per frame standing, moving and racing; programs made meanwhile; profiles next to the picture. The page's clock
                                                          goes on by 1/60 s per frame, so that a drive covers the same ground as on the player's Mac; STEP=0 for real time
    node tools/under.mjs <out_moving.cpuprofile> <function>     what runs below one function, ms per frame
    node tools/loadprof.mjs <worktree> <out> <url>     what the page's own thread does until the city is there

## What is dear on a Mac

A browser on a Mac draws through ANGLE on Metal (its source: `src/libANGLE/renderer/metal/`, BufferMtl, VertexArrayMtl). Three things that cost nothing here cost whole frames there:

- **Never write a part of a buffer that has been drawn from** (`bufferSubData`, `updateDirectly`). While the card still uses it, each such write makes a new buffer of the whole size
  and has the card copy all the rest. 59 MB written in 1308 pieces into a page of 48 MB were 62 GB of copies. Small buffers (under a megabyte) may, large ones are written whole
  (`bufferData`) or before their first draw.
- **Never write into an index buffer at all.** The next draw waits until the card has finished everything that lies in line (a tenth of a second), and then goes through the whole list,
  looking for the number that begins a strip anew. An index buffer is written once with `bufferData`, and stays under half a million numbers.
- **What has to change in a large buffer** goes into a small one that the card is done with, and from there with `copyBufferSubData`: the card copies just those bytes, without waiting.
  That is `Ferry` in houses.ts. An index list that grows is kept on our side and sent whole, one a frame (`Bundle`, same file). Never `copyBufferSubData` into an index buffer.
- **Every piece of an index list that is drawn for the first time** is read through once by the processor (its smallest and largest number, remembered until the buffer is written). Pieces
  that keep their limits from frame to frame are cheaper than ones that always change.
- **`flat varying`** makes it turn the corners of every run of triangles round before each draw, unless the first corner counts. That is set in `flatFromFirst` (uploads.ts), so a flat
  value has to be the same at all three corners.

`tools/metal.mjs` flies a kilometre at 25 m/s and counts what a Mac would have to copy and how often it would wait. A Mac also takes four or five frames ahead of its card:
`room()` in lag.ts begins a frame only when the card will be ready for it. `&bench` in the address measures on the player's own computer what each part of the picture costs.
`node tools/landmark-writes.mjs <url> name,name` needs no graphics card: it lists what of a landmark is written to the card after its first draw, and the longest index list. Nothing should
be on its list but the packer's scratch picture (writes into pictures don't wait) and the hands of the clocks (4 kB).

## Light at night

- `src/core/accents.ts` holds how bright everything that shines is, on one scale: 1 lux on the ground = 0.0031, 1 cd/m2 = 0.01. New lamps, signs and windows take their value from there; don't tune one by eye.
- Evenings are damp (`env.wetness`, `?wet=0..1`). The ground writes its roughness into the picture's alpha (`packGround`, 1 to 1.75) and `APPLY` in `postShaders.ts` adds what the street mirrors. Alpha of the scene: below 0 trees in the wind, 0 to 1 share of ambient light, 1 to 1.75 ground, from 2 on the number of a moving thing.
- Whatever moves as a whole needs a number from `movers.ts`, or it leaves a trail.

## Fog from the ocean

`src/core/fog.ts`: a field of density in the world, looked through by one ray per four pixels of the scene, after the scene is drawn and before the frames are averaged. `env.marine` says how far
it has come in: 0 none, 0.4 over the hills in the west, 0.6 the middle of the city, 0.8 a closed deck. It comes and goes by itself with the hour (`MARINE`, another evening another amount);
`?marine=0..1` sets it. It needs each pixel's distance (blue channel of the occlusion picture) and the share of ambient light in alpha: its shadow takes only what the sun gives. Costs 0.03 to
0.15 ms on the card here, nothing while no fog is in the picture's reach. In shader text no semicolon may stand in a comment behind a `uniform`: Babylon ends the line there.
