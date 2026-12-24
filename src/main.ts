import "@babylonjs/core/Lights/Shadows/shadowGeneratorSceneComponent";
import "@babylonjs/core/Lights/Clustered/clusteredLightingSceneComponent";
import "@babylonjs/core/Materials/Textures/Loaders/ktxTextureLoader";
import "@babylonjs/core/Rendering/depthRendererSceneComponent";
import { Engine } from "@babylonjs/core/Engines/engine";
import { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { ShadowGenerator } from "@babylonjs/core/Lights/Shadows/shadowGenerator";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Constants } from "@babylonjs/core/Engines/constants";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { RawTexture3D } from "@babylonjs/core/Materials/Textures/rawTexture3D";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Color3, Color4 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Scene } from "@babylonjs/core/scene";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Env } from "./core/env";
import { X0, X1, Z0, Z1 } from "./core/extent";
import { Horizon, pieces, runs, view as sight } from "./core/view";
import { Drive } from "./game/drive";
import { Player } from "./player/player";
import { FlyCamera } from "./core/flyCamera";
import { installHaze } from "./core/haze";
import { back, startAgain, type Where } from "./core/again";
import { firstMaps, START } from "./core/firstMaps";
import { beginningCity, cityPicture, steadyPage } from "./core/net";
import { flatFromFirst, paceUploads } from "./core/uploads";
import { loading, received, track, troubles } from "./core/progress";
import { fineDetail } from "./core/detail";
import { Pace, quality } from "./core/quality";
import { frameEnd, given, room } from "./core/lag";
import { lap, lapScene, lapStart, loaded, pace as reportPace, watchPrograms } from "./core/report";
import { LoadingScreen } from "./ui/loading";
import { Heights } from "./core/heights";
import { Post } from "./core/post";
import { Sky } from "./core/sky";
import { SkyField } from "./core/skyField";
import { bindCascadesOnce, onlyShown, sortDraws } from "./core/drawOrder";
import { readyOnce, sameShader, shadowsReadyOnce } from "./core/readyOnce";
import { casterLayers, cullCascades } from "./core/shadowCull";
import { sunShadows } from "./core/sunShadow";
import "./core/lampReach";
import { refine } from "./core/finer";
import { layers, loadSkyMap, openBundle, small } from "./core/textures";
import { whenIdle } from "./core/turns";
import { readLinesOnce, wholeNumbersExact } from "./core/shaderText";
import { createFacadeMaterial } from "./buildings/material";
import { Houses } from "./buildings/houses";
import { loadBackdrop } from "./world/backdrop";
import { createGroundMaterial, GROUND_LAYERS } from "./world/groundMaterial";
import { treeDetail } from "./props-dev/trees";
import { Props } from "./world/props";
import { Roads } from "./world/roads";
import { Signals } from "./world/signals";
import { StreetLights } from "./world/streetLights";
import { createRoadWear } from "./world/roadWear";
import { Sound } from "./sound/sound";
import { Billboards } from "./world/billboards";
import { Landmarks } from "./world/landmarks";
import { Grass } from "./world/grass";
import { Items } from "./world/items";
import { Traffic } from "./world/traffic/traffic";
import { createWires } from "./world/wires";
import { createWater } from "./world/water";
import { Crowd, type Scenery } from "./world/people/crowd";
import { TilePool } from "./world/tilePool";
import { World } from "./world/world";

declare global {
  interface Window {
    __ready: boolean;
    /** what index.html has asked for before there was a program (steady.ts takes it from there) */
    __early?: Map<string, unknown>;
    /** milliseconds after the start: the loading screen went away; everything was there */
    __street?: number;
    __loaded?: number;
    __stats: unknown;
    __goto: (q: string) => Promise<void>;
    __game: unknown;
  }
}

const canvas = document.getElementById("c") as HTMLCanvasElement;
const $ = (id: string) => document.getElementById(id)!;

steadyPage();

/** `hud=0`: a picture is being taken. Then the screen stays until everything is there, and quality never changes by itself. */
const picture = new URLSearchParams(location.search).get("hud") === "0";
const screen = new LoadingScreen(picture);

/** what is used here of Babylon's compiled programs */
interface Fx { isReady(): boolean; getCompilationError(): string; allFallbacksProcessed(): boolean; defines?: string; name: unknown }

async function start() {
  let here: () => Where | null = () => null;
  startAgain(canvas, () => here(), () => screen.reopen("The browser lost the graphics card. Starting again"),
    () => screen.fail("The browser takes the graphics card away again and again. Close other heavy pages, or add &tex=1024&shadow=2048 to the address and load again."));
  if (!document.createElement("canvas").getContext("webgl2")) return screen.fail("This browser gives no access to the graphics card (WebGL 2). Turn on hardware acceleration in its settings, or try Chrome.");
  const engine = new Engine(canvas, false, { useNDCHalfZRange: true, stencil: false, powerPreference: "high-performance", audioEngine: false } as never, true);
  // Buffers of instances are rewritten every few metres, not every frame: they belong into the graphics card's own memory. As "dynamic" ones they
  // sat between the upload buffers in the driver's RAM and kept a gigabyte of it from being given back.
  engine.createDynamicVertexBuffer = (data) => engine.createVertexBuffer(data);
  // Babylon switches uniform buffers off for Chrome on a Mac; either way can be asked for, to compare
  if (/[?&]noubo\b/.test(location.search)) engine.disableUniformBuffers = true;
  if (/[?&]ubo\b/.test(location.search)) engine.disableUniformBuffers = false;
  if (!location.search.includes("nopace")) paceUploads(engine._gl);
  flatFromFirst(engine._gl);
  engine.useReverseDepthBuffer = engine.isNDCHalfZRange;
  const fit = quality(engine, new URLSearchParams(location.search)), share = Number(new URLSearchParams(location.search).get("share")), pace = new Pace(engine, !picture && !share && !location.search.includes("fixed"), picture ? 1e9 : fit.pixels, picture ? 1e9 : fit.scene, share);
  if (!picture) watchPrograms(engine, fit.card);
  treeDetail(Number(new URLSearchParams(location.search).get("trees")) || Math.sqrt(fit.scene / 3.7e6));
  fineDetail(engine._gl, pace.first);
  readLinesOnce();
  wholeNumbersExact();
  screen.step = "Reading the map";
  const tables = Sky.tables(), scene = new Scene(engine);
  scene.clearColor = new Color4(0, 0, 0, 1);
  scene.skipPointerMovePicking = true;
  scene.autoClear = true;

  /** called when the first picture can be seen: `streets` is some seconds sooner, while the programs are still being prepared */
  let show = () => {};
  const seen = new Promise<void>((r) => { show = r; });
  // Whatever comes over the network is asked for here, all at once, and what needs it isn't drawn until it is there. One after the other the first street began after 24 s.
  const heightsCome = track("streets", Heights.load(seen)), whole = heightsCome.then((h) => h.whole), skyMap = track("streets", loadSkyMap(scene, whole));
  /** the exact maps first, before the megabytes that only make things finer: whoever drives off needs the heights */
  const after = seen.then(() => whole);
  const L = Array.from({ length: GROUND_LAYERS }, (_, n) => n), dir = "assets/ground/", texels = fit.tex;
  const noGround = (e: Error) => { console.error(e); troubles.push(e.message); screen.fail("The ground's textures didn't come:"); };
  // the small pictures first, all in one file of three megabytes (tools/small_textures.py); those of 1024 pixels and then the large ones take their place once one looks around already
  const map = (kind: string) => L.map((n) => `${dir}${n}_${kind}.webp`), soon = Math.min(512, texels), bundle = openBundle(`${dir}first.bin`);
  const color = layers(scene, "ground colour", soon, map("c"), map("h"), true, noGround, bundle), detail = layers(scene, "ground detail", soon, map("d"), undefined, true, noGround, bundle);
  const aerial = cityPicture(["data/aerial.jpg"], scene, {}, undefined, { small: "data/aerial_small.webp", then: after });
  aerial.wrapU = aerial.wrapV = Texture.CLAMP_ADDRESSMODE;
  aerial.anisotropicFilteringLevel = 8;
  const road = beginningCity(["data/roadplanes.webp", "data/roadmap.png"], firstMaps(), whole, scene, { noMipmap: true, invertY: false, samplingMode: Texture.BILINEAR_SAMPLINGMODE });
  road.wrapU = road.wrapV = Texture.CLAMP_ADDRESSMODE;
  road.gammaSpace = false;

  const env = new Env();
  env.blackTexture = RawTexture.CreateRGBATexture(new Uint8Array([0, 0, 0, 255]), 1, 1, scene, false, false);
  env.blackBlock = new RawTexture3D(new Uint8Array(4), 1, 1, 1, Constants.TEXTUREFORMAT_RGBA, scene, false, false);
  const sky = new Sky(scene, env, await tables);
  scene.environmentTexture = sky.environment;
  installHaze(scene, env, sky);

  const heights = await heightsCome;
  /** what has to be there before the street is shown, and what may come while one looks around already */
  const first: Promise<unknown>[] = [], rest: Promise<unknown>[] = [];
  /** called when the streets around are there */
  let open = () => {}, begun = false;
  const streets = new Promise<void>((r) => { open = () => { begun = true; if (picture || !screen.open) show(); r(); }; });
  let pictured = false;
  void seen.then(() => { pictured = true; window.__early?.clear(); });
  const part = (to: Promise<unknown>[], name: string, p: Promise<unknown>) => void to.push(p.catch((e) => console.error(`no ${name}:`, e)).then(() => { performance.mark(name); }));
  part(first, "map of the sky", skyMap.then((t) => { env.skyMap = t; }));
  let field: SkyField | null = null;
  const lookout = track("streets", Horizon.load(heights)).then((h) => {
    sight.horizon = h;
    if (h.tops && !location.search.includes("field=0")) field = new SkyField(scene, env, sky, aerial, { meta: heights.meta, levels: h.tops });
    h.tops = null;
    return h;
  });
  part(first, "horizon", lookout);
  part(rest, "the exact maps", after);
  if (!heights.exact(X0, Z0, X1, Z1)) part(rest, "the exact horizon", after.then(() => lookout).then((h) => h.again(heights).then(() => { const levels = h.tops; h.tops = null; if (levels) return field?.renew(levels); })));
  sight.off = location.search.includes("all=1");
  const camera = new FlyCamera(scene, canvas, (x, z) => heights.walkAt(x, z));

  const sun = new DirectionalLight("sun", new Vector3(0, -1, 0), scene);
  sun.intensity = 1;
  sun.shadowMinZ = -600;
  sun.shadowMaxZ = 1500;
  const shadows = new CascadedShadowGenerator(fit.shadow, sun, false, camera);
  shadows.numCascades = 4;
  shadows.lambda = 0.95;
  shadows.shadowMaxZ = 1400;
  shadows.cascadeBlendPercentage = 0.12;
  shadows.stabilizeCascades = true;
  shadows.depthClamp = true;
  // the box around everything that casts a shadow: known, so nobody has to measure two thousand meshes in every frame
  shadows.freezeShadowCastersBoundingInfo = true;
  shadows.shadowCastersBoundingInfo = new BoundingInfo(new Vector3(X0 - 500, -60, Z0 - 500), new Vector3(X1 + 500, 560, Z1 + 500));
  shadows.filter = ShadowGenerator.FILTER_PCF;
  shadows.filteringQuality = ShadowGenerator.QUALITY_MEDIUM;
  shadows.transparencyShadow = true;
  // the first map reaches 20 m; what lies further off keeps its shadow for a frame, the second and third map taking turns
  const sunMaps = sunShadows(shadows, [1, 2, 2, 4]);
  cullCascades(shadows);
  bindCascadesOnce(scene, shadows);
  sortDraws(scene);
  onlyShown(scene);
  if (!location.search.includes("noready")) { readyOnce(); shadowsReadyOnce(shadows); }
  sameShader(engine);

  const flat = (name: string, c: Color3, rough: number, metal = 0) => {
    const m = new PBRMaterial(name, scene);
    m.albedoColor = c;
    m.roughness = rough;
    m.metallic = metal;
    m.zOffset = -2;
    return m;
  };
  const rail = flat("rail", new Color3(0.36, 0.34, 0.32), 0.35, 1);
  const water = createWater(scene, sky);
  const ground = createGroundMaterial(scene, env, sky, { color, detail, aerial, road });

  const world = new World(scene, heights, { ground, water, wear: createRoadWear(scene, sky), wires: createWires(scene, sky, env), rail }, shadows, true);
  const fronts = createFacadeMaterial(scene, env, sky), houses = new Houses(scene, world.pool, fronts, shadows, fit.pixels < 2e6 ? 0.6 : 1);
  const props = new Props(scene, env, shadows);
  props.heights = heights;
  const signals = new Signals(props);
  const lamps = new StreetLights(scene, env);
  props.lights(lamps.container);
  /** props know what there is; before that nothing may be asked of them */
  let stocked = false;
  const poles = props.init().then(() => { stocked = true; return signals.init(); });
  part(first, "props", poles);
  const marks = new Landmarks(scene, env, shadows, sky);
  const roads = new Roads();
  const boards = new Billboards(scene, env, shadows);
  const items = new Items(scene, env, shadows);
  props.also = (x, z, r, out) => items.solids(x, z, r, out);
  const grass = new Grass(scene, { color, detail, aerial, road }, sky.noise);
  part(first, "street lights", lamps.init());
  part(first, "street names", track("streets", roads.init()));
  part(first, "hills and bay", track("streets", loadBackdrop(scene, water, env, sky, seen)));
  part(rest, "billboards", streets.then(() => boards.init()));
  void seen.then(() => props.later());
  part(rest, "what windows mirror", after.then(() => fronts.facade.mirrors(scene)));
  part(rest, "items", items.init(texels));
  part(rest, "walls and shops from close by", seen.then(() => fronts.facade.later(whenIdle())));
  void seen.then(() => houses.release(picture));
  if (texels > soon) part(rest, "finer ground", after.then(async () => {
    const idle = whenIdle();
    for (const size of [1024, 2048].filter((s) => s <= texels)) {
      const of = (kind: string) => (size > 1024 ? map(kind) : map(kind).map(small));
      await refine(color, size, of("c"), of("h"), idle);
      await refine(detail, size, of("d"), undefined, idle);
    }
  }));
  /** where the street lights shine from afar: nine megabytes nobody needs by day */
  let lampsWanted = false;
  const lampMap = () => {
    if (lampsWanted) return;
    lampsWanted = true;
    // the pixel in its corner says how alpha is meant: 255 in maps that don't tell shops from porches
    const t = cityPicture(["data/lampmap.webp", "data/lampmap.png"], scene, {}, (corner) => { env.shopMap = corner[3] < 200; env.lampBent = corner[3] < 96; env.lampMap = t; });
    t.wrapU = t.wrapV = Texture.CLAMP_ADDRESSMODE;
  };
  void after.then(lampMap);
  void seen.then(() => world.widen());
  const post = new Post(scene, camera, env, sky);
  pace.use(post);
  if (!picture) post.warm = 5;
  const traffic = new Traffic(scene, env, heights, signals, post.movers, shadows, lamps.container);
  const drive = new Drive(camera, heights, traffic, props);
  // the player on foot: girl=0 leaves her out, pictures (hud=0) only have her when they ask for her
  const player = /[?&]girl=0/.test(location.search) || (picture && !/[?&]girl\b/.test(location.search)) ? null : new Player(scene, camera, heights, props, traffic, drive, post.movers, shadows, env, lamps);
  if (player) { const girl = streets.then(() => player.load()); part(rest, "player", girl); part(rest, "player from close by", Promise.all([girl, seen]).then(() => player.finer())); }
  // everybody else on foot: people=0 leaves them out, people=<folder>/ takes other figures
  const who = new URLSearchParams(location.search).get("people"), crowd = who === "0" ? null : new Crowd(scene, shadows);
  if (crowd) part(rest, "people", poles.catch(() => {}).then(() => seen).then(() => crowd.load(whenIdle(), who || undefined)));
  const sound = picture || /[?&]sound=0/.test(location.search) ? null : new Sound({ camera, heights, env, drive, player, traffic, signals, crowd });
  /** in or out of the car; before there is any traffic only the wish */
  let ride = false;
  const drives = (on: boolean) => { ride = on; if (traffic.sim && drive.on !== on) drive.toggle(); };
  if (!location.search.includes("notraffic")) part(rest, "traffic", poles.catch(() => {}).then(() => traffic.init(seen)).then(() => { if (ride) drives(true); }));
  let ready = false, all = false;
  const noted = new Set<string>(), note = (what: string, is: boolean) => { if (is && !noted.has(what)) { noted.add(what); performance.mark(what); } return is; };
  void Promise.all(first).then(() => { ready = true; });
  void Promise.all(rest).then(() => { all = true; });

  const q = new URLSearchParams(location.search);
  // nothing said about where: she stands on Alamo Square late in the afternoon, before the Painted Ladies
  if (player && !["x", "z", "drive", "her", "walk"].some((k) => q.has(k))) { for (const k of ["x", "z", "yaw"] as const) q.set(k, String(START[k])); q.set("walk", ""); }
  const view = (p: URLSearchParams) => {
    const n = (k: string, d: number) => (p.has(k) ? Number(p.get(k)) : d);
    const x = n("x", -1990), z = n("z", -1450);
    if (!p.has("drive")) drives(false); // first: it puts the eye beside the car
    camera.position.set(x, p.has("y") ? n("y", 0) : heights.walkAt(x, z) + n("h", 1.7), z);
    camera.yaw = (n("yaw", 50) * Math.PI) / 180;
    camera.pitch = (n("pitch", 4) * Math.PI) / 180;
    camera.fov = (n("fov", 55) * Math.PI) / 180;
    env.hours = n("t", env.hours);
    env.fog = n("fog", env.fog);
    if (p.has("marine")) { env.tide = false; env.marine = n("marine", 0); }
    if (p.has("wet")) { env.weather = false; env.wetness = n("wet", 0); }
    env.paused = p.has("t") || p.has("pause");
    // walk: with the player, seen from behind; her=x,z,degrees: she stands there
    if (player && p.has("her")) { const [a, b, d] = p.get("her")!.split(",").map(Number); player.stand(a, b, ((d || 0) * Math.PI) / 180); }
    else if (p.has("walk")) player?.stand(x, z, camera.yaw);
    player?.toggle(p.has("walk"));
    if (p.has("drive")) drives(true);
    if (p.get("hud") === "0") for (const id of ["hud", "help", "credit", "speed"]) $(id).style.display = "none";
  };
  view(q);
  const then = back();
  if (then) {
    camera.position.set(then.x, then.y, then.z);
    camera.yaw = then.yaw; camera.pitch = then.pitch;
    env.hours = then.hours; env.paused = then.paused;
    if (then.walk) player?.stand(then.x + Math.sin(then.yaw) * 2.6, then.z + Math.cos(then.yaw) * 2.6, then.yaw);
    player?.toggle(!!then.walk);
    drives(then.drive);
  }
  if (Math.hypot(camera.position.x + 1560, camera.position.z + 250) < 40 && Math.abs(camera.yaw - (80 * Math.PI) / 180) < 0.2) houses.begin("data/buildings/first.bin");
  here = () => ({ walk: !!player?.on, x: camera.position.x, y: camera.position.y, z: camera.position.z, yaw: camera.yaw, pitch: camera.pitch, hours: env.hours, paused: env.paused, drive: drive.on });

  let frames = 0, settling = true, street = 0, around = 0, prepared = 0, counted = 0, gaze = 0, aim = 0, even = 0, limit = 0, held = 0;
  const made = new WeakSet<object>();
  /** Can the ground be drawn? It needs two pictures of the whole map and the largest program of all. */
  const floor = () => {
    const m = scene.meshes.find((m) => m.material === ground && m.isEnabled() && m.subMeshes?.length);
    return !!m && ground.isReadyForSubMesh(m, m.subMeshes[0], false);
  };
  /** Can everything be drawn that is in the picture? What waits for its pictures or its program is left out without a word: the houses, for a second. */
  const complete = () => {
    const A = scene.getActiveMeshes();
    for (let i = 0; i < A.length; i++) for (const sub of A.data[i].subMeshes) if (!sub.effect?.isReady()) return false;
    return true;
  };
  /** A program the graphics card won't have leaves its things out without a word: say which. */
  const refused = new Set<unknown>();
  const listen = (fx: Fx[]) => {
    for (const f of fx) {
      if (refused.has(f) || !f.getCompilationError?.() || !f.allFallbacksProcessed()) continue;
      refused.add(f);
      const plugin = /#define (SF[A-Z]+) true|#define (SF[A-Z]+)$/m.exec(f.defines ?? "");
      troubles.push(`The graphics card can't run a program (${plugin?.[1] ?? plugin?.[2] ?? String(f.name)}): ${f.getCompilationError().slice(0, 200)}`);
    }
  };
  const effects = () => Object.values((engine as unknown as { _compiledEffects: Record<string, Fx> })._compiledEffects);
  const times: number[] = [];
  const there = () => ready && all && marks.settled && world.settled && houses.settled && props.settled && boards.settled && items.settled && grass.settled && (!crowd || crowd.settled);
  /** Nothing is drawn while the screen hides it anyway: a slow graphics card would hold up the loading. */
  const hidden = () => settling && (picture ? !there() : screen.open && !street);
  const settle = async () => {
    settling = true;
    window.__ready = false;
    screen.step = "Building the streets around you";
    const frame = () => new Promise((r) => requestAnimationFrame(r));
    let ok = 0;
    while (ok < 12) {
      await frame();
      ok = there() && sky.ready && scene.isReady() && post.ready ? ok + 1 : 0;
    }
    // let the light meter see the finished picture, then jump to its exposure
    const seen = post.readings;
    for (let i = 0; i < 90 && post.readings < seen + 2; i++) await frame();
    post.update(0);
    for (let i = 0; i < 40; i++) await frame(); // enough for the averaged frames to settle
    screen.close();
    settling = false;
    if (!window.__loaded) { window.__loaded = performance.now(); if (!picture) loaded("all", received() / 1e6); }
    window.__ready = true;
  };
  window.__goto = async (s) => {
    window.__ready = false;
    view(new URLSearchParams(s));
    world.update(camera.position.x, camera.position.y, camera.position.z);
    env.update(0);
    sky.refresh();
    sky.update(0);
    post.update(0);
    post.reset();
    await settle();
  };
  window.__game = { pieces, sunMaps, casterLayers, sight, scene, engine, env, sky, world, camera, heights, post, shadows, sun, props, signals, lamps, roads, boards, items, grass, traffic, drive, houses, player, crowd, sound, get field() { return field; } };

  addEventListener("keydown", (e) => {
    if (e.code === "KeyG" && !player) camera.walking = !camera.walking;
    if (e.code === "KeyP") env.paused = !env.paused;
    if (e.code === "BracketRight") env.hours = (env.hours + 0.5) % 24;
    if (e.code === "BracketLeft") env.hours = (env.hours + 23.5) % 24;
    if (e.code === "KeyH" && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey) { clearTimeout(reading); help(!helped); }
    else if (/^(Key[WASD]|Arrow)/.test(e.code)) reading ||= window.setTimeout(() => help(false), 25000);   // whoever moves has read it soon
  });
  let helped = true, reading = 0;
  const help = (on: boolean) => { helped = on; $("help").textContent = on ? HELP : "H help"; };
  const HELP = "drag, arrow keys or click to look · WASD move · E/Q up, down · Shift fast · G her or the free camera · F drive (Space handbrake, C camera, R back on the road) · [ ] time · P pause time · M sound · H hides this";
  help(true);

  /** what the people on foot have to know, asked for when they take a step */
  const scenery = (): Scenery => ({
    hour: env.hours, lights: signals.time, eye: camera.position, yaw: camera.yaw, half: Math.atan(Math.tan(camera.fov / 2) * Math.max(1, engine.getRenderWidth() / engine.getRenderHeight())),
    cars: (add) => { const s = traffic.sim; if (s) { for (const c of s.cars) add(c.x, c.z, c.heading, c.v, c.length / 2); if (s.player) add(s.player.x, s.player.z, s.player.heading, s.player.v, s.player.length / 2); } },
    other: player?.person ?? null,
  });
  let last = performance.now(), work = 0;
  lapScene(scene);
  const was = camera.position.clone(), me = { x: 0, z: 0, vx: 0, vz: 0 };
  // runs of index lists for each picture since the last report
  const since = { runs: 0, frame: 0 };
  const perPicture = () => { const f = scene.getFrameId(), n = (runs.n - since.runs) / Math.max(1, f - since.frame); since.runs = runs.n; since.frame = f; return Math.round(n); };
  engine.runRenderLoop(() => {
    if (!picture && !screen.open && !room(engine._gl as WebGL2RenderingContext, work)) return;
    const now = performance.now(), gap = now - last, dt = Math.min(0.1, gap / 1000);
    times.push(now - last);
    if (times.length > 120) times.shift();
    // before anything is drawn: a canvas that changes its size is empty until the next picture
    pace.frame(now - last, work, !settling);
    if (!picture) reportPace(now - last, work, !screen.open, sight.speed, engine, () => ({ pieces: perPicture(), night: +env.night.toFixed(2), cars: traffic.sim?.cars.length ?? 0 }));
    last = now;
    lapStart();
    if (!drive.on && !player?.on) camera.step(dt);
    drive.step(dt);
    player?.step(dt);
    lap("player");
    const p = camera.position, step = Math.hypot(p.x - was.x, p.y - was.y, p.z - was.z) / Math.max(dt, 1e-3);
    sight.speed = step > 400 ? 0 : sight.speed + (step - sight.speed) * Math.min(1, dt * 6);
    // whoever walks or stands on the road is somebody the cars stop for; a camera that flies over it isn't
    const people = traffic.sim?.walkers;
    if (people) {
      people.length = 0;
      if (crowd) for (const p of crowd.road) people.push(p);
      if (player?.person) people.push(player.person);
      else if (!drive.on && sight.speed < 9 && p.y - heights.at(p.x, p.z) < 2.6) { me.vx = (p.x - was.x) / Math.max(dt, 1e-3); me.vz = (p.z - was.z) / Math.max(dt, 1e-3); me.x = p.x; me.z = p.z; people.push(me); }
    }
    was.copyFrom(p);
    TilePool.hand(screen.open && !gaze ? 400 : 5, screen.open && !gaze ? 60 : 3);
    lap("tiles");
    env.update(dt);
    if (env.night > 0) lampMap();
    sky.update(dt);
    env.eye.copyFrom(camera.position);
    if (field) { field.update(camera.position.x, camera.position.z, settling ? 4 : 1); env.field = field.texture; }
    sun.direction.copyFrom(sky.lightDir).scaleInPlace(-1);
    sun.diffuse.copyFrom(sky.lightColor);
    sun.specular.copyFrom(sky.lightColor);
    if (!sun.specular.r) sun.specular.r = 1e-9;                            // the engine makes other programs for a light without any, at sunset, in the middle of a drive
    lap("sky");
    world.update(camera.position.x, camera.position.y, camera.position.z);
    houses.update(camera.position.x, camera.position.y, camera.position.z, gaze ? aim : camera.yaw);
    signals.update(dt);
    lap("houses");
    if (stocked) props.update(camera.position.x, camera.position.y, camera.position.z, camera.yaw, camera.fov);
    lap("props");
    const speed = drive.on ? `${Math.round(Math.abs(drive.car.u) * 2.237)} mph · ${drive.car.u < -0.3 ? "R" : Math.abs(sound?.gear ?? drive.car.gear)}` : "";
    if ($("speed").textContent !== speed) $("speed").textContent = speed;
    traffic.update(dt, camera.position.x, camera.position.z, camera.yaw, camera.fov, engine.getRenderWidth() / engine.getRenderHeight());
    lap("traffic");
    crowd?.update(dt, scenery);
    lap("crowd");
    sound?.frame(dt, pictured);
    lamps.update(camera.position.x, camera.position.z);
    boards.update(camera.position.x, camera.position.z);
    marks.update(camera.position.x, camera.position.y, camera.position.z);
    lap("lamps");
    items.update(camera.position.x, camera.position.y, camera.position.z, heights.at(camera.position.x, camera.position.z));
    grass.damp(env.wetness);
    grass.update(camera.position.x, camera.position.y, camera.position.z, heights.at(camera.position.x, camera.position.z));
    lap("items");
    post.update(dt);
    sunMaps.frame();
    lap("before");
    if (!hidden()) { scene.render(); lap("post"); }
    else if (now > prepared) { scene.isReady(); prepared = performance.now() + 500; } // has the programs prepared meanwhile
    if (settling) {
      if (now > counted) {                                                 // the card has to answer for each program that isn't ready yet
        const fx = effects();
        listen(fx);
        for (const f of fx) if (!made.has(f) && f.isReady()) made.add(f);
        loading.shaders.want = fx.length;
        loading.shaders.have = fx.reduce((n, f) => n + (made.has(f) ? 1 : 0), 0);
        counted = performance.now() + 100;
      }
      const near = [note("streets around", world.around), note("houses around", houses.around), ready].every((x) => x);
      // cars and trees are waited for too, but not for ever: where the line is slow they come while one looks around
      if (near) {
        around ||= now;
        if (note("props around", props.settled && !!traffic.sim) || now - around > 8000) { open(); marks.start(); }
      }
      if (!picture && screen.open && !street && begun) { street = now; screen.step = "Drawing the first pictures"; }
      // the street is there: show it as soon as its programs are, and let the rest come while one looks around
      if (street && screen.open && note("picture's programs", post.ready) && note("sky", sky.ready) && (loading.shaders.have === loading.shaders.want || now - street > 9000) && note("small things around", items.around || now - street > 9000) && note("fronts", fronts.facade.loaded || now - street > 30000)) {
        if (note("ground", floor())) {
          // The card answers the first pictures late: it finishes a program when something is drawn with it for the first time, and up to two seconds went by with the
          // street in view and nothing moving. So the screen stays while we look round once, and until pictures come evenly.
          // It looks on when everything in that direction has its program and has been drawn: a billboard behind one's back was a frame of 80 ms at the first turn.
          if (!gaze) { aim = camera.yaw; limit = now + 9000; }
          if (gaze >= 8 || complete() || now > held) {
            held = now + 700;
            if (++gaze < 8) camera.yaw = aim + (Math.ceil((gaze % 7) / 2) * Math.PI) / 2;
          }
          even = gaze > 8 && note("everything in view", complete()) && gap < 90 ? even + 1 : 0;
          if (even >= 6 || (gaze > 8 && now > limit)) { screen.close(); window.__street ??= now; loaded("street", received() / 1e6); show(); }
        }
        else {
          screen.step = "Preparing the ground";
          if (now - street > 120000) { troubles.push("The ground isn't ready after two minutes. Please load the page again."); screen.close(); show(); }
        }
      }
    }
    work = performance.now() - now;
    if (!picture) { frameEnd(engine._gl as WebGL2RenderingContext); if (!screen.open) given(engine._gl as WebGL2RenderingContext); }
    if (++frames % 600 === 0) listen(effects());
    if (frames % 20 === 0) {
      const h = Math.floor(env.hours), m = Math.floor((env.hours % 1) * 60);
      const at = roads.nearest(camera.position.x, camera.position.z);
      $("place").textContent = at && at.dist < 25 ? at.edge.name : "";
      const s = [...times].sort((a, b) => a - b);
      $("clock").textContent = `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}  ·  ${Math.round(1000 / (s[s.length >> 1] || 1))} fps at ${engine.getRenderWidth()} × ${engine.getRenderHeight()}${sight.share < 1 ? ` from ${Math.round(engine.getRenderWidth() * sight.share)} × ${Math.round(engine.getRenderHeight() * sight.share)}` : ""}`;
      window.__stats = {
        fps: Math.round(engine.getFps()), msMedian: +(s[s.length >> 1] ?? 0).toFixed(1), ms95: +(s[Math.floor(s.length * 0.95)] ?? 0).toFixed(1),
        draws: (engine as unknown as { _drawCalls: { current: number } })._drawCalls.current, activeMeshes: scene.getActiveMeshes().length,
        tris: Math.round(scene.getActiveIndices() / 3), props: props.count, signals: signals.count, cars: traffic.sim?.cars.length ?? 0, carMs: +traffic.cost.toFixed(2), exposure: +post.exposure.toFixed(3), errors: world.pool.errors.length, card: fit.card, mb: +(received() / 1e6).toFixed(1),
      };
    }
  });
  addEventListener("resize", () => engine.resize());
  await settle();
  if (!picture && /[?&]bench\b/.test(location.search)) await (await import("./core/bench")).bench(window.__game as never, window.__goto);
}

start().catch((e: Error) => { console.error(e); troubles.push(String(e.stack ?? e)); screen.fail("Loading stopped with an error:"); });
