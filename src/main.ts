import "@babylonjs/core/Lights/Shadows/shadowGeneratorSceneComponent";
import "@babylonjs/core/Lights/Clustered/clusteredLightingSceneComponent";
import "@babylonjs/core/Materials/Textures/Loaders/ktxTextureLoader";
import "@babylonjs/core/Rendering/depthRendererSceneComponent";
import { Engine } from "@babylonjs/core/Engines/engine";
import { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { ShadowGenerator } from "@babylonjs/core/Lights/Shadows/shadowGenerator";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import { Color3, Color4 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Scene } from "@babylonjs/core/scene";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Env } from "./core/env";
import { X0, X1, Z0, Z1 } from "./core/extent";
import { Horizon, view as sight } from "./core/view";
import { Drive } from "./game/drive";
import { FlyCamera } from "./core/flyCamera";
import { installHaze } from "./core/haze";
import { back, startAgain, type Where } from "./core/again";
import { steadyPage, texture } from "./core/net";
import { paceUploads } from "./core/uploads";
import { loading, received, track, troubles } from "./core/progress";
import { fineDetail } from "./core/detail";
import { Pace, quality } from "./core/quality";
import { pace as reportPace, watchPrograms } from "./core/report";
import { LoadingScreen } from "./ui/loading";
import { Heights } from "./core/heights";
import { Post } from "./core/post";
import { Sky } from "./core/sky";
import { bindCascadesOnce, onlyShown, sortDraws } from "./core/drawOrder";
import { readyOnce, sameShader, shadowsReadyOnce } from "./core/readyOnce";
import { cullCascades } from "./core/shadowCull";
import { sunShadows } from "./core/sunShadow";
import { loadArray, loadSkyMap } from "./core/textures";
import { createFacadeMaterial } from "./buildings/material";
import { Houses } from "./buildings/houses";
import { loadBackdrop } from "./world/backdrop";
import { createGroundMaterial, GROUND_LAYERS } from "./world/groundMaterial";
import { Props } from "./world/props";
import { Roads } from "./world/roads";
import { Signals } from "./world/signals";
import { StreetLights } from "./world/streetLights";
import { createRoadWear } from "./world/roadWear";
import { Billboards } from "./world/billboards";
import { Landmarks } from "./world/landmarks";
import { Grass } from "./world/grass";
import { Items } from "./world/items";
import { Traffic } from "./world/traffic/traffic";
import { createWires } from "./world/wires";
import { createWater } from "./world/water";
import { TilePool } from "./world/tilePool";
import { World } from "./world/world";

declare global {
  interface Window {
    __ready: boolean;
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
  engine.useReverseDepthBuffer = engine.isNDCHalfZRange;
  const fit = quality(engine, new URLSearchParams(location.search)), share = Number(new URLSearchParams(location.search).get("share")), pace = new Pace(engine, !picture && !share && !location.search.includes("fixed"), picture ? 1e9 : fit.pixels, picture ? 1e9 : fit.scene, share);
  if (!picture) watchPrograms(engine, fit.card);
  fineDetail(engine._gl, pace.first);
  screen.step = "Reading the map";
  const scene = new Scene(engine);
  scene.clearColor = new Color4(0, 0, 0, 1);
  scene.skipPointerMovePicking = true;
  scene.autoClear = true;

  const env = new Env();
  env.blackTexture = RawTexture.CreateRGBATexture(new Uint8Array([0, 0, 0, 255]), 1, 1, scene, false, false);
  const sky = new Sky(scene, env);
  scene.environmentTexture = sky.environment;
  installHaze(scene, env, sky);

  const heights = await track("streets", Heights.load()), skyMap = track("streets", loadSkyMap(scene));
  sight.horizon = await track("streets", Horizon.load(heights));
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
  const sunMaps = sunShadows(shadows, [1, 1, 2, 4]);
  cullCascades(shadows);
  bindCascadesOnce(scene, shadows);
  sortDraws(scene);
  onlyShown(scene);
  if (!location.search.includes("noready")) { readyOnce(); shadowsReadyOnce(shadows); }
  sameShader(engine);

  screen.step = "Unpacking textures";
  const L = Array.from({ length: GROUND_LAYERS }, (_, n) => n), dir = "assets/ground/", texels = fit.tex;
  const [color, detail] = await Promise.all([
    loadArray(scene, "ground colour", texels, L.map((n) => `${dir}${n}_c.webp`), L.map((n) => `${dir}${n}_h.webp`), texels <= 1024),
    loadArray(scene, "ground detail", texels, L.map((n) => `${dir}${n}_d.webp`), undefined, texels <= 1024),
  ]);
  env.skyMap = await skyMap;
  const aerial = texture("data/aerial.jpg", scene);
  aerial.wrapU = aerial.wrapV = Texture.CLAMP_ADDRESSMODE;
  aerial.anisotropicFilteringLevel = 8;

  const road = texture(["data/roadmap.webp", "data/roadmap.png"], scene, { noMipmap: true, invertY: false, samplingMode: Texture.BILINEAR_SAMPLINGMODE });
  road.wrapU = road.wrapV = Texture.CLAMP_ADDRESSMODE;
  road.gammaSpace = false;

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

  screen.step = "Setting up the city";
  const world = new World(scene, heights, { ground, water, wear: createRoadWear(scene, sky), wires: createWires(scene, sky, env), rail }, shadows);
  const houses = new Houses(scene, world.pool, createFacadeMaterial(scene, env, sky), shadows, fit.pixels < 2e6 ? 0.6 : 1);
  const props = new Props(scene, env, shadows);
  props.heights = heights;
  const signals = new Signals(props);
  const lamps = new StreetLights(scene, env);
  await props.init().catch((e) => console.warn("no props", e));
  const marks = new Landmarks(scene, env, shadows);
  void marks.init().catch((e) => console.error("no landmarks", e));
  const roads = new Roads();
  const boards = new Billboards(scene, env, shadows);
  const items = new Items(scene, env, shadows);
  const grass = new Grass(scene, { color, detail, aerial, road }, sky.noise);
  await Promise.all([signals.init(), lamps.init(), boards.init().catch((e) => console.error("no billboards", e)), items.init(texels).catch((e) => console.error("no items", e)), track("streets", roads.init()), track("streets", loadBackdrop(scene, water))]);
  const lampMap = texture(["data/lampmap.webp", "data/lampmap.png"], scene, { onLoad: () => { env.lampMap = lampMap; } });
  lampMap.wrapU = lampMap.wrapV = Texture.CLAMP_ADDRESSMODE;
  const post = new Post(scene, camera, env, sky);
  pace.use(post);
  const traffic = new Traffic(scene, env, heights, signals, post.movers, shadows, lamps.container);
  if (!location.search.includes("notraffic")) await traffic.init().catch((e) => console.error("no traffic", e));

  const drive = new Drive(camera, heights, traffic, props);

  const q = new URLSearchParams(location.search);
  const view = (p: URLSearchParams) => {
    const n = (k: string, d: number) => (p.has(k) ? Number(p.get(k)) : d);
    const x = n("x", -1990), z = n("z", -1450);
    if (!p.has("drive") && drive.on) drive.toggle(); // first: it puts the eye beside the car
    camera.position.set(x, p.has("y") ? n("y", 0) : heights.walkAt(x, z) + n("h", 1.7), z);
    camera.yaw = (n("yaw", 50) * Math.PI) / 180;
    camera.pitch = (n("pitch", 4) * Math.PI) / 180;
    camera.fov = (n("fov", 55) * Math.PI) / 180;
    env.hours = n("t", env.hours);
    env.fog = n("fog", env.fog);
    env.wetness = n("wet", env.wetness);
    env.paused = p.has("t") || p.has("pause");
    if (p.has("drive") && !drive.on) drive.toggle();
    if (p.get("hud") === "0") for (const id of ["hud", "help", "credit", "speed"]) $(id).style.display = "none";
  };
  view(q);
  const then = back();
  if (then) {
    camera.position.set(then.x, then.y, then.z);
    camera.yaw = then.yaw; camera.pitch = then.pitch;
    env.hours = then.hours; env.paused = then.paused;
    if (then.drive !== drive.on) drive.toggle();
  }
  here = () => ({ x: camera.position.x, y: camera.position.y, z: camera.position.z, yaw: camera.yaw, pitch: camera.pitch, hours: env.hours, paused: env.paused, drive: drive.on });

  let frames = 0, settling = true, street = 0;
  /** Can the ground be drawn? It needs two pictures of the whole map and the largest program of all. */
  const floor = () => {
    const m = scene.meshes.find((m) => m.material === ground && m.isEnabled() && m.subMeshes?.length);
    return !!m && ground.isReadyForSubMesh(m, m.subMeshes[0], false);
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
  const there = () => world.settled && houses.settled && props.settled && boards.settled && items.settled && grass.settled;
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
  window.__game = { sight, scene, engine, env, sky, world, camera, heights, post, shadows, sun, props, signals, lamps, roads, boards, items, grass, traffic, drive, houses };

  addEventListener("keydown", (e) => {
    if (e.code === "KeyG") camera.walking = !camera.walking;
    if (e.code === "KeyP") env.paused = !env.paused;
    if (e.code === "BracketRight") env.hours = (env.hours + 0.5) % 24;
    if (e.code === "BracketLeft") env.hours = (env.hours + 23.5) % 24;
  });
  $("help").textContent = "drag, arrow keys or click to look · WASD move · E/Q up, down · Shift fast · G walk · F drive (Space handbrake, C camera) · [ ] time · P pause time";

  let last = performance.now(), work = 0;
  const was = camera.position.clone();
  engine.runRenderLoop(() => {
    const now = performance.now(), dt = Math.min(0.1, (now - last) / 1000);
    times.push(now - last);
    if (times.length > 120) times.shift();
    // before anything is drawn: a canvas that changes its size is empty until the next picture
    pace.frame(now - last, work, !settling);
    if (!picture) reportPace(now - last, work, !screen.open, sight.speed, engine, () => ({ tris: Math.round(scene.getActiveIndices() / 3), night: +env.night.toFixed(2), cars: traffic.sim?.cars.length ?? 0 }));
    last = now;
    if (!drive.on) camera.step(dt);
    drive.step(dt);
    const p = camera.position, step = Math.hypot(p.x - was.x, p.y - was.y, p.z - was.z) / Math.max(dt, 1e-3);
    sight.speed = step > 400 ? 0 : sight.speed + (step - sight.speed) * Math.min(1, dt * 6);
    was.copyFrom(p);
    TilePool.hand(screen.open ? 400 : 5, screen.open ? 60 : 3);
    env.update(dt);
    sky.update(dt);
    sun.direction.copyFrom(sky.lightDir).scaleInPlace(-1);
    sun.diffuse.copyFrom(sky.lightColor);
    sun.specular.copyFrom(sky.lightColor);
    world.update(camera.position.x, camera.position.y, camera.position.z);
    houses.update(camera.position.x, camera.position.y, camera.position.z);
    signals.update(dt);
    props.update(camera.position.x, camera.position.y, camera.position.z, camera.yaw, camera.fov);
    const speed = drive.on ? `${Math.round(Math.abs(drive.car.u) * 2.237)} mph · ${drive.car.u < -0.3 ? "R" : drive.car.gear}` : "";
    if ($("speed").textContent !== speed) $("speed").textContent = speed;
    traffic.update(dt, camera.position.x, camera.position.z, camera.yaw, camera.fov, engine.getRenderWidth() / engine.getRenderHeight());
    lamps.update(camera.position.x, camera.position.z);
    boards.update(camera.position.x, camera.position.z);
    marks.update(camera.position.x, camera.position.y, camera.position.z);
    items.update(camera.position.x, camera.position.y, camera.position.z, heights.at(camera.position.x, camera.position.z));
    grass.update(camera.position.x, camera.position.y, camera.position.z, heights.at(camera.position.x, camera.position.z));
    post.update(dt);
    sunMaps.frame();
    if (hidden()) { if (frames % 12 === 0) scene.isReady(); } // has the programs prepared meanwhile
    else scene.render();
    if (settling) {
      const fx = effects();
      listen(fx);
      loading.shaders.want = fx.length;
      loading.shaders.have = fx.filter((f) => f.isReady()).length;
      if (!picture && screen.open && !street && (world.around && houses.around)) { street = now; screen.step = "Drawing the first pictures"; }
      // the street is there: show it as soon as its programs are, and let the rest come while one looks around
      if (street && screen.open && post.ready && sky.ready && (loading.shaders.have === fx.length || now - street > 9000)) {
        if (floor()) screen.close();
        else {
          screen.step = "Preparing the ground";
          if (now - street > 120000) { troubles.push("The ground isn't ready after two minutes. Please load the page again."); screen.close(); }
        }
      }
    }
    work = performance.now() - now;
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
}

start().catch((e: Error) => { console.error(e); troubles.push(String(e.stack ?? e)); screen.fail("Loading stopped with an error:"); });
