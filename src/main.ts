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
import { Env } from "./core/env";
import { FlyCamera } from "./core/flyCamera";
import { installHaze } from "./core/haze";
import { Heights } from "./core/heights";
import { Post } from "./core/post";
import { Sky } from "./core/sky";
import { bindCascadesOnce, sortDraws } from "./core/drawOrder";
import { cullCascades } from "./core/shadowCull";
import { loadArray, loadSkyMap } from "./core/textures";
import { createFacadeMaterial } from "./buildings/material";
import { loadBackdrop } from "./world/backdrop";
import { createGroundMaterial, GROUND_LAYERS } from "./world/groundMaterial";
import { Props } from "./world/props";
import { Roads } from "./world/roads";
import { Signals } from "./world/signals";
import { StreetLights } from "./world/streetLights";
import { createRoadWear } from "./world/roadWear";
import { Billboards } from "./world/billboards";
import { Grass } from "./world/grass";
import { Items } from "./world/items";
import { createWires } from "./world/wires";
import { createWater } from "./world/water";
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

async function start() {
  const engine = new Engine(canvas, false, { useNDCHalfZRange: true, stencil: false, powerPreference: "high-performance", audioEngine: false } as never, true);
  engine.useReverseDepthBuffer = engine.isNDCHalfZRange;
  const scene = new Scene(engine);
  scene.clearColor = new Color4(0, 0, 0, 1);
  scene.skipPointerMovePicking = true;
  scene.autoClear = true;

  const env = new Env();
  env.blackTexture = RawTexture.CreateRGBATexture(new Uint8Array([0, 0, 0, 255]), 1, 1, scene, false, false);
  const sky = new Sky(scene, env);
  scene.environmentTexture = sky.environment;
  installHaze(scene, env, sky);

  const heights = await Heights.load();
  const camera = new FlyCamera(scene, canvas, (x, z) => heights.walkAt(x, z));

  const sun = new DirectionalLight("sun", new Vector3(0, -1, 0), scene);
  sun.intensity = 1;
  sun.shadowMinZ = -600;
  sun.shadowMaxZ = 1500;
  const shadows = new CascadedShadowGenerator(2048, sun, false, camera);
  shadows.numCascades = 4;
  shadows.lambda = 0.88;
  shadows.shadowMaxZ = 1400;
  shadows.cascadeBlendPercentage = 0.08;
  shadows.stabilizeCascades = true;
  shadows.depthClamp = true;
  shadows.filter = ShadowGenerator.FILTER_PCF;
  shadows.filteringQuality = ShadowGenerator.QUALITY_MEDIUM;
  shadows.bias = 0.0012;
  shadows.normalBias = 0.02;
  shadows.transparencyShadow = true;
  cullCascades(shadows);
  bindCascadesOnce(scene, shadows);
  sortDraws(scene);

  const L = Array.from({ length: GROUND_LAYERS }, (_, n) => n), dir = "assets/ground/";
  const texels = Number(new URLSearchParams(location.search).get("tex") ?? 2048); // ?tex=1024 for small graphics cards
  const [color, detail] = await Promise.all([
    loadArray(scene, "ground colour", texels, L.map((n) => `${dir}${n}_c.webp`), L.map((n) => `${dir}${n}_h.webp`)),
    loadArray(scene, "ground detail", texels, L.map((n) => `${dir}${n}_d.webp`)),
  ]);
  env.skyMap = await loadSkyMap(scene, heights);
  const aerial = new Texture("data/aerial.jpg", scene, false, true, Texture.TRILINEAR_SAMPLINGMODE);
  aerial.wrapU = aerial.wrapV = Texture.CLAMP_ADDRESSMODE;
  aerial.anisotropicFilteringLevel = 8;

  const road = new Texture("data/roadmap.png", scene, true, false, Texture.BILINEAR_SAMPLINGMODE);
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

  const world = new World(scene, heights, { ground, water, wear: createRoadWear(scene, sky), wires: createWires(scene, sky, env), facade: createFacadeMaterial(scene, env, sky), rail }, shadows);
  const props = new Props(scene, env, shadows);
  const signals = new Signals(props);
  const lamps = new StreetLights(scene, env);
  await props.init().catch((e) => console.warn("no props", e));
  const roads = new Roads();
  const boards = new Billboards(scene, env, shadows);
  const items = new Items(scene, env, shadows);
  const grass = new Grass(scene, { color, detail, aerial, road }, sky.noise);
  await Promise.all([signals.init(), lamps.init(), boards.init().catch((e) => console.error("no billboards", e)), items.init(texels).catch((e) => console.error("no items", e)), roads.init(), loadBackdrop(scene, water)]);
  const lampMap = new Texture("data/lampmap.png", scene, false, true, Texture.TRILINEAR_SAMPLINGMODE, () => (env.lampMap = lampMap), () => console.warn("no lamp map"));
  lampMap.wrapU = lampMap.wrapV = Texture.CLAMP_ADDRESSMODE;
  const post = new Post(scene, camera, env, sky);

  const q = new URLSearchParams(location.search);
  const view = (p: URLSearchParams) => {
    const n = (k: string, d: number) => (p.has(k) ? Number(p.get(k)) : d);
    const x = n("x", -1990), z = n("z", -1450);
    camera.position.set(x, p.has("y") ? n("y", 0) : heights.walkAt(x, z) + n("h", 1.7), z);
    camera.yaw = (n("yaw", 50) * Math.PI) / 180;
    camera.pitch = (n("pitch", 4) * Math.PI) / 180;
    camera.fov = (n("fov", 55) * Math.PI) / 180;
    env.hours = n("t", env.hours);
    env.fog = n("fog", env.fog);
    env.wetness = n("wet", env.wetness);
    env.paused = p.has("t") || p.has("pause");
    if (p.get("hud") === "0") for (const id of ["hud", "help", "credit"]) $(id).style.display = "none";
  };
  view(q);

  let frames = 0;
  const times: number[] = [];
  const settle = async () => {
    window.__ready = false;
    const frame = () => new Promise((r) => requestAnimationFrame(r));
    let ok = 0;
    while (ok < 12) {
      await frame();
      ok = world.settled && props.settled && boards.settled && items.settled && grass.settled && sky.ready && scene.isReady() && post.ready ? ok + 1 : 0;
    }
    // let the light meter see the finished picture, then jump to its exposure
    const seen = post.meter.readings;
    for (let i = 0; i < 90 && post.meter.readings < seen + 2; i++) await frame();
    post.update(0);
    for (let i = 0; i < 40; i++) await frame(); // enough for the averaged frames to settle
    $("load").style.opacity = "0";
    $("load").style.pointerEvents = "none"; // or it would swallow every click and drag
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
  window.__game = { scene, engine, env, sky, world, camera, heights, post, shadows, sun, props, signals, lamps, roads, boards, items, grass };

  addEventListener("keydown", (e) => {
    if (e.code === "KeyG") camera.walking = !camera.walking;
    if (e.code === "KeyP") env.paused = !env.paused;
    if (e.code === "BracketRight") env.hours = (env.hours + 0.5) % 24;
    if (e.code === "BracketLeft") env.hours = (env.hours + 23.5) % 24;
  });
  $("help").textContent = "drag, arrow keys or click to look · WASD move · E/Q up, down · Shift fast · G walk · [ ] time · P pause time";

  let last = performance.now();
  engine.runRenderLoop(() => {
    const now = performance.now(), dt = Math.min(0.1, (now - last) / 1000);
    times.push(now - last);
    if (times.length > 120) times.shift();
    last = now;
    camera.step(dt);
    env.update(dt);
    sky.update(dt);
    sun.direction.copyFrom(sky.lightDir).scaleInPlace(-1);
    sun.diffuse.copyFrom(sky.lightColor);
    sun.specular.copyFrom(sky.lightColor);
    world.update(camera.position.x, camera.position.y, camera.position.z);
    signals.update(dt);
    props.update(camera.position.x, camera.position.y, camera.position.z, camera.yaw, camera.fov);
    lamps.update(camera.position.x, camera.position.z);
    boards.update(camera.position.x, camera.position.z);
    items.update(camera.position.x, camera.position.y, camera.position.z, heights.at(camera.position.x, camera.position.z));
    grass.update(camera.position.x, camera.position.y, camera.position.z, heights.at(camera.position.x, camera.position.z));
    post.update(dt);
    scene.render();
    if (++frames % 20 === 0) {
      const h = Math.floor(env.hours), m = Math.floor((env.hours % 1) * 60);
      const at = roads.nearest(camera.position.x, camera.position.z);
      $("place").textContent = at && at.dist < 25 ? at.edge.name : "";
      $("clock").textContent = `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
      const s = [...times].sort((a, b) => a - b);
      window.__stats = {
        fps: Math.round(engine.getFps()), msMedian: +(s[s.length >> 1] ?? 0).toFixed(1), ms95: +(s[Math.floor(s.length * 0.95)] ?? 0).toFixed(1),
        draws: (engine as unknown as { _drawCalls: { current: number } })._drawCalls.current, activeMeshes: scene.getActiveMeshes().length,
        tris: Math.round(scene.getActiveIndices() / 3), props: props.count, signals: signals.count, exposure: +post.exposure.toFixed(3), errors: world.pool.errors.length,
      };
    }
  });
  addEventListener("resize", () => engine.resize());
  await settle();
}

void start();
