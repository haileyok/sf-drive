/**
 * Test page for the buildings: the real sky, ground and streaming, no traffic, props or people.
 * small: only what is next to the camera, for software rendering; near=<metres> how far fronts have their joinery (0: none).
 * facades.html?x=&z=&h=1.7&yaw=&pitch=&fov=&t=<hour>&lod=<force 0|1|2>&glow=&debug=n|a|r&noshadow&nopost&bench
 */
import { RawTexture3D } from "@babylonjs/core/Materials/Textures/rawTexture3D";
import { Constants } from "@babylonjs/core/Engines/constants";
import "@babylonjs/core/Lights/Shadows/shadowGeneratorSceneComponent";
import "@babylonjs/core/Rendering/depthRendererSceneComponent";
import "@babylonjs/core/Engines/Extensions/engine.query";
import { EngineInstrumentation } from "@babylonjs/core/Instrumentation/engineInstrumentation";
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
import { Env } from "../../core/env";
import { FlyCamera } from "../../core/flyCamera";
import { installHaze } from "../../core/haze";
import { Heights } from "../../core/heights";
import { Post } from "../../core/post";
import { Sky } from "../../core/sky";
import { loadArray, loadSkyMap } from "../../core/textures";
import { createGroundMaterial, GROUND_LAYERS } from "../../world/groundMaterial";
import { TilePool } from "../../world/tilePool";
import { World } from "../../world/world";
import { createFacadeMaterial } from "../material";
import { Houses } from "../houses";
import { onlyShown } from "../../core/drawOrder";
import { cullCascades } from "../../core/shadowCull";

const canvas = document.getElementById("c") as HTMLCanvasElement;
const params = new URLSearchParams(location.search);

async function start() {
  const engine = new Engine(canvas, false, { useNDCHalfZRange: true, stencil: false, powerPreference: "high-performance", audioEngine: false } as never, true);
  if (/[?&]noubo\b/.test(location.search)) engine.disableUniformBuffers = true;                // as on a Mac
  engine.useReverseDepthBuffer = engine.isNDCHalfZRange;
  const scene = new Scene(engine);
  scene.clearColor = new Color4(0, 0, 0, 1);
  const env = new Env();
  env.blackTexture = RawTexture.CreateRGBATexture(new Uint8Array([0, 0, 0, 255]), 1, 1, scene, false, false);
  env.blackBlock = new RawTexture3D(new Uint8Array(4), 1, 1, 1, Constants.TEXTUREFORMAT_RGBA, scene, false, false);
  const sky = new Sky(scene, env);
  scene.environmentTexture = sky.environment;
  installHaze(scene, env, sky);
  const heights = await Heights.load();
  const camera = new FlyCamera(scene, canvas, (x, z) => heights.walkAt(x, z));
  const sun = new DirectionalLight("sun", new Vector3(0, -1, 0), scene);
  sun.shadowMinZ = -600;
  sun.shadowMaxZ = 1500;
  let shadows: CascadedShadowGenerator | null = null;
  if (!params.has("noshadow")) {
    shadows = new CascadedShadowGenerator(2048, sun, false, camera);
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
    cullCascades(shadows);
  }
  onlyShown(scene);
  const L = Array.from({ length: GROUND_LAYERS }, (_, n) => n), dir = "assets/ground/";
  const [color, detail] = await Promise.all([
    loadArray(scene, "ground colour", 1024, L.map((n) => `${dir}${n}_c.webp`), L.map((n) => `${dir}${n}_h.webp`)),
    loadArray(scene, "ground detail", 1024, L.map((n) => `${dir}${n}_d.webp`)),
  ]);
  env.skyMap = await loadSkyMap(scene);
  const aerial = new Texture("data/aerial.jpg", scene, false, true, Texture.TRILINEAR_SAMPLINGMODE);
  aerial.wrapU = aerial.wrapV = Texture.CLAMP_ADDRESSMODE;
  // env.lampBent stays off here: with a map of the newer kind the pools of light look flatter on this page than in the game
  const lampMap = new Texture("data/lampmap.png", scene, false, true, Texture.TRILINEAR_SAMPLINGMODE, () => (env.lampMap = lampMap), () => console.log("no lamp map"));
  const water = new PBRMaterial("water", scene);
  water.albedoColor = new Color3(0.012, 0.03, 0.035);
  water.roughness = 0.12;
  water.metallic = 0;
  const paintM = (r: number, g: number, b: number) => { const m = new PBRMaterial("paint", scene); m.albedoColor = new Color3(r, g, b); m.roughness = 0.7; m.metallic = 0; m.zOffset = -2; return m; };
  const paint = { paint_white: paintM(0.62, 0.62, 0.6), paint_yellow: paintM(0.62, 0.4, 0.07), paint_red: paintM(0.29, 0.075, 0.06), paint_green: paintM(0.1, 0.3, 0.13), rail: paintM(0.3, 0.29, 0.27) };
  const ground = createGroundMaterial(scene, env, sky, { color, detail, aerial, road: aerial });
  const facade = createFacadeMaterial(scene, env, sky);
  const next = () => new Promise<void>((r) => requestAnimationFrame(() => r()));
  void facade.facade.later(next);
  let mirrors = false;
  void facade.facade.mirrors(scene).catch((e) => console.warn("no skyline map", e)).then(() => { mirrors = true; });
  const world = new World(scene, heights, { ground, water, wear: water, wires: null, rail: paint.rail }, shadows);
  const houses = new Houses(scene, world.pool, facade, shadows);
  if (params.has("small")) { world.nearRadius = world.groundRadius = 25; world.midRadius = -1; world.wearRadius = -1; }
  const post = params.has("nopost") ? null : new Post(scene, camera, env, sky);
  if (!post) {
    // without the light meter: a fixed exposure and a film curve
    const c = scene.imageProcessingConfiguration;
    c.toneMappingEnabled = true; c.toneMappingType = 1; c.exposure = Number(params.get("ev") ?? 0.35); c.contrast = 1.1;
  }
  const probe = new EngineInstrumentation(engine);
  probe.captureGPUFrameTime = params.has("bench");

  const view = (p: URLSearchParams) => {
    const n = (k: string, d: number) => (p.has(k) ? Number(p.get(k)) : d);
    const x = n("x", -1570), z = n("z", -180);
    camera.position.set(x, p.has("y") ? n("y", 0) : heights.walkAt(x, z) + n("h", 1.7), z);
    camera.yaw = (n("yaw", 90) * Math.PI) / 180;
    camera.pitch = (n("pitch", 0) * Math.PI) / 180;
    camera.fov = (n("fov", 55) * Math.PI) / 180;
    env.hours = n("t", 10);
    env.fog = n("fog", 0.1);
    env.wetness = n("wet", 0);
    env.paused = !p.has("run");
    facade.facade.glow = n("glow", 1);
    const lod = p.get("lod");
    Object.assign(houses.reach, params.has("small") ? { own: 40, one: 150, two: 300 } : { own: 120, one: 500, two: 1400 }, lod === "0" ? { own: 480 } : lod === "1" ? { own: -1, one: 1400 } : lod === "2" ? { own: -1, one: -1 } : lod === "3" ? { own: -1, one: -1, two: -1 } : {});
    if (params.has("small")) houses.limit = 600;
    if (!post) scene.imageProcessingConfiguration.exposure = n("ev", 0.35);
    houses.reach.fine = n("near", 27) || -1;
  };
  view(params);
  const settle = async () => {
    window.__ready = false;
    for (let ok = 0; ok < 12; ) {
      await new Promise((r) => requestAnimationFrame(r));
      ok = world.settled && houses.settled && sky.ready && facade.facade.loaded && mirrors && scene.isReady() ? ok + 1 : 0;
    }
    window.__ready = true;
  };
  window.__goto = async (s) => {
    view(new URLSearchParams(s));
    world.update(camera.position.x, camera.position.y, camera.position.z);
    env.update(0); sky.update(0); post?.update(0);
    await settle();
  };
  window.__game = { scene, engine, env, sky, world, camera, heights, post, shadows, sun, facade, houses };
  const times: number[] = [];
  let last = performance.now(), frames = 0;
  engine.runRenderLoop(() => {
    const now = performance.now(), dt = Math.min(0.1, (now - last) / 1000);
    times.push(now - last);
    TilePool.hand(400, 60);
    if (times.length > 120) times.shift();
    last = now;
    camera.step(dt);
    env.update(dt);
    sky.update(dt);
    sun.direction.copyFrom(sky.lightDir).scaleInPlace(-1);
    sun.diffuse.copyFrom(sky.lightColor);
    sun.specular.copyFrom(sky.lightColor);
    world.update(camera.position.x, camera.position.y, camera.position.z);
    houses.update(camera.position.x, camera.position.y, camera.position.z);
    post?.update(dt);
    scene.render();
    if (++frames % 10 === 0) {
      const s = [...times].sort((a, b) => a - b);
      window.__stats = {
        ms: +(s[s.length >> 1] ?? 0).toFixed(1), gpu: probe.captureGPUFrameTime ? +(probe.gpuFrameTimeCounter.lastSecAverage / 1e6).toFixed(2) : undefined,
        draws: (engine as unknown as { _drawCalls: { current: number } })._drawCalls.current, tris: Math.round(scene.getActiveIndices() / 3), exposure: post && +post.exposure.toFixed(3), errors: world.pool.errors.length, near: houses.count, houses: houses.stats,
      };
    }
  });
  addEventListener("resize", () => engine.resize());
  await settle();
}
void start();
