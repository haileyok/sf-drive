// The player by herself, under the game's own sky, sun, haze and picture: player.html?t=16&az=0&el=8&dist=3.5&ty=0.95&fov=35
//   az: 0 = from the front, 180 = from behind; t: hour; frames=n: ready after n pictures; lamp: a street lamp at night
import { RawTexture3D } from "@babylonjs/core/Materials/Textures/rawTexture3D";
import { Constants } from "@babylonjs/core/Engines/constants";
import "@babylonjs/core/Lights/Shadows/shadowGeneratorSceneComponent";
import { BoundingInfo } from "@babylonjs/core/Culling/boundingInfo";
import { Engine } from "@babylonjs/core/Engines/engine";
import { FreeCamera } from "@babylonjs/core/Cameras/freeCamera";
import { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import { PointLight } from "@babylonjs/core/Lights/pointLight";
import { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import { ShadowGenerator } from "@babylonjs/core/Lights/Shadows/shadowGenerator";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture";
import { Color3, Color4 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { CreateGround } from "@babylonjs/core/Meshes/Builders/groundBuilder";
import { CreateBox } from "@babylonjs/core/Meshes/Builders/boxBuilder";
import { Scene } from "@babylonjs/core/scene";
import { Env } from "../core/env";
import { installHaze } from "../core/haze";
import { texture } from "../core/net";
import { Post } from "../core/post";
import { Sky } from "../core/sky";
import { cullCascades } from "../core/shadowCull";
import { sunShadows } from "../core/sunShadow";
import { Figure } from "./figure";
import { Moves } from "./moves";
import { LampShade } from "./lampShade";
import { Seat } from "./seat";
import { Hem, Tail } from "./strands";
import { Walker, JOG, RUN, WALK } from "./walker";

const w = window as unknown as Record<string, unknown>;
let q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);
const canvas = document.getElementById("c") as HTMLCanvasElement;
await new Promise((r) => setTimeout(r, navigator.webdriver ? 900 : 0));
const engine = new Engine(canvas, false, { useNDCHalfZRange: true, stencil: false, audioEngine: false } as never, true);
if (q.has("noubo")) engine.disableUniformBuffers = true;
engine.useReverseDepthBuffer = engine.isNDCHalfZRange;
const scene = new Scene(engine);
scene.clearColor = new Color4(0, 0, 0, 1);
const env = new Env();
env.hours = num("t", 16); env.paused = true;
env.blackTexture = RawTexture.CreateRGBATexture(new Uint8Array([0, 0, 0, 255]), 1, 1, scene, false, false);
env.blackBlock = new RawTexture3D(new Uint8Array(4), 1, 1, 1, Constants.TEXTUREFORMAT_RGBA, scene, false, false);
const sky = new Sky(scene, env, await Sky.tables());
scene.environmentTexture = sky.environment;
installHaze(scene, env, sky);
const camera = new FreeCamera("camera", new Vector3(0, 1.6, -4), scene);
camera.minZ = 0.1; camera.maxZ = 60000;
const sun = new DirectionalLight("sun", new Vector3(0, -1, 0), scene);
sun.shadowMinZ = -600; sun.shadowMaxZ = 1500;
const shadows = new CascadedShadowGenerator(num("shadow", 2048), sun, false, camera);
shadows.numCascades = 4; shadows.lambda = 0.95; shadows.shadowMaxZ = 1400; shadows.cascadeBlendPercentage = 0.12; shadows.stabilizeCascades = true; shadows.depthClamp = true;
shadows.freezeShadowCastersBoundingInfo = true;
shadows.shadowCastersBoundingInfo = new BoundingInfo(new Vector3(-2000, -60, -2000), new Vector3(2000, 560, 2000));
shadows.filter = ShadowGenerator.FILTER_PCF; shadows.filteringQuality = ShadowGenerator.QUALITY_MEDIUM;
cullCascades(shadows);
const maps = sunShadows(shadows, [1, 1, 2, 4]);

const flat = (name: string, c: Color3, rough: number) => { const m = new PBRMaterial(name, scene); m.albedoColor = c; m.roughness = rough; m.metallic = 0; return m; };
const ground = CreateGround("ground", { width: 60, height: 60 }, scene), gm = flat("walk", Color3.White(), 0.9), slabs = texture("assets/ground/3_c.webp", scene);
slabs.uScale = slabs.vScale = 20; slabs.anisotropicFilteringLevel = 8;
gm.albedoTexture = slabs; ground.material = gm; ground.receiveShadows = true;
const wall = CreateBox("wall", { width: 14, height: 9, depth: 1 }, scene); wall.position.set(-5, 4.5, 9); wall.rotation.y = 0.5; wall.material = flat("wall", new Color3(0.42, 0.36, 0.28), 0.9); wall.receiveShadows = true; shadows.addShadowCaster(wall);
const lamp = new PointLight("lamp", new Vector3(1.6, 5.2, -1.4), scene); lamp.diffuse = new Color3(1, 0.62, 0.32); lamp.intensity = 0;

const post = new Post(scene, camera, env, sky);
post.warm = num("warm", 24);
const her = await Figure.load(scene, "/assets/player/", "girl", post.movers); await her.finer();
her.casts(shadows);
const slope = () => num("slope", 0), stairs = () => num("stairs", 0);
// a street of any steepness, or steps of 16 cm, along +z
const land = {
  level: (_x: number, z: number) => (stairs() ? Math.max(0, Math.floor((z - 2) / 0.32 + 1)) * 0.16 * stairs() : z * slope()),
  slope: (_x: number, _z: number, out: Float32Array) => { out[0] = 0; out[1] = stairs() ? 0 : slope(); },
};
const walker = new Walker(her.rig, await Moves.load("/assets/player/moves.bin"), land), tail = new Tail(her.rig, ["tail2", "tail3", "tail4"], [0, 1.3, -0.105], [0.42, 0.2, 0.12]), hem = new Hem(her.rig), under = new LampShade(scene, her.rig, env, { pool: [lamp] }, land.level);
her.looks.lamp = under.lamp;
w.__game = { scene, engine, env, sky, camera, post, shadows, her, sun, walker, tail, hem };
const treads: ReturnType<typeof CreateBox>[] = [];
/** go=w3,j2,s1,l1 …: walk 3 s, jog 2 s, run, stand s, turn to the left l or right r while walking, h3 = a push of 3 m/s to the right; the last moment is shown */
const play = (script: string) => {
  walker.reset(0, 0, 0); tail.reset(); hem.reset();
  let way = 0;
  const T = 1 / 60;
  for (const part of script.split(",")) {
    const n = Math.round(Number(part.slice(1)) / T), k = part[0], pace = k === "j" ? JOG : k === "n" ? RUN : WALK;
    if (k === "h") { walker.shove(Number(part.slice(1)), 0.6); continue; }
    if (k === "a") { way += (Number(part.slice(1)) * Math.PI) / 180; continue; }
    for (let i = 0; i < n; i++) {
      if (k === "l") way -= T * 1.2; if (k === "r") way += T * 1.2;
      const g = k === "s" ? 0 : 1;
      walker.step(T, Math.sin(way) * g, Math.cos(way) * g, pace);
      her.put(walker.x, walker.y, walker.z, walker.yaw);
      tail.step(T, her.world);
      hem.step(T, her.world);
    }
  }
  her.looks.blink = Math.max(her.looks.blink, walker.blink);
};

const view = () => {
  env.hours = num("t", 16);
  her.looks.blink = num("blink", 0); her.looks.smile = num("smile", 0);
  her.put(0, 0, 0, (num("yaw", 0) * Math.PI) / 180);
  if (q.get("pose") === "rest") {
    const r = her.rig, z = (n: string, deg: number) => { const i = r.index(n) * 4, a = (deg * Math.PI) / 360; r.q.set([0, 0, Math.sin(a), Math.cos(a)], i); };
    for (const [s, k] of [["L", 1], ["R", -1]] as const) { z("uarm" + s, 9 * k); for (const f of ["index", "middle", "ring", "pinky"]) { z(f + "1" + s, 16 * k); z(f + "2" + s, 26 * k); } }
    r.grip(); r.solve();
  }
  if (q.has("seat")) { const s = new Seat(her.rig); for (let i = 0; i < 60; i++) s.pose(num("seat", 0), 5, 1 / 60); her.hang(s.place(new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]))); }
  if (q.has("go")) play(q.get("go")!);
  const on = q.has("go");
  ground.rotation.x = -Math.atan(slope());
  if (stairs() && !treads.length) for (let i = 0; i < 12; i++) { const b = CreateBox("tread", { width: 3, height: 0.16, depth: 0.32 * (12 - i) }, scene); b.position.set(0, 0.08 + 0.16 * i, 2 + 0.32 * i + 0.16 * (12 - i)); b.material = wall.material; b.receiveShadows = true; shadows.addShadowCaster(b); treads.push(b); }
  for (const b of treads) b.setEnabled(stairs() > 0);
  wall.setEnabled(!on);
  her.finish();
  under.update(on ? walker.x : 0, on ? walker.y : 0, on ? walker.z : 0, her.world, true);
  const a = (num("az", 180) * Math.PI) / 180 + (on ? walker.yaw : 0), e = (num("el", 8) * Math.PI) / 180, d = num("dist", 3.5), ty = num("ty", 0.95), to = new Vector3(num("tx", 0) + (on ? walker.x : 0), ty + (on ? walker.y : 0), num("tz", 0) + (on ? walker.z : 0));
  camera.fov = (num("fov", 40) * Math.PI) / 180;
  camera.position.set(to.x + Math.sin(a) * Math.cos(e) * d, to.y + Math.sin(e) * d, to.z + Math.cos(a) * Math.cos(e) * d);
  camera.setTarget(to);
  her.level(num("form", -1) >= 0 ? [1, 5, 20][num("form", 0)] : d);
};
let drawn = 0;
w.__goto = async (s: string) => { q = new URLSearchParams(s); w.__ready = false; view(); env.update(0); sky.refresh(); sky.update(0); post.update(0); post.reset(); drawn = 0; };
view();
engine.runRenderLoop(() => {
  env.update(0); sky.update(0.016);
  sun.direction.copyFrom(sky.lightDir).scaleInPlace(-1);
  sun.diffuse.copyFrom(sky.lightColor); sun.specular.copyFrom(sky.lightColor);
  lamp.intensity = env.night * num("lamp", 3);
  post.update(drawn < 30 ? 0 : 0.016);
  maps.frame();
  scene.render();
  if (scene.isReady() && sky.ready && post.ready) drawn++;
  if (drawn > num("frames", 40)) w.__ready = true;
});
addEventListener("resize", () => engine.resize());
