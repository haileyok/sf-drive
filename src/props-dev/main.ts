// Turntable for props: props.html?kinds=hydrant,meter.v0&lod=0&az=30&el=10&dist=6&night=0&gap=2&base=props
// Trees: lods=0,1,2 (every LOD of each kind side by side), wind=0.15, noplug (without the tree plugin), rows=4 (repeat into depth), step=12,
// matte (magenta background, no ground; for measuring)
import { Engine } from "@babylonjs/core/Engines/engine";
import { Scene } from "@babylonjs/core/scene";
import { ArcRotateCamera } from "@babylonjs/core/Cameras/arcRotateCamera";
import { Vector3, Matrix, Quaternion, Color3, Color4 } from "@babylonjs/core/Maths/math";
import { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import { CascadedShadowGenerator } from "@babylonjs/core/Lights/Shadows/cascadedShadowGenerator";
import "@babylonjs/core/Lights/Shadows/shadowGeneratorSceneComponent";
import { HDRCubeTexture } from "@babylonjs/core/Materials/Textures/hdrCubeTexture";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { ImageProcessingConfiguration } from "@babylonjs/core/Materials/imageProcessingConfiguration";
import { CreateGround } from "@babylonjs/core/Meshes/Builders/groundBuilder";
import "@babylonjs/core/Meshes/thinInstanceMesh";
import "@babylonjs/core/Helpers/sceneHelpers";
import type { Mesh } from "@babylonjs/core/Meshes/mesh";
import { loadManifest, loadProps } from "./loader";
import { setupTree, wind } from "./trees";

const w = window as unknown as Record<string, unknown>;
const q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);
const canvas = document.getElementById("c") as HTMLCanvasElement;
// Headless Chromium drops WebGL contexts made in its first half second, while its Vulkan surface falls back.
await new Promise((r) => setTimeout(r, navigator.webdriver ? 900 : 0));
const engine = new Engine(canvas, true, { preserveDrawingBuffer: true });
const scene = new Scene(engine);
const night = num("night", 0);
scene.clearColor = new Color4(0.5, 0.6, 0.7, 1);
scene.imageProcessingConfiguration.toneMappingEnabled = true;
scene.imageProcessingConfiguration.toneMappingType = ImageProcessingConfiguration.TONEMAPPING_ACES;
scene.imageProcessingConfiguration.exposure = num("exp", 1);
const camera = new ArcRotateCamera("cam", 0, 0, 10, Vector3.Zero(), scene);
camera.minZ = num("near", 0.05);
camera.maxZ = 5000;
camera.fov = (num("fov", 35) * Math.PI) / 180;
camera.attachControl(canvas, true);
camera.wheelDeltaPercentage = 0.02;

const env = new HDRCubeTexture(`/assets/props/_dev/${q.get("hdr") ?? "env"}.hdr`, scene, 512, false, true, false, true);
scene.environmentTexture = env;
scene.environmentIntensity = night ? 0.03 : num("env", 1);
if (!q.has("nosky") && !night) scene.createDefaultSkybox(env, true, 4000, num("blur", 0.12), false);

const sun = new DirectionalLight("sun", new Vector3(num("sx", 0.5), -0.9, num("sz", -0.6)).normalize(), scene);
sun.intensity = night ? 0.02 : num("sun", 3);
sun.position = sun.direction.scale(-60);
const shadows = new CascadedShadowGenerator(2048, sun);
shadows.shadowMaxZ = num("shadow", 80);
shadows.lambda = 0.8;
shadows.bias = 0.002;
shadows.normalBias = 0.01;

const ground = CreateGround("g", { width: 400, height: 400 }, scene);
const gm = new PBRMaterial("g", scene);
gm.albedoColor = new Color3(0.25, 0.25, 0.25);
gm.metallic = 0; gm.roughness = 0.9;
ground.material = gm;
ground.receiveShadows = true;

if (q.has("matte")) { ground.setEnabled(false); scene.clearColor = new Color4(1, 0, 1, 1); } // for tools that measure (with nosky)

const base = `/assets/${q.get("base") ?? "props"}/`;
const manifest = await loadManifest(base);
const all = Object.keys(manifest.kinds);
const want = (q.get("kinds") ?? "").split(",").filter(Boolean);
const names = want.length ? want.flatMap((k) => all.filter((n) => n === k || n.startsWith(`${k}.`) || (k.endsWith("*") && n.startsWith(k.slice(0, -1))))) : all;
const props = await loadProps(scene, base, manifest, names);
if ((q.get("lods") ?? q.get("lod") ?? "0").split(",").includes("0")) { // the close-up model may be a file of its own
  const near = await loadProps(scene, base, manifest, names.filter((n) => manifest.kinds[n].near), "near");
  for (const [n, p] of near) props.get(n)!.lods[0] = p.lods[0];
}
const lod = num("lod", 0), gap = num("gap", 0.8);
const lodList = q.has("lods") ? q.get("lods")!.split(",").map(Number) : [lod];
const rows = num("rows", 1), rowStep = num("step", 12);
let x = 0, drawn = 0;
const heading = (num("heading", 0) * Math.PI) / 180;
const spots: { name: string; x: number }[] = [];
const paints = ["#8d1b1b", "#1d2f4f", "#c9ccd0", "#22252a", "#6f7a80", "#e9e9e6", "#3b5a46", "#7f8f9f"].map((h) => Color3.FromHexString(h).toLinearSpace());
const isTree = /^(tree|palm)_/;
wind.x = num("wind", 0); wind.flutter = num("wind", 0) * 0.25;
for (const [i, n] of names.entries()) for (const lod of lodList) {
  const p = props.get(n)!;
  const wd = Math.max(p.entry.size[0], p.entry.size[2] * Math.abs(Math.sin(heading)));
  const px = x + wd / 2;
  x += wd + gap;
  spots.push({ name: n, x: px });
  const list = p.lods[Math.min(lod, p.lods.length - 1)];
  for (const m of list as Mesh[]) {
    const mat = Matrix.Compose(new Vector3(1, 1, 1), Quaternion.RotationYawPitchRoll(heading, 0, 0), new Vector3(px, num("y", 0), 0));
    m.setEnabled(true);
    m.thinInstanceAdd(mat);
    for (let r = 1; r < rows; r++) m.thinInstanceAdd(Matrix.Compose(new Vector3(1, 1, 1), Quaternion.RotationYawPitchRoll(heading + r * 2.1, 0, 0), new Vector3(px + (r % 2) * rowStep * 0.4, num("y", 0), -r * rowStep)));
    if (isTree.test(n)) setupTree(m, !q.has("noplug"));
    const far = !!m.material?.name.startsWith("impostor"); // far trees carry their shade in the picture
    m.receiveShadows = !far;
    if (!far || q.has("farshadow")) shadows.addShadowCaster(m);
    drawn += m.getTotalIndices() / 3;
    const pm = m.material as PBRMaterial;
    if (pm.name === "paint") { const c = pm.clone("paint")!; c.albedoColor = paints[i % paints.length]; m.material = c; }
    if (q.has("clay")) { const c = new PBRMaterial("clay", scene); c.albedoColor = new Color3(.6, .6, .6); c.metallic = num("cm", 0); c.roughness = num("cr", .5); c.backFaceCulling = pm.backFaceCulling; c.sideOrientation = pm.sideOrientation; m.material = c; }
    if (q.has("wire")) m.material!.wireframe = true;
    if (q.has("off") && pm.emissiveColor && /lens|ped|glow|light|windows/.test(pm.name)) pm.emissiveIntensity = 0;
    if (q.has("glow") && /lens|ped|glow|light|windows/.test(pm.name)) pm.emissiveIntensity = num("glow", 1);
  }
}
const at = q.get("at");
const focus = at ? spots.find((s) => s.name === at)! : null;
const h = Math.max(...names.map((n) => props.get(n)!.entry.max[1]));
camera.setTarget(new Vector3(num("tx", focus ? focus.x : (x - gap) / 2), num("ty", h / 2), num("tz", 0)));
// az 0 = looking at the front (+z side), positive = camera moves towards +x
camera.alpha = Math.PI / 2 - (num("az", 25) * Math.PI) / 180;
camera.beta = Math.PI / 2 - (num("el", 10) * Math.PI) / 180;
camera.radius = num("dist", Math.max(x * 1.1, h * 1.9));
w.__stats = { names: names.length, tris: drawn, meshes: scene.meshes.length, spots };
await scene.whenReadyAsync();
let frames = 0;
engine.runRenderLoop(() => { wind.time = q.has("t") ? num("t", 0) : performance.now() / 1000; scene.render(); if (++frames > 20) w.__ready = true; });
addEventListener("resize", () => engine.resize());
