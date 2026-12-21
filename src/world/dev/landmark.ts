// One landmark alone, without the city, for a look at its materials on the processor: landmark-dev.html?name=castro_theatre&eye=x,y,z&at=x,y,z&night=1  (frame of the building: x right, y up, z out of the front)
import { Engine } from "@babylonjs/core/Engines/engine";
import { Scene } from "@babylonjs/core/scene";
import { UniversalCamera } from "@babylonjs/core/Cameras/universalCamera";
import { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import { HemisphericLight } from "@babylonjs/core/Lights/hemisphericLight";
import { Color3, Color4 } from "@babylonjs/core/Maths/math.color";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import "@babylonjs/core/Materials/standardMaterial";
import type { Env } from "../../core/env";
import { onlyShown } from "../../core/drawOrder";
import { fillArray, LayerTexture, openBundle } from "../../core/textures";
import { ROOMS } from "../../buildings/layers";
import { Landmarks } from "../landmarks";

const q = new URLSearchParams(location.search), num = (k: string, d: string) => (q.get(k) ?? d).split(",").map(Number);
const engine = new Engine(document.getElementById("c") as HTMLCanvasElement, false, { preserveDrawingBuffer: true });
if (q.has("noubo")) engine.disableUniformBuffers = true;
const scene = new Scene(engine), night = +(q.get("night") ?? 0), env = { night, hours: 10.15 } as unknown as Env;
scene.clearColor = night ? new Color4(0.01, 0.012, 0.02, 1) : new Color4(0.45, 0.6, 0.8, 1);
scene.imageProcessingConfiguration.toneMappingEnabled = true;
scene.imageProcessingConfiguration.exposure = +(q.get("exp") ?? (night ? 3 : 1));
const cam = new UniversalCamera("c", Vector3.Zero(), scene);
cam.fov = +(q.get("fov") ?? 0.9);
const sky = new HemisphericLight("h", Vector3.Up(), scene);
sky.intensity = night ? 0.01 : 0.9;
onlyShown(scene);
const rooms = new LayerTexture(scene, "facade rooms"), dir = "assets/facades/"; // as src/buildings/material.ts has them
void fillArray(rooms, 512, Array.from({ length: ROOMS }, (_, i) => `${dir}w_${i}.webp`), { lenient: true, many: 16, bundle: openBundle(`${dir}rooms.bin`) });
const marks = new Landmarks(scene, env, null);
if (!q.has("first")) window.__street = 0; // all that is near, at once, and the good hulls
marks.start();
const kind = (await (await fetch("assets/landmarks/manifest.json")).json()).kinds[q.get("name") ?? "castro_theatre"];
const W = ([x, y, z]: number[]) => { const c = Math.cos(kind.heading), s = Math.sin(kind.heading); return new Vector3(kind.x + x * c + z * s, kind.base_y + y, kind.z - x * s + z * c); };
cam.position.copyFrom(W(num("eye", "0,3,45")));
cam.setTarget(W(num("at", "0,10,0")));
if (!night) { const l = new DirectionalLight("s", W([0, 0, 0]).subtract(W([25, 40, 45])).normalize(), scene); l.intensity = 3.2; l.diffuse = new Color3(1, 0.95, 0.88); }
const w = window as unknown as Record<string, unknown>;
w.__scene = scene;
w.__env = env;
engine.runRenderLoop(() => {
  marks.update(cam.position.x, cam.position.y, cam.position.z);
  scene.render();
  if (marks.settled && scene.isReady()) w.__done = ((w.__done as number) ?? 0) + 1;
});
