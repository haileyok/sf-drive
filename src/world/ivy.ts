import { Constants } from "@babylonjs/core/Engines/constants";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Texture } from "@babylonjs/core/Materials/Textures/texture";
import type { Scene } from "@babylonjs/core/scene";
import { texture } from "../core/net";
import { Scatter, type Shape } from "./scatter";

/**
 * Leaves that stand on the beds of ivy round the camera, and runners that hang over their edges (spread by scatter.ts). The ground's own picture
 * (layer 20) is the thicket underneath and takes over where these end. Each leaf is cut from a scan (assets/ground/ivy_leaves.webp,
 * pipeline/ground_marks.py); from NEAR on it is flat and there are fewer and larger ones.
 */
const NEAR = 5, FAR = 16, PER_M2 = 15;
const share = (d: number): number => 1 - (0.6 * Math.max(0, d - NEAR)) / (FAR - NEAR);

const MOVE = /* glsl */ `
{
  float u = mod(gtuft.w, 2.0), d = distance(vEyePosition.xyz, gtuft.xyz), a = u * 6283.1;
  bool rim = gtuft.w >= 4.0;
  if (rim) a = -atan(gslope.y, gslope.x) - (fract(u * 53.0) - 0.5) * 1.5;                    // the runner's x axis points out
  float c = cos(a), s = sin(a), size = (0.8 + 0.5 * fract(u * 97.0)) * clamp((${FAR.toFixed(1)} - d) * 0.25, 0.0, 1.0);
  size *= clamp((1.0 - ${(0.6 / (FAR - NEAR)).toFixed(5)} * max(0.0, d - ${NEAR.toFixed(1)}) - u) * 14.0 + step(d, ${NEAR.toFixed(1)}), 0.0, 1.0);
  vec2 q = size * vec2(position.x * c + position.z * s, position.z * c - position.x * s);
  normalUpdated = vec3(normal.x * c + normal.z * s, normal.y, normal.z * c - normal.x * s);
  positionUpdated = gtuft.xyz + vec3(q.x, position.y * size + (rim ? 0.0 : dot(gslope, q)), q.y);
  float n = fract(uv2.x * 7.31 + u * 5.17); vLeaf = vec3(n, uv2.y, fract(n * 13.7));
}`;

class Defines {
  SFIVY = false;
}

class IvyPlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial) {
    super(m, "SfIvy", 510, new Defines() as unknown as Record<string, boolean>, false);
    this._pluginManager._addPlugin(this);
    this._enable(true);
  }
  override getClassName() {
    return "SfIvyPlugin";
  }
  override prepareDefines(d: MaterialDefines): void {
    (d as unknown as Defines).SFIVY = true;
  }
  override getAttributes(a: string[]) {
    a.push("gtuft", "gslope", "uv2");
  }
  override getCustomCode(type: string): Record<string, string> {
    // uv2.x: the leaf's own number, uv2.y: how deep in the thicket it is
    if (type === "vertex")
      return { CUSTOM_VERTEX_DEFINITIONS: "attribute vec4 gtuft; attribute vec2 gslope; varying vec3 vLeaf;\n#ifndef UV2\nattribute vec2 uv2;\n#endif\n", CUSTOM_VERTEX_UPDATE_POSITION: MOVE };
    return {
      CUSTOM_FRAGMENT_DEFINITIONS: "varying vec3 vLeaf;",
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: "surfaceAlbedo *= vec3(0.21, 0.34, 0.17) * mix(0.55, 1.35, vLeaf.x) * mix(vec3(1.0), vec3(1.55, 1.40, 0.90), step(0.93, vLeaf.z)) * mix(0.45, 1.0, vLeaf.y);",
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: "if (dot(normalW, vEyePosition.xyz - vPositionW) < 0.0) normalW = -normalW;",
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
        #ifdef REFLECTION                                    // after haze.ts (500), which puts the light of the sky in here
        finalIrradiance *= 1.2 * mix(0.35, 1.0, vLeaf.y); finalRadianceScaled *= 0.14 * mix(0.35, 1.0, vLeaf.y);
        #endif
        #ifdef SPECULARTERM                                  // wax gives a soft gloss. All of them lie nearly flat and would turn white together towards the sun, a few shine more
        finalSpecularScaled *= mix(0.04, 0.18, vLeaf.z * vLeaf.z) * vLeaf.y;
        #endif
        finalDiffuse *= 0.30;                                // the film shows dark things lighter than they are: with all of the sun they were sage beside white concrete`,
    };
  }
}

type Leaf = (x: number, y: number, z: number, out: [number, number, number], up: [number, number, number], size: number, own: number, depth: number) => void;

/** A shape of single leaves, each folded a little along its middle, or flat. */
function leaves(name: string, flat: boolean, make: (leaf: Leaf, rnd: () => number) => void): Shape {
  let seed = 11;
  const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8) / 16777216;
  const data: number[] = [], index: number[] = [];
  const unit = (v: number[]) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
  const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  make((x, y, z, out, up, size, n, depth) => {
    const d = unit(out), s = unit(cross(up, d)), u = cross(d, s), k = Math.floor(n * 7.999), kind = k === 7 && n * 97 % 1 > 0.12 ? 1 : k, cu = (kind % 4) / 4, cv = 0.5 - Math.floor(kind / 4) / 2, v = data.length / 10;
    for (let r = 0; r < 2; r++)
      for (const c of flat ? [-1, 1] : [-1, 0, 1]) {
        const a = c * size * 0.5, l = r * size, h = (flat ? 0.06 : Math.abs(c) * 0.13) * size - r * size * 0.10, q = unit([0, 1, 2].map((i) => u[i] - s[i] * c * 0.35));
        data.push(x + s[0] * a + d[0] * l + u[0] * h, y + s[1] * a + d[1] * l + u[1] * h, z + s[2] * a + d[2] * l + u[2] * h, ...q, cu + 0.125 + c * 0.124, cv + 0.006 + r * 0.488, n, depth);
      }
    if (flat) index.push(v, v + 2, v + 1, v + 1, v + 2, v + 3);
    else index.push(v, v + 3, v + 1, v + 1, v + 3, v + 4, v + 1, v + 4, v + 2, v + 2, v + 4, v + 5);
  }, rnd);
  return { name, data, index };
}

/** A hand's breadth of thicket: leaves on stalks, most of them turned to the light. */
const bed = (name: string, flat: boolean, n: number, large: number): Shape => leaves(name, flat, (leaf, rnd) => {
  for (let i = 0; i < n; i++) {
    const a = rnd() * 6.283, r = 0.17 * Math.sqrt(rnd()), up = rnd(), t = rnd() * 6.283, tilt = 0.10 + 0.55 * rnd();
    leaf(Math.cos(a) * r, 0.012 + 0.085 * up, Math.sin(a) * r, [Math.cos(t), -tilt * 0.6, Math.sin(t)], [Math.cos(t) * tilt, 1, Math.sin(t) * tilt], (0.042 + 0.036 * rnd()) * large, rnd(), 0.35 + 0.65 * up);
  }
});

/** A runner: out along x over the edge, then down. */
const runner = (name: string, flat: boolean, n: number, large: number): Shape => leaves(name, flat, (leaf, rnd) => {
  for (let i = 0; i < n; i++) {
    const f = (i + rnd()) / n, bend = Math.max(0, f - 0.38) / 0.62, x = 0.44 * Math.min(f / 0.62, 1) - 0.10, y = 0.055 + 0.03 * Math.sin(f * 5) - 0.42 * bend * bend, z = (rnd() - 0.5) * 0.12;
    const side = i % 2 ? 1 : -1;
    leaf(x, y, z, [0.45, -0.25 - 0.9 * bend, side * (0.4 + 0.5 * rnd())], [0.25 + bend, 1.05 - 0.75 * bend, 0.2 * (rnd() - 0.5)], (0.040 + 0.034 * (1 - f * 0.5) * (0.6 + 0.6 * rnd())) * large, rnd(), 0.75 + 0.25 * rnd());
  }
});

export class Ivy extends Scatter {
  constructor(scene: Scene) {
    const m = new PBRMaterial("ivy", scene), t = texture("assets/ground/ivy_leaves.webp", scene, { noMipmap: false, invertY: true, samplingMode: Texture.TRILINEAR_SAMPLINGMODE });
    t.hasAlpha = true; t.anisotropicFilteringLevel = 4; t.wrapU = t.wrapV = Constants.TEXTURE_CLAMP_ADDRESSMODE;
    m.albedoTexture = t; m.transparencyMode = PBRMaterial.PBRMATERIAL_ALPHATEST; m.alphaCutOff = 0.45;
    m.metallic = 0; m.roughness = 0.55; m.specularIntensity = 0.22; m.maxSimultaneousLights = 4; m.backFaceCulling = false;
    new IvyPlugin(m);
    super(scene, {
      plant: "ivy", material: m, perM2: PER_M2, cell: 16, plots: 2, wide: 0, far: FAR, reach: [0.6, 0.3], split: true, share,
      shapes: [bed("ivy leaves near", false, 9, 1), bed("ivy leaves far", true, 7, 1.25), runner("ivy runners near", false, 13, 1), runner("ivy runners far", true, 10, 1.25)],
      shape: (d, edge) => (d < NEAR ? 0 : 1) + (edge ? 2 : 0),
    });
  }
}
