import { mapUv } from "../core/extent";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { Scene } from "@babylonjs/core/scene";
import type { GroundTextures } from "./groundMaterial";
import { Ivy } from "./ivy";
import { LAWN_GLSL } from "./lawn";
import { Scatter, type Shape } from "./scatter";

/**
 * Blades of grass in front of the camera, spread by scatter.ts: all of the tufts up close, then fewer and fewer. There are three forms of a tuft.
 * The coarser one has the first blades of the finer one, so that little changes when a plot goes over. No blade is narrower than a pixel: from some
 * metres on each gets wider with the distance (WIDE). They shrink into the ground's own picture before they end. Colour, and on lots whether there
 * is a lawn at all, follow the same rule as the ground shader (kinds 4 and 5).
 */
const FULL = 3.5, MID = 12, FAR = 30, PER_M2 = 26, WIDE = 0.0012;
/** Forms: blades, width, joints; and the distance of the plot from which on the next one takes over. */
const FORMS: [number, number, 1 | 2, number][] = [[30, 0.0046, 2, FULL], [14, 0.0095, 1, MID], [9, 0.0095, 1, FAR]];
/** Share of the tufts that stand at a distance of `d` metres. The shader has the same rule and lets the last of them grow. */
const share = (d: number): number => (d < FULL ? 1 : d < MID ? 1 - (0.55 * (d - FULL)) / (MID - FULL) : (0.64 * MID) / d);
const f = (v: number): string => v.toFixed(5);

const VERT = /* glsl */ `
attribute vec4 gtuft; attribute vec2 gslope;
#ifndef UV2
attribute vec2 uv2;
#endif
uniform sampler2D gRoad; uniform sampler2D gNoise; uniform sampler2D gAerial;
varying vec4 vBlade;
${LAWN_GLSL}
float g_noise(vec2 p) { return textureLod(gNoise, p, 0.0).r; }`;

// gtuft, gslope: see scatter.ts. uv2.x: number of the blade + 2 on its right side; uv2.y: height along it + 2 x its form. The normal lies across the blade.
const MOVE = /* glsl */ `
{
  vec3 root = gtuft.xyz;
  vec2 p = root.xz, uv = ${mapUv("p")};
  bool wild = gtuft.w >= 8.0, rim = !wild && gtuft.w >= 4.0, lot = !wild && !rim && gtuft.w >= 2.0;
  float u = mod(gtuft.w, 2.0), up = mod(uv2.y, 2.0), number = mod(uv2.x, 2.0), side = up > 0.99 ? 0.0 : uv2.x > 1.5 ? 1.0 : -1.0;
  vec3 road = textureLod(gRoad, uv, 0.0).rgb; float kerb = (road.r * 255.0 - 128.0) * 0.05;
  float m = g_noise(p * 0.05) * 0.5 + g_noise(p * 0.33) * 0.5;
  // where the lawn passes into soil: only on open ground
  float n = g_noise(p * 0.13 + 0.61) * 0.40 + g_noise(p * 0.71 + 0.23) * 0.38 + g_noise(p * 2.9) * 0.22;
  vec2 rule = lawnAt(p, lot, m, kerb), bare = lot || rim ? vec2(0.0) : bareAt(vec2(kerb, road.b), false, wild, n);
  vec3 hill = bare.y > 0.0 ? wildAt(p, n, g_noise(p * 0.17 + 0.13), g_noise(p * 0.47 + 0.47)) : vec3(0.0, 1.0, 0.5);
  float lawn = rule.y, k = mix(rule.x, 0.85 * hill.x, bare.y);
  float d = distance(vEyePosition.xyz, root), tall = 0.72 + 0.5 * g_noise(p * 0.21 + 0.3) + (g_noise(p * 1.3) > 0.66 ? 0.35 : 0.0);
  tall *= (1.0 - smoothstep(${(FAR * 0.62).toFixed(1)}, ${FAR.toFixed(1)}, d)) * mix(mix(0.55, 1.0, k), mix(0.7, 2.1, hill.z), bare.y);
  float part = d < ${f(FULL)} ? 2.0 : d < ${f(MID)} ? 1.0 - ${f(0.55 / (MID - FULL))} * (d - ${f(FULL)}) : ${f(0.64 * MID)} / d;
  tall *= clamp((part - u) * 14.0, 0.0, 1.0);
  tall *= 1.0 - bare.x;
  if (lawn < 0.5) tall = 0.0;
  // turned and sized by its number, standing on the slope
  float a = u * 6283.1, c = cos(a), s = sin(a), size = 0.85 + 0.35 * fract(u * 97.0);
  vec2 q = size * vec2(position.x * c + position.z * s, position.z * c - position.x * s);
  normalUpdated = vec3(normal.x * c + normal.z * s, normal.y, normal.z * c - normal.x * s);
  q += vec2(normalUpdated.z, -normalUpdated.x) * side * max(0.0, ${f(WIDE)} * d - (uv2.y < 1.5 ? ${f(FORMS[0][1])} : ${f(FORMS[1][1])})) * 0.5 * (1.0 - 0.35 * up);
  float h = position.y * size * tall;
  if (rim) {                                                       // a narrow tuft that hangs over the paving
    float lean = 0.35 + 0.75 * fract(u * 53.0);
    root += vec3(-gslope.x * 0.035, 0.012, -gslope.y * 0.035);
    q = q * 0.55 + gslope * lean * h; h *= 1.05 - 0.45 * lean;
  } else h += dot(gslope, q);
  positionUpdated = tall > 0.01 ? root + vec3(q.x, h, q.y) : root;
  // every blade its own green, some of them dead; from some metres on they come closer to that of the ground
  float own = fract(number * 7.31 + u * 5.17), dead = step(0.95 - 0.45 * (1.0 - k), fract(own * 13.7));
  vec3 lush = LAWN_LUSH * mix(vec3(0.85, 0.92, 0.75), vec3(1.5, 1.28, 1.4), own), brown = mix(LAWN_DRY, WILD_DRY, bare.y) * (0.8 + 0.6 * own);
  lush = mix(lush, LAWN_LUSH * vec3(1.17, 1.10, 1.07), clamp((d - 4.0) / 16.0, 0.0, 0.8));
  vBlade = vec4(mix(lush, brown, dead) * mix(0.95, 1.80, up) * mix(1.0, hill.y * mix(0.70, 1.20, hill.z), bare.y), up);
}`;

class Defines {
  SFGRASS = false;
}

class GrassPlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial, private readonly tex: GroundTextures, private readonly noise: BaseTexture) {
    super(m, "SfGrass", 200, new Defines() as unknown as Record<string, boolean>, false);
    this._pluginManager._addPlugin(this);
    this._enable(true);
  }
  override getClassName() {
    return "SfGrassPlugin";
  }
  override prepareDefines(d: MaterialDefines): void {
    (d as unknown as Defines).SFGRASS = true;
  }
  override isReadyForSubMesh() {
    return this.tex.road.isReady() && this.tex.aerial.isReady() && this.noise.isReady();
  }
  override getSamplers(s: string[]) {
    s.push("gRoad", "gNoise", "gAerial");
  }
  override getAttributes(a: string[]) {
    a.push("gtuft", "gslope", "uv2");
  }
  override bindForSubMesh(u: UniformBuffer) {
    u.setTexture("gRoad", this.tex.road);
    u.setTexture("gNoise", this.noise);
    u.setTexture("gAerial", this.tex.aerial);
  }
  override getCustomCode(type: string): Record<string, string> {
    if (type === "vertex") return { CUSTOM_VERTEX_DEFINITIONS: VERT, CUSTOM_VERTEX_UPDATE_POSITION: MOVE };
    return {
      CUSTOM_FRAGMENT_DEFINITIONS: `varying vec4 vBlade; uniform sampler2D gAerial; uniform sampler2D gNoise;\n${LAWN_GLSL}`,
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: "surfaceAlbedo *= vBlade.rgb;", // times the material's colour, which says how wet they are
      // a lawn is lit as a whole: blades keep only some of their own tilt
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: /* glsl */ `
        vec3 g_n = normalize(vNormalW); if (dot(g_n, vEyePosition.xyz - vPositionW) < 0.0) g_n = -g_n;
        normalW = normalize(vec3(0.0, 1.0, 0.0) + g_n * 0.55);`,
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
        #ifdef REFLECTION
        finalIrradiance *= mix(0.45, 1.0, vBlade.a); finalRadianceScaled *= 0.15 * vBlade.a;
        #endif
        #ifdef SPECULARTERM
        finalSpecularScaled *= 0.35 * vBlade.a;               // a little gleam on the tips
        #endif
        finalDiffuse *= lawnThrough(vPositionW - vEyePosition.xyz, hazeLight.xy, vBlade.rgb);`,
    };
  }
}

/** One tuft: blades leaning outwards. uv2: see MOVE. */
function tuft(form: number): Shape {
  const [blades, wide, joints] = FORMS[form], data: number[] = [], index: number[] = [];
  let seed = 7;
  const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8) / 16777216;
  for (let b = 0; b < blades; b++) {
    const a = rnd() * 6.283, r = 0.125 * Math.sqrt(rnd()), h = 0.042 + 0.045 * rnd(), w = wide * (0.7 + 0.6 * rnd()), own = rnd() * 0.999;
    const dir = a + (rnd() - 0.5) * 2.4, lean = 0.012 + 0.035 * rnd() ** 2, dx = Math.cos(dir), dz = Math.sin(dir), turn = rnd() * 6.283;
    const sx = (Math.cos(turn) * w) / 2, sz = (Math.sin(turn) * w) / 2, x = Math.cos(a) * r, z = Math.sin(a) * r, v = data.length / 10;
    const put = (px: number, py: number, pz: number, t: number, right = false) => { data.push(px, py, pz, (-sz / w) * 2, 0.25, (sx / w) * 2, 0, 0, own + (right ? 2 : 0), t + 2 * form); };
    put(x - sx, -0.004, z - sz, 0); put(x + sx, -0.004, z + sz, 0, true);
    if (joints === 2) {
      put(x + dx * lean * 0.3 - sx * 0.8, h * 0.6, z + dz * lean * 0.3 - sz * 0.8, 0.6);
      put(x + dx * lean * 0.3 + sx * 0.8, h * 0.6, z + dz * lean * 0.3 + sz * 0.8, 0.6, true);
      index.push(v, v + 1, v + 3, v, v + 3, v + 2, v + 2, v + 3, v + 4);
    } else index.push(v, v + 1, v + 2);
    put(x + dx * lean, h, z + dz * lean, 1);
  }
  return { name: `grass ${["near", "mid", "far"][form]}`, data, index };
}

/** The blades, and the ivy that comes with them. */
export class Grass extends Scatter {
  readonly ivy: Ivy;
  private readonly blades: PBRMaterial;
  private wet = 0;

  constructor(scene: Scene, tex: GroundTextures, noise: BaseTexture) {
    const material = new PBRMaterial("grass", scene);
    material.metallic = 0; material.roughness = 0.75; material.specularIntensity = 0.5; material.maxSimultaneousLights = 4; material.backFaceCulling = false;
    new GrassPlugin(material, tex, noise);
    super(scene, {
      plant: "lawn", material, shapes: FORMS.map((_, k) => tuft(k)), perM2: PER_M2, cell: 16, plots: 4, wide: MID, far: FAR, reach: [0.2, 0.2], split: false, share,
      shape: (d) => (d < FULL ? 0 : d < MID ? 1 : 2),
    });
    this.blades = material;
    this.ivy = new Ivy(scene);
  }

  override get settled(): boolean {
    return super.settled && this.ivy.settled;
  }

  /** 0 dry .. 1 soaked: blades with water on them are darker and gleam. Uniforms of the material only. */
  damp(wet: number): void {
    if (Math.abs(wet - this.wet) < 0.01 && (wet > 0 || this.wet === 0)) return;
    this.wet = wet;
    const k = Math.min(1, wet * 1.5), m = this.blades;
    m.albedoColor.setAll(1 - 0.2 * k);
    m.roughness = 0.75 - 0.33 * k; m.specularIntensity = 0.5 + 0.7 * k;
  }

  override update(x: number, y: number, z: number, ground: number): void {
    super.update(x, y, z, ground);
    this.ivy.update(x, y, z, ground);
  }
}
