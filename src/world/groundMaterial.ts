import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import type { Sky } from "../core/sky";
import { CITY_LIGHT_GLSL, bindCityLight, CITY_LIGHT_SAMPLERS, CITY_LIGHT_UNIFORMS } from "./cityLight";

/** Ground kinds, as written into the `kind` vertex attribute by the tile worker. */
export const KINDS = ["asphalt", "sidewalk", "sidewalk_brick", "curb", "lot", "grass", "dirt", "rock", "path", "structure", "far"] as const;

export interface GroundTextures {
  color: BaseTexture;
  detail: BaseTexture;
  aerial: BaseTexture;
}

const FRAG = /* glsl */ `
precision highp sampler2DArray;
uniform sampler2DArray gColor; uniform sampler2DArray gDetail; uniform sampler2D gAerial; uniform sampler2D gNoise;
varying vec2 vGuv; varying float vKind;
${CITY_LIGHT_GLSL}
vec3 g_albedo; vec3 g_normal; float g_rough; float g_ao;

struct Surf { vec3 c; vec2 n; float r; float h; };
Surf layer(float l, vec2 uv, float bias) {
  vec4 c = texture2D(gColor, vec3(uv, l), bias), d = texture2D(gDetail, vec3(uv, l), bias);
  // colours are stored around 0.5 linear, so that a tint is the real average albedo
  return Surf(pow(c.rgb, vec3(2.2)) * 2.0, d.xy * 2.0 - 1.0, d.z, c.a);
}
vec2 rot(vec2 p, float a) { float s = sin(a), c = cos(a); return vec2(c * p.x - s * p.y, s * p.x + c * p.y); }
vec2 unrot(vec2 n, float a) { return rot(n, -a); }
float noiseF(vec2 p) { return texture2D(gNoise, p).r; }
vec3 aerialAt(vec2 p) { return texture2D(gAerial, vec2((p.x + 2560.0) / 4864.0, (p.y + 2304.0) / 4864.0)).rgb; }

void asphaltSurf(vec2 p, float dist) {
  float big = noiseF(p * 0.0137), mid = noiseF(p * 0.071 + 0.37), age = smoothstep(0.35, 0.65, noiseF(p * 0.0041 + 0.7));
  Surf a = layer(0.0, p * 0.42, 0.0), b = layer(1.0, rot(p, 0.7) * 0.55, 0.0);
  float k = clamp(age * 0.8 + (mid - 0.5) * 0.9, 0.0, 1.0);
  vec3 c = mix(b.c * vec3(0.082, 0.083, 0.087), a.c * vec3(0.158, 0.155, 0.15), k);
  vec2 n = mix(unrot(b.n, 0.7), a.n, k) * 0.8;
  float r = mix(0.86, 0.93, k);
  c *= 0.78 + 0.44 * big;
  // worn wheel paths and drips: slow stains
  c *= 0.9 + 0.2 * noiseF(p * 0.31 + 0.11);
  float near = 1.0 - smoothstep(35.0, 90.0, dist);
  if (near > 0.0) {
    // alligator cracks in the old parts
    float cr = texture2D(gColor, vec3(p * 0.19, 2.0)).a;
    float m = smoothstep(0.56, 0.72, noiseF(p * 0.033 + 0.2)) * k;
    c *= mix(1.0, mix(0.35, 1.0, smoothstep(0.1, 0.42, cr)), m * near);
    // tar-sealed cracks: thin iso-lines of the noise
    vec2 q = p * 0.021 + vec2(noiseF(p * 0.11), noiseF(p * 0.11 + 0.5)) * 0.02;
    float e = 0.0012, v = noiseF(q);
    float g = length(vec2(noiseF(q + vec2(e, 0.0)) - v, noiseF(q + vec2(0.0, e)) - v)) / e * 0.021;
    float d = abs(v - 0.52) / max(g, 1e-3);
    float seal = (1.0 - smoothstep(0.03, 0.055, d)) * smoothstep(0.5, 0.6, noiseF(p * 0.009 + 0.33)) * near;
    c = mix(c, vec3(0.022, 0.022, 0.024), seal * 0.85);
    r = mix(r, 0.55, seal * 0.8);
    n *= 1.0 - 0.8 * seal;
  }
  g_albedo = c; g_rough = r; g_normal = vec3(n.x, 0.0, n.y); g_ao = 1.0;
}

// scored concrete: 3 ft squares parallel to the kerb, each poured, patched and stained differently
void sidewalkSurf(vec2 uv, vec2 p, float dist) {
  Surf a = layer(3.0, uv * 0.31, 0.0);
  vec2 g = uv / 0.914, id = floor(g), f = abs(fract(g) - 0.5);
  float h1 = fract(sin(dot(id, vec2(12.99, 78.23))) * 43758.5);
  float panel = floor(uv.x / 5.48) + 57.0 * floor(uv.y / 40.0);
  float h2 = fract(sin(panel * 91.7) * 4375.5);
  vec3 tint = mix(vec3(0.33, 0.315, 0.29), vec3(0.40, 0.39, 0.365), h2) * (0.93 + 0.14 * h1);
  if (h1 > 0.965) tint = vec3(0.46, 0.45, 0.43);
  float stain = noiseF(p * 0.09 + 0.3) * 0.6 + noiseF(p * 0.43) * 0.4;
  vec3 c = a.c * tint * (0.62 + 0.72 * stain);
  float w = fwidth(g.x) + fwidth(g.y);
  float line = max(smoothstep(0.5 - 0.011 - w * 0.7, 0.5 - 0.004, f.x), smoothstep(0.5 - 0.011 - w * 0.7, 0.5 - 0.004, f.y));
  float vis = 1.0 - smoothstep(0.12, 0.5, w);
  c *= 1.0 - 0.55 * line * vis;
  // old chewing gum
  vec2 gq = uv * 2.7, gi = floor(gq);
  float gh = fract(sin(dot(gi, vec2(41.3, 289.1))) * 27644.4);
  vec2 go = vec2(fract(gh * 37.1), fract(gh * 91.7)) * 0.7 + 0.15;
  float gum = (1.0 - smoothstep(0.045, 0.07, length(fract(gq) - go))) * step(0.72, gh) * (1.0 - smoothstep(12.0, 30.0, dist));
  c = mix(c, vec3(0.07, 0.068, 0.066), gum * 0.75);
  g_albedo = c; g_rough = 0.86 - 0.08 * a.h; g_ao = 1.0 - 0.35 * line * vis;
  g_normal = vec3(a.n * 0.55 * (1.0 - smoothstep(20.0, 80.0, dist)), 0.0);
}

void brickSurf(vec2 uv, vec2 p) {
  Surf a = layer(4.0, uv * 0.62, 0.0);
  float s = noiseF(p * 0.06) * 0.6 + noiseF(p * 0.31 + 0.4) * 0.4;
  g_albedo = a.c * vec3(0.235, 0.128, 0.1) * (0.65 + 0.7 * s);
  g_rough = clamp(a.r, 0.55, 0.95); g_ao = mix(0.6, 1.0, a.h); g_normal = vec3(a.n * 0.8, 0.0);
}

void groundSurf(vec3 P, vec3 N, float dist) {
  int kind = int(vKind + 0.5);
  vec2 p = P.xz;
  bool uvFrame = false;
  if (kind == 0) asphaltSurf(p, dist);
  else if (kind == 1) { sidewalkSurf(vGuv, p, dist); uvFrame = true; }
  else if (kind == 2) { brickSurf(vGuv, p); uvFrame = true; }
  else if (kind == 3) {
    Surf a = layer(3.0, vGuv * vec2(0.4, 0.4), 0.0);
    float joint = smoothstep(0.494, 0.498, abs(fract(vGuv.x / 3.05) - 0.5));
    float dirt = N.y < 0.6 ? 0.72 : 1.0;
    g_albedo = a.c * vec3(0.36, 0.345, 0.32) * (0.6 + 0.65 * noiseF(p * 0.21)) * dirt * (1.0 - 0.4 * joint);
    g_rough = 0.85; g_ao = dirt; g_normal = vec3(a.n * 0.4, 0.0); uvFrame = true;
  } else if (kind == 5 || kind == 4) {
    vec3 air = pow(aerialAt(p), vec3(2.2));
    float green = clamp((air.g * 2.0 - air.r - air.b) / max(air.g, 0.02) * 2.2 + (kind == 5 ? 0.35 : -0.05), 0.0, 1.0);
    Surf g1 = layer(5.0, p * 0.45, 0.0), g2 = layer(5.0, rot(p, 1.1) * 0.13, 0.0), dry = layer(6.0, p * 0.3, 0.0);
    float m = noiseF(p * 0.05) * 0.5 + noiseF(p * 0.33) * 0.5;
    vec3 lush = g1.c * (0.55 + 0.45 * g2.c) * vec3(0.062, 0.094, 0.026), brown = dry.c * vec3(0.23, 0.18, 0.10);
    if (kind == 5) {
      float k = smoothstep(0.25, 0.75, green + (m - 0.5) * 0.8);
      g_albedo = mix(brown, lush, k); g_normal = vec3(mix(dry.n, g1.n, k).x, 0.0, mix(dry.n, g1.n, k).y); g_rough = 0.92; g_ao = 0.6 + 0.4 * g1.h;
    } else {
      Surf con = layer(3.0, p * 0.27, 0.0);
      float lum = clamp(dot(air, vec3(0.3, 0.6, 0.1)) * 1.1, 0.09, 0.42);
      vec3 paved = con.c * lum * vec3(1.0, 0.97, 0.92) * (0.7 + 0.6 * m);
      float k = smoothstep(0.35, 0.65, green + (m - 0.5) * 0.5);
      g_albedo = mix(paved, mix(brown, lush, 0.7), k); g_rough = 0.9; g_ao = 1.0;
      g_normal = vec3(mix(con.n * 0.5, g1.n, k).x, 0.0, mix(con.n * 0.5, g1.n, k).y);
    }
  } else if (kind == 6) {
    Surf a = layer(7.0, p * 0.34, 0.0), b = layer(6.0, rot(p, 0.6) * 0.27, 0.0);
    float m = smoothstep(0.42, 0.62, noiseF(p * 0.06) * 0.6 + noiseF(p * 0.4) * 0.4);
    vec3 air = pow(aerialAt(p), vec3(2.2)); air /= max(dot(air, vec3(0.333)), 0.03);
    g_albedo = mix(a.c * vec3(0.27, 0.19, 0.125), b.c * vec3(0.24, 0.19, 0.105), m) * mix(vec3(1.0), air, 0.4);
    vec2 n = mix(a.n, unrot(b.n, 0.6), m); g_normal = vec3(n.x, 0.0, n.y); g_rough = 0.95; g_ao = 0.7 + 0.3 * a.h;
  } else if (kind == 7) {
    // red chert: thin beds, seen on three planes
    vec3 w = pow(abs(N), vec3(5.0)); w /= w.x + w.y + w.z;
    vec3 q = P * 0.36; float warp = noiseF(p * 0.05) * 0.5;
    Surf x = layer(8.0, vec2(q.z, q.y * 1.5 + warp), 0.0), y = layer(8.0, q.xz * 0.9, 0.0), z = layer(8.0, vec2(q.x, q.y * 1.5 + warp), 0.0);
    vec3 c = x.c * w.x + y.c * w.y + z.c * w.z;
    float lichen = smoothstep(0.55, 0.75, noiseF(p * 0.5 + P.y * 0.2)) * smoothstep(0.3, 0.9, N.y);
    vec3 tint = mix(vec3(0.235, 0.112, 0.078), vec3(0.30, 0.185, 0.125), noiseF(p * 0.13 + P.y * 0.07));
    g_albedo = mix(c * tint, c * vec3(0.25, 0.23, 0.17), lichen * 0.55);
    g_normal = vec3(0.0, x.n.y, x.n.x) * w.x + vec3(y.n.x, 0.0, y.n.y) * w.y + vec3(z.n.x, z.n.y, 0.0) * w.z;
    g_normal *= 1.5; g_rough = 0.82; g_ao = 0.75;
  } else if (kind == 8) {
    Surf a = layer(3.0, p * 0.3, 0.0), b = layer(7.0, p * 0.4, 0.0);
    vec3 air = pow(aerialAt(p), vec3(2.2)); float lum = dot(air, vec3(0.333));
    float earth = smoothstep(0.03, 0.09, air.r - air.b);
    g_albedo = mix(a.c * clamp(lum * 1.1, 0.12, 0.4) * vec3(1.0, 0.97, 0.92), b.c * vec3(0.30, 0.22, 0.15), earth) * (0.75 + 0.5 * noiseF(p * 0.12));
    vec2 n = mix(a.n * 0.5, b.n, earth); g_normal = vec3(n.x, 0.0, n.y); g_rough = 0.9; g_ao = 1.0;
  } else if (kind == 9) {
    vec3 w = pow(abs(N), vec3(4.0)); w /= w.x + w.y + w.z;
    Surf x = layer(3.0, P.zy * 0.2, 0.0), y = layer(3.0, P.xz * 0.2, 0.0), z = layer(3.0, P.xy * 0.2, 0.0);
    float streak = noiseF(vec2((P.x + P.z) * 0.13, P.y * 0.012)) * (1.0 - w.y) + 0.5 * w.y;
    g_albedo = (x.c * w.x + y.c * w.y + z.c * w.z) * vec3(0.34, 0.33, 0.305) * (0.55 + 0.8 * streak);
    g_normal = vec3(0.0); g_rough = 0.88; g_ao = N.y < -0.3 ? 0.6 : 1.0;
    if (N.y > 0.9 && vGuv.x > 0.5) asphaltSurf(p, dist);
  } else {
    vec3 air = pow(aerialAt(p), vec3(2.2));
    g_albedo = air * 0.62; g_normal = vec3(0.0); g_rough = 0.95; g_ao = 1.0;
  }
  if (uvFrame) {
    // tangent frame from the kerb-aligned coordinates
    vec3 dx = dFdx(P), dy = dFdy(P); vec2 ux = dFdx(vGuv), uy = dFdy(vGuv);
    float det = ux.x * uy.y - ux.y * uy.x;
    vec3 T = (dx * uy.y - dy * ux.y) * sign(det), B = (dy * ux.x - dx * uy.x) * sign(det);
    T = T / max(length(T), 1e-9); B = B / max(length(B), 1e-9);
    g_normal = T * g_normal.x + B * g_normal.y;
  }
  g_normal = normalize(N + (g_normal - N * dot(g_normal, N)) * 0.9);
}`;

class Defines {
  SFGROUND = false;
}

class GroundPlugin extends MaterialPluginBase {
  constructor(m: PBRMaterial, private readonly tex: GroundTextures, private readonly env: Env, private readonly sky: Sky) {
    super(m, "SfGround", 200, new Defines() as unknown as Record<string, boolean>);
    this._enable(true);
  }
  override getClassName() {
    return "SfGroundPlugin";
  }
  override prepareDefines(d: MaterialDefines): void {
    (d as unknown as Defines).SFGROUND = true;
  }
  override isReadyForSubMesh() {
    return this.tex.color.isReady() && this.tex.detail.isReady() && this.tex.aerial.isReady() && this.sky.noise.isReady();
  }
  override getSamplers(s: string[]) {
    s.push("gColor", "gDetail", "gAerial", "gNoise", ...CITY_LIGHT_SAMPLERS);
  }
  override getAttributes(a: string[]) {
    a.push("guv", "kind");
  }
  override getUniforms() {
    return { ubo: CITY_LIGHT_UNIFORMS.ubo, fragment: CITY_LIGHT_UNIFORMS.fragment };
  }
  override bindForSubMesh(u: UniformBuffer) {
    u.setTexture("gColor", this.tex.color);
    u.setTexture("gDetail", this.tex.detail);
    u.setTexture("gAerial", this.tex.aerial);
    u.setTexture("gNoise", this.sky.noise);
    bindCityLight(u, this.env);
  }
  override getCustomCode(type: string): Record<string, string> {
    if (type === "vertex")
      return {
        CUSTOM_VERTEX_DEFINITIONS: "attribute vec2 guv; attribute float kind; varying vec2 vGuv; varying float vKind;",
        CUSTOM_VERTEX_MAIN_END: "vGuv = guv; vKind = kind;",
      };
    return {
      CUSTOM_FRAGMENT_DEFINITIONS: FRAG,
      CUSTOM_FRAGMENT_MAIN_BEGIN: "groundSurf(vPositionW, normalize(vNormalW), distance(vEyePosition.xyz, vPositionW));",
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: /* glsl */ `
        float g_wet = cityWet.x * (0.75 + 0.25 * vNormalW.y);
        surfaceAlbedo = g_albedo * mix(1.0, 0.5, g_wet);`,
      CUSTOM_FRAGMENT_UPDATE_METALLICROUGHNESS: /* glsl */ `
        metallicRoughness = vec2(0.0, mix(g_rough, 0.12 + 0.3 * g_rough * smoothstep(0.35, 0.6, texture2D(gNoise, vPositionW.xz * 0.05).r), cityWet.x));`,
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: "normalW = normalize(mix(g_normal, normalize(vNormalW), cityWet.x * 0.7));",
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
        float g_vis = skyVisibility(vPositionW, normalW) * g_ao;
        #ifdef REFLECTION
        finalIrradiance *= g_vis; finalRadianceScaled *= g_vis;
        #endif
        finalDiffuse += surfaceAlbedo * lampLight(vPositionW, normalW) * g_ao;`,
    };
  }
}

export function createGroundMaterial(scene: Scene, env: Env, sky: Sky, tex: GroundTextures): PBRMaterial {
  const m = new PBRMaterial("ground", scene);
  m.metallic = 0;
  m.roughness = 1;
  m.maxSimultaneousLights = 4;
  m.specularIntensity = 1;
  new GroundPlugin(m, tex, env, sky);
  return m;
}
