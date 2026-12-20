import { Constants } from "@babylonjs/core/Engines/constants";
import type { Engine } from "@babylonjs/core/Engines/engine";
import type { RenderTargetWrapper } from "@babylonjs/core/Engines/renderTargetWrapper";
import type { Effect } from "@babylonjs/core/Materials/effect";
import { EffectWrapper } from "@babylonjs/core/Materials/effectRenderer";
import type { InternalTexture } from "@babylonjs/core/Materials/Textures/internalTexture";
import type { Vector3 } from "@babylonjs/core/Maths/math.vector";
import type { Env } from "./env";
import { HAZE_GLSL, hazeAir } from "./haze";
import type { Sky } from "./sky";

/**
 * The marine layer: a bank of fog that comes in from the ocean in the late afternoon, pours over Twin Peaks, on some evenings covers the city as a low
 * deck, and is gone by noon. A field of density in the world (FIELD), looked through by one ray per four pixels of the scene (FOG), and once from the sun
 * for the shadow that it throws on hills and streets (SHADE). post.ts puts both into the picture. Costs nothing while no fog is about.
 */
const FIELD = /* glsl */ `
uniform sampler2D noiseTex; uniform sampler2D landMap;
uniform vec4 rect;    // the map: xmin, zmin, 1 / width, 1 / depth
uniform vec4 layer;   // how far east it reaches (x), its base and its top above the sea, metres, thickness per metre
uniform vec4 wind;    // how far it has drifted (x, z), time in seconds, how closed the deck is
float landAt(vec2 p) { return texture2DLodEXT(landMap, clamp((p - rect.xy) * rect.zw, 0.004, 0.996), 0.0).r; }
/** Noise in space from the flat noise of the sky: two slices of it, somewhere else for every height. */
float puffs(vec3 p, float size, float lod) {
  float h = p.y / size * 3.2, i = floor(h), f = h - i; f = f * f * (3.0 - 2.0 * f);
  vec2 q = p.xz / (size * 4.0);
  return mix(texture2DLodEXT(noiseTex, q + i * vec2(0.371, 0.713), lod).g, texture2DLodEXT(noiseTex, q + (i + 1.0) * vec2(0.371, 0.713), lod).g, f);
}
/** Large forms of the bank at a place: how much of it is there (x), its top (y) and its base (z). */
vec3 bank(vec2 p) {
  vec3 n = texture2DLodEXT(noiseTex, (p - wind.xy * 0.6) / 14000.0, 0.0).rgb, m = texture2DLodEXT(noiseTex, (p - wind.xy) / 4200.0 + 0.31, 1.0).rgb;
  float gate = 2600.0 * exp(-pow((p.y - 5200.0) / 1100.0, 2.0));                 // through the Golden Gate it reaches farther in
  float front = layer.x + gate + (n.r - 0.5) * 3400.0 + (m.r - 0.5) * 1500.0 + 1800.0 * wind.w;
  float much = 1.0 - smoothstep(front - 1500.0, front + 500.0, p.x), g = landAt(p);
  float top = layer.z - (1.0 - much) * 90.0 + (n.g - 0.45) * 120.0 + (m.g - 0.45) * 70.0;
  // it climbs the ridge and hangs over the far side
  top = max(top, g + 70.0 * much - 12.0);
  return vec3(much, top, layer.y + (m.r - 0.5) * 60.0 + (1.0 - much) * 25.0);
}
float dense(vec3 p, vec3 b, float lod, float fine) {
  float shape = smoothstep(0.0, 75.0, b.y - p.y) * smoothstep(0.0, 45.0, p.y - b.z) * b.x;
  if (shape <= 0.002) return 0.0;
  vec3 q = vec3(p.x - wind.x, p.y - wind.z * 0.8, p.z - wind.y);
  float a = puffs(q, 420.0, lod), c = fine > 0.5 ? puffs(q + vec3(37.0, wind.z * 1.5, 11.0), 95.0, max(lod - 1.0, 0.0)) : 0.5;
  float hole = 1.0 - clamp((a * 0.64 + c * 0.36 - 0.2) * 1.8, 0.0, 1.0), eat = mix(mix(0.95, 0.55, b.x), 0.22, wind.w * b.x);
  return clamp((shape - hole * eat) / max(1.0 - eat * 0.55, 0.05), 0.0, 1.0);
}`;

/** Light that the fog sends towards the eye (rgb) and what it lets through (a), at half the scene's width and height. */
const FOG = /* glsl */ `
precision highp float; precision highp sampler2D;
varying vec2 vUV;
uniform vec4 proj; uniform vec4 size; uniform vec2 jitter;
uniform sampler2D aoMap; uniform sampler2D skyLut;
uniform vec3 right; uniform vec3 up; uniform vec3 ahead; uniform vec3 eye;
uniform vec3 sun; uniform vec3 sunCol; uniform vec3 night; uniform vec4 hazeLight; uniform vec4 air; uniform vec3 glow; uniform float seed;
${FIELD}
${HAZE_GLSL}
float hg(float mu, float g) { float d = 1.0 + g * g - 2.0 * g * mu; return (1.0 - g * g) / (12.566371 * d * sqrt(d)); }
void main() {
  gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
  ivec2 t = min(ivec2(gl_FragCoord.xy) * 2, ivec2(size.xy) - 1);
  float z = texelFetch(aoMap, t, 0).b;
  vec3 v = vec3(((vec2(t) + 0.5) * size.zw * 2.0 - 1.0 - jitter) / proj.xy, 1.0);
  float far = length(v); vec3 d = (right * v.x + up * v.y + ahead * v.z) / far;
  float end = z > 50000.0 ? 16000.0 : z * far;
  // only the part of the ray between the lowest base and the highest top, and west of the front
  float lo = layer.y - 45.0, hi = max(layer.z + 95.0, 360.0), t0 = 0.0, t1 = end;
  if (abs(d.y) > 1e-4) { float a = (lo - eye.y) / d.y, b = (hi - eye.y) / d.y; t0 = max(t0, min(a, b)); t1 = min(t1, max(a, b)); } else if (eye.y < lo || eye.y > hi) return;
  float edge = layer.x + 5600.0;
  if (abs(d.x) > 1e-4) { float a = (edge - eye.x) / d.x; if (d.x > 0.0) t1 = min(t1, a); else t0 = max(t0, a); } else if (eye.x > edge) return;
  if (t1 <= t0) return;
  float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238 * seed, vec2(0.06711056, 0.00583715))));
  float mu = dot(d, sun);
  // light that has turned many times in the drops comes from everywhere; the first turns keep to the sun's direction
  float p1 = 0.75 * hg(mu, 0.72) + 0.25 * hg(mu, -0.2), p2 = hg(mu, 0.35), p3 = 0.0796;
  vec3 zenith = skyLookup(skyLut, vec3(0.0, 1.0, 0.0), hazeLight.xy), low = skyLookup(skyLut, normalize(vec3(-sun.x, 0.25, -sun.z)), hazeLight.xy), rim = skyLookup(skyLut, normalize(vec3(sun.x, 0.3, sun.z)), hazeLight.xy);
  vec3 above = zenith * 0.45 + low * 0.3 + rim * 0.25 + glow;
  vec3 sum = vec3(0.0); float T = 1.0, mean = 0.0, weight = 0.0;
  const float N = 36.0, C = 160.0;
  float ratio = pow((t1 + C) / (t0 + C), 1.0 / N), s = (t0 + C) * pow(ratio, n) - C, was = t0;
  for (float i = 0.0; i < N; i += 1.0) {
    if (s > t1) break;
    vec3 p = eye + d * s; float step = s - was + (i < 0.5 ? 0.0 : 0.0);
    step = max(step, 1.0); was = s;
    vec3 b = bank(p.xz);
    float k = dense(p, b, clamp(log2(step / 6.0), 0.0, 6.0), step < 260.0 ? 1.0 : 0.0);
    if (k > 0.003) {
      float od = k * layer.w * step, through = exp(-od);
      float rise = clamp((b.y - p.y) / max(b.y - b.z, 60.0), 0.0, 1.0);
      // the way to the sun: up to the top, and a look at the next puff in its direction
      float next = dense(p + sun * 55.0, b, 2.0, 0.0), deep = layer.w * (55.0 * next + 0.45 * min(max(b.y - p.y - 55.0 * sun.y, 0.0) / max(sun.y, 0.09), 900.0));
      float thin = texture2DLodEXT(noiseTex, (p.xz - wind.xy) / 1900.0, 0.0).g * 0.6 + texture2DLodEXT(noiseTex, (p.xz - wind.xy * 1.3) / 610.0 + 0.4, 0.0).g * 0.4;
      float under = mix(1.0, 0.4 + 1.2 * smoothstep(0.34, 0.66, thin), rise);
      vec3 light = sunCol * (exp(-deep) * p1 + 0.5 * exp(-deep * 0.35) * p2 + 0.42 * exp(-deep * 0.11) * p3 * mix(1.0, 0.75 * under, rise)) * 2.6
        + above * mix(1.0, 0.33, rise) * (0.65 + 0.35 * (1.0 - k)) * under + night * mix(0.3, 1.0, rise) * mix(1.0, under, 0.7) * smoothstep(-5200.0, -1500.0, p.x);
      sum += T * (1.0 - through) * light;
      mean += T * (1.0 - through) * s; weight += T * (1.0 - through);
      T *= through;
      if (T < 0.012) { T = 0.0; break; }
    }
    s = (s + C) * ratio - C;
  }
  if (weight < 1e-4) return;
  float a = 1.0 - T;
  // drops scatter all colours alike, and what has turned many times between them has lost some of its colour
  sum = mix(vec3(dot(sum, vec3(0.2126, 0.7152, 0.0722))), sum, 0.72);
  // the air in front of the fog
  vec3 c = applyHaze(sum / weight, eye, eye + d * (mean / weight), skyLut, hazeLight, air, glow);
  gl_FragColor = vec4(min(c * a, vec3(200.0)), T);
}`;

/** How much of the sun the fog keeps from the ground, for the plane at sea level seen along the sun's rays. */
const SHADE = /* glsl */ `
precision highp float; precision highp sampler2D;
varying vec2 vUV;
uniform vec3 sun; uniform vec4 area;
${FIELD}
void main() {
  vec2 q = area.xy + vUV * area.zw; float y = max(sun.y, 0.07), od = 0.0, lo = layer.y - 45.0, hi = max(layer.z + 95.0, 360.0), step = (hi - lo) / 9.0;
  for (float i = 0.5; i < 9.0; i += 1.0) { vec3 p = vec3(q.x, lo + step * i, q.y); p.xz += sun.xz * (p.y / y); od += dense(p, bank(p.xz), 3.0, 0.0) * step / y; }
  gl_FragColor = vec4(exp(-od * layer.w * 0.5), 0.0, 0.0, 1.0);
}`;

/** Heights of the ground, averaged over 60 m: the fog flows over hills, not over kerbs. */
const LAND = /* glsl */ `
precision highp float; precision highp sampler2D;
varying vec2 vUV; uniform sampler2D skyMap;
void main() { float s = 0.0; for (int j = 0; j < 6; j++) for (int i = 0; i < 6; i++) s += texture2DLodEXT(skyMap, vUV + (vec2(float(i), float(j)) - 2.5) / 6.0 / 96.0, 0.0).b; gl_FragColor = vec4(s / 36.0, 0.0, 0.0, 1.0); }`;

/** For APPLY in postShaders.ts: the four rays around a pixel, those that ended at the same distance count, and the fog's shadow on what the sun lights. */
export const FOG_APPLY = /* glsl */ `
uniform sampler2D fogMap; uniform sampler2D shadeMap;
uniform vec4 fogUse;   // 1: there is fog, how much its shadow counts, its base, its top
uniform vec4 fogArea; uniform vec3 fogSun; uniform vec3 right; uniform vec3 up; uniform vec3 ahead; uniform vec3 eye;
vec4 fogAt(float z) {
  vec2 g = (gl_FragCoord.xy - 0.5) * 0.5, f = fract(g); ivec2 i = ivec2(g), last = textureSize(fogMap, 0) - 1, full = ivec2(size.xy) - 1;
  vec4 sum = vec4(0.0); float w = 0.0;
  for (int k = 0; k < 4; k++) {
    ivec2 o = ivec2(k & 1, k >> 1), q = min(i + o, last);
    float d = texelFetch(aoMap, min(q * 2, full), 0).b, e = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y) / (0.015 + abs(d - z) / max(z, 1.0)) + 1e-4;
    sum += texelFetch(fogMap, q, 0) * e; w += e;
  }
  return sum / w;
}
float fogShade(vec2 uv, float z) {
  if (z > 50000.0) return 1.0;
  vec3 v = viewAt(uv, z), p = eye + right * v.x + up * v.y + ahead * v.z;
  vec2 q = (p.xz - fogSun.xz * (p.y / max(fogSun.y, 0.07)) - fogArea.xy) / fogArea.zw;
  float s = texture2D(shadeMap, clamp(q, 0.002, 0.998)).r;
  return mix(1.0, s, fogUse.y * clamp((fogUse.w - p.y) / max(fogUse.w - fogUse.z, 1.0), 0.0, 1.0));
}`;

const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v)), mix = (a: number, b: number, t: number) => a + (b - a) * t;
const smooth = (a: number, b: number, v: number) => { const t = clamp((v - a) / (b - a)); return t * t * (3 - 2 * t); };
const LAND_N = 96, SHADE_N = 160;

interface Eye { right: Vector3; up: Vector3; ahead: Vector3; at: Vector3 }

export class Fog {
  /** there is fog near enough to matter */
  on = false;
  private readonly fx: { land: EffectWrapper; shade: EffectWrapper; fog: EffectWrapper };
  private readonly land: RenderTargetWrapper;
  private readonly shade: RenderTargetWrapper;
  private map: RenderTargetWrapper | null = null;
  private known = false;
  private time = 0;
  private frame = 0;
  private readonly layer = [0, 0, 0, 0];
  private readonly area: [number, number, number, number];

  constructor(private readonly engine: Engine, private readonly env: Env, private readonly sky: Sky) {
    const make = (name: string, fragmentShader: string, uniformNames: string[], samplerNames: string[]) => new EffectWrapper({ engine, name, fragmentShader, uniformNames, samplerNames });
    const field = ["rect", "layer", "wind"];
    this.fx = {
      land: make("fogLand", LAND, [], ["skyMap"]),
      shade: make("fogShade", SHADE, [...field, "sun", "area"], ["noiseTex", "landMap"]),
      fog: make("fog", FOG, [...field, "proj", "size", "jitter", "right", "up", "ahead", "eye", "sun", "sunCol", "night", "hazeLight", "air", "glow", "seed"], ["aoMap", "skyLut", "noiseTex", "landMap"]),
    };
    const flat = (n: number) => engine.createRenderTargetTexture({ width: n, height: n }, { type: Constants.TEXTURETYPE_HALF_FLOAT, format: Constants.TEXTUREFORMAT_RGBA, samplingMode: Constants.TEXTURE_BILINEAR_SAMPLINGMODE, generateDepthBuffer: false, generateMipMaps: false });
    this.land = flat(LAND_N);
    this.shade = flat(SHADE_N);
    const [x0, z0, x1, z1] = env.lampRect;
    this.area = [x0 - 1200, z0 - 1200, x1 - x0 + 2400, z1 - z0 + 2400];
  }

  get ready(): boolean { return Object.values(this.fx).every((f) => f.effect.isReady()); }

  resize(w: number, h: number): void {
    this.map?.dispose();
    this.map = this.engine.createRenderTargetTexture({ width: Math.max(1, Math.ceil(w / 2)), height: Math.max(1, Math.ceil(h / 2)) },
      { type: Constants.TEXTURETYPE_HALF_FLOAT, format: Constants.TEXTUREFORMAT_RGBA, samplingMode: Constants.TEXTURE_NEAREST_SAMPLINGMODE, generateDepthBuffer: false, generateMipMaps: false });
  }

  update(dt: number): void {
    const m = this.env.marine, deck = smooth(0.4, 0.85, m);
    this.time += dt;
    this.on = m > 0.02 && this.env.skyMap !== null;
    this.layer[0] = mix(-7600, 4600, m);
    this.layer[1] = mix(70, 175, deck);
    this.layer[2] = mix(250, 330, deck);
    this.layer[3] = 0.02;
  }

  private field(e: Effect): void {
    const [x0, z0, x1, z1] = this.env.lampRect, [a, b, c, d] = this.layer, t = this.time;
    e.setFloat4("rect", x0, z0, 1 / (x1 - x0), 1 / (z1 - z0));
    e.setFloat4("layer", a, b, c, d);
    e.setFloat4("wind", t * 13, t * 2.5, t, smooth(0.45, 0.8, this.env.marine));
    e.setTexture("noiseTex", this.sky.noise);
    e._bindTexture("landMap", this.land.texture);
  }

  /** Draws the fog of this picture; `ao`: its blue channel has the distances. */
  render(pass: (fx: EffectWrapper, out: RenderTargetWrapper, bind: (e: Effect) => void) => void, view: (e: Effect) => void, eye: Eye, ao: InternalTexture, seed: number): void {
    const { fx, sky, env } = this, L = sky.lightDir, n = Math.hypot(L.x, L.z) || 1, air = hazeAir(env);
    if (!this.known) {
      if (!env.skyMap?.isReady()) return;
      pass(fx.land, this.land, (e) => e.setTexture("skyMap", env.skyMap));
      this.known = true;
    }
    if (this.frame++ % 3 === 0) pass(fx.shade, this.shade, (e) => {
      this.field(e);
      e.setFloat3("sun", L.x, L.y, L.z);
      e.setFloat4("area", ...this.area);
    });
    pass(fx.fog, this.map!, (e) => {
      view(e);
      this.field(e);
      this.axes(e, eye);
      e._bindTexture("aoMap", ao);
      e.setTexture("skyLut", sky.lut);
      e.setFloat3("sun", L.x, L.y, L.z);
      e.setFloat3("sunCol", sky.lightColor.r, sky.lightColor.g, sky.lightColor.b);
      // from below: the lit streets of the whole city
      e.setFloat3("night", 0.0066 * env.night, 0.0054 * env.night, 0.0045 * env.night);
      e.setFloat4("hazeLight", L.x / n, L.z / n, 0, 0);
      e.setFloat4("air", air[0], air[1], air[2], 0);
      e.setFloat3("glow", sky.glow.r, sky.glow.g, sky.glow.b);
      e.setFloat("seed", seed);
    });
  }

  private axes(e: Effect, { right, up, ahead, at }: Eye): void {
    e.setFloat3("right", right.x, right.y, right.z);
    e.setFloat3("up", up.x, up.y, up.z);
    e.setFloat3("ahead", ahead.x, ahead.y, ahead.z);
    e.setFloat3("eye", at.x, at.y, at.z);
  }

  /** What FOG_APPLY needs. */
  bind(e: Effect, eye: Eye): void {
    const on = this.on && this.known, L = this.sky.lightDir;
    e.setFloat4("fogUse", on ? 1 : 0, on && L.y > 0 ? 1 - this.env.night : 0, this.layer[1], this.layer[2]);
    e.setFloat4("fogArea", ...this.area);
    e.setFloat3("fogSun", L.x, L.y, L.z);
    this.axes(e, eye);
    e._bindTexture("fogMap", this.map!.texture);
    e._bindTexture("shadeMap", this.shade.texture);
  }
}
