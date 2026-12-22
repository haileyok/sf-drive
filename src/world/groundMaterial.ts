import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import type { Sky } from "../core/sky";
import { mapUv } from "../core/extent";
import { sunName } from "../core/sunName";
import type { EffectFallbacks } from "@babylonjs/core/Materials/effectFallbacks";
import { LAWN_GLSL } from "./lawn";
import { CITY_LIGHT_GLSL, bindCityLight, CITY_LIGHT_SAMPLERS, CITY_LIGHT_UNIFORMS } from "./cityLight";
import { GROUND_GLSL } from "../core/movers";

/** Ground kinds, as written into the `kind` vertex attribute by the tile worker. */
export const KINDS = ["asphalt", "sidewalk", "sidewalk_brick", "curb", "lot", "grass", "dirt", "rock", "path", "structure", "far", "patch", "tar", "bed", "paint_white", "paint_yellow", "paint_red", "paint_green", "tactile", "ramp"] as const;

export interface GroundTextures {
  /** distance to kerb and buildings, age of the asphalt (pipeline/roadwear.py) */
  road: BaseTexture;
  color: BaseTexture;
  detail: BaseTexture;
  aerial: BaseTexture;
}

/** Layers of the texture arrays (tools/pack_ground.py), with the metres each scan covers. */
export const GROUND_LAYERS = 21;

const FRAG = /* glsl */ `
precision highp sampler2DArray;
uniform sampler2DArray gColor; uniform sampler2DArray gDetail; uniform sampler2D gAerial; uniform sampler2D gNoise; uniform sampler2D gRoad;
varying vec2 vGuv; varying float vKind;
${CITY_LIGHT_GLSL}
vec3 g_albedo; vec3 g_normal; float g_rough; float g_ao; float g_spec; float g_lawn = 0.0; float g_leafy = 0.0; float g_wet = 0.0; float g_glow = 0.0; vec3 g_beyond = vec3(0.0);
const vec3 STATION = vec3(0.150, 0.140, 0.118);
// what a drizzle does to the spot (wetSurf), said by each surface: how much lower it lies than what is around it, in the noise's unit; what is left of its
// colour when it is soaked, and its roughness under a film of water
float g_hollow = 0.0, g_soak = 0.50, g_film = 0.36;
#ifdef SFGROUND_FULL
// How large a pixel is on the ground, set first of all; what is finer than that isn't read, its average is used instead. g_px: its short side in
// metres (0.01 at 14 m), g_fine: 1 where bumps show, up to 7 .. 12 m, g_near: 1 where stones and cracks show, up to 14 .. 26 m, then 0;
// g_noise: the level of the noise for one period per metre
float g_px, g_near, g_fine, g_noise;
// the average roughness of each scan
const float ROUGH[21] = float[21](0.93, 0.77, 0.78, 0.57, 0.52, 0.26, 0.47, 0.66, 0.68, 0.66, 0.88, 0.88, 0.77, 0.76, 0.76, 0.52, 0.53, 0.93, 0.16, 0.50, 0.66);

struct Surf { vec3 c; vec2 n; float r; float h; };
// colours are stored around 0.3 linear, so that a tint is the real average albedo
Surf unpack(vec4 c, vec4 d) { return Surf(pow(c.rgb, vec3(2.2)) / 0.3, d.xy * 2.0 - 1.0, d.z, c.a); }
Surf mixS(Surf a, Surf b, float k) { return Surf(mix(a.c, b.c, k), mix(a.n, b.n, k), mix(a.r, b.r, k), mix(a.h, b.h, k)); }
// temporal anti-aliasing averages many samples per pixel, so the textures can be read sharper than usual
// the colour alone
vec3 tone(float l, vec2 uv, float bias) { return pow(texture2D(gColor, vec3(uv, l), bias - 0.6).rgb, vec3(2.2)) / 0.3; }
Surf layer(float l, vec2 uv, float bias) {
  vec4 d = vec4(0.5, 0.5, ROUGH[int(l)], 0.5);
  if (g_fine > 0.0) d = mix(d, texture2D(gDetail, vec3(uv, l), bias - 0.4), g_fine);
  return unpack(texture2D(gColor, vec3(uv, l), bias - 0.6), d);
}
vec2 rot(vec2 p, float a) { float s = sin(a), c = cos(a); return vec2(c * p.x - s * p.y, s * p.x + c * p.y); }
vec2 unrot(vec2 n, float a) { return rot(n, -a); }
// With the sun near the horizon the bumps shade each other, so that they catch far less of it than a normal map alone would say. up: sun over the surface
vec3 relief(vec3 n, vec3 N, float up) { return normalize(mix(N, n, mix(0.30, 1.0, smoothstep(0.02, 0.36, up)))); }
// The noise without the card's own choice of a level, which costs several reads at a flat angle. l: log2 of the periods per metre
float noiseF(vec2 q, float l) { return textureLod(gNoise, q, g_noise + l).r; }
float noise0(vec2 q) { return textureLod(gNoise, q, 0.0).r; }
float hash1(float n) { return fract(sin(n * 91.345) * 47453.5453); }
float hash2(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
${LAWN_GLSL}
vec3 aerialAt(vec2 p) { return texture2D(gAerial, ${mapUv("p")}).rgb; }

// A read with gradients of one's own costs the card several times a plain one (0.2 ms of a street at noon). Where all four pixels it works on together
// see one piece of a picture both give the same. o: what is the same all over a piece
bool whole(vec2 o) {
  vec2 e = abs(dFdx(o)) + abs(dFdy(o)); float u = e.x + e.y > 0.0 ? 1.0 : 0.0;
  u = max(u, abs(dFdx(u))); u = max(u, abs(dFdy(u)));                       // the pixel across the corner as well
  return u < 0.5;
}
// A scan without its repeat: two copies shifted by amounts that change from place to place, blended where the picture allows it.
Surf wide(float l, vec2 uv, float where) {
  float k = where * 9.0, i = floor(k), f = fract(k);
  vec2 dx = dFdx(uv) * 0.66, dy = dFdy(uv) * 0.66;
  vec2 a = vec2(hash1(i + l * 7.0), hash1(i + 31.7 + l)), b = vec2(hash1(i + 1.0 + l * 7.0), hash1(i + 32.7 + l));
  // the nearer of the two first: where it covers all of the other whatever that shows, the other is not read (a third of the ground)
  if (f > 0.5) { vec2 t = a; a = b; b = t; f = 1.0 - f; }
  bool one = whole(a); a += uv; b += uv;
  vec4 ca = one ? texture2D(gColor, vec3(a, l), -0.6) : textureGrad(gColor, vec3(a, l), dx, dy), cb = ca; float m = 0.0;
  if (f + 0.22 * (1.0 - ca.a) > 0.3) { cb = one ? texture2D(gColor, vec3(b, l), -0.6) : textureGrad(gColor, vec3(b, l), dx, dy); m = smoothstep(0.3, 0.7, f + 0.22 * (cb.a - ca.a)); }
  vec4 d = vec4(0.5, 0.5, ROUGH[int(l)], 0.5);
  if (g_fine > 0.0) {
    vec4 e = m >= 0.98 ? vec4(0.0) : one ? texture2D(gDetail, vec3(a, l), -0.6) : textureGrad(gDetail, vec3(a, l), dx, dy);
    if (m > 0.02) { vec4 g = one ? texture2D(gDetail, vec3(b, l), -0.6) : textureGrad(gDetail, vec3(b, l), dx, dy); e = m < 0.98 ? mix(e, g, m) : g; }
    d = mix(d, e, g_fine);
  }
  return mixS(unpack(ca, d), unpack(cb, d), m);
}

// x: metres to the kerb, positive on the road; y: metres to the nearest building; z: age of the asphalt, on open ground how bare it is (lawn.ts)
// w: 8 if the gutter is a strip of concrete, plus the colour of the kerb: 0 bare, 1 red, 2 yellow, 3 white, 4 green, 5 blue
vec4 roadAt(vec2 p) {
  vec3 r = textureLod(gRoad, ${mapUv("p")}, 0.0).rgb;
  return vec4((r.r * 255.0 - 128.0) * 0.05, r.g * 12.75, r.b, 0.0);
}
float kerbCode(vec2 p) {
  ivec2 s = textureSize(gRoad, 0);
  return floor((255.0 - texelFetch(gRoad, clamp(ivec2(${mapUv("p")} * vec2(s)), ivec2(0), s - 1), 0).a * 255.0) / 8.0 + 0.5);
}

// How much of a pixel w wide a line of half width hw covers, d away from its middle. It never fades, it only gets thinner.
float cover(float d, float hw, float w) { return clamp((min(d + 0.5 * w, hw) - max(d - 0.5 * w, -hw)) / w, 0.0, 1.0); }
vec2 width2(vec2 uv) { vec2 x = dFdx(uv), y = dFdy(uv); return max(sqrt(x * x + y * y) * 0.8, vec2(1e-4)); }

// Gum, cracks, stains and light specks (pipeline/ground_marks.py) at 1/4 m of the picture per slab. x gum, y crack, z stain, w light speck.
vec4 marks(vec2 q, vec2 dx, vec2 dy, bool one) { return one ? texture2D(gColor, vec3(q, 19.0), -0.6) : textureGrad(gColor, vec3(q, 19.0), dx * 0.66, dy * 0.66); }

// Leaves, crumbs and twigs: the picture's alpha says from which amount on a thing is there. much: 0 swept .. 1 a drift.
void litter(vec2 p, float much) {
  vec2 q = rot(p, 0.6) / 2.4;                                                          // before the way out: the card needs it from all four pixels
  if (much < 0.03) return;
  float t = 1.0 - much, w = max(length(dFdx(p)), length(dFdy(p)));
  float near = 1.0 - smoothstep(0.004, 0.022, w), k = 0.42 * much * much * much;      // beyond that a leaf is smaller than a pixel: use the average
  if (near <= 0.0) { g_wet *= 1.0 - k; g_albedo = mix(g_albedo, vec3(0.168, 0.122, 0.0635), k); g_rough = mix(g_rough, 0.78, k); g_ao = mix(g_ao, 1.0, k); return; }
  vec4 c = texture2D(gColor, vec3(q, 18.0), -0.69);
  if (c.a < t - 0.35 && near >= 1.0) return;                                          // nothing here, and nothing close enough to shade it
  vec3 d = texture2D(gDetail, vec3(q, 18.0), -0.49).rgb;
  k = mix(k, smoothstep(t - 0.04, t + 0.04, c.a), near);
  g_albedo *= 1.0 - 0.6 * smoothstep(t - 0.05, t + 0.22, d.z) * near;
  vec3 leaf = pow(c.rgb, vec3(2.2)); leaf = mix(leaf, vec3(dot(leaf, vec3(0.33))) * vec3(1.05, 0.98, 0.86), 0.32) * mix(0.95, 0.60, min(1.0, cityWet.x * 2.0)) * (1.0 - 0.74 * g_leafy); g_wet *= 1.0 - k;    // between ivy they lie in its shade
  g_albedo = mix(g_albedo, leaf, k); g_rough = mix(g_rough, 0.78, k); g_ao = mix(g_ao, 1.0, k);
  vec2 n = unrot(d.xy * 2.0 - 1.0, 0.6) * near; g_normal = mix(g_normal, vec3(n.x, 0.0, n.y) * 0.8, k);
}

// what stands for the road's data (roadAt) on asphalt that no street has: old, never swept. w below zero: paint is older there as well
// some lots have been given a black coat in the last years. x: 1.65 m from a kerb is where cars drip
const vec3 LOT_TINT = vec3(0.93, 0.925, 0.905);
vec4 lotRoad(vec2 p) { return vec4(1.65, 9.0, mix(0.10, 0.62, smoothstep(0.42, 0.50, noiseF(p * 0.0052 + 0.8, -7.59))) + 0.36 * (noiseF(p * 0.027 + 0.3, -5.21) - 0.5), -1.0); }

void asphaltSurf(vec2 p, vec4 road) {
  float big = noiseF(p * 0.0137, -6.19), mid = noiseF(p * 0.071 + 0.37, -3.82), fine = noiseF(p * 0.43 + 0.11, -1.22);
  float age = clamp(road.z * 0.85 + 0.08 + (mid - 0.5) * 0.30 + (big - 0.5) * 0.3, 0.0, 1.0);
  // black and even when new; then grey; pale with the stones showing at the end
  float w = smoothstep(0.08, 0.36, age);
  float bare = 0.6 * smoothstep(0.35, 0.85, age + (fine - 0.5) * 0.5);
  vec3 ca = vec3(0.050, 0.051, 0.053), cb = mix(vec3(0.086, 0.086, 0.085), vec3(0.142, 0.139, 0.133), smoothstep(0.25, 0.95, age)), cc = vec3(0.118, 0.115, 0.108);
  Surf s = Surf(mix(ca * 0.97, mix(cb * 0.963, cc * 0.88, bare), w), vec2(0.0), mix(0.66, mix(0.93, 0.77, bare), w), 0.52);        // the averages of the three scans
  if (g_near > 0.0) {
    Surf q = Surf(vec3(0.0), vec2(0.0), 0.8, 0.5);
    if (w < 0.98) { q = wide(9.0, p / 2.1, noiseF(p * 0.017, -5.88)); q.c *= ca; }
    if (w > 0.02) {
      Surf c = wide(0.0, p / 4.04, noiseF(p * 0.011 + 0.6, -6.51)); c.c *= cb;
      if (bare > 0.02) { Surf b = Surf(vec3(0.88), vec2(0.0), 0.77, 0.69); if (g_fine > 0.0) { b = mixS(b, layer(1.0, rot(p, 0.5) / 3.0, 0.0), g_fine); b.n = unrot(b.n, 0.5); } b.c *= cc; c = mixS(c, b, bare); }
      if (w < 0.98) q = mixS(q, c, w); else q = c;
    }
    s = mixS(s, q, g_near);
  }
  // a 30 m scan from above carries what no close-up has: tyre marks, spills, uneven laying
  // (read coarsely: its own grain is a stone of 5 cm)
  float side = float(textureSize(gColor, 0).x);
  vec3 far = textureLod(gColor, vec3(rot(p, 0.35) / 30.0, 2.0), max(log2(max(length(dFdx(p)), length(dFdy(p))) * side / 30.0), log2(side) - 7.4)).rgb;
  float fl = pow(dot(far, vec3(0.333)), 2.2) / 0.3;
  vec3 c = s.c * vec3(0.985, 1.000, 1.005) * mix(1.0, clamp(fl, 0.4, 1.7), 0.75) * (0.88 + 0.24 * big) * (0.95 + 0.10 * fine);
  // drops of oil and tar, spills, droppings; most where cars stand, along the kerb
  float park = 1.0 - smoothstep(1.7, 2.6, road.x);
  vec2 mq = rot(p, 1.1) / 3.656; vec4 m = texture2D(gColor, vec3(mq, 19.0), -0.6);
  float crowd = 0.10 + 0.30 * park + 0.30 * smoothstep(0.45, 0.7, mid);
  float drop = smoothstep(1.0 - crowd - 0.08, 1.0 - crowd + 0.08, m.r);
  c = mix(c, vec3(0.020, 0.019, 0.018), drop * 0.85);
  c *= clamp(1.0 + (m.b - 0.5) * mix(1.0, 3.4, park), 0.35, 1.2);
  c = mix(c, vec3(0.30, 0.29, 0.27), smoothstep(0.62, 0.72, m.a) * 0.7);
  float rough = clamp(s.r * 0.5 + 0.46, 0.72, 0.97) - 0.22 * drop;
  float ao = mix(0.78, 1.0, smoothstep(0.1, 0.6, s.h));
  // some gutters are a strip of concrete that the asphalt laps over
  if (road.x < 0.75 && road.x > -0.4 && road.w > 7.5) {
    float rim = road.x + (fine - 0.5) * 0.05 + (noiseF(p * 2.9, 1.54) - 0.5) * 0.03;
    Surf g = Surf(vec3(0.97), vec2(0.0), 0.8, 0.5); float dirt = 0.55;
    if (g_near > 0.0) { g = mixS(g, layer(14.0, rot(p, 0.3) / 2.12, 0.0), g_near); dirt = mix(dirt, texture2D(gColor, vec3(p / 3.1, 15.0), -0.5).g, g_near); }
    vec3 con = g.c * vec3(0.205, 0.196, 0.178) * mix(0.55, 1.1, smoothstep(0.35, 0.75, dirt)) * clamp(1.0 + (m.b - 0.5) * 3.0, 0.4, 1.2);
    float k = 1.0 - smoothstep(0.50, 0.515, rim);
    c = mix(c, vec3(0.018), (1.0 - k) * (1.0 - smoothstep(0.52, 0.55, rim)) * 0.7);
    c = mix(c, con, k); s.n = mix(s.n, g.n * 0.8, k); rough = mix(rough, 0.93, k); ao = mix(ao, 1.0, k);
  }
  // the gutter collects dust and grit; the last hand's breadth stays damp and black
  float gut = (1.0 - smoothstep(0.02, 0.62, road.x + (mid - 0.5) * 0.5 + (fine - 0.5) * 0.3)) * step(-0.5, road.x);
  if (gut > 0.01) {
    float heap = smoothstep(0.30, 0.68, noiseF(p * 0.31 + 0.8, -1.69) * 0.6 + fine * 0.4);
    Surf l = Surf(vec3(0.97), vec2(0.0), 0.8, 0.5); if (g_near > 0.0) l = mixS(l, layer(13.0, p / 1.7, 0.0), g_near);
    c = mix(c, l.c * mix(vec3(0.105, 0.094, 0.077), vec3(0.150, 0.132, 0.104), heap), gut * (0.22 + 0.55 * heap));
    s.n = mix(s.n, l.n * 0.8, gut * heap); rough = mix(rough, 0.96, gut);
    c *= 1.0 - 0.55 * (1.0 - smoothstep(0.0, 0.10, road.x + (fine - 0.5) * 0.08)) * step(-0.3, road.x);
  }
  g_albedo = c; g_rough = rough; g_normal = vec3(s.n.x, 0.0, s.n.y) * 0.9; g_ao = ao; g_spec = 0.2;
  g_hollow = 0.16 * (0.5 - s.h); g_soak = 0.55; g_film = 0.27 - 0.08 * drop;
}
float gutterLeaves(vec2 p, vec4 road) {
  float where = noiseF(p * 0.043 + 0.21, -4.54), fine = road.x < 0.61 ? noiseF(p * 0.52 + 0.4, -0.94) : 0.5;
  float near = 1.0 - smoothstep(0.03, 0.42, road.x + (fine - 0.5) * 0.35);
  return clamp(near * (0.42 + 0.95 * smoothstep(0.38, 0.72, where)) + 0.10 + 0.22 * smoothstep(0.5, 0.75, where) - 0.05 * min(road.x, 3.0), 0.0, 0.97) * step(-0.5, road.x);
}

// Trenches refilled with whatever the crew brought that day.
void patchSurf(vec2 uv, vec2 p, vec4 road) {
  float tone = floor(uv.y / 64.0);
  float l = tone < 3.0 ? 9.0 : tone < 6.0 ? 1.0 : 0.0;
  Surf s = layer(l, rot(p, 1.3 + tone) / (l == 0.0 ? 4.04 : l == 1.0 ? 3.0 : 2.1), 0.0);
  float mid = noiseF(p * 0.09 + 0.6, -3.47);
  g_albedo = s.c * mix(0.040, 0.150, tone / 7.0) * vec3(1.0, 0.985, 0.96) * (0.8 + 0.4 * mid);
  g_albedo *= clamp(1.0 + (texture2D(gColor, vec3(p / 3.656, 19.0), -0.5).b - 0.5) * 2.0, 0.5, 1.2);
  g_rough = clamp(s.r * 0.5 + 0.45, 0.72, 0.97); g_normal = vec3(unrot(s.n, 1.3 + tone), 0.0).xzy; g_ao = 1.0; g_spec = 0.2;
  g_hollow = 0.05 + 0.16 * (0.5 - s.h); g_soak = 0.55; g_film = 0.25;              // the trench has settled
}

// Cells of a worn out road: x how far to the nearest crack, y how far to the one after that (both in cells), z a number for the cell.
// Some of the walls between two cells have not cracked yet: they are left out.
vec3 cells(vec2 q) {
  vec2 i = floor(q), f = q - i, near = vec2(0.0), to = vec2(0.0); float m = 9.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 o = vec2(float(x), float(y)); float h = hash2(i + o); vec2 r = o + 0.12 + 0.76 * vec2(h, fract(h * 57.31)) - f; float d = dot(r, r);
    if (d < m) { m = d; near = o; to = r; }
  }
  vec2 e = vec2(1.0);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    if (x == 0 && y == 0) continue;
    vec2 o = near + vec2(float(x), float(y)); float h = hash2(i + o); vec2 r = o + 0.12 + 0.76 * vec2(h, fract(h * 57.31)) - f;
    if (fract(h * 13.7 + hash2(i + near) * 13.7) < 0.24) continue;
    float d = dot(0.5 * (to + r), normalize(r - to)); if (d < e.x) e = vec2(d, e.x); else e.y = min(e.y, d);
  }
  return vec3(e, hash2(i + near + 7.7));
}

// Cracks, on strips that repeat the asphalt under them, so that the crack can be as ragged as we like without a hard edge. uv.x: metres along the strip,
// uv.y: -1 .. 1 across it, plus 0 for a crack that the city has sealed, 4 for an open one, 8 for a patch where the road has gone to pieces,
// 12 + 4 * tone for the joint of a refilled trench (which lies where v is positive), 44 + 4 * tone for a sealed crack across such a trench.
void tarSurf(vec2 uv, vec2 p, vec4 road) {
  float code = floor((uv.y + 2.0) * 0.25), v = uv.y - 4.0 * code, s = uv.x;
  if (code > 2.5) code = 0.0;
  // which way across is, how many metres half the strip measures there, and how many a pixel
  vec2 px = dFdx(p), py = dFdy(p), dv = vec2(dFdx(uv.y), dFdy(uv.y));
  float det = px.x * py.y - px.y * py.x; det = abs(det) < 1e-12 ? 1e-12 : det;
  vec2 side = vec2(dv.x * py.y - dv.y * px.y, dv.y * px.x - dv.x * py.x) / det; float W = 1.0 / max(length(side), 0.5); side *= W;
  float w = max(length(dv) * W, 0.0012), close = 1.0 - smoothstep(0.003, 0.012, w), n = noiseF(p * 5.3 + 0.3, 2.41);
  if (code < 0.5) {
    // rubber and bitumen, poured from a wand by somebody who walks along: it swells and thins out, runs into the stones at its rim, stands up a little,
    // shines when the sun is low; tyres rub it off the highest stones and dust greys it
    float one = v > 0.0 ? 0.17 : 0.63, e = 0.66 + 0.55 * (noiseF(vec2(s * 0.42, one), -1.25) - 0.5) + 0.0045 / W * (n - 0.5) * 2.0;
    float k = cover(v * W, e * W, w), x = min(abs(v) / max(e, 0.05), 1.0);
    float old = smoothstep(0.35, 0.70, noiseF(p * 0.047 + 0.4, -4.41)), worn = smoothstep(0.44, 0.66, noiseF(p * 0.9 + 0.7, -0.15) * 0.6 + 0.4 * n) * (0.25 + 0.5 * old);
    vec3 tar = mix(vec3(0.0125, 0.0125, 0.0135), vec3(0.036, 0.035, 0.034), old) * (0.8 + 0.4 * n);
    g_albedo = mix(g_albedo * (1.0 - 0.18 * (1.0 - abs(v))), mix(tar, g_albedo, worn * 0.55), k);
    g_normal = mix(g_normal, g_normal * 0.35 * (1.0 + worn) + vec3(side.x, 0.0, side.y) * (sign(v) * x * x * x * 0.32 * close + (noiseF(p * 1.7 + 0.2, 0.77) - 0.5) * 0.24), k);
    g_rough = mix(g_rough, 0.52 + 0.14 * old + 0.14 * worn, k); g_spec = mix(g_spec, 0.42 - 0.2 * worn, k); g_ao = mix(g_ao, 1.0, k * (1.0 - worn));
    g_soak = mix(g_soak, 0.92, k); g_film = mix(g_film, 0.15, k); g_hollow -= 0.07 * k;
  } else if (code < 1.5) {
    // the road has torn: a jagged line, a few millimetres wide, its rims broken away here and there
    float c = clamp((noiseF(vec2(s * 0.37, 0.23), -1.43) - 0.5) * 1.6 + (noiseF(vec2(s * 2.3, 0.71), 1.20) - 0.5) * 1.1, -0.72, 0.72);
    float d = abs(v - c) * W, thin = clamp(W * 25.0, 0.3, 1.0), hw = (0.0009 + 0.0062 * smoothstep(0.36, 0.72, noiseF(vec2(s * 0.8, 0.47), -0.32) * 0.65 + 0.35 * n)) * thin;
    float k = cover(d, hw, w), rim = (1.0 - smoothstep(hw, hw + 0.013, d)) * smoothstep(0.35, 0.65, n + 0.12) * thin;
    g_albedo = mix(g_albedo * (1.0 - 0.42 * rim), vec3(0.012, 0.011, 0.010), k * 0.95);
    g_normal += vec3(side.x, 0.0, side.y) * sign(c - v) * rim * 0.22 * close;
    g_ao = min(g_ao, 1.0 - 0.75 * k); g_spec *= 1.0 - k; g_rough = mix(g_rough, 1.0, k); g_hollow += 0.10 * rim + 0.18 * k;
  } else {
    // where wheels have bent a tired road too often it breaks into pieces a hand wide, the more the nearer the middle
    float much = (1.0 - smoothstep(0.30, 0.98, abs(v) + (noiseF(p * 0.33 + 0.1, -1.60) - 0.5) * 1.1)); if (much < 0.01) return;
    vec2 q = p / 0.155 + vec2(noiseF(p * 0.83, -0.27), noiseF(p * 0.83 + 0.51, -0.27)) * 1.5 + vec2(n, noiseF(p * 5.3 + 0.81, 2.41)) * 0.34;
    vec3 b = cells(q); float d = b.x * 0.155, more = smoothstep(0.35, 0.65, noiseF(p * 0.71 + 0.33, -0.49)) * much, hw = 0.0007 + 0.0038 * more;
    float k = cover(d, hw, w) * smoothstep(0.02, 0.30, much), rim = (1.0 - smoothstep(hw, hw + 0.006 + 0.016 * more, d)) * much;
    g_albedo *= 1.0 + (b.z - 0.5) * 0.16 * much; g_albedo = mix(g_albedo, vec3(0.036, 0.033, 0.029), rim * (0.30 + 0.45 * more)); g_albedo = mix(g_albedo, vec3(0.012, 0.011, 0.010), k * 0.92);
    g_normal += vec3(b.z - 0.5, 0.0, fract(b.z * 31.7) - 0.5) * 0.09 * much * close;
    g_ao = min(g_ao, 1.0 - 0.7 * k); g_spec *= 1.0 - k; g_rough = mix(g_rough, 1.0, k); g_hollow += 0.06 * much + 0.12 * rim;
  }
}

// Lines, crossings and coloured lanes. Tyres take the paint off the stones that stand up, water and grit take the rest;
// what is left is grey with rubber. How far that has gone differs from street to street.
void paintSurf(int kind, vec2 p, vec4 road, float dist) {
  vec3 stone = g_albedo;
  float px = max(length(dFdx(p)), length(dFdy(p))), h1 = 0.5, h2 = 0.7, grit = 0.5;
  float big = noiseF(p * 0.0061 + 0.13, -7.36), mid = noiseF(p * 0.083 + 0.51, -3.59), fine = noiseF(p * 0.61 + 0.27, -0.71);
  bool lane = kind > 15;
  // 0 fresh .. 1 nearly gone
  float gone = clamp(0.10 + 0.95 * smoothstep(0.30, 0.80, big) + (mid - 0.5) * 0.75 + (fine - 0.5) * 0.35 + (lane ? 0.12 : 0.0) + 0.12 * road.z + (road.w < 0.0 ? 0.10 : 0.0), 0.03, 0.86);
  float left = 1.0 - gone * 0.55;                                            // far away the pattern is smaller than a pixel: how much is left on average
  if (px < 0.16) {
    h1 = texture2D(gColor, vec3(p / 4.04, 0.0), -0.6).a; h2 = texture2D(gColor, vec3(rot(p, 0.5) / 3.0, 1.0), -0.6).a; grit = noiseF(p * 3.1, 1.63);
    float up = h1 * 0.5 + h2 * 0.25 + grit * 0.25;                            // what sticks out is worn first
    float k = 1.0 - smoothstep(-0.10, 0.10, gone * 0.92 - (1.0 - up) - 0.02);
    // chips where the film has let go of the road
    k *= 1.0 - smoothstep(0.60, 0.67, noiseF(p * 2.3 + 0.6, 1.20) * 0.40 + fine * 0.25 + noiseF(p * 7.9, 2.98) * 0.35 + gone * 0.13);
    k *= 1.0 - 0.85 * (1.0 - smoothstep(0.12, 0.28, h2));
    left = mix(k, left, smoothstep(0.03, 0.16, px));
  }
  vec3 tint = kind == 14 ? vec3(0.56, 0.555, 0.535) : kind == 15 ? vec3(0.56, 0.345, 0.055) : kind == 16 ? vec3(0.255, 0.066, 0.050) : vec3(0.085, 0.27, 0.115);
  float grime = clamp(0.25 + 0.75 * gone + (mid - 0.5) * 0.5 + (grit - 0.5) * 0.4, 0.0, 1.0);
  tint *= mix(vec3(1.0), lane ? vec3(0.66, 0.68, 0.70) : vec3(0.60, 0.585, 0.56), grime);
  tint *= 0.80 + 0.40 * mix(h1, 0.5, 0.35);
  g_albedo = mix(stone, tint, left * 0.96);
  g_rough = mix(g_rough, 0.62 + 0.2 * grime, left); g_normal *= 1.0 - 0.35 * left;
  g_soak = mix(g_soak, 0.86, left); g_film = mix(g_film, 0.17, left);              // paint drinks nothing: it only gets slick
}

// Scored concrete: 3 ft squares along the kerb. Everyone looks after the walk in front of his own lot, so every 24 ft there is another mix,
// another age and another finish; single slabs have been broken out and poured anew.
void sidewalkSurf(vec2 uv, vec2 p, float dist, vec4 road) {
  vec2 g = uv / 0.914, id = floor(g), f = g - id - 0.5;
  float lot = floor(uv.x / 7.312), hl = hash1(lot * 1.31 + 3.3), hm = hash1(lot * 0.77 + 71.9);
  float h1 = hash2(id), h3 = hash2(floor(id * vec2(0.5, 1.0)) + 17.3), h4 = hash2(id + 41.9), h5 = hash2(id + 5.1);
  // slabs that were broken out and poured anew: runs of one to four, rarely two rows
  vec2 part = vec2(floor(id.x / 6.0), floor(id.y / 3.0)), at = id - part * vec2(6.0, 3.0); float hr = hash2(part + 17.3), hl2 = hash2(part + 3.9), hw2 = hash2(part + 57.1);
  float from = floor(hl2 * 5.99), row = floor(hw2 * 2.99);
  bool fresh = hr > 0.955 && at.x >= from && at.x <= from + floor(fract(hl2 * 37.0) * 3.99) && at.y >= row && at.y <= row + step(0.8, fract(hw2 * 29.0));
  float age = fresh ? 0.30 * hl2 : 0.25 + 0.75 * hm;
  float big = noiseF(p * 0.031 + 0.3, -5.01), mid = noiseF(p * 0.23 + 0.7, -2.12), fine = noiseF(p * 1.1, 0.14);

  bool old = age > 0.42;
  Surf a = Surf(vec3(0.97), vec2(0.0), old ? 0.76 : 0.57, 0.5);
  if (g_near > 0.0) a = mixS(a, layer(old ? 14.0 : 3.0, rot(uv, h3 > 0.5 ? 0.0 : 1.5708) / (old ? 2.12 : 3.0) + hl * 7.0, 0.0), g_near);
  vec3 tint = mix(vec3(0.312, 0.307, 0.282), vec3(0.250, 0.244, 0.219), smoothstep(0.1, 0.9, age)) * (0.90 + 0.20 * hl) * (0.90 + 0.19 * h5);
  if (hash1(lot * 2.3 + 9.1) > 0.90 && !fresh) tint = vec3(0.158, 0.156, 0.150);         // lampblack in the mix
  vec3 c = tint * a.c;

  // years of rain, feet and shade: blotches from a scan of old concrete, at two sizes
  float w1 = g_near > 0.0 ? mix(0.55, texture2D(gColor, vec3(rot(p, 0.7) / 2.0, 15.0), -0.5).g, g_near) : 0.55, w2 = texture2D(gColor, vec3(rot(p, 2.1) / 7.3, 15.0), -0.3).g;
  float dirt = 1.0 - smoothstep(0.34, 0.74, w1 * 0.45 + w2 * 0.55 + (big - 0.5) * 0.35);
  float wall = 1.0 - smoothstep(0.0, 0.8, road.y + (mid - 0.5) * 0.8), kerb = 1.0 - smoothstep(0.1, 0.9, -road.x + (mid - 0.5) * 0.7);
  float grime = clamp(dirt * (0.35 + 0.65 * age) + 0.45 * max(wall, kerb * 0.7) * age, 0.0, 1.0);
  c *= mix(vec3(1.08), vec3(0.525, 0.515, 0.475), grime * (fresh ? 0.55 : 0.92)); if (fresh) c *= mix(0.80, 0.97, hw2);

  // each slab gets one of sixteen pictures in one of eight positions: gum, spills, cracks, chips. The older, the worse
  float cell = floor(15.99 * pow(h4, fresh ? 6.0 : mix(2.6, 1.05, age))), turn = floor(h1 * 7.99);
  vec2 q = turn > 3.5 ? vec2(-f.x, f.y) : f, e = turn > 3.5 ? vec2(-1.0, 1.0) : vec2(1.0);
  float t4 = mod(turn, 4.0); mat2 R = t4 < 0.5 ? mat2(1.0, 0.0, 0.0, 1.0) : t4 < 1.5 ? mat2(0.0, 1.0, -1.0, 0.0) : t4 < 2.5 ? mat2(-1.0, 0.0, 0.0, -1.0) : mat2(0.0, -1.0, 1.0, 0.0);
  vec2 mq = (vec2(mod(cell, 4.0), floor(cell / 4.0)) + 0.5 + R * q) * 0.25, gx = R * (dFdx(g) * e) * 0.25, gy = R * (dFdy(g) * e) * 0.25;
  bool one = whole(id); vec4 m = marks(mq, gx, gy, one);
  float gum = 0.0; if (g_near > 0.0) { float crowd = clamp(0.03 + 0.62 * smoothstep(0.42, 0.72, noiseF(p * 0.045 + 0.15, -4.47)) + 0.16 * (h5 - 0.5), 0.0, 0.75) * (fresh ? 0.3 : 1.0);
  gum = smoothstep(1.0 - crowd - 0.07, 1.0 - crowd + 0.07, m.r); }
  c *= clamp(1.0 + (m.b - 0.5) * (fresh ? 0.8 : 2.0), 0.35, 1.25);
  c = mix(c, vec3(0.058, 0.055, 0.052) * (1.0 + 1.3 * step(0.7, h5)), gum * 0.86);
  c = mix(c, vec3(0.42, 0.41, 0.385), smoothstep(0.72, 0.80, m.a) * 0.75);
  c *= 1.0 - 0.80 * m.g;

  // tooled joints, 9 mm wide with round shoulders, wandering a little, filled with dirt and here and there with moss
  // (most of a slab has no joint near it, and from afar all that remains of them is a thin line)
  vec2 w = width2(uv), wob = vec2(0.0), dj = (0.5 - abs(f)) * 0.914; float kept = 0.93, moss = 0.0, broken = 0.0;
  if (g_near > 0.0 && (min(dj.x - w.x, dj.y - w.y) < 0.045 || abs(uv.y - 0.174) < 0.012 + w.y)) {
    wob = (vec2(noiseF(p * 0.9, -0.15), noiseF(p * 0.9 + 0.5, -0.15)) - 0.5) * 0.007;
    kept = mix(kept, mix(0.30, 1.0, smoothstep(0.30, 0.52, noiseF(p * 0.37 + 0.9, -1.43) * 0.6 + noiseF(p * 1.9, 0.93) * 0.4 + 0.10 * (1.0 - age))), g_near);
    moss = g_near * smoothstep(0.56, 0.70, noiseF(p * 0.13 + 0.55, -2.94) + 0.18 * wall) * smoothstep(0.42, 0.6, fine);
  }
  dj = abs(dj + wob);
  float seam = step(abs(mod(id.x + (f.x > 0.0 ? 1.0 : 0.0), 8.0)), 0.5);                    // between two lots: a wider one
  vec2 hw = vec2(mix(0.0042, 0.0080, seam), 0.0042) * (0.65 + 0.7 * mid + 0.35 * hl);
  // corners knocked off, and joints that have closed up with cement and dust
  if (g_near > 0.0 && max(dj.x, dj.y) < 0.14) {
    float hc = hash2(id + step(0.0, f) + 11.7);
    broken = g_near * (1.0 - smoothstep(0.85, 1.0, length(dj * (1.0 + 0.7 * vec2(noiseF(p * 5.1, 2.35), noiseF(p * 5.1 + 0.4, 2.35)))) / (0.012 + 0.075 * pow(max(hc - 0.45 + 0.25 * age, 0.0), 2.0) * 2.5)));
  }
  float j = max(cover(dj.x, hw.x, w.x), max(cover(dj.y, hw.y, w.y), 0.8 * cover(uv.y - 0.174 + wob.y, 0.004, w.y)));     // the last one: against the kerb
  g_hollow = 0.10 * (h5 - 0.55) + 0.24 * j + 0.15 * m.g; g_soak = fresh ? 0.60 : 0.50;          // single slabs have sunk
  float band = max(cover(dj.x, 0.024, w.x + 0.016), cover(dj.y, 0.024, w.y + 0.016));
  c *= 1.0 - (0.10 + 0.20 * age) * band;
  c = mix(c, mix(vec3(0.036, 0.033, 0.029), vec3(0.050, 0.066, 0.020), moss), min(1.0, j * (1.0 + 0.5 * moss)) * 0.88 * kept);
  c = mix(c, vec3(0.105, 0.097, 0.084) * (0.7 + 0.6 * fine), broken * 0.5 * (fresh ? 0.0 : 1.0));
  vec2 md = g_fine > 0.0 ? ((one ? texture2D(gDetail, vec3(mq, 19.0)) : textureGrad(gDetail, vec3(mq, 19.0), gx, gy)).xy * 2.0 - 1.0) * g_fine : vec2(0.0);
  vec2 n = a.n * (old ? 0.42 : 0.75) + (transpose(R) * md) * e * 0.6 + (vec2(h1, h4) - 0.5) * 0.028;
  n += sign(f) * (1.0 - smoothstep(hw, hw + 0.012, dj)) * 0.24 * (1.0 - j) * (1.0 - smoothstep(vec2(0.003), vec2(0.012), w));
  g_albedo = c; g_rough = clamp(a.r * 0.4 + 0.55 - 0.12 * gum, 0.6, 0.96); g_ao = (1.0 - 0.45 * j) * (1.0 - 0.5 * m.g); g_spec = 0.6;
  g_normal = vec3(n, 0.0);
}
float walkLeaves(vec2 p, vec4 road) {
  float where = noiseF(p * 0.052 + 0.63, -4.27), fine = noiseF(p * 0.47 + 0.1, -1.09);
  float side = max(1.0 - smoothstep(0.0, 0.7, road.y + (fine - 0.5) * 0.6), 0.55 * (1.0 - smoothstep(0.15, 0.7, -road.x + (fine - 0.5) * 0.5)));
  return clamp(0.04 + 0.40 * smoothstep(0.46, 0.76, where) + 0.42 * side * smoothstep(0.3, 0.6, where) + (fine - 0.5) * 0.25, 0.0, 0.85);
}

// Soil in the pavement around a tree, with its edging.
void bedSurf(vec2 uv, vec2 p, float dist) {
  float t = floor((uv.y + 2.0) / 4.0), edge = mod(t, 5.0), fill = floor(t / 5.0 + 0.01);
  vec2 q = vec2(uv.x, uv.y - 4.0 * t);
  float r = max(abs(q.x), abs(q.y)), mid = noiseF(p * 0.37 + 0.2, -1.43), fine = noiseF(p * 1.7, 0.77);
  if (r < 0.985 || edge < 0.5) {
    Surf s = layer(12.0, rot(p, 0.8) / 3.0, 0.0);
    vec3 c = mix(s.c, vec3(dot(s.c, vec3(0.33))), 0.45) * vec3(0.092, 0.070, 0.050);
    if (fill > 2.5) {                                                // a grate of cast iron, open round the trunk
      float d = length(q), w = max(length(vec2(dFdx(d), dFdy(d))), 1e-3), a = atan(q.y, q.x) / 6.2832;
      if (d > 0.27) {
        float ring = cover((0.5 - abs(fract((d - 0.27) * 9.0) - 0.5)) / 9.0, 0.024, w), spoke = max(cover((0.5 - abs(fract(a * 16.0) - 0.5)) / 16.0 * 6.2832 * d, 0.03, w), smoothstep(0.93, 0.95, max(d * 0.93, r)));
        vec3 iron = mix(vec3(0.060, 0.056, 0.054), vec3(0.105, 0.060, 0.038), smoothstep(0.45, 0.7, fine)) * (0.7 + 0.6 * mid);
        g_albedo = mix(vec3(0.012), iron, max(max(ring, spoke), r > 0.94 ? 1.0 : 0.0)); g_rough = 0.62; g_ao = 0.9; g_normal = vec3(0.0); g_spec = 0.6; g_soak = 0.80; g_film = 0.26;
        return;
      }
    }
    if (fill > 1.5) { s = layer(7.0, p / 1.7, 0.0); c = s.c * vec3(0.27, 0.215, 0.15); }
    Surf m = layer(11.0, rot(p, 0.8) / 2.0, 0.0);
    float k = fill > 0.5 && fill < 1.5 ? smoothstep(0.15, 0.4, mid + 0.15) : 0.35 * smoothstep(0.5, 0.7, mid);
    c = mix(c, m.c * vec3(0.082, 0.055, 0.036), k); s.n = mix(s.n, m.n, k);
    float damp = smoothstep(0.35, 0.7, fine * 0.4 + mid * 0.6);
    c *= mix(1.0, 0.58, damp);
    float rim = smoothstep(1.0, 0.80, r);
    g_albedo = c * mix(0.45, 1.0, rim); g_ao = mix(0.4, 1.0, rim) * (0.55 + 0.45 * s.h); g_rough = 0.97; g_normal = vec3(s.n.x, 0.0, s.n.y) * 1.3;
    g_hollow = 0.03 + 0.25 * (0.4 - s.h); g_soak = 0.46; g_film = 0.72;
    return;
  }
  bool side = abs(q.x) > abs(q.y);
  float along = side ? q.y : q.x;
  Surf a = layer(3.0, p / 1.9, 0.0);
  vec3 c = a.c * vec3(0.30, 0.285, 0.255) * (0.6 + 0.6 * mid);
  g_rough = 0.88; g_ao = 0.85; g_normal = vec3(a.n.x, 0.0, a.n.y) * 0.5;
  if (edge > 3.5) { c = mix(vec3(0.045, 0.030, 0.022), vec3(0.13, 0.062, 0.032), smoothstep(0.4, 0.65, fine)); g_rough = 0.72; }
  else if (edge > 2.5) {
    vec2 g = side ? vec2(p.y, p.x) : p; float fib = noiseF(vec2(g.x * 0.35, g.y * 5.0), 2.32);
    c = mix(vec3(0.115, 0.092, 0.070), vec3(0.20, 0.175, 0.145), fib) * (0.75 + 0.5 * mid);
  } else if (edge > 1.5) {
    float b = along * 5.2, i = floor(b), e = abs(fract(b) - 0.5);
    c = a.c * mix(vec3(0.185, 0.078, 0.052), vec3(0.27, 0.135, 0.095), hash1(i + floor(p.x) * 3.0 + floor(p.y))) * (0.7 + 0.5 * mid);
    c = mix(c, vec3(0.16, 0.15, 0.135), smoothstep(0.44, 0.47, e));
  }
  g_albedo = c * mix(0.72, 1.0, smoothstep(1.0, 1.06, r));
}

// Plate with truncated domes for people who feel their way: 23 mm wide, 5 mm high, 60 mm apart, yellow until the feet have had it.
void tactileSurf(vec2 uv, vec2 p) {
  vec2 c = (fract(uv / 0.0597) - 0.5) * 0.0597;
  float r = length(c), wide = smoothstep(0.004, 0.02, max(fwidth(uv.x), fwidth(uv.y))), top = (1.0 - smoothstep(0.0065, 0.0115, r)) * (1.0 - wide);
  float side = smoothstep(0.0065, 0.008, r) * (1.0 - smoothstep(0.0105, 0.012, r)) * (1.0 - wide);
  float mid = noiseF(p * 0.71, -0.49), fine = noiseF(p * 4.3, 2.10), worn = clamp(smoothstep(0.35, 0.8, mid * 0.6 + fine * 0.4) + 0.45 * top, 0.0, 1.0);
  Surf a = layer(13.0, p / 1.6, 0.0);
  g_albedo = mix(vec3(0.46, 0.265, 0.028), vec3(0.215, 0.165, 0.085), worn) * (0.72 + 0.28 * a.c) * (1.0 - 0.35 * side) * (0.75 + 0.4 * fine);
  float rim = max(smoothstep(0.594, 0.604, abs(uv.x - 0.61)), smoothstep(0.289, 0.299, abs(uv.y - 0.305)));
  g_albedo = mix(g_albedo, vec3(0.05, 0.046, 0.04), rim * (1.0 - wide));
  g_hollow = 0.05 - 0.2 * top; g_soak = 0.80; g_film = 0.30;
  g_rough = 0.74; g_ao = 1.0 - 0.3 * side; g_normal = vec3(c / max(r, 1e-4) * side * 0.9, 0.0);
}

// The sloped slab from the paving to the street: poured in one go, brushed across, dirtier towards the gutter.
void rampSurf(vec2 p, vec4 road) {
  Surf a = layer(14.0, rot(p, 0.4) / 2.12, 0.0);
  float mid = noiseF(p * 0.23 + 0.7, -2.12), fine = noiseF(p * 1.1, 0.14), big = noiseF(p * 0.05 + 0.3, -4.32), hue = noise0(floor(p / 9.0) * 0.137);
  float grime = smoothstep(0.28, 0.75, big * 0.35 + mid * 0.45 + fine * 0.2);
  g_albedo = a.c * mix(vec3(0.255, 0.249, 0.224), vec3(0.302, 0.297, 0.271), smoothstep(0.3, 0.7, hue)) * mix(vec3(1.08), vec3(0.60, 0.585, 0.545), grime);
  g_albedo *= 1.0 - 0.35 * (1.0 - smoothstep(0.0, 0.7, -road.x + (mid - 0.5) * 0.5));
  vec4 m = texture2D(gColor, vec3(rot(p, 0.4) / 3.656, 19.0), -0.6);
  g_albedo *= clamp(1.0 + (m.b - 0.5) * 2.2, 0.4, 1.2); g_albedo = mix(g_albedo, vec3(0.055), smoothstep(0.55, 0.7, m.r) * 0.8);
  g_rough = clamp(a.r * 0.4 + 0.55, 0.62, 0.96); g_ao = 1.0; g_normal = vec3(a.n.x, 0.0, a.n.y) * 0.4; g_spec = 0.6;
}

void brickSurf(vec2 uv, vec2 p) {
  Surf a = layer(4.0, uv * 0.62, 0.0);
  float s = noiseF(p * 0.06, -4.06) * 0.6 + noiseF(p * 0.31 + 0.4, -1.69) * 0.4;
  g_albedo = a.c * vec3(0.235, 0.128, 0.1) * (0.65 + 0.7 * s);
  g_rough = clamp(a.r, 0.55, 0.95); g_ao = mix(0.6, 1.0, a.h); g_normal = vec3(a.n * 0.8, 0.0);
  g_hollow = 0.30 * (0.55 - a.h); g_soak = 0.60; g_film = 0.30;
}

// Squares and forecourts: 6 slabs in panels with darker bands, 7 brick, 8 stripes of light and dark setts (pipeline/ground_plazas.py).
// uv.y: their direction in radians + 4 * variant.
void plazaSurf(vec2 p, vec2 uv) {
  float v = floor(uv.y / 4.0 + 0.01), turn = uv.y - 4.0 * v; vec2 q = rot(p, -turn), w = width2(q);
  float big = noiseF(p * 0.031 + 0.3, -5.01), mid = noiseF(p * 0.23 + 0.7, -2.12), fine = noiseF(p * 1.1, 0.14);
  float dirt = texture2D(gColor, vec3(rot(p, 0.8) / 2.3, 15.0), -0.5).g * 0.5 + texture2D(gColor, vec3(rot(p, 2.0) / 7.9, 15.0), -0.3).g * 0.5;
  vec4 m = texture2D(gColor, vec3(rot(p, 0.35) / 3.656, 19.0), -0.6);
  vec3 c; vec2 n = vec2(0.0), dj = vec2(1.0); float ao = 1.0, h = 0.5;
  if (uv.x > 6.5 && uv.x < 7.5) {
    Surf a = layer(4.0, q * 0.62, 0.0);
    c = a.c * vec3(0.235, 0.128, 0.1) * (0.70 + 0.35 * mid + 0.35 * big); n = a.n * 0.8; ao = mix(0.6, 1.0, a.h);
    if (v > 1.5) c *= vec3(0.38, 0.46, 0.52);                                     // at the foot of a wall
    else if (v > 0.5) {
      vec2 e = abs(fract(q / 6.1) - 0.5) * 6.1; float b = min(e.x, e.y);
      if (b < 0.24) { c = mix(vec3(0.285, 0.272, 0.245), vec3(0.33, 0.32, 0.295), hash2(floor(q / 0.61))); n = vec2(0.0); ao = 1.0; dj = vec2((0.5 - abs(fract((e.x < e.y ? q.y : q.x) / 0.61) - 0.5)) * 0.61, 0.24 - b); }
    }
  } else if (uv.x > 8.5) {
    // a reservoir's lid: big panels of concrete with sealed joints, rain has drawn dark runs and pale lime
    vec2 g = q / vec2(7.32, 6.1), id = floor(g); vec2 e = (0.5 - abs(fract(g) - 0.5)) * vec2(7.32, 6.1);
    float h1 = hash2(id), run = noiseF(vec2(q.x * 0.9, q.y * 0.06), -0.2), seal = max(cover(e.x, 0.016, w.x), cover(e.y, 0.016, w.y)) * smoothstep(0.22, 0.42, fine + 0.15 * h1);
    c = mix(0.165, 0.345, v / 7.0) * vec3(1.0, 0.985, 0.95) * (0.92 + 0.16 * h1) * mix(0.80, 1.08, smoothstep(0.30, 0.66, run));
    Surf a = Surf(vec3(0.97), vec2(0.0), 0.7, 0.5); if (g_near > 0.0) a = mixS(a, layer(14.0, q / 1.9, 0.0), g_near);
    c *= mix(vec3(0.97), a.c, 0.8) * (1.0 - 0.22 * smoothstep(0.22, 0.0, min(e.x, e.y)) * smoothstep(0.35, 0.6, mid));
    c = mix(c, vec3(0.034, 0.033, 0.034), seal * 0.9); n = a.n * 0.5 + (vec2(h1, hash2(id + 41.9)) - 0.5) * 0.02;
  } else {
    vec2 id; bool band = false;
    if (uv.x < 6.5) {
      vec2 a = q / 3.96, i = floor(a), f = (a - i) * 3.96, e = min(f, 3.96 - f), g = (f - 0.152) / 0.914; band = min(e.x, e.y) < 0.152;
      id = band ? i * 5.0 + (e.x < e.y ? vec2(0.0, floor(f.y / 0.66)) : vec2(floor(f.x / 0.66), 0.0)) : i * 5.0 + floor(g);
      dj = band ? vec2(abs(min(e.x, e.y) - 0.152), (0.5 - abs(fract((e.x < e.y ? f.y : f.x) / 0.66) - 0.5)) * 0.66) : (0.5 - abs(fract(g) - 0.5)) * 0.914;
      c = mix(0.145, 0.345, v / 7.0) * vec3(1.0, 0.985, 0.945) * (band ? vec3(0.60, 0.585, 0.59) : vec3(1.0));
    } else {
      // stripes of setts, or sawn stone in courses, or a single course of darker ones along its edge
      bool sawn = v > 1.5; vec2 s = sawn ? vec2(0.40, 0.60) : vec2(v > 0.5 ? 1.025 : 0.5125, 0.77);
      float x = q.x / s.x, row = floor(x); vec2 g = vec2(x, q.y / s.y + 0.5 * mod(row, 2.0));
      if (v > 2.5) g = vec2(0.5, q.y / s.y);
      id = floor(g); dj = (0.5 - abs(fract(g) - 0.5)) * s;
      band = sawn ? v > 2.5 : mod(row, 8.0) < (v > 0.5 ? 3.0 : 4.0);
      c = sawn ? (band ? vec3(0.150, 0.145, 0.137) : vec3(0.345, 0.325, 0.287)) : band ? vec3(0.112, 0.114, 0.118) : vec3(0.315, 0.305, 0.280);
    }
    Surf a = Surf(vec3(0.97), vec2(0.0), 0.7, 0.5); if (g_near > 0.0) a = mixS(a, layer(14.0, q / 1.7, 0.0), g_near);
    float h1 = hash2(id); h = hash2(id + 41.9);
    c *= mix(vec3(0.97), a.c, band ? 0.6 : 0.8) * (0.88 + 0.24 * h1); n = a.n * 0.4 + (vec2(h1, h) - 0.5) * 0.03;
  }
  c *= mix(vec3(0.56, 0.54, 0.50), vec3(1.07), smoothstep(0.34, 0.70, dirt + (mid - 0.5) * 0.3 + (big - 0.5) * 0.2));
  c *= clamp(1.0 + (m.b - 0.5) * 2.0, 0.4, 1.2) * (1.0 - 0.6 * m.g * g_near); c = mix(c, vec3(0.055), smoothstep(0.60, 0.74, m.r) * 0.8);
  float j = max(cover(dj.x, 0.0035, w.x), cover(dj.y, 0.0035, w.y)) * mix(0.7, 0.55 + 0.45 * smoothstep(0.35, 0.6, fine), g_near);
  c = mix(c, vec3(0.040, 0.037, 0.033), j * 0.85);
  n = rot(n, turn); g_albedo = c; g_normal = vec3(n.x, 0.0, n.y) * 0.7; g_rough = 0.84; g_ao = ao * (1.0 - 0.4 * j); g_spec = 0.6;
  g_hollow = 0.10 * (h - 0.5) + 0.24 * j + 0.5 * (1.0 - ao); g_soak = 0.56; g_film = 0.32;
}

// Under play equipment (pipeline/ground_plazas.py, play): 10 rubber poured on the spot, granules of two colours, trodden pale where children land, 11 sand,
// raked and full of footprints, darker where it is damp. uv.y: which colours.
void playSurf(vec2 p, vec2 uv) {
  float big = noiseF(p * 0.09 + 0.3, -3.4), mid = noiseF(p * 0.61 + 0.7, -0.7), fine = noiseF(p * 2.9, 0.9);
  vec3 c; vec2 n = vec2(0.0);
  if (uv.x < 10.5) {
    float v = floor(uv.y + 0.5), grain = mix(0.5, hash2(floor(p * 330.0)), g_fine);
    vec3 a = v < 0.5 ? vec3(0.175, 0.062, 0.040) : v < 1.5 ? vec3(0.052, 0.088, 0.128) : v < 2.5 ? vec3(0.060, 0.098, 0.056) : vec3(0.165, 0.118, 0.066);
    c = mix(a, vec3(0.022, 0.022, 0.023), step(0.68, grain) * 0.75) * (0.86 + 0.28 * hash2(floor(p * 330.0) + 7.3) * g_fine);
    c = mix(c, vec3(dot(c, vec3(0.333))) * 1.5 + 0.02, 0.32 * smoothstep(0.45, 0.72, big * 0.6 + mid * 0.4)); c *= 0.84 + 0.3 * fine;
    n = (vec2(grain, hash2(floor(p * 330.0) + 19.1)) - 0.5) * 0.22 * g_fine; g_rough = 0.93; g_ao = 0.95; g_soak = 0.7; g_film = 0.35;
  } else {
    Surf d = layer(12.0, rot(p, 0.6) / 1.3, 0.0); float step_ = smoothstep(0.40, 0.62, mid * 0.55 + fine * 0.45);
    c = mix(vec3(0.400, 0.330, 0.235), vec3(0.300, 0.240, 0.165), smoothstep(0.35, 0.7, big)) * mix(vec3(1.0), d.c / max(dot(d.c, vec3(0.333)), 0.05), 0.12) * mix(0.80, 1.06, step_) * (0.90 + 0.20 * d.h);
    n = d.n * 0.7; g_rough = 0.97; g_ao = mix(0.72, 1.0, step_) * (0.8 + 0.2 * d.h); g_soak = 0.62; g_film = 0.5;
  }
  g_albedo = c; g_normal = vec3(n.x, 0.0, n.y); g_spec = 0.3; g_hollow = 0.06 * (mid - 0.5);
}

// Concrete poured in fields, over what is in c: joints, no two slabs alike, some poured again, some mended with asphalt, dark ways where cars turn in and spots
// of oil where they stand. code: the slabs' direction in radians + 4 * their size (pipeline/ground_lots.py), below 4 there are none.
void slabs(vec2 p, float code, inout vec3 c, inout vec2 n) {
  float v = floor(code / 4.0 + 0.01); if (v < 0.5) return;
  float size = v < 1.5 ? 1.52 : v < 2.5 ? 3.05 : v < 3.5 ? 3.96 : 4.88;
  vec2 q = rot(p, 4.0 * v - code), w = width2(q), g = q / size, id = floor(g), e = (0.5 - abs(fract(g) - 0.5)) * size;
  float h1 = hash2(id), h2 = hash2(id + 41.9), rim = min(e.x, e.y), fine = noiseF(p * 1.1, 0.14);
  c *= 0.87 + 0.24 * h1;
  if (v > 1.5) {
    // whole fields of the yard were poured in other years
    float big = noiseF(p * 0.043 + 0.41, -4.54), bend = noiseF(p * 0.071 + 0.17, -3.82), mid = noiseF(p * 0.31 + 0.23, -1.69);
    c *= mix(vec3(0.86, 0.85, 0.83), vec3(1.08), smoothstep(0.40, 0.56, big));
    if (h2 > 0.93) c = c * 0.45 + vec3(0.150, 0.146, 0.135) * (0.8 + 0.4 * fine);
    else if (h2 < 0.035) { c = vec3(0.062, 0.060, 0.057) * (0.7 + 0.7 * fine); }
    float way = noiseF(vec2(q.x * 0.05 + bend * 0.5, q.y * 0.62 + bend * 1.9), -0.69) * 0.7 + noiseF(vec2(q.x * 0.09, q.y * 2.9 + bend * 6.0), 1.54) * 0.3;
    c *= 1.0 - 0.36 * smoothstep(0.50, 0.66, way) * smoothstep(0.34, 0.56, bend * 0.6 + big * 0.4);
    c = mix(c, vec3(0.050, 0.046, 0.041), 0.62 * smoothstep(0.69, 0.78, mid * 0.62 + fine * 0.38));
  }
  float j = max(cover(e.x, 0.006, w.x), cover(e.y, 0.006, w.y)) * mix(0.85, 0.6 + 0.4 * smoothstep(0.35, 0.6, fine), g_near);
  c *= 1.0 - 0.24 * smoothstep(0.16, 0.0, rim) * smoothstep(0.35, 0.60, fine);
  c = mix(c, vec3(0.042, 0.040, 0.034), j * 0.88); g_hollow = 0.30 * j;
  n += (vec2(h1, h2) - 0.5) * 0.016;
}

// Asphalt that no street crew looks after: cracks wander across it, most of them sealed with a black line some year, squares have been cut out and filled,
// and the ways where cars turn in are rubbed dark. code: direction in radians + 4, 0 on the path of a park.
void lotWear(vec2 p, float code) {
  float w = max(length(dFdx(p)), length(dFdy(p))), n = noiseF(p * 5.3 + 0.3, 2.41), a = noiseF(p * 0.061 + 0.27, -4.04) + 0.045 * noiseF(p * 0.47 + 0.1, -1.09) + 0.007 * n, big = noiseF(p * 0.017 + 0.55, -5.88);
  // the line where a slow noise passes a value: how far away it is in pixels
  float b = noiseF(p * 0.043 + 0.71, -4.54) + 0.045 * noiseF(p * 0.52 + 0.4, -0.94) + 0.007 * n;
  float da = abs(a - 0.52) / max(length(vec2(dFdx(a), dFdy(a))), 1e-5) * w, db = abs(b - 0.50) / max(length(vec2(dFdx(b), dFdy(b))), 1e-5) * w;
  if (code > 3.5) {
    vec2 q = rot(p, 4.0 - code), g = q / vec2(5.3, 3.4), id = floor(g), f = (g - id) * vec2(5.3, 3.4); float h1 = hash2(id), h2 = hash2(id + 17.3), h3 = hash2(id + 41.9);
    if (h1 > 0.86) {
      vec2 size = vec2(1.0 + 3.4 * h2, 0.8 + 2.1 * h3), e = min(f - 0.2, 0.2 + size - f); float k = min(e.x, e.y) + 0.02 * (n - 0.5), in_ = smoothstep(-0.5 * w - 0.004, 0.5 * w + 0.004, k);
      g_albedo = mix(g_albedo, vec3(0.043 + 0.060 * h3) * (0.85 + 0.3 * n), in_ * 0.9); g_albedo *= 1.0 - 0.55 * cover(k, 0.015, w);
      da = mix(da, 1.0, in_); db = mix(db, 1.0, in_);
    }
    float bend = noiseF(p * 0.071 + 0.17, -3.82), way = noiseF(vec2(q.x * 0.05 + bend * 0.5, q.y * 0.62 + bend * 1.9), -0.69) * 0.7 + noiseF(vec2(q.x * 0.09, q.y * 2.9 + bend * 6.0), 1.54) * 0.3;
    g_albedo *= 1.0 - 0.26 * smoothstep(0.50, 0.66, way) * smoothstep(0.34, 0.56, bend * 0.6 + big * 0.4);
  }
  float seal = cover(da, 0.030 + 0.022 * n, w) * smoothstep(0.38, 0.50, big), open = cover(db, 0.004, w) * smoothstep(0.36, 0.44, 1.0 - big);
  g_albedo = mix(g_albedo, vec3(0.017, 0.017, 0.018) * (0.8 + 0.4 * n), seal * 0.88); g_rough = mix(g_rough, 0.62, seal); g_normal *= 1.0 - 0.6 * seal;
  g_albedo = mix(g_albedo * (1.0 - 0.25 * (1.0 - smoothstep(0.004, 0.03, db)) * smoothstep(0.36, 0.44, 1.0 - big)), vec3(0.012), open * 0.9);
}

// Where a picture lies on a lot. Seen from above it would be drawn out long on a steep bank: there it lies along the bank, in one of 16 directions so
// that it doesn't slide about.
vec2 bankAt(vec3 P, vec3 gx, vec3 gy) {
  vec3 n = cross(gx, gy);
  if (abs(n.y) >= 0.71 * length(n)) return P.xz;
  float a = floor(atan(n.z, n.x) * 2.546479 + 0.5) * 0.392699;
  return vec2(P.z * cos(a) - P.x * sin(a), P.y);
}

// Ivy from afar: heaps half a metre to two metres wide. One looks across them at a flat angle and sees their fronts one behind the other,
// so the line of sight is followed down through them. s: metres it goes on from the top of the thicket to the ground. Returns how high it ends, 0 .. 1.
float ivyHeap(vec2 p) {
  return clamp((textureLod(gNoise, p * 0.17, g_noise - 3.6).g * 0.62 + textureLod(gNoise, vec2(dot(p, vec2(0.071, 0.045)), dot(p, vec2(-0.045, 0.071))) + vec2(0.3, 0.6), g_noise - 4.6).g * 0.38 - 0.40) * 2.94, 0.0, 1.0);
}
float ivyRelief(vec2 p, vec2 s) {
  float y0 = 1.0, h0 = 0.0;
  for (int k = 1; k <= 6; k++) {
    float y = 1.0 - float(k) / 6.0, h = ivyHeap(p - s * y);
    if (h >= y) return y0 - (y0 - y) * clamp((y0 - h0) / max(y0 - h0 + h - y, 1e-4), 0.0, 1.0);
    y0 = y; h0 = h;
  }
  return 0.0;
}

// What grows in front of the houses: 2 bark mulch, 3 ivy, 4 gravel, 5 soil and weeds (pipeline/ground_yards.py; 1, lawn, is kind 5).
void yardSurf(vec2 p, vec3 N, float plant) {
  vec2 gx = dFdx(p), gy = dFdy(p);
  float big = noiseF(p * 0.071 + 0.4, -3.82), mid = noiseF(p * 0.37 + 0.2, -1.43), fine = noiseF(p * 1.7, 0.77);
  Surf s = layer(12.0, rot(p, 0.8) / 3.0, 0.0);
  vec3 c = mix(s.c, vec3(dot(s.c, vec3(0.33))), 0.4) * vec3(0.098, 0.074, 0.052) * mix(1.0, 0.6, smoothstep(0.35, 0.7, fine * 0.4 + mid * 0.6));
  float ao = 0.55 + 0.45 * s.h, r = 0.97, spec = 0.3;
  if (plant < 2.5) {
    Surf m = layer(11.0, rot(p, 0.8) / 2.0, 0.0);
    float k = smoothstep(0.22, 0.40, mid * 0.6 + big * 0.4 + 0.1 * (m.h - 0.5));
    c = mix(c, m.c * mix(vec3(0.095, 0.060, 0.038), vec3(0.120, 0.098, 0.076), smoothstep(0.35, 0.65, big)), k); s.n = mix(s.n, m.n, k); ao = mix(ao, 0.45 + 0.55 * m.h, k);
  } else if (plant > 3.5 && plant < 4.5) {
    Surf g = layer(7.0, p / 1.7, 0.0);
    c = mix(g.c, vec3(dot(g.c, vec3(0.33))), 0.4) * vec3(0.275, 0.240, 0.190) * mix(0.62, 1.1, smoothstep(0.3, 0.7, mid * 0.5 + big * 0.5)); s.n = g.n; ao = 0.5 + 0.5 * g.h;
  }
  // the ivy covers its own beds, elsewhere it comes back in places
  float want = plant < 2.5 ? 0.10 : plant < 3.5 ? 0.95 : plant < 4.5 ? 0.04 : 0.34, lim = 1.0 - want;
  float k = plant > 2.5 && plant < 3.5 ? 1.0 - 0.9 * smoothstep(0.70, 0.76, big * 0.5 + mid * 0.35 + fine * 0.15) : smoothstep(0.60 + 0.25 * lim * lim - 0.08, 0.64 + 0.25 * lim * lim - 0.08, big * 0.45 + mid * 0.40 + fine * 0.15);
  if (k > 0.01) {
    // on a face steeper than about 45 degrees it hangs: larger leaves, darker, with deep shade between them, or it looks like a mown carpet
    bool hangs = N.y + (mid - 0.5) * 0.16 < 0.72;
    // Single leaves stand on it to 16 m (ivy.ts), with their shade under them. From there on heaps and hollows have to show that it is no lawn.
    vec3 v = vPositionW - vEyePosition.xyz; float off = length(v), away = hangs ? 0.0 : smoothstep(6.0, 16.0, off) * smoothstep(0.74, 0.80, N.y), deep = 1.0; vec2 at = p; v /= off;
    if (away > 0.01) {
      vec2 s = v.xz * (0.30 * away / max(-dot(v, N), 0.04)); float y = ivyRelief(p, s); at -= s * y;
      deep = mix(1.0, (0.12 + 1.30 * y) * clamp(1.0 + 0.9 * (y - ivyHeap(at + 0.35 * hazeLight.xy)), 0.55, 1.4), away);
    }
    float scale = hangs ? 3.1 : 1.8; vec2 w = normalize(v.xz + 1e-5), q = at / scale + (vec2(textureLod(gNoise, p * 0.017, 5.0).r, textureLod(gNoise, p * 0.017 + 0.5, 5.0).r) - 0.5) * 1.4;        // only its widest waves, the finer ones would pull the leaves long
    gx = (gx - w * (dot(gx, w) * 0.7 * away)) / scale; gy = (gy - w * (dot(gy, w) * 0.7 * away)) / scale;        // one looks at the fronts of the heaps, not along them
    vec4 a = textureGrad(gColor, vec3(q, 20.0), gx * 0.66, gy * 0.66); vec3 d = textureGrad(gDetail, vec3(q, 20.0), gx * 0.76, gy * 0.76).rgb;
    float leaf = k * smoothstep(0.05, 0.12, a.a);
    vec3 i = pow(a.rgb, vec3(2.2)); i = mix(i, vec3(dot(i, vec3(0.3, 0.6, 0.1))) * vec3(0.92, 1.10, 0.62), 0.35) * vec3(0.62, 0.64, 0.58) * (0.75 + 0.5 * mid);
    if (hangs) i *= 0.72 * mix(0.30, 1.12, smoothstep(0.25, 0.75, a.a)) * mix(0.70, 1.15, fine) * (0.40 + 0.85 * ivyHeap(p * vec2(1.6, 0.9)));
    else i *= mix(vec3(0.38, 0.41, 0.52), vec3(0.44, 0.50, 0.72), smoothstep(4.0, 16.0, off)) * deep;
    c = mix(c * (1.0 - 0.55 * k), i, leaf); s.n = mix(s.n, (d.xy * 2.0 - 1.0) * 0.9, leaf); r = mix(r, 0.6 + 0.4 * d.z, leaf); ao = mix(ao, (hangs ? 0.12 : 0.35) + (hangs ? 0.88 : 0.65) * smoothstep(0.2, 0.8, a.a), leaf); spec = mix(spec, 0.16, leaf); g_leafy = leaf;
  }
  g_albedo = c; g_rough = r; g_ao = ao; g_normal = vec3(s.n.x, 0.0, s.n.y); g_spec = spec; g_hollow = -0.06; g_soak = 0.55; g_film = 0.66;
}

// The ways down to the trains (pipeline/ground_wells.py): glazed tiles, a dark floor, a ceiling of sheet metal. uv.x metres from the daylight.
// Past 500 it is the wall at the end of a street tunnel, and shows how the tunnel goes on: 100 x ten times the width + 10 + height, across from the middle + 7.
void tileSurf(vec3 P, vec3 N, vec2 uv) {
  if (uv.x > 500.0) {
    float W = 0.05 * floor(uv.x / 100.0), C = 3.18, B = 2.12, x = mod(uv.y + 1.0, 16.0) - 8.0, y = mod(uv.x, 100.0) - 10.0;
    vec3 V = normalize(P - vEyePosition.xyz); vec2 v = vec2(dot(V, vec3(N.z, 0.0, -N.x)), V.y); float into = max(-dot(V, N), 0.02);
    // the arch is half an ellipse on two walls
    vec2 e = vec2(x, y - C) / vec2(W, B), o = v / vec2(W, B); float a = max(dot(o, o), 1e-6), b = dot(e, o), t = (sqrt(max(b * b - a * (dot(e, e) - 1.0), 0.0)) - b) / a;
    if (y + t * v.y < C) t = (W * sign(v.x) - x) / (abs(v.x) > 1e-4 ? v.x : 1e-4);
    bool down = v.y < -1e-4 && y + t * v.y < 0.0; if (down) t = -y / v.y;
    float z = t * into, X = x + t * v.x, Y = y + t * v.y, far = exp(-z / 45.0), spot = noiseF(vec2(z * 0.11, X + Y) * 0.7, -0.5);
    vec3 c = down ? vec3(0.13, 0.125, 0.12) : Y < C ? vec3(0.50, 0.48, 0.42) * (0.55 + 0.45 * smoothstep(0.2, 1.3, Y)) : vec3(0.33, 0.32, 0.30);
    if (down) c = mix(c, vec3(0.42), (1.0 - smoothstep(0.06, 0.10, abs(X))) * step(mod(z, 12.0), 3.5) * far);
    c *= (0.75 + 0.5 * spot) * mix(1.0, 0.72 + 0.56 * abs(fract(z / 9.0) - 0.5), far);
    // two rows of lamps under the arch
    float lamp = !down && Y > C ? (1.0 - smoothstep(0.10, 0.16, abs(abs(X) - 0.55 * W))) * mix(0.4, step(fract(z / 9.0), 0.30), far) : 0.0;
    g_albedo = vec3(0.02); g_glow = 1.0; g_rough = 0.95; g_spec = 0.0; g_ao = 0.0; g_normal = vec3(0.0);
    g_beyond = (c + lamp * vec3(7.0, 6.3, 5.0)) * (0.35 + 0.65 * exp(-z / 160.0)) * mix(1.0, 0.22, cityLamp.x);      // after dark the lamps are turned down
    return;
  }
  bool wall = abs(N.y) < 0.5; vec2 q = wall ? vec2(P.x * N.z - P.z * N.x, P.y) : P.xz, w = width2(q), s = wall ? vec2(0.152) : N.y > 0.0 ? vec2(0.61) : vec2(1.22, 0.305);
  vec2 g = q / s, d = (0.5 - abs(fract(g) - 0.5)) * s; float h = hash2(floor(g)), mid = noiseF(q * 0.31 + 0.2, -1.69), fine = noiseF(q * 1.3 + 0.6, 0.38);
  vec3 c = wall ? vec3(0.56, 0.535, 0.47) * (0.92 + 0.12 * h) : N.y > 0.0 ? vec3(0.150, 0.142, 0.135) * (0.85 + 0.3 * h) : vec3(0.42, 0.41, 0.39);
  c *= mix(0.62, 1.05, smoothstep(0.25, 0.65, mid * 0.6 + fine * 0.4)); c = mix(c, vec3(0.05), max(cover(d.x, 0.0025, w.x), cover(d.y, 0.0025, w.y)) * 0.7);
  g_albedo = c; g_rough = wall ? 0.30 : 0.55; g_spec = 0.35; g_normal = vec3(0.0);
  float in_ = max(uv.x, 0.0); g_ao = 1.0 / (1.0 + 0.16 * in_ * in_); g_glow = 1.0 - exp(-0.35 * in_);
  if (uv.x > 7.0) g_glow *= mix(1.0, 0.22, cityLamp.x * smoothstep(7.0, 14.0, in_));
}

// Low walls in front of the yards. uv.x metres along; uv.y = height + 16 * number, on level tops 8 + metres across + 16 * number;
// number = 1 + what it is made of + 8 * colour (pipeline/ground_walls.py).
void wallSurf(vec3 P, vec3 N, vec2 uv) {
  float k = floor((uv.y + 1.0) / 16.0) - 1.0, of = mod(k, 8.0), seed = floor(k / 8.0), v = uv.y - 16.0 * (k + 1.0);
  bool top = v > 7.5; if (top) v -= 8.0;
  vec2 q = vec2(uv.x, top ? v : P.y), s = q + vec2(seed * 3.7, seed * 1.9), pw = P.xz + P.y * 0.7;
  float big = noiseF(pw * 0.05, -4.32), mid = noiseF(s * 0.31 + 0.2, -1.69), fine = noiseF(s * 1.3 + 0.6, 0.38), hs = hash1(seed * 3.1 + of);
  float dirt = texture2D(gColor, vec3(rot(s, 0.9) / 2.2, 15.0), -0.5).g;
  vec4 m = texture2D(gColor, vec3(s / 3.656 + 0.13, 19.0), -0.6);
  // rain takes the dirt down in streaks that start under the cap and at every flaw
  float run = noiseF(vec2(s.x * 0.117, v * 0.011 + 0.3), -3.10) * 0.6 + noiseF(vec2(s.x * 0.41, v * 0.027 + 0.71), -1.29) * 0.4;
  float streak = top ? 0.0 : smoothstep(0.50, 0.72, run) * smoothstep(0.35, 0.65, big + 0.2 * mid);
  // the foot stays damp; steps and small drops (number 0) only here and there, or every riser would have the same dark line
  float high = k < 0.5 ? mix(0.04, 0.30, smoothstep(0.3, 0.7, noiseF(pw * 0.29 + 0.6, -1.79))) : 0.32;
  float foot = top ? 0.0 : (1.0 - smoothstep(0.0, high, v + (mid - 0.5) * 1.1 * high)) * (k < 0.5 ? 0.15 + 0.75 * smoothstep(0.38, 0.66, noiseF(pw * 0.61 + 0.1, -0.71)) : 1.0);
  vec3 c; vec2 n; float r = 0.9, ao = 1.0;
  if (of < 1.5) {                                                    // poured concrete, 1 old, with the marks of the boards
    Surf a = layer(14.0, s / 2.12, 0.0);
    c = a.c * mix(vec3(0.225, 0.215, 0.195), vec3(0.325, 0.315, 0.29), hs); n = a.n;
    if (of > 0.5 && !top) {
      float b = P.y / 0.142 + 0.02 * mid, e = abs(fract(b) - 0.5), w = width2(vec2(b, 0.0)).x;
      c *= (0.90 + 0.20 * hash1(floor(b) + seed)) * (1.0 - 0.32 * smoothstep(0.5 - 0.05 - w, 0.5, e)); n.y += (e > 0.44 ? 0.35 : 0.0) * sign(fract(b) - 0.5) * (1.0 - smoothstep(0.1, 0.4, w));
      n += (texture2D(gDetail, vec3(s.y / 0.7, s.x / 3.0, 3.0), 0.0).yx * 2.0 - 1.0) * 0.5;
    }
  } else if (of < 2.5) {                                             // stucco under many coats of paint
    Surf a = layer(13.0, s / 1.9, 0.0);
    float t = seed;
    vec3 paint = t < 0.5 ? vec3(0.62, 0.60, 0.55) : t < 1.5 ? vec3(0.55, 0.49, 0.38) : t < 2.5 ? vec3(0.34, 0.33, 0.31) : t < 3.5 ? vec3(0.46, 0.30, 0.22) : t < 4.5 ? vec3(0.35, 0.40, 0.33) : t < 5.5 ? vec3(0.25, 0.31, 0.36) : t < 6.5 ? vec3(0.60, 0.53, 0.43) : vec3(0.52, 0.52, 0.51);
    float bare = smoothstep(0.60, 0.68, noiseF(s * 0.43, -1.22) * 0.5 + fine * 0.3 + (1.0 - dirt) * 0.25 + 0.10 * foot);
    c = mix(paint * (0.90 + 0.10 * a.c), a.c * vec3(0.27, 0.25, 0.22), bare); n = a.n * 0.6; r = 0.82;
  } else if (of < 3.5) {                                             // brick
    Surf a = layer(16.0, s + vec2(0.0, floor(s.x / 3.0) * 0.0), 0.0);
    c = a.c * mix(vec3(0.165, 0.082, 0.060), vec3(0.215, 0.105, 0.072), hs) * (0.75 + 0.5 * noise0(vec2(floor(s.x * 4.4), floor(s.y * 13.0)) * 0.137));
    n = a.n * 1.1; ao = 0.55 + 0.45 * smoothstep(0.15, 0.6, a.h); r = clamp(a.r + 0.2, 0.6, 0.95);
    if (seed > 5.5) c = mix(c, vec3(0.58, 0.56, 0.52), 0.92 * (1.0 - smoothstep(0.55, 0.66, fine * 0.5 + mid * 0.5 + 0.1 * foot)));   // painted
  } else if (of > 4.5) {                                             // slabs of granite or of cast stone, two and a half feet high
    Surf a = layer(14.0, s / 0.9, 0.0);
    vec2 g = vec2(q.x / 1.22 + (top ? 0.0 : 0.5 * mod(floor(q.y / 0.762), 2.0)), top ? 0.5 : q.y / 0.762), d = (0.5 - abs(fract(g) - 0.5)) * vec2(1.22, 0.762), w = width2(q);
    c = mix(vec3(0.97), a.c, 0.7) * (seed < 0.5 ? vec3(0.275, 0.268, 0.258) : seed < 1.5 ? vec3(0.290, 0.270, 0.232) : vec3(0.17, 0.165, 0.165)) * (0.88 + 0.24 * hash2(floor(g) + seed));
    c *= 1.0 - 0.8 * max(cover(d.x, 0.004, w.x), top ? 0.0 : cover(d.y, 0.004, w.y)); n = a.n * 0.35; r = 0.66;
  } else {                                                           // squared stone
    Surf a = layer(17.0, s / 2.055, 0.0);
    c = a.c * (seed < 2.5 ? vec3(0.225, 0.215, 0.20) : seed < 5.5 ? vec3(0.27, 0.225, 0.165) : vec3(0.17, 0.165, 0.16)); n = a.n * 1.1; ao = 0.55 + 0.45 * smoothstep(0.1, 0.6, a.h);
  }
  c *= clamp(1.0 + (m.b - 0.5) * 2.2, 0.4, 1.2); c *= 1.0 - 0.7 * m.g * (of < 2.5 ? 1.0 : 0.0);
  // quays stand three metres deep in the bay (ground_mesh.py steps()), and nothing else has its foot there
  bool quay = !top && P.y - v < -2.0 && P.y - v > -3.1;
  if (of < 2.5 && (k > 0.5 || quay)) {                               // a joint every 8 ft, on quays every 20, steps have none
    float bay = quay ? 6.1 : 2.44, w = width2(q).x, d = (0.5 - abs(fract(q.x / bay + hs) - 0.5)) * bay;
    c *= 1.0 - 0.75 * cover(d, 0.005, w); n.x += sign(fract(q.x / bay + hs) - 0.5) * 0.3 * (1.0 - smoothstep(0.004, 0.014, d)) * (1.0 - smoothstep(0.003, 0.012, w));
  }
  float grime = clamp((1.0 - smoothstep(0.36, 0.70, dirt)) * (top ? 0.85 : 0.5) + 0.6 * streak + 0.55 * foot, 0.0, 1.0);
  c *= mix(vec3(1.05), vec3(0.42, 0.40, 0.355), grime * 0.85);
  // moss and algae where it stays wet: at the foot, on the cap, down the streaks; more on sides that see no sun
  float north = clamp(0.5 + 0.5 * N.z, 0.0, 1.0), wet = (0.65 * foot + (top ? 0.55 : 0.0) + 0.35 * streak) * (0.35 + 0.65 * north);
  float moss = smoothstep(0.52, 0.74, wet * 0.50 + noiseF(pw * 0.09 + 0.3, -3.47) * 0.50 + fine * 0.20);
  c = mix(c, mix(vec3(0.050, 0.060, 0.022), vec3(0.085, 0.090, 0.040), fine), moss * 0.65);
  r = mix(r, 0.96, max(moss, grime * 0.5));
  if (quay && P.y < 2.2) {
    // what the tide leaves, by the height above the water: wet and black with weed, then barnacles, then a dark stain that runs out
    float h = P.y + (mid - 0.5) * 0.55 + (fine - 0.5) * 0.30, clump = noiseF(s * 2.7 + 0.2, 1.43), grain = noiseF(s * 11.0, 3.46);
    float weed = 1.0 - smoothstep(0.30, 0.62, h + (clump - 0.5) * 0.35), shell = smoothstep(0.22, 0.50, h) * (1.0 - smoothstep(0.80, 1.40, h + (clump - 0.5) * 0.7));
    c *= mix(1.0, 0.50, 1.0 - smoothstep(0.9, 1.7, h));
    shell *= smoothstep(0.38, 0.60, clump * 0.6 + grain * 0.4 + 0.12 * shell);
    // each a small crater of two to four centimetres; from further off only their mean is left
    vec2 cell = s * 30.0 + (vec2(clump, grain) - 0.5) * 2.2, at = floor(cell), e = cell - at - 0.5; float a = hash2(at + 3.1), b = hash2(at + 7.7), seen = 1.0 - smoothstep(0.35, 0.9, max(width2(cell).x, width2(cell).y));
    float o = length(e + (vec2(a, fract(b * 7.3)) - 0.5) * (0.8 - 0.6 * b)) / (0.16 + 0.34 * b), one = step(fract(a * 5.7), 0.40 + 0.6 * shell) * (1.0 - smoothstep(0.75, 1.0, o)) * (0.35 + 0.65 * smoothstep(0.18, 0.42, o));
    one = mix(0.38, one, seen);
    c = mix(c * (1.0 - 0.35 * shell), vec3(0.40, 0.385, 0.34) * (0.70 + 0.45 * grain), shell * one); n += (vec2(grain, clump) - 0.5) * 1.6 * shell;
    c = mix(c, mix(vec3(0.004, 0.006, 0.0035), vec3(0.016, 0.021, 0.009), clump * clump), 0.94 * weed); n += (vec2(clump, fine) - 0.5) * 1.2 * weed;
    r = mix(mix(r, 0.85, shell), 0.38, 1.0 - smoothstep(0.15, 0.50, h));
  }
  g_albedo = c; g_rough = r; g_ao = ao * (1.0 - 0.35 * foot * (1.0 - smoothstep(0.0, 0.12, v))); g_normal = vec3(n * 0.8, 0.0); g_spec = 0.6;
}

// Freeways and footbridges (pipeline/ground_decks.py). uv.x metres along; uv.y height on parapets, 4 + height on girders, -1 - height on columns,
// metres across the roadway on undersides.
void deckSurf(vec3 P, vec3 N, vec2 uv) {
  bool under = N.y < -0.5, top = N.y > 0.5, col = !under && uv.y < -0.9, gir = !under && uv.y > 3.5;
  float h = col ? -1.0 - uv.y : gir ? uv.y - 4.0 : uv.y;
  vec2 q = under ? uv : top ? P.xz : vec2(uv.x, P.y);
  float big = noiseF(P.xz * 0.013 + P.y * 0.02, -6.27), mid = noiseF(q * 0.19 + 0.3, -2.40), fine = noiseF(q * 1.2 + 0.6, 0.26);
  Surf a = layer(14.0, q / 2.12, 0.0);
  float dirt = texture2D(gColor, vec3(rot(q, 0.8) / 2.7, 15.0), -0.5).g * 0.5 + texture2D(gColor, vec3(rot(q, 2.0) / 9.1, 15.0), -0.3).g * 0.5;
  vec4 m = texture2D(gColor, vec3(q / 3.656 + 0.31, 19.0), -0.6);
  vec3 c = a.c * mix(vec3(0.262, 0.254, 0.232), vec3(0.330, 0.322, 0.298), big); vec2 n = a.n * 0.7, w = width2(q);
  // sheets of plywood or steel leave their edges and every one a tone of its own
  vec2 sheet = col ? vec2(1.0e3, 2.44) : under ? vec2(2.44, 1.22) : vec2(2.44, 1.0e3), g = vec2(q.x, col ? h : q.y) / sheet, id = floor(g), f = (0.5 - abs(g - id - 0.5)) * sheet;
  float line = max(cover(f.x, 0.004, w.x), cover(f.y, 0.004, w.y));
  if (!top) { c *= 0.93 + 0.14 * hash2(id + 3.7); c *= 1.0 - 0.45 * line * smoothstep(0.25, 0.55, mid * 0.6 + fine * 0.4); }
  // water comes through the joints of the roadway and over its rim, and leaves soot and lime
  float grime = 1.0 - smoothstep(0.34, 0.70, dirt), lime = 0.0;
  if (under) {
    float j = abs(fract(uv.x / 30.0) - 0.5) * 30.0;
    float wet = (1.0 - smoothstep(0.1, 1.6 + 2.4 * mid, j)) * smoothstep(0.35, 0.65, noiseF(vec2(uv.y * 0.083, floor(uv.x / 30.0) * 0.37 + 0.11), -3.59) * 0.7 + fine * 0.3);
    c *= 1.0 - 0.8 * cover(j, 0.02, w.x); grime = max(grime * 0.75, wet); lime = wet * smoothstep(0.60, 0.72, fine * 0.6 + mid * 0.4);
    c *= 0.80 + 0.12 * big;
  } else if (!top) {
    float run = noiseF(vec2(uv.x * 0.093, h * 0.010 + 0.3), -3.43) * 0.55 + noiseF(vec2(uv.x * 0.37, h * 0.024 + 0.71), -1.43) * 0.45, streak = smoothstep(0.50, 0.70, run) * smoothstep(0.3, 0.6, mid + 0.2 * big);
    if (col) {
      grime = max(grime * 0.6, max(streak * 0.7, 1.0 - smoothstep(0.0, 0.55, h + (mid - 0.5) * 0.5)));
      // the city paints over what is written there, in whatever grey is in the bucket
      vec2 b = vec2(uv.x / 1.35, (h - 0.35) / 1.75), i = floor(b), e = abs(b - i - 0.5); float hb = hash2(i + 5.3), hc = hash1(floor(P.x / 9.0) + 7.0 * floor(P.z / 9.0));
      float on = step(0.45, fract(hb + hc)) * step(0.0, i.y) * step(i.y, 0.5) * (1.0 - smoothstep(0.44, 0.465, max(e.x, e.y) + (fine - 0.5) * 0.05));
      c = mix(c, mix(vec3(0.335, 0.325, 0.30), vec3(0.42, 0.40, 0.355), hc) * (0.94 + 0.06 * a.c), on * 0.92); grime *= 1.0 - 0.5 * on;
    } else {
      grime = max(grime * 0.7, streak * (gir ? 0.95 : 0.8));
      if (gir) grime = max(grime, 1.0 - smoothstep(0.02, 0.10, h + (fine - 0.5) * 0.06));                     // the drip under the edge
      else { float j = (0.5 - abs(fract(uv.x / 6.1) - 0.5)) * 6.1; c *= 1.0 - 0.8 * cover(j, 0.007, w.x); grime = max(grime, 0.8 * (1.0 - smoothstep(0.0, 0.5, j + (mid - 0.3))) * smoothstep(0.3, 0.6, fine)); }
      lime = streak * smoothstep(0.62, 0.74, fine * 0.5 + mid * 0.5) * 0.7;
    }
  } else grime = min(1.0, grime + 0.35);
  c *= mix(vec3(1.06), vec3(0.40, 0.385, 0.355), grime * 0.85); c = mix(c, vec3(0.46, 0.45, 0.42), lime * 0.5);
  c *= clamp(1.0 + (m.b - 0.5) * 1.8, 0.45, 1.2);
  g_albedo = c; g_rough = 0.9; g_ao = under ? 0.7 : 1.0; g_spec = 0.5;
  g_normal = under || top ? vec3(n.x, 0.0, n.y) * 0.5 : vec3(-N.z, 0.0, N.x) * n.x * 0.6 + vec3(0.0, n.y * 0.6, 0.0);
}

// Soil, roots and clippings that a lawn leaves on the paving beside it. e: 1 at the lawn's edge, 0 from 12 cm on (ground_lawn.py SPILL).
// Red chert in thin beds, seen on three planes. k: how much of it shows.
void chert(vec3 P, vec3 N, float k) {
  vec2 p = P.xz; vec3 w = pow(abs(N), vec3(5.0)); w /= w.x + w.y + w.z;
  vec3 q = P * 0.36; float warp = noiseF(p * 0.05, -4.32) * 0.5;
  Surf x = layer(8.0, vec2(q.z, q.y * 1.5 + warp), 0.0), y = layer(8.0, q.xz * 0.9, 0.0), z = layer(8.0, vec2(q.x, q.y * 1.5 + warp), 0.0);
  vec3 c = min(pow(x.c * w.x + y.c * w.y + z.c * w.z, vec3(1.6)), vec3(1.15)), tint = mix(vec3(0.122, 0.084, 0.063), vec3(0.180, 0.138, 0.105), noiseF(p * 0.13 + P.y * 0.07, -2.94));
  float lichen = smoothstep(0.55, 0.75, noiseF(p * 0.5 + P.y * 0.2, -1.00)) * smoothstep(0.3, 0.9, N.y);
  vec3 n = vec3(0.0, x.n.y, x.n.x) * w.x + vec3(y.n.x, 0.0, y.n.y) * w.y + vec3(z.n.x, z.n.y, 0.0) * w.z;
  g_albedo = mix(g_albedo, mix(c * tint, c * vec3(0.21, 0.195, 0.145), lichen * 0.55), k); g_normal = mix(g_normal, n * 1.5, k);
  g_rough = mix(g_rough, 0.82, k); g_ao = mix(g_ao, 0.75, k);
}
void spill(vec2 p, float e) {
  float d = (1.0 - e) * 0.12, n = noiseF(p * 0.9 + 0.2, -0.15) * 0.5 + noiseF(p * 4.1, 2.04) * 0.3 + noiseF(p * 11.0, 3.46) * 0.2;
  float reach = 0.012 + 0.125 * smoothstep(0.32, 0.72, n), k = 1.0 - smoothstep(reach - 0.022, reach + 0.006, d);
  if (k < 0.01) return;
  Surf s = layer(12.0, p / 1.5, 0.0), g = layer(5.0, p / 1.3, 0.0);
  float leaf = smoothstep(0.42, 0.60, g.h * 0.6 + 0.4 * noiseF(p * 6.3 + 0.4, 2.66)) * (1.0 - smoothstep(0.02, 0.09, d));
  vec3 c = mix(s.c * vec3(0.082, 0.064, 0.044), g.c * mix(vec3(0.120, 0.105, 0.050), vec3(0.055, 0.080, 0.024), smoothstep(0.35, 0.65, n)), leaf);
  g_albedo = mix(g_albedo * (1.0 - 0.25 * e), c, k * 0.92); g_rough = mix(g_rough, 0.96, k); g_spec = mix(g_spec, 0.2, k);
  g_normal = mix(g_normal, vec3(s.n.x, 0.0, s.n.y) * 1.2, k); g_ao = mix(g_ao, 0.6 + 0.4 * s.h, k);
}

// After a drizzle. Everything flat is damp: darker, and slick under a thin film. Water stands where the ground lies low: in the gutter, in the ruts that
// tyres have pressed, on settled patches and slabs, in joints; hardly any on the crown of the road, and the steeper the street the less. Round
// a puddle the ground is soaked; that's the dark rim.
void wetSurf(vec2 p, vec3 N, int kind, float kerb) {
  float flat_ = smoothstep(0.35, 0.85, N.y), hold = 1.0 - smoothstep(0.022, 0.095, length(N.xz)), damp = min(1.0, cityWet.x * 1.5) * mix(0.35, 1.0, flat_) * mix(0.55, 1.0, hold);
  float n1 = noiseF(p * 0.05, -4.32), n2 = noiseF(p * 0.31 + 0.7, -1.69), n3 = noiseF(p * 1.45 + 0.2, 0.54), low = n1 * 0.40 + n2 * 0.38 + n3 * 0.22 + g_hollow, less = 0.40;
  if (kind == 0 || kind == 11 || kind == 12 || kind > 13 && kind < 18) {
    float gutter = (1.0 - smoothstep(0.12, 0.62, kerb)) * step(-0.4, kerb); vec2 rut = (kerb - vec2(3.25, 4.85)) / 0.30; rut = exp(-rut * rut);
    low += 0.26 * gutter + 0.07 * (rut.x + rut.y) - 0.07 * smoothstep(1.0, 4.6, kerb); less = mix(0.40, 0.16, gutter);
  }
  float d = low - mix(0.65, 0.47, cityWet.x) - less * (1.0 - hold);
  if (g_lawn > 0.5) d = -1.0;                                                     // it sinks in between the blades
  float pool = smoothstep(0.0, 0.030, d) * flat_, rim = smoothstep(-0.05, 0.0, d) * flat_, wet = max(damp * 0.85, rim);
  g_albedo = mix(vec3(dot(g_albedo, vec3(0.333))), g_albedo, 1.0 + 0.22 * wet) * mix(1.0, g_soak, wet) * (1.0 - 0.22 * pool);
  g_rough = mix(mix(g_rough, g_film + 0.28 * (0.5 - n2) + 0.20 * (0.5 - n3) - 0.05 * rim, damp), 0.085, pool);
  g_normal *= 1.0 - max(0.96 * pool, 0.40 * damp); g_wet = max(pool, 0.42 * damp * (1.0 - g_lawn));
}

void groundSurf(vec3 P, vec3 N, float dist) {
  int kind = int(vKind + 0.5);
  vec2 p = P.xz;
  bool uvFrame = false; float leaves = 0.0;
  vec3 gx = dFdx(P), gy = dFdy(P); float gl = length(gx), gt = length(gy);
  g_px = min(gl, gt); g_fine = 1.0 - smoothstep(0.0050, 0.0090, g_px); g_near = 1.0 - smoothstep(0.0100, 0.0190, g_px); g_noise = 10.0 + log2(max(g_px, 0.3 * max(gl, gt)) + 1e-6);
  vec4 road = roadAt(p);
  g_spec = 1.0;
  // the road's mesh knows the distance to the kerb exactly, the map only to 5 cm
  if (kind == 0 && vGuv.y > 0.5) road.x = mix(vGuv.y - 1.0, road.x, smoothstep(2.5, 4.0, vGuv.y - 1.0));
  if (kind == 3 || (road.x < 0.8 && road.x > -0.45 && kind != 1 && kind < 18 && kind != 4 && kind != 5)) road.w = kerbCode(p);
  // Everything that is asphalt or lies on it goes through one place: each call of asphaltSurf is one more copy of it in the program, and a program too
  // long for the card's memory of instructions costs time on every pixel. The same goes for the leaves.
  bool paint = kind > 13 && kind < 18, wall = kind == 9 && vGuv.y > 14.0 && (N.y > -0.5 || vGuv.y > 80.0), deck = kind == 9 && !wall && N.y > 0.9 && vGuv.x > 0.5;
  bool lot = (paint && vGuv.x > 0.5) || (kind == 8 && vGuv.x > 0.5 && vGuv.x < 1.5), filled = kind == 11, road_ = kind == 0 || kind == 12 || paint || lot || deck; float walk = 0.0;
  if (filled || road_) {
    vec4 r = lot ? lotRoad(p) : deck ? vec4(9.0, 9.0, 0.6, 0.0) : road; vec2 trench = vGuv;
    if (kind == 12) {
      float code = floor((vGuv.y + 2.0) * 0.25);
      if (code > 10.5 || (code > 2.5 && vGuv.y > 4.0 * code)) { filled = true; trench = vec2(0.0, 64.0 * (code - (code > 10.5 ? 11.0 : 3.0)) + 1.0); }
    }
    if (filled) patchSurf(trench, p, r); else asphaltSurf(p, r);
    if (kind == 12) tarSurf(vGuv, p, r); else if (paint) paintSurf(kind, p, r, dist); else if (lot) lotWear(p, vGuv.y);
    if (lot) g_albedo *= LOT_TINT; else if (!deck) leaves = gutterLeaves(p, road) * (paint ? 0.8 : 1.0);
    // the paths of a park: laid thin, old, never swept
    if (lot && !paint) leaves = clamp(0.12 + 0.5 * smoothstep(0.42, 0.72, noiseF(p * 0.09 + 0.3, -3.47)), 0.0, 0.6);
  }
  else if (kind == 13) bedSurf(vGuv, p, dist);
  else if (kind == 18) { tactileSurf(vGuv, p); uvFrame = true; }
  else if (kind == 19) { rampSurf(p, road); walk = 1.0; }
  else if (kind == 1) { sidewalkSurf(vGuv, p, dist, road); uvFrame = true; walk = 1.0; }
  else if (kind == 2) { brickSurf(vGuv, p); uvFrame = true; walk = 0.8; }
  else if (kind == 3) {
    Surf a = layer(14.0, vGuv / 2.12, 0.0);
    float stone = floor(vGuv.x / 3.05 + 0.5), h = hash1(stone + 0.3), face = 1.0 - smoothstep(0.35, 0.8, N.y);
    float m1 = noiseF(p * 0.21, -2.25), m2 = noiseF(vec2(vGuv.x * 0.7, vGuv.y * 2.0 + h), 1.00), fine = noiseF(vGuv * 2.7 + h, 1.43);
    float dirt = texture2D(gColor, vec3(vGuv / 1.7 + h, 15.0), -0.5).g;
    vec4 m = texture2D(gColor, vec3(vGuv.x / 3.656, vGuv.y / 3.656 + floor(h * 4.0) * 0.25 + 0.1, 19.0), -0.6);
    vec3 c = a.c * mix(vec3(0.215, 0.203, 0.180), vec3(0.315, 0.302, 0.275), h) * (0.72 + 0.45 * m1) * mix(0.55, 1.12, smoothstep(0.35, 0.72, dirt));
    c *= clamp(1.0 + (m.b - 0.5) * 2.5, 0.4, 1.2);
    // the edge is knocked about by wheels: broken bits show clean stone
    float edge = 1.0 - smoothstep(0.004, 0.030, abs(vGuv.y - 0.165) + 0.02 * (fine - 0.35));
    float chip = edge * smoothstep(0.50, 0.62, noiseF(vGuv * vec2(1.3, 1.3) + h * 5.0, 0.38) * 0.6 + fine * 0.4);
    float code = mod(road.w, 8.0);
    float w = max(width2(vGuv).x, 1e-3), joint = cover((0.5 - abs(fract(vGuv.x / 3.05) - 0.5)) * 3.05, 0.005, w);
    if (code > 0.5) {
      // paint of the parking rules, coat over coat, scraped off where the tyres reach
      vec3 paint = code < 1.5 ? vec3(0.330, 0.040, 0.030) : code < 2.5 ? vec3(0.520, 0.330, 0.040) : code < 3.5 ? vec3(0.560, 0.550, 0.520) : code < 4.5 ? vec3(0.050, 0.210, 0.090) : vec3(0.045, 0.130, 0.340);
      float gone = smoothstep(0.60, 0.70, noiseF(vGuv * 1.9 + 0.3, 0.93) * 0.45 + fine * 0.35 + 0.25 * (1.0 - a.h) + 0.10 * noiseF(p * 0.31, -1.69)) + chip;
      c = mix(c, paint * (0.62 + 0.5 * m1) * mix(0.8, 1.05, dirt), clamp(1.0 - gone, 0.0, 1.0) * 0.94);
      g_rough = 0.7;
    } else g_rough = 0.9;
    c = mix(c, a.c * vec3(0.33, 0.315, 0.28), chip * 0.7);
    c = mix(c, vec3(0.047, 0.045, 0.043), face * smoothstep(0.40, 0.70, m2) * 0.72);       // rubber from parking
    c *= 1.0 - 0.42 * face * (1.0 - smoothstep(0.0, 0.07, vGuv.y)); c = mix(c, vec3(0.035), joint * 0.85);
    g_albedo = c; g_ao = 1.0 - 0.25 * face; g_normal = vec3(a.n * 0.7, 0.0); g_spec = 0.6; uvFrame = true; walk = 0.7 * (1.0 - face);
  } else if (kind >= 4 && kind <= 7) {
    vec2 s = bankAt(P, gx, gy);
    // rock (7) is a hill like the untended grass (5.4): one rule for both says where the stone shows, so the shapes on the map have no edge
    bool untended = kind == 7 || (kind == 5 && vKind > 5.2); float speck = 0.5;
    float m = noiseF(p * 0.05, -4.32) * 0.5 + noiseF(p * 0.33, -1.60) * 0.5;
    vec2 lawn = kind == 6 ? vec2(0.7, 1.0) : lawnAt(p, kind == 4, m, road.x), bare = vec2(0.0);
    vec3 hill = vec3(0.0, 1.0, 0.5); vec2 lean = vec2(0.0);
    if (kind != 4) {
      float n = noiseF(p * 0.13 + 0.61, -2.94) * 0.40 + noiseF(p * 0.71 + 0.23, -0.49) * 0.38 + noiseF(p * 2.9, 1.54) * 0.22;
      bare = bareAt(road.xz, kind == 6, kind == 6 || untended, n); speck = n;
      if (bare.y > 0.0 && bare.x < 1.0) {
        // tussocks of half a metre to two, with shadow between them
        vec2 q = p * 0.17 + 0.13; float t1 = noiseF(q, -2.56);
        hill = wildAt(p, n, t1, noiseF(p * 0.47 + 0.47, -1.09));
        lean = (t1 - vec2(noiseF(q + vec2(0.06, 0.0), -2.56), noiseF(q + vec2(0.0, 0.06), -2.56))) * 1.2 * bare.y;
        lawn.x = mix(lawn.x, 0.85 * hill.x, bare.y);
      }
    }
    g_lawn = lawn.y * (1.0 - bare.x); g_rough = 0.92; g_ao = 0.83; g_albedo = vec3(0.0); g_normal = vec3(0.0);
    if (g_lawn > 0.0) {
      float k = lawn.x;
      Surf g1 = Surf(vec3(0.91, 0.93, 0.80), vec2(0.0), 0.3, 0.38), dry = Surf(vec3(0.94, 0.93, 0.80), vec2(0.0), 0.5, 0.5);
      if (g_near > 0.0) {
        g1 = mixS(g1, layer(5.0, s * 0.45, 0.0), g_near);
        if (k < 0.99) dry = mixS(dry, layer(6.0, s * 0.3, 0.0), g_near);
      }
      // the scan is of a meadow, its leaves from yellow to blue: a mown lawn is of one kind of green
      g1.c = mix(vec3(dot(g1.c, vec3(0.25, 0.60, 0.15))), g1.c, 0.38); dry.c = mix(vec3(dot(dry.c, vec3(0.25, 0.60, 0.15))) * vec3(1.01, 1.0, 0.86), dry.c, 0.5);
      vec3 lush = g1.c * (0.55 + 0.45 * tone(5.0, rot(s, 1.1) * 0.13, 0.0)) * LAWN_LUSH * 1.05, brown = dry.c * mix(LAWN_DRY * 1.15, WILD_DRY, bare.y);
      vec2 n = kind != 4 ? mix(dry.n, g1.n, k) : g1.n;
      g_albedo = mix(brown, lush, k) * mix(1.0, hill.y * mix(0.58, 1.32, hill.z), bare.y); g_normal = vec3(n.x + lean.x, 0.0, n.y + lean.y); g_ao = kind != 4 ? 0.6 + 0.4 * g1.h : 1.0;
    }
    if (lawn.y < 1.0) {                                                 // the lot's own paving, as bright as in the picture from the air
      Surf con = Surf(vec3(0.97), vec2(0.0), 0.6, 0.5); if (g_near > 0.0) con = mixS(con, layer(14.0, rot(s, 0.35) / 2.12, 0.0), g_near);
      float lum = clamp(dot(pow(aerialAt(p), vec3(2.2)), vec3(0.3, 0.6, 0.1)) * 0.62, 0.10, 0.225);
      float dirt = texture2D(gColor, vec3(rot(s, 0.8) / 2.3, 15.0), -0.5).g * 0.5 + texture2D(gColor, vec3(rot(s, 2.0) / 7.9, 15.0), -0.3).g * 0.5;
      vec4 mk = texture2D(gColor, vec3(rot(s, 0.35) / 3.656, 19.0), -0.6);
      vec3 pave = con.c * lum * vec3(1.0, 0.965, 0.89) * mix(vec3(0.60, 0.58, 0.54), vec3(1.10), smoothstep(0.34, 0.70, dirt + (m - 0.5) * 0.45));
      pave *= clamp(1.0 + (mk.b - 0.5) * 2.2, 0.4, 1.2) * (1.0 - 0.75 * mk.g);
      if (N.y > 0.93) slabs(p, vGuv.y, pave, con.n);
      g_albedo = mix(pave, g_albedo, lawn.y);
      g_normal = mix(vec3(con.n.x, 0.0, con.n.y) * 0.5, g_normal, lawn.y); g_rough = 0.9; g_ao = 1.0;
    }
    if (bare.x > 0.0) {
      Surf a = layer(7.0, s * 0.34, 0.0), b = layer(6.0, rot(s, 0.6) * 0.27, 0.0);
      float loam = smoothstep(0.42, 0.62, noiseF(p * 0.06, -4.06) * 0.6 + noiseF(p * 0.4, -1.32) * 0.4);
      vec3 air = pow(aerialAt(p), vec3(2.2)); air /= max(dot(air, vec3(0.333)), 0.03);
      g_albedo = mix(g_albedo, mix(a.c * vec3(0.27, 0.19, 0.125), b.c * vec3(0.24, 0.19, 0.105), loam) * mix(vec3(1.0), air, 0.4), bare.x);
      vec2 n = mix(a.n, unrot(b.n, 0.6), loam);
      g_normal = mix(g_normal, vec3(n.x, 0.0, n.y), bare.x); g_rough = mix(g_rough, 0.95, bare.x); g_ao = mix(g_ao, 0.7 + 0.3 * a.h, bare.x); g_spec = mix(g_spec, 0.3, bare.x);
    }
    if (untended) {
      float steep = smoothstep(0.50, 1.15, sqrt(max(1.0 - N.y * N.y, 0.0)) / max(N.y, 0.05));
      float stone = steep > 0.0 ? smoothstep(0.46, 0.58, steep * 0.56 + (speck - 0.5) * 1.15 + (noiseF(p * 1.7 + P.y * 0.6, 0.77) - 0.5) * 0.55 + (kind == 7 ? 0.09 : 0.0) - hill.x * 0.20) : 0.0;
      if (stone > 0.0) { chert(P, N, stone); g_lawn *= 1.0 - stone; }
    }
  } else if (kind == 8 && vGuv.x > 9.5) {
    playSurf(p, vGuv);
  } else if (kind == 8 && vGuv.x > 5.5) {
    plazaSurf(p, vGuv); walk = 0.6;
  } else if (kind == 8 && vGuv.x > 1.5) {
    yardSurf(bankAt(P, gx, gy), N, floor(vGuv.x + 0.5)); leaves = clamp(0.35 + 0.5 * (noiseF(p * 0.11 + 0.7, -3.18) - 0.4), 0.05, 0.7) * (1.0 - 0.3 * g_leafy);
  } else if (kind == 8) {
    // walks, steps and drives of the lots, paths of the parks: old concrete, or trodden earth where the air photo is brown
    vec3 air = pow(aerialAt(p), vec3(2.2)); float lum = dot(air, vec3(0.333));
    float earth = smoothstep(0.03, 0.09, air.r - air.b) * step(6.0, -road.x), flat_ = smoothstep(0.7, 0.95, N.y);
    vec2 q = N.y > 0.7 ? p : abs(N.x) > abs(N.z) ? P.zy : P.xy;
    Surf a = layer(14.0, rot(q, 0.35) / 2.12, 0.0);
    float mid = noiseF(q * 0.23 + 0.7, -2.12), dirt = texture2D(gColor, vec3(rot(q, 0.8) / 2.3, 15.0), -0.5).g * 0.5 + texture2D(gColor, vec3(rot(q, 2.0) / 7.9, 15.0), -0.3).g * 0.5;
    vec4 m = texture2D(gColor, vec3(rot(q, 0.35) / 3.656, 19.0), -0.6);
    vec3 c = a.c * mix(vec3(0.250, 0.238, 0.215), vec3(0.300, 0.290, 0.265), noiseF(p * 0.017, -5.88)) * clamp(0.72 + lum * 1.6, 0.75, 1.2);
    c *= mix(vec3(0.50, 0.475, 0.43), vec3(1.08), smoothstep(0.36, 0.72, dirt + (mid - 0.5) * 0.3));
    c *= clamp(1.0 + (m.b - 0.5) * 2.2, 0.4, 1.2) * (1.0 - 0.75 * m.g * flat_);
    c = mix(c, vec3(0.055), smoothstep(0.62, 0.75, m.r) * 0.8 * flat_);
    c *= mix(0.80, 1.0, flat_);                                                          // the front of a step gets the kicks and the splashes
    if (flat_ > 0.5) slabs(p, vGuv.y, c, a.n);
    if (earth > 0.0) { Surf b = layer(7.0, p * 0.4, 0.0); c = mix(c, b.c * vec3(0.30, 0.22, 0.15) * (0.75 + 0.5 * mid), earth); a.n = mix(a.n, b.n, earth); }
    g_albedo = c; g_normal = N.y > 0.7 ? vec3(a.n.x, 0.0, a.n.y) * 0.6 : vec3(0.0); g_rough = 0.9; g_ao = 1.0; g_spec = 0.6;
    walk = 0.85 * flat_;
  } else if (wall) {
    if (mod(floor((vGuv.y + 1.0) / 16.0), 8.0) > 6.5) tileSurf(P, N, vGuv);
    else { wallSurf(P, N, vGuv); uvFrame = true; }
  } else if (kind == 9) {
    deckSurf(P, N, vGuv);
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
  if (walk > 0.0) leaves = walkLeaves(p, road) * walk;
  // the tile worker adds 0.4 x "how near a lawn is" to the kind, on grass 0.4 where nobody tends it
  float edge = vKind - float(kind);
  if (edge > 0.004 && kind != 5) { spill(p, min(edge * 2.5, 1.0)); leaves = max(leaves, 0.55 * edge * 2.5); }
  if (cityWet.x > 0.0 && g_glow == 0.0) { if (g_lawn > 0.5) { g_soak = 0.80; g_film = 0.60; } else if (kind == 6) { g_soak = 0.48; g_film = 0.74; } wetSurf(p, N, kind, road.x); }
  litter(p, leaves);
  g_normal = normalize(N + (g_normal - N * dot(g_normal, N)) * 0.9);
}
#else
// For a graphics card that refuses all of the above: plain colours and the picture from the air, so that there's a floor in any case.
float noiseF(vec2 q, float l) { return texture2D(gNoise, q).r; }
void groundSurf(vec3 P, vec3 N, float dist) {
  int kind = int(vKind + 0.5);
  float big = noiseF(P.xz * 0.031, 0.0), fine = noiseF(P.xz * 0.43, 0.0);
  vec3 air = pow(texture2D(gAerial, ${mapUv("P.xz")}).rgb, vec3(2.2)) * 0.62;
  vec3 c = kind == 0 || kind == 11 ? vec3(0.105, 0.105, 0.103) : kind == 1 || kind == 3 || kind == 9 || kind == 19 ? vec3(0.270, 0.262, 0.238) : kind == 2 ? vec3(0.180, 0.105, 0.085)
    : kind == 12 ? vec3(0.03) : kind == 13 ? vec3(0.075, 0.058, 0.042) : kind == 14 ? vec3(0.45) : kind == 15 || kind == 18 ? vec3(0.42, 0.25, 0.04) : kind == 16 ? vec3(0.18, 0.05, 0.04) : kind == 17 ? vec3(0.07, 0.20, 0.09) : air;
  g_albedo = c * (0.80 + 0.25 * big + 0.15 * fine); g_normal = normalize(N); g_rough = 0.92; g_ao = 1.0; g_spec = 0.3;
  g_wet = cityWet.x * smoothstep(0.8, 0.96, N.y) * 0.5; g_albedo *= 1.0 - 0.6 * g_wet; g_rough = mix(0.92, 0.35, g_wet);
}
#endif`;

class Defines {
  SFGROUND = false;
  SFGROUND_FULL = false;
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
    (d as unknown as Defines).SFGROUND = (d as unknown as Defines).SFGROUND_FULL = true;
  }
  /** The first thing that goes when the program doesn't compile (Babylon's own ranks start at 0). */
  override addFallbacks(_d: MaterialDefines, f: EffectFallbacks, rank: number) {
    f.addFallback(-1, "SFGROUND_FULL");
    return rank;
  }
  override isReadyForSubMesh() {
    return this.tex.color.isReady() && this.tex.detail.isReady() && this.tex.aerial.isReady() && this.tex.road.isReady() && this.sky.noise.isReady();
  }
  override getSamplers(s: string[]) {
    s.push("gColor", "gDetail", "gAerial", "gNoise", "gRoad", ...CITY_LIGHT_SAMPLERS);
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
    u.setTexture("gRoad", this.tex.road);
    bindCityLight(u, this.env);
  }
  override getCustomCode(type: string): Record<string, string> {
    if (type === "vertex")
      return {
        CUSTOM_VERTEX_DEFINITIONS: "attribute vec2 guv; attribute float kind; varying vec2 vGuv; varying float vKind;",
        CUSTOM_VERTEX_MAIN_END: /* glsl */ `
          vGuv = guv; vKind = kind;
          // what lies on the road is drawn a little nearer along the line of sight: same place on screen, no flicker
          if (kind > 10.5 && kind < 17.5) gl_Position = viewProjection * vec4(mix(worldPos.xyz, vEyePosition.xyz, kind > 13.5 ? 0.0036 : 0.003), 1.0);`,
      };
    return {
      CUSTOM_FRAGMENT_DEFINITIONS: FRAG + GROUND_GLSL,
      CUSTOM_FRAGMENT_MAIN_BEGIN: "groundSurf(vPositionW, normalize(vNormalW), distance(vEyePosition.xyz, vPositionW));",
      CUSTOM_FRAGMENT_UPDATE_ALBEDO: /* glsl */ `
        surfaceAlbedo = g_albedo;`,
      CUSTOM_FRAGMENT_UPDATE_METALLICROUGHNESS: /* glsl */ `
        metallicRoughness = vec2(0.0, g_rough);`,
      CUSTOM_FRAGMENT_BEFORE_LIGHTS: /* glsl */ `
        #if defined(DIRLIGHT0) && defined(SFGROUND_FULL)
        if (g_lawn < 0.5) g_normal = relief(g_normal, normalize(vNormalW), -dot(normalize(${sunName(this._material)}.xyz), normalize(vNormalW)));
        #endif
        normalW = g_normal;`,
      CUSTOM_FRAGMENT_BEFORE_FINALCOLORCOMPOSITION: /* glsl */ `
        float g_vis; vec3 g_sky, g_lamp; vec4 g_soft;
        #ifdef REFLECTION
        cityAround(vPositionW, normalW, reflect(-viewDirectionW, normalW), reflectionOut.environmentIrradiance, g_vis, g_sky, g_soft, g_lamp);
        #else
        cityAround(vPositionW, normalW, normalW, vec3(1.0), g_vis, g_sky, g_soft, g_lamp);
        #endif
        g_vis *= g_ao;
        // stones and pores shade each other: a rough street shines far less at a flat angle than the smooth surface of the model; water fills them
        float g_shine = mix(g_spec, 1.0, g_wet);
        #ifdef REFLECTION
        // a rough street seen at a flat angle mirrors what stands low over it, houses, trees and cars, not the sky: most of what is cut of the
        // sky's reflection comes back as light that the street and the walls throw about; a wet one keeps the mirror
        float g_keep = mix(g_vis * g_vis * g_shine, g_vis, g_wet);
        vec3 g_low = mix(cityBounce.rgb, vec3(dot(cityBounce.rgb, vec3(0.2126, 0.7152, 0.0722))), 0.65);
        g_low = mix(g_low, g_soft.rgb, g_soft.a);
        finalIrradiance *= g_sky * g_ao;
        finalRadianceScaled = finalRadianceScaled * g_keep + g_low * colorSpecularEnvironmentReflectance * vLightingIntensity.z * 0.8 * (g_vis - g_keep);
        #endif
        #ifdef SPECULARTERM
        finalSpecularScaled *= g_shine;
        #endif
        #ifdef SFGROUND_FULL
        if (g_leafy > 0.0) {                                 // nor do the leaves of ivy, each one lies its own way
          #ifdef REFLECTION
          finalRadianceScaled *= 1.0 - 0.6 * g_leafy * (1.0 - g_wet);
          #endif
          #ifdef SPECULARTERM
          finalSpecularScaled *= 1.0 - 0.5 * g_leafy * (1.0 - g_wet);
          #endif
        }
        if (g_lawn > 0.0) {                                  // blades have no common surface that could shine
          #ifdef REFLECTION
          finalRadianceScaled *= 1.0 - mix(0.85, 0.65, min(1.0, cityWet.x * 1.5)) * g_lawn;
          #endif
          #ifdef SPECULARTERM
          finalSpecularScaled *= 1.0 - mix(0.9, 0.7, min(1.0, cityWet.x * 1.5)) * g_lawn;
          #endif
          finalDiffuse *= mix(vec3(1.0), lawnThrough(vPositionW - vEyePosition.xyz, hazeLight.xy, g_albedo), g_lawn);
        }
        #endif
        finalDiffuse += surfaceAlbedo * (g_lamp * g_ao + g_glow * STATION) + g_beyond * STATION;`,
      // tells the pass that adds the reflections of the street (APPLY in postShaders.ts) that this is ground, and how rough
      CUSTOM_FRAGMENT_BEFORE_FRAGCOLOR: "if (g_lawn < 0.5 && max(cityWet.x, cityLamp.x) > 0.001) finalColor.a = packGround(finalColor.a, g_rough, fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453));",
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
