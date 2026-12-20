import { mapUv } from "../core/extent";
import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { MaterialDefines } from "@babylonjs/core/Materials/materialDefines";
import type { BaseTexture } from "@babylonjs/core/Materials/Textures/baseTexture";
import { MaterialPluginBase } from "@babylonjs/core/Materials/materialPluginBase";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import type { Scene } from "@babylonjs/core/scene";
import type { Env } from "../core/env";
import type { Sky } from "../core/sky";
import { LAWN_GLSL } from "./lawn";
import { CITY_LIGHT_GLSL, bindCityLight, CITY_LIGHT_SAMPLERS, CITY_LIGHT_UNIFORMS } from "./cityLight";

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
export const GROUND_LAYERS = 14;

const FRAG = /* glsl */ `
precision highp sampler2DArray;
uniform sampler2DArray gColor; uniform sampler2DArray gDetail; uniform sampler2D gAerial; uniform sampler2D gNoise; uniform sampler2D gRoad;
varying vec2 vGuv; varying float vKind;
${CITY_LIGHT_GLSL}
vec3 g_albedo; vec3 g_normal; float g_rough; float g_ao; float g_lawn = 0.0;

struct Surf { vec3 c; vec2 n; float r; float h; };
// colours are stored around 0.3 linear, so that a tint is the real average albedo
Surf unpack(vec4 c, vec4 d) { return Surf(pow(c.rgb, vec3(2.2)) / 0.3, d.xy * 2.0 - 1.0, d.z, c.a); }
Surf mixS(Surf a, Surf b, float k) { return Surf(mix(a.c, b.c, k), mix(a.n, b.n, k), mix(a.r, b.r, k), mix(a.h, b.h, k)); }
// temporal anti-aliasing averages many samples per pixel, so the textures can be read sharper than usual
Surf layer(float l, vec2 uv, float bias) {
  return unpack(texture2D(gColor, vec3(uv, l), bias - 0.6), texture2D(gDetail, vec3(uv, l), bias - 0.4));
}
vec2 rot(vec2 p, float a) { float s = sin(a), c = cos(a); return vec2(c * p.x - s * p.y, s * p.x + c * p.y); }
vec2 unrot(vec2 n, float a) { return rot(n, -a); }
float noiseF(vec2 p) { return texture2D(gNoise, p).r; }
float hash1(float n) { return fract(sin(n * 91.345) * 47453.5453); }
float hash2(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
${LAWN_GLSL}
vec3 aerialAt(vec2 p) { return texture2D(gAerial, ${mapUv("p")}).rgb; }

// A scan without its repeat: two copies shifted by amounts that change from place to place, blended where the picture allows it.
Surf wide(float l, vec2 uv, float where) {
  float k = where * 9.0, i = floor(k), f = fract(k);
  vec2 dx = dFdx(uv) * 0.66, dy = dFdy(uv) * 0.66;
  vec2 a = uv + vec2(hash1(i + l * 7.0), hash1(i + 31.7 + l)), b = uv + vec2(hash1(i + 1.0 + l * 7.0), hash1(i + 32.7 + l));
  vec4 ca = textureGrad(gColor, vec3(a, l), dx, dy), cb = textureGrad(gColor, vec3(b, l), dx, dy);
  float m = smoothstep(0.3, 0.7, f + 0.22 * (cb.a - ca.a));
  Surf A = unpack(ca, textureGrad(gDetail, vec3(a, l), dx, dy)), B = unpack(cb, textureGrad(gDetail, vec3(b, l), dx, dy));
  return mixS(A, B, m);
}

// x: metres to the kerb, positive on the road; y: metres to the nearest building; z: age of the asphalt; w: 1 away from junctions
vec4 roadAt(vec2 p) {
  vec4 r = texture2D(gRoad, ${mapUv("p")});
  return vec4((r.r * 255.0 - 128.0) * 0.05, r.g * 12.75, r.b, r.a);
}

void asphaltSurf(vec2 p, vec4 road) {
  float big = noiseF(p * 0.0137), mid = noiseF(p * 0.071 + 0.37), fine = noiseF(p * 0.43 + 0.11);
  float age = clamp(road.z * 0.85 + 0.08 + (mid - 0.5) * 0.34 + (big - 0.5) * 0.3, 0.0, 1.0);
  float w1 = smoothstep(0.06, 0.3, age), w2 = smoothstep(0.34, 0.85, age);
  Surf s = Surf(vec3(0.0), vec2(0.0), 0.8, 0.5);
  if (w1 < 1.0) { s = wide(9.0, p / 2.1, noiseF(p * 0.017)); s.c *= vec3(0.047, 0.048, 0.050); }
  if (w1 > 0.0 && w2 < 1.0) { Surf b = wide(1.0, rot(p, 0.5) / 3.0, noiseF(p * 0.013 + 0.2)); b.n = unrot(b.n, 0.5); b.c *= vec3(0.094, 0.093, 0.090); s = mixS(s, b, w1); }
  if (w2 > 0.0) { Surf c = wide(0.0, p / 4.04, noiseF(p * 0.011 + 0.6)); c.c *= vec3(0.158, 0.153, 0.146); s = mixS(s, c, w2); }
  // a 30 m scan from above carries what no close-up has: tyre marks, spills, uneven laying
  Surf far = layer(2.0, rot(p, 0.35) / 30.0, 0.0);
  float fl = dot(far.c, vec3(0.333));
  vec3 c = s.c * mix(1.0, clamp(fl, 0.45, 1.6), 0.75) * (0.86 + 0.28 * big) * (0.93 + 0.14 * fine);
  // the gutter collects dust, grit and leaves
  float gut = (1.0 - smoothstep(0.05, 0.85, road.x + (mid - 0.5) * 0.7 + (fine - 0.5) * 0.35)) * smoothstep(-0.6, 0.0, road.x + 0.5);
  if (gut > 0.01) {
    Surf l = wide(10.0, p / 2.0, noiseF(p * 0.03 + 0.4));
    float k = gut * (0.35 + 0.65 * smoothstep(0.35, 0.65, noiseF(p * 0.05 + 0.8)));
    c = mix(c, l.c * vec3(0.092, 0.078, 0.062), k * 0.85);
    s.n = mix(s.n, l.n, k); s.r = mix(s.r, 0.95, k);
  }
  g_albedo = c; g_rough = clamp(s.r + 0.06, 0.55, 0.97); g_normal = vec3(s.n.x, 0.0, s.n.y); g_ao = 1.0;
}

// Trenches refilled with whatever the crew brought that day.
void patchSurf(vec2 uv, vec2 p, vec4 road) {
  float tone = floor(uv.y / 64.0);
  float l = tone < 3.0 ? 9.0 : tone < 6.0 ? 1.0 : 0.0;
  Surf s = layer(l, rot(p, 1.3 + tone) / (l == 0.0 ? 4.04 : l == 1.0 ? 3.0 : 2.1), 0.0);
  float mid = noiseF(p * 0.09 + 0.6);
  g_albedo = s.c * mix(0.040, 0.150, tone / 7.0) * vec3(1.0, 0.985, 0.96) * (0.8 + 0.4 * mid);
  g_rough = clamp(s.r + 0.05, 0.55, 0.97); g_normal = vec3(unrot(s.n, 1.3 + tone), 0.0).xzy; g_ao = 1.0;
}

// Sealed and open cracks. The strip repeats the asphalt under it, so that its rim is as ragged as we like without a hard edge.
void tarSurf(vec2 uv, vec2 p, vec4 road) {
  asphaltSurf(p, road);
  bool opened = uv.y > 2.0;
  float v = abs(uv.y - (opened ? 4.0 : 0.0));
  float n = noiseF(p * 1.9) * 0.6 + noiseF(p * 5.3 + 0.3) * 0.4;
  if (opened) {
    float k = 1.0 - smoothstep(0.35, 0.95, v + (n - 0.5) * 1.1);
    g_albedo = mix(g_albedo * (1.0 - 0.35 * (1.0 - v)), vec3(0.013, 0.012, 0.011), k * 0.9);
    g_ao = 1.0 - 0.7 * k; g_rough = mix(g_rough, 1.0, k);
  } else {
    float k = 1.0 - smoothstep(0.62, 0.95, v + (n - 0.5) * 0.75);
    float worn = smoothstep(0.5, 0.75, noiseF(p * 0.21 + 0.4)) * 0.45;
    g_albedo = mix(g_albedo, vec3(0.017, 0.017, 0.018), k * (0.93 - worn));
    g_rough = mix(g_rough, 0.42 + 0.3 * n, k); g_normal *= 1.0 - 0.75 * k;
  }
}

// Lines, crossings and coloured lanes. Tyres take the paint off the stones that stand up, water and grit take the rest;
// what is left is grey with rubber. How far that has gone differs from street to street.
void paintSurf(int kind, vec2 p, vec4 road, float dist) {
  asphaltSurf(p, road);
  vec3 stone = g_albedo;
  float h1 = texture2D(gColor, vec3(p / 4.04, 0.0), -0.6).a, h2 = texture2D(gColor, vec3(rot(p, 0.5) / 3.0, 1.0), -0.6).a;
  float big = noiseF(p * 0.0061 + 0.13), mid = noiseF(p * 0.083 + 0.51), fine = noiseF(p * 0.61 + 0.27), grit = noiseF(p * 3.1);
  bool lane = kind > 15;
  // 0 fresh .. 1 nearly gone
  float gone = clamp(0.10 + 0.95 * smoothstep(0.30, 0.80, big) + (mid - 0.5) * 0.75 + (fine - 0.5) * 0.35 + (lane ? 0.12 : 0.0) + 0.12 * road.z, 0.03, 0.86);
  float up = h1 * 0.5 + h2 * 0.25 + grit * 0.25;                            // what sticks out is worn first
  float left = 1.0 - smoothstep(-0.10, 0.10, gone * 0.92 - (1.0 - up) - 0.02);
  // chips where the film has let go of the road
  left *= 1.0 - smoothstep(0.60, 0.67, noiseF(p * 2.3 + 0.6) * 0.40 + fine * 0.25 + noiseF(p * 7.9) * 0.35 + gone * 0.13);
  float crack = 1.0 - smoothstep(0.12, 0.28, h2);
  left *= 1.0 - 0.85 * crack;
  // far away the pattern is smaller than a pixel: use how much is left on average
  float px = max(length(dFdx(p)), length(dFdy(p)));
  left = mix(left, 1.0 - gone * 0.55, smoothstep(0.03, 0.16, px));
  vec3 tint = kind == 14 ? vec3(0.56, 0.555, 0.535) : kind == 15 ? vec3(0.56, 0.345, 0.055) : kind == 16 ? vec3(0.255, 0.066, 0.050) : vec3(0.085, 0.27, 0.115);
  float grime = clamp(0.25 + 0.75 * gone + (mid - 0.5) * 0.5 + (grit - 0.5) * 0.4, 0.0, 1.0);
  tint *= mix(vec3(1.0), lane ? vec3(0.66, 0.68, 0.70) : vec3(0.60, 0.585, 0.56), grime);
  tint *= 0.80 + 0.40 * mix(h1, 0.5, 0.35);
  g_albedo = mix(stone, tint, left * 0.96);
  g_rough = mix(g_rough, 0.62 + 0.2 * grime, left); g_normal *= 1.0 - 0.35 * left;
}

// Scored concrete: 3 ft squares along the kerb. Every pour has its own colour, every slab its own dirt and a slight tilt.
void sidewalkSurf(vec2 uv, vec2 p, float dist, vec4 road) {
  vec2 g = uv / 0.914, id = floor(g), f = fract(g) - 0.5;
  float h1 = hash2(id), h3 = hash2(id + 17.3), h4 = hash2(id + 41.9);
  vec2 pour = floor(vec2(uv.x / 5.48, uv.y / 1.83));
  float h2 = hash2(pour + 7.7);
  Surf a = layer(3.0, (rot(uv, h2 > 0.5 ? 0.0 : 1.5708) + vec2(h2 * 7.3, hash2(pour) * 5.1)) / 3.0, 0.0);
  Surf grit = layer(13.0, uv / 2.4 + h2, 0.0);
  float speck = smoothstep(0.25, 0.75, noiseF(p * 0.019 + h2 * 0.35));
  float big = noiseF(p * 0.05 + 0.3), mid = noiseF(p * 0.23 + 0.7), fine = noiseF(p * 1.1);
  vec3 tint = mix(vec3(0.225, 0.208, 0.182), vec3(0.315, 0.300, 0.275), h2) * (0.90 + 0.20 * h1);
  bool fresh = h3 > 0.986;                                   // a slab replaced not long ago
  if (fresh) tint = vec3(0.355, 0.345, 0.32);
  vec3 c = tint * mix(a.c, a.c * grit.c, 0.55 * speck);
  // years of feet, rain and drips: blotches at three sizes, darker by the walls and the kerb
  float grime = smoothstep(0.30, 0.78, big * 0.45 + mid * 0.4 + fine * 0.15);
  c *= mix(vec3(1.10), vec3(0.62, 0.595, 0.555), grime * (fresh ? 0.25 : 0.9));
  float wall = 1.0 - smoothstep(0.0, 0.75, road.y + (mid - 0.5) * 0.8), kerb = 1.0 - smoothstep(0.1, 0.8, -road.x + (mid - 0.5) * 0.7);
  c *= 1.0 - 0.36 * max(wall, kerb * 0.7);

  // tooled joints, 9 mm wide, wandering a little and filled with dirt; a wider one every 20 ft
  float w = max(fwidth(uv.x), fwidth(uv.y));
  vec2 wob = (vec2(noiseF(p * 0.9), noiseF(p * 0.9 + 0.5)) - 0.5) * 0.006;
  vec2 dj = (0.5 - abs(f)) * 0.914 + wob;
  float wideJ = step(abs(mod(id.x + (f.x > 0.0 ? 1.0 : 0.0), 6.0)), 0.5);
  vec2 hw = vec2(mix(0.0045, 0.009, wideJ), 0.0045);
  vec2 line = 1.0 - smoothstep(hw - w * 0.5, hw + w * 0.6 + 0.0015, dj);
  float cover = clamp(max(hw.x, hw.y) * 2.0 / max(w, 1e-4), 0.0, 1.0);        // how much of a pixel a joint fills
  float j = max(line.x, line.y) * mix(cover, 1.0, step(w, 0.009)) * (1.0 - smoothstep(0.05, 0.35, w));
  float round_ = max(1.0 - smoothstep(0.0, 0.035, dj.x), 1.0 - smoothstep(0.0, 0.035, dj.y)) * (1.0 - smoothstep(0.01, 0.05, w));
  c *= 1.0 - 0.14 * round_;
  float moss = smoothstep(0.60, 0.72, noiseF(p * 0.13 + 0.55)) * smoothstep(0.42, 0.6, fine);
  c = mix(c, mix(vec3(0.045, 0.041, 0.036), vec3(0.055, 0.070, 0.022), moss), j * 0.82);
  vec2 n = a.n * 0.7 + (vec2(h1, h4) - 0.5) * 0.03;
  // rounded shoulders of the joint
  n += sign(f) * vec2(1.0 - smoothstep(hw.x, hw.x + 0.012, dj.x), 1.0 - smoothstep(hw.y, hw.y + 0.012, dj.y)) * 0.28 * (1.0 - j) * (1.0 - smoothstep(0.002, 0.008, w));

  // one slab in nine is cracked: the crack is a real one, from the asphalt scan
  if (h4 > 0.89 && !fresh) {
    float k = texture2D(gColor, vec3(rot(uv, h1 * 6.28) / 3.0 + h3, 1.0), -0.5).a;
    float cr = (1.0 - smoothstep(0.10, 0.26, k)) * (1.0 - smoothstep(0.004, 0.02, w));
    c *= 1.0 - 0.7 * cr;
  }
  // trodden gum: black, uneven, in groups
  if (dist < 26.0 && !fresh) {
    vec2 q = uv * 3.1, gi = floor(q);
    float gh = hash2(gi + 3.1), crowd = smoothstep(0.42, 0.66, noiseF(p * 0.045 + 0.15));
    vec2 go = vec2(hash1(gh * 37.1), hash1(gh * 91.7)) * 0.64 + 0.18, d = fract(q) - go;
    float rad = mix(0.022, 0.060, hash1(gh * 11.3)) * (1.0 + (noiseF(p * 3.7) - 0.5) * 0.9);
    float gum = (1.0 - smoothstep(rad * 0.75, rad * 1.1, length(d * vec2(1.0, 0.75 + 0.5 * hash1(gh * 5.7))))) * step(1.0 - 0.42 * crowd, gh);
    c = mix(c, vec3(0.055, 0.052, 0.050) * (1.0 + 1.6 * step(0.8, hash1(gh * 3.3))), gum * 0.8 * (1.0 - smoothstep(14.0, 26.0, dist)));
  }
  g_albedo = c; g_rough = clamp(a.r + 0.28 - 0.1 * (1.0 - grime), 0.6, 0.96); g_ao = 1.0 - 0.45 * j;
  g_normal = vec3(n, 0.0);
}

// Soil in the pavement around a tree, with its edging.
void bedSurf(vec2 uv, vec2 p, float dist) {
  float t = floor((uv.y + 2.0) / 4.0), edge = mod(t, 5.0), fill = floor(t / 5.0 + 0.01);
  vec2 q = vec2(uv.x, uv.y - 4.0 * t);
  float r = max(abs(q.x), abs(q.y)), mid = noiseF(p * 0.37 + 0.2), fine = noiseF(p * 1.7);
  if (r < 0.985 || edge < 0.5) {
    Surf s = layer(12.0, rot(p, 0.8) / 3.0, 0.0);
    vec3 c = mix(s.c, vec3(dot(s.c, vec3(0.33))), 0.45) * vec3(0.092, 0.070, 0.050);
    if (fill > 1.5) { s = layer(7.0, p / 1.7, 0.0); c = s.c * vec3(0.27, 0.215, 0.15); }
    Surf m = layer(11.0, rot(p, 0.8) / 2.0, 0.0);
    float k = fill > 0.5 && fill < 1.5 ? smoothstep(0.15, 0.4, mid + 0.15) : 0.35 * smoothstep(0.5, 0.7, mid);
    c = mix(c, m.c * vec3(0.082, 0.055, 0.036), k); s.n = mix(s.n, m.n, k);
    float damp = smoothstep(0.35, 0.7, fine * 0.4 + mid * 0.6);
    c *= mix(1.0, 0.58, damp);
    float rim = smoothstep(1.0, 0.80, r);
    g_albedo = c * mix(0.45, 1.0, rim); g_ao = mix(0.4, 1.0, rim) * (0.55 + 0.45 * s.h); g_rough = 0.97; g_normal = vec3(s.n.x, 0.0, s.n.y) * 1.3;
    return;
  }
  bool side = abs(q.x) > abs(q.y);
  float along = side ? q.y : q.x;
  Surf a = layer(3.0, p / 1.9, 0.0);
  vec3 c = a.c * vec3(0.30, 0.285, 0.255) * (0.6 + 0.6 * mid);
  g_rough = 0.88; g_ao = 0.85; g_normal = vec3(a.n.x, 0.0, a.n.y) * 0.5;
  if (edge > 3.5) { c = mix(vec3(0.045, 0.030, 0.022), vec3(0.13, 0.062, 0.032), smoothstep(0.4, 0.65, fine)); g_rough = 0.72; }
  else if (edge > 2.5) {
    vec2 g = side ? vec2(p.y, p.x) : p; float fib = noiseF(vec2(g.x * 0.35, g.y * 5.0));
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
  float mid = noiseF(p * 0.71), fine = noiseF(p * 4.3), worn = clamp(smoothstep(0.35, 0.8, mid * 0.6 + fine * 0.4) + 0.45 * top, 0.0, 1.0);
  Surf a = layer(13.0, p / 1.6, 0.0);
  g_albedo = mix(vec3(0.46, 0.265, 0.028), vec3(0.215, 0.165, 0.085), worn) * (0.72 + 0.28 * a.c) * (1.0 - 0.35 * side) * (0.75 + 0.4 * fine);
  float rim = max(smoothstep(0.594, 0.604, abs(uv.x - 0.61)), smoothstep(0.289, 0.299, abs(uv.y - 0.305)));
  g_albedo = mix(g_albedo, vec3(0.05, 0.046, 0.04), rim * (1.0 - wide));
  g_rough = 0.74; g_ao = 1.0 - 0.3 * side; g_normal = vec3(c / max(r, 1e-4) * side * 0.9, 0.0);
}

// The sloped slab from the paving to the street: poured in one go, brushed across, dirtier towards the gutter.
void rampSurf(vec2 p, vec4 road) {
  Surf a = layer(3.0, rot(p, 0.4) / 3.0, 0.0), b = layer(13.0, p / 2.4, 0.0);
  float mid = noiseF(p * 0.23 + 0.7), fine = noiseF(p * 1.1), big = noiseF(p * 0.05 + 0.3);
  float grime = smoothstep(0.28, 0.75, big * 0.35 + mid * 0.45 + fine * 0.2);
  g_albedo = mix(a.c, a.c * b.c, 0.5) * vec3(0.275, 0.258, 0.230) * mix(vec3(1.06), vec3(0.62, 0.595, 0.555), grime);
  g_albedo *= 1.0 - 0.35 * (1.0 - smoothstep(0.0, 0.7, -road.x + (mid - 0.5) * 0.5));
  g_rough = clamp(a.r + 0.25, 0.62, 0.96); g_ao = 1.0; g_normal = vec3(a.n.x, 0.0, a.n.y) * 0.6;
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
  vec4 road = roadAt(p);
  if (kind == 0) asphaltSurf(p, road);
  else if (kind == 11) patchSurf(vGuv, p, road);
  else if (kind == 12) tarSurf(vGuv, p, road);
  else if (kind == 13) bedSurf(vGuv, p, dist);
  else if (kind == 18) { tactileSurf(vGuv, p); uvFrame = true; }
  else if (kind == 19) rampSurf(p, road);
  else if (kind > 13) paintSurf(kind, p, road, dist);
  else if (kind == 1) { sidewalkSurf(vGuv, p, dist, road); uvFrame = true; }
  else if (kind == 2) { brickSurf(vGuv, p); uvFrame = true; }
  else if (kind == 3) {
    Surf a = layer(3.0, vGuv / 2.2, 0.0), b = layer(13.0, vGuv / 2.4, 0.0);
    float joint = smoothstep(0.4955, 0.4985, abs(fract(vGuv.x / 3.05) - 0.5));
    float stone = floor(vGuv.x / 3.05 + 0.5), h = hash1(stone + 0.3), face = 1.0 - smoothstep(0.35, 0.8, N.y);
    float m1 = noiseF(p * 0.21), m2 = noiseF(vec2(vGuv.x * 0.7, vGuv.y * 2.0 + h));
    vec3 c = mix(a.c, a.c * b.c, 0.6) * mix(vec3(0.24, 0.225, 0.20), vec3(0.33, 0.315, 0.285), h) * (0.68 + 0.5 * m1);
    c = mix(c, vec3(0.052, 0.049, 0.046), face * smoothstep(0.38, 0.72, m2) * 0.8);     // rubber from parking
    c *= 1.0 - 0.30 * face; c *= 1.0 - 0.55 * joint;
    g_albedo = c; g_rough = 0.88; g_ao = 1.0 - 0.3 * face; g_normal = vec3(a.n * 0.6, 0.0); uvFrame = true;
  } else if (kind == 5 || kind == 4) {
    Surf g1 = layer(5.0, p * 0.45, 0.0), g2 = layer(5.0, rot(p, 1.1) * 0.13, 0.0), dry = layer(6.0, p * 0.3, 0.0);
    float m = noiseF(p * 0.05) * 0.5 + noiseF(p * 0.33) * 0.5;
    vec2 lawn = lawnAt(p, kind == 4, m, road.x);
    vec3 lush = g1.c * (0.55 + 0.45 * g2.c) * LAWN_LUSH * 1.05, brown = dry.c * LAWN_DRY * 1.15;
    g_lawn = lawn.y;
    if (kind == 5) {
      float k = lawn.x;
      g_albedo = mix(brown, lush, k); g_normal = vec3(mix(dry.n, g1.n, k).x, 0.0, mix(dry.n, g1.n, k).y); g_rough = 0.92; g_ao = 0.6 + 0.4 * g1.h;
    } else {
      Surf con = layer(3.0, p * 0.27, 0.0);
      vec3 air = pow(aerialAt(p), vec3(2.2));
      float lum = clamp(dot(air, vec3(0.3, 0.6, 0.1)) * 0.6, 0.08, 0.24);
      vec3 paved = con.c * lum * vec3(1.0, 0.95, 0.87) * (0.6 + 0.7 * m);
      // near a street an unbuilt strip is a front garden more often than not
      float k = lawn.y;
      g_albedo = mix(paved, mix(brown, lush, lawn.x), k); g_rough = 0.9; g_ao = 1.0;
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
    if (N.y > 0.9 && vGuv.x > 0.5) asphaltSurf(p, road);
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
        finalIrradiance *= g_vis; finalRadianceScaled *= g_vis * (1.0 - 0.85 * g_lawn);
        #endif
        if (g_lawn > 0.0) {                                  // blades have no common surface that could shine
          #ifdef SPECULARTERM
          finalSpecularScaled *= 1.0 - 0.9 * g_lawn;
          #endif
          finalDiffuse *= mix(vec3(1.0), lawnThrough(vPositionW - vEyePosition.xyz, hazeLight.xy), g_lawn);
        }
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
