import type { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer";
import type { Env } from "../core/env";
import type { Sky } from "../core/sky";
import { NIGHT } from "../core/accents";
import { skyline } from "./skyline";

const f = (v: number) => (Number.isInteger(v) ? `${v}.0` : String(+v.toFixed(5)));

/**
 * What glass mirrors by day: the houses opposite with their windows, tree crowns, parked cars and the street, found by a march through the height map of roofs and crowns
 * (skyline.ts) along the reflected ray; the sky beyond is the scene's own. The facades use it (window.ts, material.ts), and so may any other material with glass:
 *
 *   samplers:  ...MIRROR_SAMPLERS                     uniforms: ...MIRROR_UNIFORMS.ubo, and MIRROR_UNIFORMS.fragment among the declarations
 *   shader:    CITY_LIGHT_GLSL (world/cityLight.ts), MIRROR_BASE_GLSL, MIRROR_GLSL, then where the light is put together, as material.ts does:
 *                vec4 cy = mirrorCity(P, N, R, environmentIrradiance, distance to the eye);
 *                finalRadianceScaled = mix(finalRadianceScaled, finalRadianceScaled * cy.a + cy.rgb * colorSpecularEnvironmentReflectance, glass);
 *              and the room behind loses what the glass gives back: emissive *= 1.0 - clamp(colorSpecularEnvironmentReflectance.g, 0.0, 0.95) * glass.
 *   binding:   bindCityLight(u, env) and bindMirror(u, env, sky) in bindForSubMesh.
 *
 * mirrorCity(P, N, R, amb, dist) needs nothing but its arguments, these uniforms and the city's light: P the point on the glass, N its normal, R the reflected ray, amb the light of
 * the sky around, dist how far the eye is. rgb: the light of what it meets times its share, a: the share of the sky that is left. At night, or before the map has come, it is the sky alone.
 */
export const MIRROR_SAMPLERS = ["fSky", "fNoise"];
export const MIRROR_UNIFORMS = {
  ubo: [
    { name: "fClock", size: 4, type: "vec4" },
    { name: "fSunDir", size: 4, type: "vec4" },
    { name: "fSunCol", size: 4, type: "vec4" },
  ],
  fragment: "uniform vec4 fClock; uniform vec4 fSunDir; uniform vec4 fSunCol;",
};

/** Hashes and noise of the facades (shader.ts has them from here). */
export const NOISE_GLSL = /* glsl */ `float fh1(float n) { return fract(sin(n * 91.3458) * 47453.5453); }
float fh2(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float fh3(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
/** Noise needs no reading along the slant of a wall: one level, from the shorter side of the pixel. */
vec4 fnoise4(vec2 p) { vec2 a = dFdx(p), b = dFdy(p); float u = dot(a, a), v = dot(b, b); return textureLod(fNoise, p, 0.5 * log2(max(min(u, v), 0.09 * max(u, v)) * 1048576.0 + 1e-12)); }
float fnoise(vec2 p) { return fnoise4(p).r; }`;
/** Share of a pixel between lo and hi, w the half width of its soft edge (window.ts has it from here). */
export const FAA_GLSL = /* glsl */ `float faa(float x, float lo, float hi, float w) { return smoothstep(lo - w, lo + w, x) - smoothstep(hi - w, hi + w, x); }`;

/** For a material that has none of the facades' own: the two samplers and the helpers that MIRROR_GLSL calls. The facade shader declares and defines them itself. */
export const MIRROR_BASE_GLSL = /* glsl */ `
uniform highp sampler2D fSky; uniform sampler2D fNoise;
${NOISE_GLSL}
${FAA_GLSL}
`;

/** houseAcross, sunOnStreet, streetFloor, parkedCar, roofUv and mirrorCity. */
export const MIRROR_GLSL = /* glsl */ `/** Front of a house across the street, x along it and y above the pavement: a bay or not, floors of windows, garage and door, belts and cornice. */
vec3 houseAcross(float x, float y, float top, float side, float soft, vec3 amb, float sun, vec3 lamp) {
  float lot = floor(x / 7.6), u = x - lot * 7.6, hl = fh2(vec2(lot, side)), h1 = fh1(hl * 7.3), h2 = fh1(hl * 3.1), h3 = fh1(hl * 5.7);
  if (h2 < 0.5) u = 7.6 - u;
  vec3 base = (h1 < 0.4 ? vec3(0.5, 0.45, 0.36) : h1 < 0.6 ? vec3(0.36, 0.4, 0.42) : h1 < 0.75 ? vec3(0.45, 0.33, 0.27) : h1 < 0.88 ? vec3(0.3, 0.35, 0.3) : vec3(0.55, 0.54, 0.5)) * (0.55 + 0.6 * fh1(hl * 2.3));
  float fy = (y - 3.1) / 3.2, fl = floor(fy), v = (fy - fl) * 3.2, up = faa(y, 3.1, top - 0.9, soft), bay = step(h3, 0.72) * up;
  // windows: three in the bay, two beside it; without a bay an even row
  float in3 = bay > 0.5 && u < 3.7 ? 1.0 : 0.0, c = in3 > 0.5 ? (u < 1.15 ? 0.78 : u > 2.85 ? 3.22 : 2.0) : bay > 0.5 ? (u < 5.55 ? 4.7 : 6.45) : 1.3 + 1.7 * clamp(floor((u - 0.45) / 1.7), 0.0, 3.0);
  float w = in3 > 0.5 ? (abs(c - 2.0) < 0.1 ? 0.62 : 0.2) : 0.42, q = u - c;
  float win = faa(q, -w, w, soft) * faa(v, 0.75, 2.45, soft) * up, frame = faa(q, -w - 0.14, w + 0.14, soft) * faa(v, 0.62, 2.66, soft) * up, bar = faa(v, 1.55, 1.63, soft);
  float belt = faa(v, 0.0, 0.16, soft) * up, cornice = faa(y, top - 0.8, top - 0.05, soft), under = faa(y, top - 1.25, top - 0.8, soft);
  // street floor: garage below the bay, the door in its recess beside it
  float garage = faa(u, 0.75, 3.25, soft) * faa(y, 0.1, 2.35, soft) * step(0.3, h1), door = faa(u, 5.0, 6.5, soft) * faa(y, 0.3, 2.85, soft);
  vec3 trim = vec3(0.62, 0.60, 0.55), paint = mix(base, trim, max(max(frame, belt), cornice) * 0.8);
  paint = mix(paint, mix(trim, base * 0.6, step(0.5, h3)) * (0.85 + 0.15 * step(0.12, fract(y / 0.56))), garage) * (1.0 - 0.45 * under) * (1.0 - 0.75 * door);
  // the cheeks of a bay turn to and away from the light
  float cheek = in3 * (faa(u, 0.35, 1.2, soft) - faa(u, 2.8, 3.65, soft)) * (h2 < 0.5 ? -1.0 : 1.0);
  vec3 wall = paint * (amb * (0.55 + 0.08 * cheek) + fSunCol.rgb * sun * (1.0 + 0.35 * cheek) + lamp);
  float hw = fh2(vec2(lot * 5.0 + floor(c * 1.3) + side, fl)), glass = win * (1.0 - 0.8 * bar);
  wall = mix(wall, (hw < 0.35 ? vec3(0.40, 0.39, 0.36) * (amb * 0.4 + fSunCol.rgb * sun * 0.8) : amb * 0.07) + amb * 0.05, glass);
  float t = fClock.x < 12.0 ? fClock.x + 24.0 : fClock.x, lit = glass * step(fract(hw * 7.7), t < 22.0 ? 0.42 : t < 24.0 ? 0.25 : 0.06) * fClock.y;
  return wall + vec3(1.0, 0.62, 0.32) * lit * ${f(0.05 * NIGHT.home)} * fClock.z * (0.3 + 1.4 * fh1(hw * 3.3));
}

/** Sun on the street at G: 0 where a house stands in the way, less under a crown. */
float sunOnStreet(vec3 G) {
  if (fSunDir.y < 0.02) return 0.0;
  float hz = max(length(fSunDir.xz), 0.05), el = fSunDir.y / hz, s = 1.0, t = 5.0; vec2 d = fSunDir.xz / hz;
  for (int i = 0; i < 5; i++) {
    vec4 v = textureLod(fSky, cityUv(G.xz + d * t), 0.0); float y = G.y + el * t, hf = v.g - v.b;
    s = min(s, smoothstep(-0.9, 0.9, y - v.r)); if (hf > 0.25) s = min(s, mix(1.0, 0.3, smoothstep(0.5, -0.5, abs(y - v.b) - hf)));
    t *= 1.75;
  }
  return s;
}

/** Colour of the ground w metres from the wall, a along it: pavement in slabs, kerb, gutter, asphalt, and the same again on the other side. */
vec3 streetFloor(float a, float w, float soft) {
  float v = w > 10.5 && w < 21.0 ? 21.0 - w : w, e = soft * 0.7;
  vec2 g = abs(fract(vec2(a, v) / 0.91) - 0.5) * 0.91, id = floor(vec2(a, v) / 0.91);
  float n = fnoise(vec2(a, w) * 0.11), joint = smoothstep(0.455 - 0.012 - e, 0.455 - 0.004 + e, max(g.x, g.y)) * 0.02 / (0.02 + e);
  vec3 slab = vec3(0.27, 0.262, 0.245) * (0.86 + 0.2 * fh2(id + 7.0) + 0.3 * (n - 0.5)) * (1.0 - 0.6 * joint), road = vec3(0.088, 0.087, 0.085) * (0.8 + 0.5 * n) * (1.0 - 0.35 * faa(v, 5.2, 6.4, 0.5));
  vec3 c = mix(slab, vec3(0.33, 0.32, 0.30), smoothstep(4.3 - e, 4.3 + e, v));
  c = mix(c, vec3(0.17, 0.165, 0.155), smoothstep(4.46 - e, 4.46 + e, v)); return mix(c, road, smoothstep(4.9 - e, 4.9 + e, v));
}

/** One car of a parked row, seen from the side: a along the row, y above the street. rgb: its colour with its shading, a: share covered. */
vec4 parkedCar(float a, float y, float row, float soft, vec3 amb, vec3 sun) {
  float i = floor(a / 5.8), h = fh2(vec2(i, row)), k = fh1(h * 9.1), u = a - (i + 0.5) * 5.8 - (k - 0.5) * 0.5; if (h < 0.2 || y > 2.0) return vec4(0.0);
  if (fh1(h * 3.7) < 0.5) u = -u;
  bool tall = fh1(h * 5.3) > 0.6; float half_ = 2.05 + 0.35 * k, top = tall ? 1.72 : 1.42, belt = tall ? 1.02 : 0.88, r = clamp((y - belt) / (top - belt), 0.0, 1.0);
  vec2 cab = tall ? vec2(-half_ * mix(0.99, 0.90, r), half_ * mix(0.62, 0.40, r)) : vec2(-half_ * mix(0.88, 0.52, r), half_ * mix(0.55, 0.20, r));
  float nose = half_ - 0.22 * pow(clamp(abs(y - 0.55) / 0.36, 0.0, 1.0), 3.0), body = faa(u, -nose, nose, soft) * faa(y, 0.24, belt - 0.05 * smoothstep(0.4, 1.0, u / half_), soft);
  float cabin = faa(u, cab.x, cab.y, soft) * faa(y, belt - 0.05, top, soft), glass = faa(u, cab.x + 0.16, cab.y - 0.16, soft) * faa(y, belt + 0.03, top - 0.1, soft) * (1.0 - 0.9 * faa(u, -0.42, -0.32, soft));
  vec2 q = vec2(abs(u) - half_ * 0.62, y - 0.32); float wh = length(q), wheel = 1.0 - smoothstep(0.33 - soft, 0.33 + soft, wh), rim = 1.0 - smoothstep(0.21 - soft, 0.21 + soft, wh);
  float c = fh1(h * 7.9); vec3 paint = c < 0.22 ? vec3(0.46, 0.46, 0.45) : c < 0.42 ? vec3(0.012) : c < 0.56 ? vec3(0.19, 0.20, 0.21) : c < 0.72 ? vec3(0.055, 0.058, 0.062) : c < 0.82 ? vec3(0.018, 0.045, 0.13) : c < 0.90 ? vec3(0.23, 0.014, 0.012) : c < 0.95 ? vec3(0.02, 0.06, 0.045) : vec3(0.22, 0.16, 0.09);
  // the shoulder shows the sky, the sills the street
  float seam = 1.0 - 0.55 * smoothstep(0.022 + soft, 0.004, min(abs(u - half_ * 0.36), abs(u + 0.37))) * step(y, belt), wide = 0.60 + 0.40 * smoothstep(0.30, 0.66, y) - 0.22 * smoothstep(0.07, 0.0, abs(y - 0.60));
  vec3 col = paint * (amb * (0.22 + 0.35 * smoothstep(0.3, 0.9, y)) + sun * 0.8 * wide) * seam + amb * mix(0.008, 0.07, smoothstep(0.62, 0.86, y));
  // glass is dark, with a pale streak of sky along its upper edge
  col = mix(col, amb * (0.018 + 0.07 * r * r) + sun * 0.012, glass); col = mix(col, vec3(0.010) * amb, wheel); col = mix(col, vec3(0.16) * (amb * 0.4 + sun * 0.7), rim * wheel * (0.55 + 0.45 * step(0.5, fract(atan(q.y, q.x) * 0.7958))));
  float under = faa(u, -half_ * 0.95, half_ * 0.95, 0.1 + soft) * (1.0 - smoothstep(0.24 - soft, 0.24 + soft, y)) * (1.0 - wheel);
  return vec4(mix(col, amb * 0.008, under), max(max(max(body, cabin), wheel), under));
}

/** Where to ask the map for the height of a roof: it stays level across nearly all of a cell and changes between two, or the gap between two houses opens like a V and roofs of different height melt into each other. */
vec2 roofUv(vec2 p) { vec2 z = vec2(textureSize(fSky, 0)), q = cityUv(p) * z - 0.5, i = floor(q); return (i + 0.5 + smoothstep(0.38, 0.62, q - i)) / z; }

/** Houses, trees, parked cars and ground along the ray R. rgb: their light times their share, a: share of the sky left. */
vec4 mirrorCity(vec3 P, vec3 N, vec3 R, vec3 amb, float dist) {
  if (cityLamp.w < 0.5 || fSunCol.w < 0.5) return vec4(0.0, 0.0, 0.0, 1.0);
  float hz = length(R.xz);
  if (hz < 0.03) return vec4(0.0, 0.0, 0.0, 1.0);
  vec2 d = R.xz / hz; float m = R.y / hz, off = max(dot(normalize(N.xz + 1e-5), d), 0.12);
  int n = dist < 45.0 ? 17 : dist < 120.0 ? 12 : dist < 350.0 ? 8 : 5;
  float t0 = min(3.4 / off, 12.0), t = t0, q = pow(170.0 / t0, 1.0 / float(n - 1)), best = 1e3, tp = t0 * 0.6, yp = P.y + m * tp, b = 0.0, left = 1.0, px = 0.004 + dist * 0.00012;
  vec3 col = vec3(0.0); bool floor_ = false, away = false; vec4 s = textureLod(fSky, cityUv(P.xz + d), 0.0), w = s;
  // the last step that was still above the ground, and how high the ground was there
  float tl = 0.0, low = s.a;
  vec2 T = vec2(-N.z, N.x);
  for (int i = 0; i < n; i++) {
    vec2 p = P.xz + d * t; float y = P.y + m * t;
    s = textureLod(fSky, cityUv(p), 0.0);
    if (y < s.a) { floor_ = true; break; }
    tl = t; low = s.a;
    // a crown: a flattened ball whose edge is leaves
    float half_ = s.g - s.b;
    if (half_ > 0.25 && left > 0.05) {
      // boughs, sprays and leaves, smooth where a pixel is as wide as they are; between them the sky. Every step of the march has its own, and none where the crown gets thin at its
      // rim: with the crown's height in the noise they ran down in streaks, and ended in a straight cut at the edge of a cell of the map
      vec2 lv = vec2(dot(p, T), y) + float(i) * vec2(1.7, 3.1); float lod = 10.0 + log2(px * t); vec2 n1 = textureLod(fNoise, lv * 0.19, lod - 2.4).rg, n2 = textureLod(fNoise, lv * 0.83 + 3.7, lod - 0.3).rg; float n3 = textureLod(fNoise, lv * 2.9 + 1.7, lod + 1.5).g - 0.46;
      // glass that is a little wavy mirrors them soft. The side we see looks back at the glass: the sun is on it only from behind us, else it is the crown's shade
      float e = min(half_ - abs(y - s.b), 1.8) / 1.8, lf = (n1.x - 0.5) * 2.3 + (n2.y - 0.46) * 1.1 + n3 * 0.8, soft_ = 0.13 + min(px * t, 0.25);
      float k = smoothstep(0.4 - soft_, 0.4 + soft_, e * 0.55 + lf * 1.5 + 0.13 - (1.0 - smoothstep(0.2, 0.9, half_)) * 1.4) * 0.96, hf = clamp((y - s.b) / half_ * 0.5 + 0.5, 0.0, 1.0), sunny = smoothstep(0.35, 0.75, 0.5 + (n1.y - 0.46) * 1.5 + (n2.x - 0.5) * 1.5 + (hf - 0.5) * 0.5);
      float back = clamp(0.15 - dot(vec3(d.x, m, d.y) / sqrt(1.0 + m * m), fSunDir.xyz) * 0.85, 0.0, 1.0);
      col += left * k * mix(vec3(0.034, 0.052, 0.018), vec3(0.07, 0.095, 0.032), clamp(n2.x * 2.0 - 0.5, 0.0, 1.0)) * (0.5 + 0.5 * n2.y + 0.45 * n3) * (amb * (0.3 + 0.7 * hf) + fSunCol.rgb * back * (0.1 + 0.6 * sunny)); left *= 1.0 - k;
    }
    // the map's own house reaches up to 3.5 m into the street: nothing counts before the ray has left it, or has gone where it must have
    if (s.r <= s.a + 2.0) away = true;
    else if ((away || t * off > 5.0) && min(y, yp) < s.r + 2.5) {
      // a house since the last step. Its wall stands where the map is half way up, so that it is a plane however high the ray meets it
      float lo = tp, hi = t, hm; vec4 r = textureLod(fSky, roofUv(p), 0.0), r2 = textureLod(fSky, roofUv(p + d * 2.5), 0.0); if (r2.r > r.r) r = r2;
      hm = (r.r - r.a) * 0.5;
      float under = -1.0, over = 1.0;
      for (int j = 0; j < 6; j++) { float c = (lo + hi) * 0.5; vec4 v = textureLod(fSky, cityUv(P.xz + d * c), 0.0); float o = v.r - v.a - hm; if (o > 0.0) { hi = c; over = o; } else { lo = c; under = o; } }
      hi = mix(lo, hi, clamp(under / (under - over), 0.0, 1.0));   // or the wall jumps by a hand from pixel to pixel
      // over the wall, but not over a higher part further back
      float c = (P.y + m * hi - r.r) / hi; if (c > px && y < s.r) { hi = t; c = (y - s.r) / t; r = s; }
      if (c < best) { best = c; b = hi; w = r; if (c < -px) break; }
    }
    tp = t; yp = y; t *= q;
  }
  float house = floor_ ? 0.0 : 1.0 - smoothstep(-px, px, best), across_ = max(dot(normalize(N.xz + 1e-5), d), 0.02), a0 = dot(P.xz, T), a1 = dot(d, T), blurK = 0.0035 + dist * 0.00005;
  if (floor_) {
    // where the ray meets the ground, which slopes: at the step behind it the ground is higher or lower, and the street would jump with every step of the march
    float lo = 0.0, hi = t, above = max(P.y - low, 0.05), below = P.y + m * t - s.a;
    if (tl > 0.0) { lo = tl; above = max(P.y + m * tl - low, 1e-3); }
    for (int j = 0; j < 4; j++) { t = mix(lo, hi, clamp(above / (above - below), 0.02, 0.98)); s = textureLod(fSky, cityUv(P.xz + d * t), 0.0); float o = P.y + m * t - s.a; if (o > 0.0) { lo = t; above = o; } else { hi = t; below = o; } }
    t = max(t, 0.3);
  }
  float end = floor_ ? t : house > 0.5 ? b : 1e3;
  if (dist < 110.0 && left > 0.05) {
    // cars at both kerbs, if there is a street
    vec4 g1 = textureLod(fSky, cityUv(P.xz + N.xz * 8.0), 0.0);
    if (g1.r - g1.a < 1.5) for (int j = 0; j < 2; j++) {
      float w = j == 0 ? 4.75 : 14.45, tc = w / across_, y = P.y + m * tc - g1.a, tb = (w + 1.75) / across_, y2 = P.y + m * tb - g1.a;
      if (tc > end + 0.5 || tc > 90.0 || min(y, y2) > 1.9 || max(y, y2) < 0.0) continue;
      vec2 at = P.xz + d * tc; vec4 gc = textureLod(fSky, cityUv(at), 0.0); if (gc.r - gc.a > 1.5) continue;
      y += g1.a - gc.a; y2 += g1.a - gc.a;
      float row = float(j) + floor(dot(P.xz, N.xz) / 25.0) * 2.0, soft = 0.028 + tc * blurK * 1.5, lit = sunOnStreet(vec3(at.x, gc.a + 0.8, at.y));
      vec3 lamp = fClock.y > 0.02 ? lampLight(vec3(at.x, gc.a + 0.8, at.y), vec3(0.0, 1.0, 0.0)) * 0.6 : vec3(0.0);
      vec4 car = parkedCar(a0 + a1 * tc, y, row, soft, amb, fSunCol.rgb * max(dot(-N, fSunDir.xyz), 0.0) * lit + lamp);
      if (car.a < 0.98 && m < 0.0) { vec4 lid = parkedCar(a0 + a1 * tb, y2, row, soft, amb * 1.6, fSunCol.rgb * max(fSunDir.y, 0.0) * lit + lamp); lid.a *= smoothstep(0.62, 0.74, y); car = vec4(mix(lid.rgb, car.rgb, car.a), max(car.a, lid.a)); }
      col += left * car.a * car.rgb; left *= 1.0 - car.a;
    }
  }
  if (floor_) {
    vec3 G = vec3(P.x + d.x * t, s.a, P.z + d.y * t), g = streetFloor(a0 + a1 * t, t * across_, 0.01 + t * blurK / max(-m, 0.05) * 0.5) * (amb * 0.85 + fSunCol.rgb * max(fSunDir.y, 0.0) * (left > 0.03 ? sunOnStreet(G) : 0.0) + (fClock.y > 0.02 ? lampLight(G, vec3(0.0, 1.0, 0.0)) : vec3(0.0)));
    return vec4(col + left * g, 0.0);
  }
  if (!floor_ && best < 0.3 && left > 0.01) {
    // houses run along our street or across it, whichever way the roofs drop here: else windows on a side wall smear into bows
    vec2 p = P.xz + d * b, G = vec2(textureLod(fSky, cityUv(p + T * 2.5), 0.0).r - textureLod(fSky, cityUv(p - T * 2.5), 0.0).r, textureLod(fSky, cityUv(p + N.xz * 2.5), 0.0).r - textureLod(fSky, cityUv(p - N.xz * 2.5), 0.0).r);
    bool across = abs(G.x) > abs(G.y) * 1.5; vec2 W = across ? N.xz : T; vec3 wn = across ? vec3(T.x, 0.0, T.y) * -sign(dot(d, T)) : -N;
    // the map's cells melt the roofs of neighbours into one curve: each house has one height, that of its middle
    float at = dot(p, W), y = P.y + m * b; vec2 mid = p + W * ((floor(at / 7.6) + 0.5) * 7.6 - at) - wn.xz * 4.0;
    float foot = textureLod(fSky, cityUv(p), 0.0).a, H = textureLod(fSky, cityUv(mid), 0.0).r; if (H - foot < 3.0 || (best < -px && y > H)) H = w.r;   // a ray that met a higher part than the middle has not gone over the house: on a hill the sky stood in holes there
    house = 1.0 - smoothstep(-px, px, (y - H) / b);
    float own = textureLod(fSky, cityUv(P.xz - N.xz * 3.0), 0.0).r, el = fSunDir.y / max(length(fSunDir.xz), 0.05);
    float sun = max(dot(wn, fSunDir.xyz), 0.0) * smoothstep(-2.5, 2.5, y - own + b * off * max(el, 0.0));
    col += left * house * houseAcross(at, y - foot, max(H, y) - foot, floor(dot(p, vec2(-W.y, W.x)) / 30.0), 0.03 + b * (0.004 + dist * 0.00005), amb, sun, fClock.y > 0.02 ? lampLight(vec3(p.x, y, p.y), wn) : vec3(0.0));
    left *= 1.0 - house;
  }
  return vec4(col, left);
}
`;

/** Uniforms and samplers of MIRROR_GLSL for one draw. glow: how bright lit windows across the street are (the houses' own, 1 elsewhere). */
export function bindMirror(u: UniformBuffer, env: Env, sky: Sky, glow = 1): void {
  const d = sky.lightDir, c = sky.lightColor, t = skyline.texture;
  u.updateFloat4("fClock", env.hours, env.night, glow, performance.now() / 1000);
  u.updateFloat4("fSunDir", d.x, d.y, d.z, sky.ambientLuminance);
  u.updateFloat4("fSunCol", c.r / Math.PI, c.g / Math.PI, c.b / Math.PI, t ? 1 : 0);
  u.setTexture("fSky", t ?? env.blackTexture);
  u.setTexture("fNoise", sky.noise);
}
