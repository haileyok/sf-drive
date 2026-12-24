// Draws the sky into a map, as seen from the block. Clear air after Hillaire 2020 (tables from src/core/atmosphere.ts). Clouds after Schneider
// 2015 and 2017 (SIGGRAPH "The real-time volumetric cloudscapes of Horizon: Zero Dawn" and "Nubis": a weather map says where clouds stand and how
// high, Perlin-Worley shapes are eroded by finer Worley noise, billowy above and wispy below), here with the heaps of the weather map placed one by
// one in four sizes (many small, a few big; cumulus humilis to mediocris), each of three lobes, so that each stands with a flat foot and its own
// turreted top. Lit after Hillaire 2016 ("Physically based sky, atmosphere and cloud rendering in Frostbite": energy-conserving steps, a phase of
// two lobes) and Wrenninge, Kulla and Lundqvist 2013 ("Oz: the great and volumetric", octaves of multiple scattering). Cirrus and altocumulus are
// thin layers above; the marine layer and the morning's stratus have a march of their own. By night the moon lights the clouds and the town's glow
// lights them from below; the stars and the moon's face are drawn per pixel (lib.wgsl). Looked at beside free photographs of cumulus (Wikimedia
// Commons, CC BY and CC BY-SA, only looked at; nothing of them is used).
// Entry points: noise (once: the two 3D noise textures), weather (when cover or kind change), main (the map, or some tiles of it a frame while
// the clouds drift; the readers mix the two drawn last, lib.wgsl's sky_map).
struct Sky { sun: vec4f, moon: vec4f, cloud: vec4f, night: vec4f, more: vec4f, tile: vec4u, mixer: vec4f }
// moon: direction, w: lux it gives outside the air (times the lit share of its face); cloud: cover 0..1, base km, thickness km, seed;
// night: rgb of the town's glow, w: stars (drawn per pixel in lib.wgsl, not here);
// more: kind (0 fair-weather cumulus, 1 stratocumulus deck, 2 high cirrus and altocumulus over an afternoon's cumulus (fair()), 3 overcast; between them they blend), seconds (drift),
//       mist 0..1 (the marine layer), hour;
// tile: number of the first tile, tiles in a row, tile size in texels (0: the whole map at once), w: 0 light, 1 the number of samples, for
//       checking 2 and 3 the noise, 4 the weather map, 5 the brightness of sky and clear air;
// mixer: x tiles in a round (the lowest row of tiles, wholly under the clouds and the fog, is drawn only with the whole map)
@group(0) @binding(0) var<uniform> S: Sky;
@group(0) @binding(1) var<storage, read> tables: array<vec4f>;          // 256x64 transmittance, then 32x32 multiple scattering
@group(0) @binding(2) var out_: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var shapeT: texture_3d<f32>;                       // r Perlin-Worley, g b a 1 - Worley at 4, 8, 16 cells (tiles over SHAPE km)
@group(0) @binding(4) var detailT: texture_3d<f32>;                      // r g b 1 - Worley at 4, 8, 16 cells (tiles over DETAIL km)
@group(0) @binding(5) var smp: sampler;                                  // linear, repeating
@group(0) @binding(6) var weatherT: texture_2d<f32>;                     // r how much cloud (for heaps 1 - (distance / radius)^2, below 0 beside one), g foot km, b top km, a kind of profile (0 slab .. 1 heap)
@group(0) @binding(7) var shapeW: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(8) var detailW: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(9) var weatherW: texture_storage_2d<rgba16float, write>;
const PI = 3.14159265359; const SKY_UP = 0.857142857; const RB = 6360.0; const RT = 6460.0; const HH = 1132.254388;
const E0 = 128000.0;                                                     // lux outside the air
const EYE = 0.12;                                                        // km above the sea
const PER = 48.0;                                                        // km: the weather map repeats after this
const SHAPE = 3.2; const DETAIL = 0.45;                                  // km over which the noise textures repeat
const SIG = 50.0;                                                        // extinction of the densest cloud, per km
const WIND = vec2f(0.0064, -0.0018);                                     // km/s at the clouds' height: from west-north-west
const LOW = 0.22; const HIGH = 3.3;                                      // km: no cloud of the marching layer outside these heights
const MA = 0.7; const MB = 0.62; const AMB = 0.4; const OCT = 5;                        // octaves of scattering: strength and extinction per octave; share of the sky's light
fn table(at: u32, w: u32, h: u32, uv: vec2f) -> vec3f { let q = clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(f32(w - 1u), f32(h - 1u)); let i = min(vec2u(q), vec2u(w - 2u, h - 2u)); let f = q - vec2f(i); let k = at + i.y * w + i.x;
  return mix(mix(tables[k].rgb, tables[k + 1u].rgb, f.x), mix(tables[k + w].rgb, tables[k + w + 1u].rgb, f.x), f.y); }
fn sun_through(r: f32, mu: f32) -> vec3f {
  let horizon = -sqrt(max(0.0, 1.0 - (RB / r) * (RB / r))); let vis = clamp((mu - horizon + 0.0047) / 0.0094, 0.0, 1.0); let rho = sqrt(max(0.0, r * r - RB * RB));
  let d = max(0.0, -r * mu + sqrt(max(0.0, r * r * (mu * mu - 1.0) + RT * RT)));
  return table(0u, 256u, 64u, vec2f((d - (RT - r)) / (rho + HH - (RT - r)), rho / HH)) * vis;
}
fn many(h: f32, mu: f32) -> vec3f { return table(16384u, 32u, 32u, vec2f(mu * 0.5 + 0.5, h / (RT - RB))); }
struct Air { ray: vec3f, mie: vec3f, ext: vec3f }
fn air(h: f32) -> Air { let r = exp(-h / 8.0); let m = exp(-h / 1.2); let o = max(0.0, 1.0 - abs(h - 25.0) / 15.0); let fine = vec3f(5.09, 6.09, 8.07) * m;
  let a = vec3f(7.118e-3, 14.26e-3, 32.73e-3) * r; return Air(a, 3.996e-3 * fine, a + 4.44e-3 * fine + vec3f(2.511e-3, 1.747e-3, 0.0) * o); }
struct Lamp { dir: vec3f, lux: f32 }
fn lamp() -> Lamp { if (S.sun.y > -0.08) { return Lamp(S.sun.xyz, E0); } return Lamp(S.moon.xyz, S.moon.w); }   // what lights the clouds: by night the moon
fn hg(c: f32, g: f32) -> f32 { return (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * c, 1.5)); }
fn hu(x0: u32) -> u32 { var x = x0; x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u; return x; }
fn hi3(q: vec3i, k: u32) -> u32 { let u = bitcast<vec3u>(q); return hu(u.x ^ hu(u.y ^ hu(u.z ^ hu(k + 0x9e3779b9u)))); }
fn f01(x: u32) -> f32 { return f32(x) * 2.3283064e-10; }
fn h3(p: vec3f) -> f32 { return f01(hi3(vec3i(floor(p)), 0u)); }
fn n3(p: vec3f) -> f32 { let i = floor(p); let f = p - i; let u = f * f * (3.0 - 2.0 * f); let e = vec2f(0.0, 1.0);
  return mix(mix(mix(h3(i), h3(i + e.yxx), u.x), mix(h3(i + e.xyx), h3(i + e.yyx), u.x), u.y), mix(mix(h3(i + e.xxy), h3(i + e.yxy), u.x), mix(h3(i + e.xyy), h3(i + e.yyy), u.x), u.y), u.z); }
fn fbm(p0: vec3f, n: i32) -> f32 { var p = p0; var a = 0.5; var s = 0.0; var t = 0.0; for (var i = 0; i < n; i++) { s += a * n3(p); t += a; p = p * 2.07 + vec3f(3.1, 1.7, 5.3); a *= 0.52; } return s / t; }
fn remap(x: f32, a: f32, b: f32, c: f32, d: f32) -> f32 { return c + (x - a) / (b - a) * (d - c); }

// ---------------------------------------------------------------- noise that repeats (for the textures and the weather map)
fn wrap3(i: vec3i, n: i32) -> vec3i { return ((i % n) + n) % n; }
fn perlin(p: vec3f, n: i32) -> f32 {                                     // gradient noise with period n cells, about -1..1
  let i = vec3i(floor(p)); let f = fract(p); let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); var r = array<f32, 8>();
  for (var k = 0; k < 8; k++) { let o = vec3i(k & 1, (k >> 1) & 1, (k >> 2) & 1); let h = hi3(wrap3(i + o, n), 7u);
    let z = f01(h) * 2.0 - 1.0; let a = f01(hu(h)) * 2.0 * PI; let s = sqrt(1.0 - z * z); r[k] = dot(vec3f(s * cos(a), s * sin(a), z), f - vec3f(o)); }
  return mix(mix(mix(r[0], r[1], u.x), mix(r[2], r[3], u.x), u.y), mix(mix(r[4], r[5], u.x), mix(r[6], r[7], u.x), u.y), u.z) * 1.6;
}
fn worley(p: vec3f, n: i32) -> f32 {                                     // distance to the nearest of one point per cell, period n cells
  let i = vec3i(floor(p)); let f = fract(p); var d = 9.0;
  for (var k = 0; k < 27; k++) { let o = vec3i(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1); let h = hi3(wrap3(i + o, n), 11u);
    let q = vec3f(o) + vec3f(f01(h), f01(hu(h)), f01(hu(h ^ 0x5bd1e995u))) - f; d = min(d, dot(q, q)); }
  return sqrt(d);
}
fn wfbm(p: vec3f, n: i32) -> f32 { return (1.0 - worley(p * f32(n), n)) * 0.625 + (1.0 - worley(p * f32(2 * n), 2 * n)) * 0.25 + (1.0 - worley(p * f32(4 * n), 4 * n)) * 0.125; }
@compute @workgroup_size(4, 4, 4) fn noise(@builtin(global_invocation_id) g: vec3u) {
  let n = textureDimensions(shapeW).x;
  if (all(g < vec3u(n))) {
    let p = (vec3f(g) + 0.5) / f32(n);
    var pf = 0.0; var a = 1.0; var t = 0.0; for (var o = 0; o < 4; o++) { let m = 4 << u32(o); pf += a * perlin(p * f32(m), m); t += a; a *= 0.5; }
    let pn = clamp(pf / t * 0.5 + 0.5, 0.0, 1.0); let w4 = wfbm(p, 4);
    let pw = clamp(remap(pn, 0.0, 1.0, w4, 1.0), 0.0, 1.0);                     // Perlin-Worley: soft heaps with billowy rims
    textureStore(shapeW, g, vec4f(pw, 1.0 - worley(p * 4.0, 4), 1.0 - worley(p * 8.0, 8), 1.0 - worley(p * 16.0, 16)));   // balls of three sizes, full contrast
  }
  let m = textureDimensions(detailW).x;
  if (all(g < vec3u(m))) { let p = (vec3f(g) + 0.5) / f32(m); textureStore(detailW, g, vec4f(1.0 - worley(p * 4.0, 4), 1.0 - worley(p * 8.0, 8), 1.0 - worley(p * 16.0, 16), 1.0)); }
}

// ---------------------------------------------------------------- the weather map: where clouds stand, their foot and top
fn h2(i: vec2i, k: u32) -> u32 { let u = bitcast<vec2u>(i); return hu(u.x ^ hu(u.y ^ hu(k * 0x27d4eb2du + 0x165667b1u))); }
fn vn2(q: vec2f, n: i32) -> f32 {                                        // value noise with period n cells
  let i = vec2i(floor(q)); let f = fract(q); let u = f * f * (3.0 - 2.0 * f); let w = vec2i(n);
  let a = f01(h2(((i % w) + w) % w, 3u)); let b = f01(h2(((i + vec2i(1, 0)) % w + w) % w, 3u)); let c = f01(h2(((i + vec2i(0, 1)) % w + w) % w, 3u)); let d = f01(h2(((i + vec2i(1, 1)) % w + w) % w, 3u));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn fbm2(q: vec2f, km: f32) -> f32 {                                      // repeats over PER; km: size of the largest lumps
  var n = i32(round(PER / km)); var s = 0.0; var a = 0.5; var t = 0.0; let p = q / PER;
  for (var o = 0; o < 5; o++) { s += a * vn2(p * f32(n) + f32(o) * 17.0, n); t += a; n *= 2; a *= 0.5; } return s / t;
}
fn cells2(q: vec2f, km: f32) -> f32 {                                    // 1 - distance to the nearest point, one per cell of km, repeating
  let n = i32(round(PER / km)); let p = q / PER * f32(n); let i = vec2i(floor(p)); let f = fract(p); var d = 9.0; let w = vec2i(n);
  for (var k = 0; k < 9; k++) { let o = vec2i(k % 3 - 1, k / 3 - 1); let h = h2(((i + o) % w + w) % w, 5u); let r = vec2f(o) + vec2f(f01(h), f01(hu(h))) - f; d = min(d, dot(r, r)); }
  return 1.0 - sqrt(d);
}
struct W { v: f32, foot: f32, top: f32, kind: f32 }
fn heaps(q: vec2f, cover: f32, base: f32, thick: f32) -> W {             // fair-weather cumulus: few heaps of unequal size, the big ones rarer and taller
  // heaps in three sizes of cell (6, 3 and 1.5 km), their radii spread 1 : 2.5 within a size; each heap five lobes of their own heights, so
  // that its plan is not round and its top not one dome; heaps gather in groups with clear sky between them. Each lobe is a dome, height
  // H (1 - (distance / radius)^2)^(1 / 2.4); where lobes meet, the higher dome wins (so no cliff stands where they meet). Foot and the scale
  // of heights Hs are the lobes' soft mean; the plan value stored is the one that gives the highest dome at that scale, (D / Hs)^2.4, or
  // beside all lobes the nearest one's 1 - (distance / radius)^2, below 0
  var v = -9.0; var D = 0.0; var sw = 0.0; var sf = 0.0; var st = 0.0;
  let warp = (vec2f(fbm2(q, 3.0), fbm2(q + vec2f(11.0, 5.0), 3.0)) - 0.5) * 1.4;
  for (var k = 0; k < 3; k++) {
    let C = 6.0 / f32(1 << u32(k)); let n = i32(round(PER / C)); let w = vec2i(n); let wq = q + warp * C * 0.25; let p = wq / C; let i = vec2i(floor(p));
    let prob = cover * array<f32, 3>(0.75, 0.6, 0.45)[k];
    for (var j = 0; j < 9; j++) {
      let o = vec2i(j % 3 - 1, j / 3 - 1); var h = h2(((i + o) % w + w) % w, 21u + u32(k));
      let group = smoothstep(0.32, 0.68, fbm2((vec2f(i + o) + 0.5) * C + vec2f(31.0, 17.0), 12.0));   // decided once per cell, or heaps would be cut
      if (f01(h) > prob * mix(0.08, 2.0, group)) { continue; }
      h = hu(h); let c = (vec2f(i + o) + 0.25 + 0.5 * vec2f(f01(h), f01(hu(h)))) * C; h = hu(hu(h));
      let u = f01(h); let R = C * (0.1 + 0.15 * u * u) * (0.8 + 0.4 * cover); h = hu(h);
      let tall = clamp(R * (0.7 + 0.9 * f01(h)), 0.08, thick); h = hu(h); let foot = base + (f01(h) - 0.5) * 0.06;
      for (var l = 0; l < 7; l++) {                                      // turrets: the middle one the highest, the others lower and narrower
        h = hu(h ^ u32(l)); let off = select((vec2f(f01(h), f01(hu(h))) - 0.5) * R * 1.6, vec2f(0.0), l == 0); h = hu(hu(h));
        let ul = f01(h); let rl = R * select(0.3 + 0.35 * ul, 0.6, l == 0); h = hu(h); let hl = select(0.35 + 0.35 * ul + 0.3 * f01(h), 1.0, l == 0);
        let e = (wq - c - off) / rl; let vl = 1.0 - dot(e, e); v = max(v, vl); let H = tall * hl;
        if (vl > 0.0) { D = max(D, H * pow(vl, 1.0 / 2.4)); }
        let wt = exp(max(vl, -10.0) * 2.5); sw += wt; sf += wt * foot; st += wt * H;
      }
    }
  }
  if (sw <= 0.0) { return W(-1.0, base, base + 0.1, 1.0); }
  let Hs = st / sw; let ve = select(v, pow(D / Hs, 2.4), D > 0.0);
  return W(clamp(ve, -1.0, 3.0), sf / sw, sf / sw + Hs, 1.0);
}
// Fair-weather cumulus of an afternoon (the heaps of kind 2): many sizes, from torn scraps of a hundred metres to heaps of a few kilometres,
// in loose groups and rows along the wind, more scraps round the bigger heaps. Each heap is a few lobes strung along an axis near the wind's,
// its highest turret off the middle, flatter than wide for the small ones and as tall as wide at most for the big ones; one foot for all. The
// foot's last metres carry the heap's age (0 young and hard .. 1 old, soft and torn), which cloud_at reads back (fair_age). Stored as heaps()
// stores its heaps: plan value, foot, top, 1.
const FAIR_P = array<f32, 4>(0.55, 0.6, 0.5, 0.22);                     // chance of a heap in a cell of 4.8, 2.4, 1.2 and 0.6 km at cover 1, before the groups
fn vn2v(q: vec2f, n: vec2i) -> f32 {                                     // value noise, n cells to the period along x and z
  let i = vec2i(floor(q)); let f = fract(q); let u = f * f * (3.0 - 2.0 * f);
  let a = f01(h2(((i % n) + n) % n, 13u)); let b = f01(h2(((i + vec2i(1, 0)) % n + n) % n, 13u)); let c = f01(h2(((i + vec2i(0, 1)) % n + n) % n, 13u)); let d = f01(h2(((i + vec2i(1, 1)) % n + n) % n, 13u));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn fair_group(c: vec2f) -> f32 {                                         // groups: lumps of some 8 km, and rows of 12 by 2.4 km along the wind (east)
  let p = c / PER; let rows = vn2v(p * vec2f(4.0, 20.0), vec2i(4, 20)) * 0.6 + vn2v(p * vec2f(8.0, 40.0) + 0.5, vec2i(8, 40)) * 0.4;
  return smoothstep(0.32, 0.72, fbm2(c, 8.0) * 0.55 + rows * 0.45);
}
struct FH { c: vec2f, R: f32, h: u32, u: f32, p: f32 }
fn fair_cell(k: i32, cell: vec2i, cover: f32) -> FH {                    // the heap a cell may hold: middle, radius, hash, its draw and its chance
  let C = 4.8 / f32(1 << u32(k)); let n = vec2i(i32(round(PER / C)));
  var h = h2(((cell % n) + n) % n, 41u + u32(k)); let u = f01(h); h = hu(h);
  let c = (vec2f(cell) + 0.2 + 0.6 * vec2f(f01(h), f01(hu(h)))) * C; h = hu(hu(h));
  let R = C * (0.15 + 0.17 * f01(h)); h = hu(h);
  return FH(c, R, h, u, cover * FAIR_P[k] * mix(0.03, 2.6, fair_group(c)));
}
// How far from q (km, across) the nearest fair heap stands at least, for the march's leaps through clear air (clouds()). fair() has measured
// to the lobes of the heaps in its 3 x 3 cells (gap0); here the cells round them, each heap as far as its lobes can reach (scraps counted
// wherever they might be), and the cells further off no nearer than their own distance.
fn fair_gap(q: vec2f, cover: f32, warp: vec2f, gap0: f32) -> f32 {
  var gap = gap0;
  for (var k = 0; k < 4; k++) {
    let C = 4.8 / f32(1 << u32(k)); let m = select(2, 1, k == 0) + select(0, 1, k == 3); let i = vec2i(floor(q / C)); let iw = vec2i(floor((q + warp * C * 0.35) / C));
    gap = min(gap, (f32(m) - 0.75) * C);
    for (var a = -m; a <= m; a++) { for (var b = -m; b <= m; b++) {
      let cell = i + vec2i(a, b); if (all(abs(cell - iw) <= vec2i(1))) { continue; }
      let f = fair_cell(k, cell, cover); if (f.u > f.p * select(1.0, 8.0, k == 3)) { continue; }
      gap = min(gap, length(q - f.c) - 2.45 * f.R - 0.18 * C); } }
  }
  return max(gap * 0.9 - 0.05, 0.0);
}
fn fair(q: vec2f, cover: f32, base: f32, thick: f32) -> W {
  var v = -9.0; var D = 0.0; var sw = 0.0; var sf = 0.0; var st = 0.0; var gap = 9.0;
  let wd = normalize(WIND); let warp = vec2f(fbm2(q, 1.5), fbm2(q + vec2f(7.0, 3.0), 1.5)) - 0.5;
  for (var k = 0; k < 4; k++) {
    let C = 4.8 / f32(1 << u32(k)); let wq = q + warp * C * 0.35; let i = vec2i(floor(wq / C)); let big = f32(3 - k) / 3.0;
    for (var j = 0; j < 9; j++) {
      let f = fair_cell(k, i + vec2i(j % 3 - 1, j / 3 - 1), cover); var pr = f.p;
      if (k == 3) {                                                      // scraps: eight times as many beside a bigger heap, off its skirt
        if (f.u > pr * 8.0) { continue; }
        var near = 0.0;
        for (var pk = 0; pk < 2; pk++) { let Cp = 4.8 / f32(1 << u32(pk)); let b = vec2i(floor(f.c / Cp - 0.5));
          for (var m = 0; m < 4; m++) { let g = fair_cell(pk, b + vec2i(m & 1, m >> 1), cover);
            if (g.u < g.p) { let dd = length(f.c - g.c) / g.R; near = max(near, smoothstep(2.8, 1.7, dd) * smoothstep(0.7, 1.1, dd)); } } }
        pr *= mix(1.0, 8.0, near);
      }
      if (f.u > pr) { continue; }
      var h = f.h; let R = f.R;
      let tall = clamp(R * mix(mix(0.3, 0.6, f01(h)), mix(0.45, 1.1, f01(h) * f01(h)), big), 0.05, thick * 0.9); h = hu(h);
      let age = clamp(f01(h) * f01(h) * 0.85 + (1.0 - big) * 0.1 + select(0.0, 0.35, k == 3), 0.0, 1.0); h = hu(h);   // most young or in their prime
      let foot = base - 0.02 + 0.04 * age;
      let th = atan2(wd.y, wd.x) + (f01(h) - 0.5) * 1.2; let ax = vec2f(cos(th), sin(th)); let ay = vec2f(-ax.y, ax.x); h = hu(h);
      let el = mix(1.0, 1.9, f01(h)); h = hu(h);                        // drawn out along its axis
      // lobes: the body, three to six of them along the axis and about as high as each other, then two to four turrets on it, narrower, one of
      // them the highest, anywhere along the axis
      let nb = 3u + (h % 4u); let nl = nb + 2u + ((h >> 3u) % 3u); let ti = nb + ((h >> 6u) % (nl - nb)); h = hu(h);
      for (var l = 0u; l < nl; l++) {
        h = hu(h ^ (l * 0x9e3779b9u)); let tur = l >= nb; let a = (f01(h) - 0.5) * select(1.5, 1.1, tur) * el; let b = (f01(hu(h)) - 0.5) * select(0.7, 0.5, tur); h = hu(hu(h));
        let rl = R * select(0.42 + 0.3 * f01(h), 0.22 + 0.18 * f01(h), tur) * (1.0 - 0.3 * abs(a) / el); h = hu(h);
        let hl = select(select(0.45 + 0.2 * f01(h), 0.7 + 0.2 * f01(h), tur), 1.0, l == ti);
        let e = (wq - f.c - (ax * a + ay * b) * R) / rl; let vl = 1.0 - dot(e, e); v = max(v, vl); let H = tall * hl;
        if (vl > 0.0) { D = max(D, H * pow(vl, 1.0 / 2.4)); }
        let wt = exp(max(vl, -10.0) * 2.5); sw += wt; sf += wt * foot; st += wt * H;
        gap = min(gap, (length(e) - 1.4) * rl / (1.0 + 0.12 * C));       // to where the march would look (-0.75), less what the warp may squeeze
      }
    }
  }
  // beside the heaps, below -0.75 (where the march looks for no cloud): less by how far one may go across without meeting a heap
  if (sw <= 0.0) { return W(-0.75 - fair_gap(q, cover, warp, gap), base, base + 0.1, 1.0); }
  let Hs = st / sw; var ve = select(v, pow(D / Hs, 2.4), D > 0.0); if (ve < -0.75) { ve = -0.75 - fair_gap(q, cover, warp, gap); }
  return W(clamp(ve, -40.0, 3.0), sf / sw, sf / sw + Hs, 1.0);
}
var<private> FAIR: bool;                                                 // the heaps are fair()'s (set in main from the kind)
var<private> LEAP: bool;                                                 // and no deck: the map holds the leaps through clear air
fn fair_age(w: vec4f) -> f32 { return clamp((w.y - S.cloud.y + 0.02) / 0.04, 0.0, 1.0); }
fn kinds(k: f32) -> vec4f { return max(vec4f(0.0), vec4f(1.0) - abs(vec4f(k) - vec4f(0.0, 1.0, 2.0, 3.0))); }
// the kind asked for, or none (below 0): then only high cloud, cirrus and a veil, up to a cover of 0.6, and beyond it the veil thickens into overcast
fn kind_now() -> vec4f { if (S.more.x < 0.0) { return vec4f(0.0, 0.0, 0.0, smoothstep(0.6, 1.0, S.cloud.x)); } return kinds(clamp(S.more.x, 0.0, 3.0)); }
fn high_only() -> f32 { return select(0.0, 1.0, S.more.x < 0.0); }
@compute @workgroup_size(8, 8) fn weather(@builtin(global_invocation_id) g: vec3u) {
  let n = textureDimensions(weatherW); if (any(g.xy >= n)) { return; }
  let q = (vec2f(g.xy) + 0.5) / vec2f(n) * PER; let cover = S.cloud.x; let K = kind_now(); let base = S.cloud.y; let thick = S.cloud.z;
  // 0: fair-weather cumulus (and a few of them under high cloud)
  var cu: W; if (K.z > K.x) { cu = fair(q, min(cover, 0.3) * K.z, base, thick); } else { cu = heaps(q, cover * (K.x + 0.3 * K.z), base, thick); }   // 2: fair-weather cumulus under high cloud, no more of them past a cover of 0.3 (the rest is high cloud)
  let hv = select(-1.0, select((K.x + K.z) * cu.v, cu.v, K.z > K.x), K.x + K.z > 0.001);
  // 1: a deck of stratocumulus, lumps of about a kilometre with gaps between
  let big = fbm2(q, 6.0); let lump = cells2(q + (big - 0.5) * 1.5, 0.8) * 0.6 + fbm2(q, 1.5) * 0.4; let t1 = 0.66 - 0.42 * cover + (1.0 - K.y) * 0.15;  // less of the kind: fewer lumps, and a little thinner
  let sc = sqrt(K.y) * smoothstep(t1, t1 + 0.25, lump * 0.75 + big * 0.35); let f1 = base - 0.35 + 0.15 * big;
  // 3: overcast, a grey sheet with darker and lighter parts
  let oc = K.w * (0.72 + 0.28 * fbm2(q, 4.0)); let f3 = 0.5 + 0.12 * big + 0.12 * fbm2(q + vec2f(3.0, 9.0), 1.5);
  // the deck's foot and top are set everywhere, also in its gaps (by the kinds, not by how much of each is there), so that a texel in a gap
  // does not bring another foot and top into its neighbours
  let ks = K.y * 0.4 + 1e-4; let ko = K.w; let dv = sc + oc;
  let df = (ks * f1 + ko * f3) / (ks + ko); let dt = (ks * (f1 + 0.22 + 0.4 * lump) + ko * (f3 + 0.7 + 0.3 * fbm2(q, 2.0))) / (ks + ko);
  // one layer a place: the heap where it stands out of the deck by its skirt (where its noise still reaches), else the deck; between the two
  // a ring of clear air (as round a cumulus that sinks the air beside it). A texel that mixed both would hang the deck's foot under the heap's
  // top: a curtain, that the low sun lights from the side
  let deck = K.y + K.w > 0.0;
  if (K.z > K.x && deck) {
    // fair heaps beside a deck: a ring of clear air of 150 m round each heap (fair() keeps the distance below -0.75), the deck fading in
    // beyond it, and foot and top changing in the ring's middle, so that no texel nor its filtering hangs the deck's foot under a heap
    let gp = max(-0.75 - cu.v, 0.0); let inh = cu.v > -0.75;
    let vv = select(mix(-1.0, select(-1.0, dv, dv > 0.0), smoothstep(0.15, 0.3, gp)), cu.v, inh);
    let rr = select(vec3f(df, dt, 0.0), vec3f(cu.foot, cu.top, cu.kind), inh || gp < 0.075);
    textureStore(weatherW, g.xy, vec4f(clamp(vv, -1.0, 3.0), rr.x, max(rr.y, rr.x + 0.05), rr.z)); return;
  }
  // The ring is -1 over most of the change, and foot, top and kind change from the deck's to the heap's in its middle: so neither this
  // texel nor the filtering between neighbours brings the deck's foot under a heap. In the deck's gaps -1 too, not 0
  let wh = select(1.0, smoothstep(-0.25, 0.25, hv + 0.45 - dv), deck); let ring = smoothstep(0.0, 0.2, 4.0 * wh * (1.0 - wh));
  let r = select(vec4f(df, dt, 0.0, 0.0), vec4f(cu.foot, cu.top, cu.kind, 0.0), wh > 0.5);
  let v0 = mix(mix(select(-1.0, dv, dv > 0.0), hv, wh), -1.0, ring);
  textureStore(weatherW, g.xy, vec4f(clamp(v0, select(-1.0, -40.0, K.z > K.x && !deck), 3.0), r.x, max(r.y, r.x + 0.05), r.z));   // fair: below -0.75 the leap
}

// ---------------------------------------------------------------- clouds in the marching layer
fn drift() -> vec2f { return WIND * S.more.y + vec2f(S.cloud.w * 3.7, S.cloud.w * 1.9); }
fn wat(xz: vec2f) -> vec4f { return textureSampleLevel(weatherT, smp, (xz + drift()) / PER, 0.0); }
fn seen(size: f32, fp: f32) -> f32 { return smoothstep(2.5, 5.0, size / fp); }   // how much of a noise of this size (km) shows where a texel is fp km
// A fair-weather heap's skin (cloud_at, kind 2). The foot flat and one level, a little soft; the big balls make the turrets and the small ones
// the cauliflower, only up on the young heaps; old heaps (fair_age) sink a little, soften and tear into wisps, and grow thin. Torn edges more
// low down.
fn fair_skin(p: vec3f, w: vec4f, fp: f32, h: f32, H: f32, s: vec4f, e: f32, fd: vec3f, hs: f32, up: f32) -> f32 {
  let age = fair_age(w); let young = 1.0 - age; let top = smoothstep(0.12, 0.55, h);
  let fs = fp * 2.4;                                                     // the march's step there (clouds()): finer noise than two steps only gives grain
  let dd = (1.0 - s.gba) / 0.62;
  let bs = mix(vec3f(0.42), sqrt(max(vec3f(0.0), 1.0 - dd * dd)), vec3f(seen(hs / 4.0, fp), seen(hs / 8.0, fs), seen(hs / 16.0, fs)));
  let wb = vec3f(0.5, 0.24 * mix(0.45, 1.0, top), 0.08 * top * young);    // the cauliflower only where young and high
  let balls = smoothstep(0.25, 0.75, s.r) * 0.25 + dot(bs, wb) - 0.125 - 0.42 * (wb.x + wb.y + wb.z);
  let A = mix(0.3, 2.1, smoothstep(0.02, 0.6, h)) * mix(1.0, 0.8, age);    // turrets a fifth of the heap high; the foot hardly pushed: flat
  let sh = 1.0 - smoothstep(0.0, 0.12, h);
  var g = w.x - pow(h, 2.4) - 0.05 * sh * sh + A * balls + mix(0.16, 0.3, h) * (mix(1.0 - e, e, top) - 0.5) - age * 0.05 * top;
  let fray = clamp(age * 0.8 + (1.0 - smoothstep(0.3, 0.62, s.r)) * mix(0.2, 0.65, age) + (1.0 - top) * 0.3, 0.0, 1.0);
  var ef = 0.5;
  if (g > -0.35 && g < 0.35) {
    let f3 = vec3f(seen(DETAIL / 16.0, fs), seen(DETAIL / 32.0, fs), seen(DETAIL / 64.0, fs));
    if (f3.x > 0.0) { let t = textureSampleLevel(detailT, smp, vec3f(p.x + drift().x * 1.2, p.y - up * 1.6, p.z + drift().y * 1.2) / (DETAIL * 0.25) + 0.37, 0.0);
      ef = mix(0.48, t.r, f3.x) * 0.5 + mix(0.48, t.g, f3.y) * 0.3 + mix(0.48, t.b, f3.z) * 0.2;
      g += mix(0.03, 0.16, fray) * (mix(ef, 1.0 - ef, fray) - 0.5); }
  }
  let kk = min(mix(mix(6.0, 11.0, smoothstep(0.1, 0.6, h)), 4.0, fray), max(2.0, H / (3.6 * fp)));   // crisp where young, softer where torn (not blurred)
  var heap = clamp(g * kk, 0.0, 1.0);
  heap = clamp(remap(heap, ((1.0 - e) * 0.45 * (1.0 - top) + (1.0 - ef) * 0.85 * fray) * fd.x, 1.0, 0.0, 1.0), 0.0, 1.0);   // wisps torn off, holes in old ones
  heap *= smoothstep(0.0, mix(0.015, 0.06, age), p.y - w.y);         // the foot soft over 15 to 60 m
  return heap * mix(1.0, 0.7, age * age) * mix(0.65, 1.0, smoothstep(0.06, 0.3, H));   // old and small ones a little thinner, not cotton
}
fn cloud_at(p: vec3f, w: vec4f, fp: f32) -> f32 {                         // p km (y above the sea); density 0..1; fp: km across one texel there (1 for no fine noise)
  let H = max(w.z - w.y, 0.02); let h = (p.y - w.y) / H; if (h <= 0.0 || h >= 1.35) { return 0.0; }
  let up = S.more.y * 0.0009;                                            // heaps boil slowly upwards
  // the balls (a quarter, eighth and sixteenth of hs) go with the heap's size: towers of a big one, knobs of a small one. Two fixed scales mixed,
  // because a scale that changes from place to place would squeeze the noise into streaks
  let pq = vec3f(p.x + drift().x * 1.08, p.y - up, p.z + drift().y * 1.08); let big = smoothstep(0.25, 0.9, H) * w.w + (1.0 - w.w);
  let sa = textureSampleLevel(shapeT, smp, pq / 0.5, 0.0); var s = sa; if (big > 0.0) { s = mix(sa, textureSampleLevel(shapeT, smp, pq / 2.0, 0.0), big); }
  let hs = mix(0.5, 2.0, big);
  let fd = vec3f(seen(DETAIL / 4.0, fp), seen(DETAIL / 8.0, fp), seen(DETAIL / 16.0, fp)); var e = 0.5;
  if (fd.x > 0.0) { let t = textureSampleLevel(detailT, smp, vec3f(p.x + drift().x * 1.15, p.y - up * 1.3, p.z + drift().y * 1.15) / DETAIL, 0.0);
    e = mix(0.48, t.r, fd.x) * 0.5 + mix(0.48, t.g, fd.y) * 0.3 + mix(0.48, t.b, fd.z) * 0.2; }
  var heap = 0.0;
  if (FAIR) { heap = fair_skin(p, w, fp, h, H, s, e, fd, hs, up); } else {
  // a heap: the plan (1 at its middle, 0 at its radius, below 0 beside it) less the height to the power 2.4, so that the sides stand steep and
  // the top is round; pushed out and in by balls of four sizes, little at the foot and much higher up, so that the outline is turrets and the
  // foot stays flat; then knobs of the detail noise above and torn wisps below. Noise finer than a few texels is left out (it would only flicker)
  let dd = (1.0 - s.gba) / 0.62;                                         // balls: a half sphere round each point of the Worley noise
  let bs = mix(vec3f(0.42), sqrt(max(vec3f(0.0), 1.0 - dd * dd)), vec3f(seen(hs / 4.0, fp), seen(hs / 8.0, fp), seen(hs / 16.0, fp)));
  let balls = smoothstep(0.25, 0.75, s.r) * 0.25 + bs.x * 0.42 + bs.y * 0.24 + bs.z * 0.14;
  let A = mix(0.8, 1.1, smoothstep(0.03, 0.5, h)); let top = smoothstep(0.1, 0.45, h);   // the foot as knobbly as the rest, so that the flat base is as wide as the body
  let sh = 1.0 - smoothstep(0.0, 0.18, h);                               // the foot drawn in under a bulge, so that the base is flat but smaller than the heap
  var g = w.x - 1.2 * (1.0 - w.w) - pow(h, 2.4) - 0.07 * sh * sh + A * (balls - 0.45) + mix(0.2, 0.32, h) * (mix(1.0 - e, e, top) - 0.5);
  // frayed places: here and there, and more on the low side, the skin is soft and torn into wisps; beside them the turrets stay hard
  let fray = clamp((1.0 - smoothstep(0.32, 0.6, s.r)) * 0.8 + (1.0 - top) * 0.35, 0.0, 1.0);
  // near the skin a finer erosion, cells of 28, 14 and 7 m, as far as the texels there can carry it: knobs on the hard skin, threads on the soft
  var ef = 0.5;
  if (g > -0.3 && g < 0.35) {
    let f3 = vec3f(seen(DETAIL / 16.0, fp), seen(DETAIL / 32.0, fp), seen(DETAIL / 64.0, fp));
    if (f3.x > 0.0) { let t = textureSampleLevel(detailT, smp, vec3f(p.x + drift().x * 1.2, p.y - up * 1.6, p.z + drift().y * 1.2) / (DETAIL * 0.25) + 0.37, 0.0);
      ef = mix(0.48, t.r, f3.x) * 0.5 + mix(0.48, t.g, f3.y) * 0.3 + mix(0.48, t.b, f3.z) * 0.2;
      g += mix(0.045, 0.12, fray) * (mix(ef, 1.0 - ef, fray) - 0.5); }
  }
  let kk = min(mix(mix(5.0, 9.0, smoothstep(0.1, 0.6, h)), 1.4, fray), max(2.0, H / (3.6 * fp)));   // a crisp skin, a soft one where frayed; never thinner than a texel
  heap = clamp(g * kk, 0.0, 1.0);
  heap = clamp(remap(heap, ((1.0 - e) * 0.4 * (1.0 - top) + (1.0 - ef) * 0.5 * fray) * fd.x, 1.0, 0.0, 1.0), 0.0, 1.0);   // wisps torn off
  heap *= mix(0.5, 1.0, smoothstep(0.08, 0.35, H));                     // the small ones thinner: bits of fractus and humilis, not cotton
  }
  // a sheet (stratus, stratocumulus): Nubis' coverage remap of the Perlin-Worley noise, soft above and below
  // its lumps of 2 km carry billows of half a kilometre, and the detail noise eats into its edges
  let billow = clamp((s.g * 0.35 + s.b * 0.2 + s.a * 0.1 + sa.g * 0.2 + sa.b * 0.15 - 0.2) / 0.6, 0.0, 1.0);
  let cov = max(w.x, 0.0) * smoothstep(0.0, 0.12, h) * (1.0 - h * h);   // narrower upwards, so that the lumps are rounded, not walled
  let base = remap(mix(s.r, sa.r, 0.4), billow - 1.0, 1.0, 0.0, 1.0);
  var sheet = clamp(remap(base, 1.0 - cov, 1.0, 0.0, 1.0), 0.0, 1.0) * cov;
  sheet = clamp(remap(sheet, (1.0 - e) * 0.38 * fd.x, 1.0, 0.0, 1.0), 0.0, 1.0);
  return mix(clamp(sheet * 2.0, 0.0, 1.0), heap, w.w);
}
fn density(p: vec3f, fp: f32) -> f32 { let w = wat(p.xz); if (w.x < -0.75) { return 0.0; } return cloud_at(p, w, fp); }
fn hit(r: f32, mu: f32, h: f32) -> f32 { let R = RB + h; return -r * mu + sqrt(max(0.0, r * r * mu * mu + R * R - r * r)); }

struct Clouds { light: vec3f, t: f32, depth: f32, n: f32, nl: f32 }
var<private> PX: f32;                                                    // radians across one texel of the map, the longer of its two sides
fn clouds(d: vec3f, j: f32) -> Clouds {
  var o = Clouds(vec3f(0.0), 1.0, 0.0, 0.0, 0.0);
  let r = RB + EYE; let t0 = hit(r, d.y, LOW); let t1 = min(hit(r, d.y, HIGH), 160.0); if (t1 <= t0) { return o; }   // rays a little under the level still rise into the layers far off
  let lp = lamp(); let sun = lp.dir; let c = dot(d, sun);
  let mid = 0.5 * (S.cloud.y + HIGH * 0.5); let st = sun_through(RB + mid, sun.y) * lp.lux;
  let sky = many(mid, S.sun.y) * E0 * 2.4; let ground = st * max(sun.y, 0.0) * 0.12 / PI;
  let town = S.night.rgb * 2.0;
  // five octaves of scattering (Wrenninge et al.): each later one stands for light that has scattered more often, so it is weaker in strength,
  // passes deeper (extinction times MB^k) and is spread more evenly (eccentricity times 0.5^k)
  var ph = array<f32, OCT>(); for (var k = 0; k < OCT; k++) { let q = pow(0.5, f32(k)); ph[k] = mix(hg(c, 0.82 * q), hg(c, -0.25 * q), 0.28) * pow(MA, f32(k)); }
  // in the open: long steps; on meeting a heap's column: one step back and on in short ones, until six in a row have found no column
  var t = t0 + j * 0.03; var w_ = 0.0; var steps = 0; var near = false; var miss = 0; var back = 0.0;
  // the light at a point (the march to the lamp and the shade from above: eight of the nine lookups of a step) is found on every second step in
  // the cloud and kept for the one between, except where it changes fast: on the first step after a gap, and near the surface the eye sees of
  // a dense cloud (little dimmed yet, much in the way of the lamp)
  var lit = vec3f(0.0); var odL = 0.0; var keep = false;
  loop {
    if (t >= t1 || steps >= 700 || o.t < 0.008) { break; } steps++;
    let x = d * t + vec3f(0.0, r, 0.0); let p = vec3f(x.x, length(x) - RB, x.z);
    let w = wat(p.xz); o.n += 1.0;
    let H = max(w.z - w.y, 0.02); let col = w.x > -0.75 && p.y > w.y - 0.02 && p.y < w.z + 0.35 * H + 0.02;
    let fdt = clamp(t * 0.0035, 0.008, 0.25);
    if (!near) {
      keep = false; if (col) { near = true; miss = 0; t = max(t - back + j * fdt, t0); continue; }
      let dt = clamp(t * 0.014, 0.025, 1.5); back = dt;
      // fair weather: the map says how far (across) the nearest heap is at least, so the ray may leap that far
      t += select(dt, max(dt, min((-0.75 - w.x) / max(length(d.xz), 0.1), 4.0)), LEAP && w.x < -0.75); continue;
    }
    if (!col) { keep = false; miss++; if (miss > 6) { near = false; back = 0.0; } t += fdt; continue; }
    miss = 0;
    let fp = max(t * PX, 0.002);                                         // km across a texel of the map there
    let den = cloud_at(p, w, fp) * mix(1.0, smoothstep(1.0, 3.5, H * 2.5 / fp), w.w);   // far off, heaps smaller than a few texels fade into the haze (no popcorn)
    if (den > 0.0) {
      if (!keep || (o.t > 0.5 && odL > 0.5)) {
        var od = 0.0; var s0 = 0.0;
        let nk = select(6, 3, FAIR);
        for (var k = 0; k < nk; k++) { let ds = 0.032 * pow(1.8, f32(k)); od += density(p + sun * (s0 + ds * 0.5), select(1.0, max(fp, ds * 0.5), k < 3)) * ds; s0 += ds; o.nl += 1.0; }
        // fair heaps: the last three steps (to 1.3 km) guessed from the heap's top: the way still under it, a third of it in cloud
        if (FAIR) { od += clamp((w.z - p.y) / max(sun.y, 0.02) - s0, 0.0, 1.32 - s0) * 0.33 * select(0.0, 1.0, sun.y > 0.0); }
        od *= SIG;
        let h = clamp((p.y - w.y) / H, 0.0, 1.0);
        var sl = vec3f(0.0); for (var k = 0; k < OCT; k++) { sl += st * ph[k] * exp(-od * pow(MB, f32(k))); }
        var ou = 0.0;
        if (FAIR) { let above = w.y + H * pow(max(w.x, 0.0), 1.0 / 2.4) - p.y; ou = (smoothstep(0.02, 0.1, above) * 0.12 + smoothstep(0.12, 0.32, above) * 0.3) * SIG; }   // from the plan's dome
        else { ou = (density(p + vec3f(0.0, 0.06, 0.0), 1.0) * 0.12 + density(p + vec3f(0.0, 0.25, 0.0), 1.0) * 0.3) * SIG; o.nl += 2.0; }   // cloud above shades it from the sky
        let amb = sky * (0.12 + 0.88 * pow(h, 0.8)) * exp(-ou * 0.25) + (ground + town) * (1.0 - h) * 0.6;
        lit = sl + amb * AMB; odL = od; keep = true;
      } else { keep = false; }
      let sig = den * SIG; let a = exp(-sig * fdt);
      o.light += o.t * lit * (1.0 - a); w_ += o.t * (1.0 - a); o.depth += o.t * (1.0 - a) * t; o.t *= a;
    } else { keep = false; }
    t += fdt;
  }
  o.depth = select(t1, o.depth / max(w_, 1e-5), w_ > 1e-5);
  return o;
}

// ---------------------------------------------------------------- the marine layer: fog from the sea, far off (the near fog is the path tracer's)
// Places in km from the eye (x east, z north): Ocean Beach about 10 km west, the Golden Gate 6.3 km west and 2.4 km north, Twin Peaks and Mount
// Sutro 4 to 5 km south-west (280 m), Marin's headlands north of the Gate. The bank lies over the sea; with more mist it climbs over the western
// hills and pours through the Gate into the bay, more so from the afternoon on (as on summer days). Its top is 250 to 550 m.
const FOG_NEAR = 3.0;                                                    // km: nearer than this the fog is the path tracer's
fn marine(xz: vec2f) -> f32 {                                            // the top of the marine layer in km above the sea, 0 where there is none
  let m = S.more.z; if (m < 0.05) { return 0.0; }
  let push = m * (0.55 + 0.45 * smoothstep(13.0, 19.0, S.more.w));       // how far it has come in
  let coast = -9.8 + 0.3 * sin(xz.y * 0.45);
  var dep = smoothstep(coast + mix(-2.0, 6.5, push), coast + mix(-2.0, 6.5, push) - 1.0, xz.x);
  let gw = mix(0.55, 1.5, smoothstep(-6.5, -1.5, xz.x));                // the tongue through the Gate widens as it spreads over the bay
  let gate = smoothstep(gw, gw * 0.55, abs(xz.y - 2.45 - 0.08 * (xz.x + 6.3))) * smoothstep(mix(-5.8, 1.5, push), mix(-6.8, -0.5, push), xz.x);   // flat-topped between the headlands
  dep = max(dep, gate * smoothstep(0.12, 0.5, push));
  dep = max(dep, smoothstep(3.0, 4.6, xz.y) * smoothstep(-1.0, -4.0, xz.x) * smoothstep(0.25, 0.7, push) * 0.85);
  let n = fbm(vec3f(xz * 0.3 + vec2f(S.more.y * 0.0015, 0.0), 4.0), 4);
  dep = clamp(dep * 1.5 + (n - 0.5) * 1.2, 0.0, 1.0);
  return sqrt(dep) * mix(0.25, 0.55, m);                                 // the top of an inversion: level, falling off only at the edge
}
fn morning() -> f32 { let hr = S.more.w; return smoothstep(4.5, 6.5, hr) * (1.0 - smoothstep(10.0, 12.5, hr)) * smoothstep(0.3, 0.8, S.more.z); }
const DECK = 0.27;                                                       // km: the foot of the morning's stratus
fn deck_at(p: vec3f, mo: f32) -> f32 {                                   // the morning's low stratus over the town: a grey ceiling that breaks up towards noon
  if (mo <= 0.0 || p.y < DECK - 0.06 || p.y > DECK + 0.4) { return 0.0; }
  let n = fbm(vec3f(p.xz * 0.25 + vec2f(S.more.y * 0.0016, 0.0), 6.0), 4);
  let top = DECK + 0.16 + 0.14 * n; let foot = DECK + 0.05 * (fbm(vec3f(p.xz * 1.1, 2.0), 3) - 0.5);
  let s = textureSampleLevel(shapeT, smp, vec3f(p.x * 0.7, p.y * 2.0, p.z * 0.7) / 0.8, 0.0);
  let cov = smoothstep(1.25 - mo * 1.2, 1.4 - mo * 1.2, n * 0.6 + s.r * 0.4);   // whole at first light, in pieces by eleven
  return cov * smoothstep(foot, foot + 0.05, p.y) * (1.0 - smoothstep(top - 0.06, top, p.y));
}
fn fog_at(p: vec3f, top: f32, fp: f32) -> f32 {                          // density 0..1 under a lumpy top
  if (top <= 0.0) { return 0.0; }
  let s = textureSampleLevel(shapeT, smp, vec3f(p.x * 0.6 + S.more.y * 0.0012, p.y * 1.4, p.z * 0.6) / 0.8, 0.0);
  let yt = top + (s.g * 0.6 + s.b * 0.4 - 0.48) * 0.16 * mix(1.0, 0.4, smoothstep(0.6, 2.0, fp / 0.01));
  return smoothstep(0.0, 0.05, yt - p.y) * smoothstep(0.0, 0.03, top);
}
fn fog(d: vec3f, j: f32) -> Clouds {                                     // the marine layer along a ray: its light, what passes, its depth
  var o = Clouds(vec3f(0.0), 1.0, 0.0, 0.0, 0.0);
  let mo = morning(); if (S.more.z < 0.05 || (d.y > 0.12 && mo <= 0.0)) { return o; }
  let r = RB + EYE; let lp = lamp(); let sun = lp.dir; let c = dot(d, sun);
  var t1 = min(hit(r, d.y, 0.62), 60.0); if (mo > 0.0) { t1 = max(t1, min(hit(r, d.y, DECK + 0.42), 60.0)); }
  let st = sun_through(RB + 0.3, sun.y) * lp.lux; let sky = many(0.3, S.sun.y) * E0 * 2.4; let town = S.night.rgb * 2.0;
  var ph = array<f32, OCT>(); for (var k = 0; k < OCT; k++) { let q = pow(0.5, f32(k)); ph[k] = mix(hg(c, 0.8 * q), hg(c, -0.2 * q), 0.3) * pow(MA, f32(k)); }
  const SF = 30.0;                                                       // extinction of the thickest fog, per km
  var t = select(FOG_NEAR - 0.5, max(hit(r, d.y, DECK - 0.07), 0.0), mo > 0.0 && d.y > 0.0); var w_ = 0.0; t += j * 0.03;
  for (var i = 0; i < 260; i++) {
    if (t >= t1 || o.t < 0.01) { break; }
    let dt = clamp(t * 0.02, 0.015, 0.8); let x = d * t + vec3f(0.0, r, 0.0); let p = vec3f(x.x, length(x) - RB, x.z); o.n += 1.0;
    let top0 = marine(p.xz); let dk = deck_at(p, mo); let top = max(top0, select(0.0, DECK + 0.3, dk > 0.0));
    if ((top0 > 0.0 && p.y < top0 + 0.1) || dk > 0.0) {
      let den = max(fog_at(p, top0, t * PX) * smoothstep(FOG_NEAR - 0.5, FOG_NEAR + 0.5, t), dk);
      if (den > 0.0) {
        let od = max(top - p.y, 0.0) / max(sun.y + 0.04, 0.06) * SF * 0.8;   // light from the sun through the fog above
        var sl = vec3f(0.0); for (var k = 0; k < OCT; k++) { sl += st * ph[k] * exp(-od * pow(MB, f32(k))); }
        let amb = sky * (0.25 + 0.75 * exp(-max(top - p.y, 0.0) * SF * 0.15)) + town * 0.8;
        let a = exp(-den * SF * dt);
        o.light += o.t * (sl + amb * AMB) * (1.0 - a); w_ += o.t * (1.0 - a); o.depth += o.t * (1.0 - a) * t; o.t *= a;
      }
    }
    t += dt;
  }
  o.depth = select(t1, o.depth / max(w_, 1e-5), w_ > 1e-5);
  return o;
}

// ---------------------------------------------------------------- high cloud
fn along(q: vec2f) -> vec2f { let w = normalize(WIND); return vec2f(dot(q, w), dot(q, vec2f(-w.y, w.x))); }   // x along the wind, y across
fn cirrus(q0: vec2f, fp: f32) -> f32 {                                   // ice clouds 9 km up: patches of bands drawn out by the wind, each band a bundle
  let q = along(q0);                                                     // of fine fibres that thickens towards a hooked head and frays behind it
  let spot = smoothstep(0.5, 0.72, fbm(vec3f(q * 0.016, 1.0), 3));
  let warp = fbm(vec3f(q * 0.04, 5.0), 3) - 0.5;
  let bend = (fbm(vec3f(q * 0.12, 6.0), 3) - 0.5) * 3.0;                 // fibres curl and hook
  let band = fbm(vec3f(q.x * 0.035 + warp * 1.2, q.y * 0.16 + warp * 2.6 + bend * 0.3, 2.0), 4);
  let fw = smoothstep(4.0, 1.5, fp / 0.06);                              // fibres only where a texel is well under their width
  let fib = mix(0.5, n3(vec3f(q.x * 0.2 + band * 3.0, q.y * 2.4 + warp * 8.0 + bend * 2.0, 7.0)) * 0.6 + n3(vec3f(q.x * 0.5, q.y * 6.0 + warp * 12.0 + bend * 5.0, 3.0)) * 0.4, fw);
  let ph = fract(q.x * 0.04 + band * 2.2 + warp); let head = smoothstep(0.0, 0.8, ph) * (1.0 - smoothstep(0.8, 0.95, ph));
  return spot * smoothstep(0.5, 0.78, band) * mix(0.15, 1.0, smoothstep(0.4, 0.75, fib)) * (0.3 + 0.7 * head);
}
fn cells2d(q: vec2f) -> f32 {                                            // 1 - distance to the nearest of one point per cell (not repeating)
  let i = floor(q); let f = q - i; var d = 9.0;
  for (var k = 0; k < 9; k++) { let o = vec2f(f32(k % 3 - 1), f32(k / 3 - 1)); let h = h2(vec2i(i + o), 9u); let r = o + vec2f(f01(h), f01(hu(h))) * 0.8 + 0.1 - f; d = min(d, dot(r, r)); }
  return 1.0 - sqrt(d);
}
fn alto_at(q: vec2f) -> f32 {                                            // altocumulus 4 km up: billows in patches, in rows across the wind that bend
  // the billowy noise (Perlin-Worley and balls of 400, 200 and 100 m) shown through a cover that varies: thin, it leaves loose cloudlets of
  // unequal size with soft edges, thick, they run together into a sheet; the noise is read from slices that change from place to place, so
  // that it does not repeat
  let spot = smoothstep(0.4, 0.75, fbm(vec3f(q * 0.045, 3.0), 3)); if (spot <= 0.0) { return 0.0; }
  let a = along(q); let bend = (fbm(vec3f(q * 0.06, 9.0), 3) - 0.5) * 6.0;
  let rows = 0.5 + 0.5 * sin(6.2831853 * (a.y / 0.9 + bend));            // rows across the wind
  let z = fbm(vec3f(q * 0.08, 5.0), 2) * 3.0;
  let p = vec3f(a.x * 0.75 + bend * 0.15, a.y, 0.0) / 1.6;
  let n = textureSampleLevel(shapeT, smp, vec3f(p.x, p.y, z), 0.0); let m = textureSampleLevel(shapeT, smp, vec3f(p.y * 0.43 + 0.3, p.x * 0.43, z * 0.7 + 0.5), 0.0);
  let billow = mix(n.r * 0.45 + n.g * 0.3 + n.b * 0.15 + n.a * 0.1, m.r * 0.5 + m.g * 0.5, 0.35);
  let cov = spot * mix(0.72, 1.0, rows * smoothstep(0.3, 0.7, fbm(vec3f(q * 0.2, 7.0), 2))) * 0.85;
  return clamp(remap(billow, 1.0 - cov, 1.0, 0.0, 1.0), 0.0, 1.0) * mix(0.6, 1.0, spot);
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g0: vec3u) {
  let size = vec2f(textureDimensions(out_)); var g = g0.xy;
  if (S.tile.z > 0u) {                                                   // a few tiles a frame, upper and lower half by turns (the upper ones cost more)
    let n = select(S.tile.y * (u32(size.y) / S.tile.z), u32(S.mixer.x), S.mixer.x > 0.0); let ti = S.tile.x + g0.z; let tj = (ti >> 1u) + (ti & 1u) * (n / 2u);
    g = vec2u(tj % S.tile.y, tj / S.tile.y) * S.tile.z + g0.xy; }
  if (any(vec2f(g) >= size)) { return; }
  let uv = (vec2f(g) + 0.5) / size; let up = uv.y < SKY_UP; let az = (uv.x - 0.5) * 2.0 * PI;   // the map as lib.wgsl's sky_uv reads it
  let sr = select((uv.y - SKY_UP) / (1.0 - SKY_UP), 1.0 - uv.y / SKY_UP, up); let el = select(-sr * sr, pow(sr, 1.5), up) * 0.5 * PI;
  let row = 0.5 * PI / size.y * select(2.0 * sr / (1.0 - SKY_UP), 1.5 * sqrt(sr) / SKY_UP, up);   // radians from one row to the next
  let d = vec3f(sin(az) * cos(el), sin(el), cos(az) * cos(el));
  let r = RB + EYE; let mu = max(d.y, 0.002); let far = -r * mu + sqrt(max(0.0, r * r * (mu * mu - 1.0) + RT * RT)); let sun = S.sun.xyz;
  let mo = S.moon.xyz; let cm = dot(d, mo); let prm = 0.0596831 * (1.0 + cm * cm); let pmm = 0.1193662 * ((1.0 - 0.6084) * (1.0 + cm * cm)) / ((2.6084) * pow(1.6084 - 1.56 * cm, 1.5));
  let moonlit = select(0.0, S.moon.w / E0, S.sun.y < 0.05 && S.moon.w > 0.0);   // by night the moon's light in the air: a glow round it
  let c = dot(d, sun); let pr = 0.0596831 * (1.0 + c * c); let gg = 0.78; let pm = 0.1193662 * ((1.0 - gg * gg) * (1.0 + c * c)) / ((2.0 + gg * gg) * pow(1.0 + gg * gg - 2.0 * gg * c, 1.5));
  var cl = Clouds(vec3f(0.0), 1.0, 1e9, 0.0, 0.0); PX = max(2.0 * PI / size.x * cos(el), row);
  let jit = h3(vec3f(vec2f(g), 3.0 + floor(S.more.y)));
  let K = kind_now(); FAIR = K.z > K.x; LEAP = FAIR && K.y + K.w <= 0.0;
  if (S.cloud.x > 0.0 && d.y > -0.006 && dot(K, vec4f(1.0)) > 0.0) { cl = clouds(d, jit); }   // no low cloud: no march
  if (S.more.z >= 0.05 && d.y > -0.01 && (d.y < 0.12 || morning() > 0.0)) {   // the marine layer and the morning stratus lie in front of the clouds
    let f = fog(d, jit); if (f.t < 0.995) { let w0 = 1.0 - f.t; let w1 = f.t * (1.0 - cl.t);
      cl = Clouds(f.light + f.t * cl.light, f.t * cl.t, (w0 * f.depth + w1 * min(cl.depth, 160.0)) / max(w0 + w1, 1e-5), cl.n + f.n, cl.nl); } }
  let shade = 1.0 - clamp(S.cloud.x * (0.25 * K.x + 0.55 * K.y + 0.92 * K.w), 0.0, 0.92);   // the air under a deck is lit by the deck, not by the sun
  var T = vec3f(1.0); var L = vec3f(0.0); var prev = 0.0; var Lc = vec3f(0.0); var Tc = vec3f(1.0); var passed = cl.t > 0.995;
  for (var i = 0; i < 40; i++) {
    let f = f32(i + 1) / 40.0; let t1 = far * f * f; let dt = t1 - prev; let t = 0.5 * (t1 + prev); prev = t1;
    if (!passed && t > cl.depth) { passed = true; Lc = L; Tc = T; }
    let p = vec3f(d.x * t, r + mu * t, d.z * t); let rr = length(p); let ms = dot(p, sun) / rr; let a = air(rr - RB);
    let under = select(1.0, shade, rr - RB < S.cloud.y + S.cloud.z); let src = sun_through(rr, ms) * (a.ray * pr + a.mie * pm) * under + mix(vec3f(dot(many(rr - RB, ms), vec3f(0.3333))), many(rr - RB, ms), under) * (a.ray + a.mie) * (0.35 + 0.65 * under); var src2 = src; if (moonlit > 0.0) { src2 += sun_through(rr, dot(p, mo) / rr) * (a.ray * prm + a.mie * pmm) * moonlit; }
    let s = exp(-a.ext * dt); L += T * src2 * (1.0 - s) / a.ext; T *= s;
  }
  let thin = S.cloud.x * (0.3 * K.x + 0.2 * K.y + 1.0 * K.z + 0.1 * K.w + 1.2 * high_only());
  let late = mix(0.4, 1.0, smoothstep(-0.02, 0.14, sun.y));             // after sunset the high clouds keep the last light longer
  if (d.y > 0.01 && thin > 0.0) {                                        // ice clouds, 9 km up
    let t = (sqrt(r * r * d.y * d.y + 2.0 * r * 9.0) - r * d.y); let a = clamp(cirrus(d.xz * t + S.cloud.w * 5.0 + drift() * 2.0, t * PX) * thin, 0.0, 0.7) * smoothstep(0.01, 0.12, d.y); let li = sun_through(RB + 9.0, sun.y);
    let c2 = li * (0.9 * hg(c, 0.75) + 0.35 * hg(c, 0.2) + 0.03) + many(9.0, sun.y) * 1.2; L = mix(L, L * mix(0.7, 0.35, late) + late * c2 * exp(-0.35 / max(d.y, 0.05) * vec3f(0.10, 0.18, 0.38)), a);
  }
  // the veil (cirrostratus), 9 km up: a thin milky sheet, faint overhead, whiter towards the horizon where the way through it is long
  let veil = S.cloud.x * (0.5 * high_only() + 0.35 * K.z);
  if (d.y > -0.01 && veil > 0.0) {
    let t = (sqrt(r * r * max(d.y, 0.0) * max(d.y, 0.0) + 2.0 * r * 9.0) - r * max(d.y, 0.0)); let q = d.xz * t + drift() * 2.0;
    let tau = veil * 0.05 * (0.35 + 1.3 * smoothstep(0.3, 0.75, fbm(vec3f(q * 0.012, 4.0), 3))); let a = (1.0 - exp(-tau / max(d.y + 0.02, 0.03))) * smoothstep(-0.01, 0.03, d.y);
    let li = sun_through(RB + 9.0, sun.y); let cv = li * (0.7 * hg(c, 0.8) + 0.3 * hg(c, 0.3) + 0.02) + many(9.0, sun.y) * 1.4;
    L = mix(L, L * 0.85 + late * cv * exp(-0.35 / max(d.y, 0.05) * vec3f(0.10, 0.18, 0.38)), clamp(a, 0.0, 0.6));
  }
  let alto = S.cloud.x * (1.1 * K.z + 0.25 * K.y + 0.75 * high_only());      // beside the veil alone, too: rippled patches, without the afternoon's heaps
  if (d.y > 0.01 && alto > 0.0) {                                        // altocumulus, 4 km up: thicker, so lit on the side towards the sun and grey behind
    let t = (sqrt(r * r * d.y * d.y + 2.0 * r * 4.0) - r * d.y); let q = d.xz * t + S.cloud.w * 3.0 + drift() * 1.4;
    let fw = smoothstep(4.0, 1.5, t * PX / 0.15);                         // the cloudlets blur into a sheet where a texel is near their size
    let v = alto_at(q); let a = clamp(mix(smoothstep(0.0, 0.5, alto * 0.8) * 0.5, v * alto * 1.3, fw), 0.0, 0.8) * smoothstep(0.01, 0.1, d.y);
    if (a > 0.002) {
      let sxz = sun.xz / max(length(sun.xz), 1e-3); let lit = clamp((v - alto_at(q + sxz * 0.09)) * 1.4 * fw + 0.55, 0.0, 1.0);   // the side towards the sun
      let li = sun_through(RB + 4.0, sun.y); let sky4 = many(4.0, sun.y) * 2.4;
      let c4 = li * (mix(0.07, 0.14, lit) * (0.5 + 2.5 * hg(c, 0.6)) * max(sun.y + 0.1, 0.0) * 4.0 + 0.01) + sky4 * mix(0.3, 0.5, lit);
      L = mix(L, L * 0.25 + late * c4 * exp(-0.3 / max(d.y, 0.05) * vec3f(0.10, 0.18, 0.38)), a);
    }
  }
  let glow = S.night.rgb * (vec3f(0.16, 0.24, 0.42) + 1.55 * exp(-max(d.y, 0.0) * 5.0));    // the town lights the lower air from below; higher up its light is bluer. Ten times what one measures there, so that roofs stand out against the sky as an eye sees them
  // the stars and the moon's face are drawn per pixel where the sky is seen (lib.wgsl), so that they are points and a sharp disc
  var clear = L * E0;
  if (cl.t < 0.995) { clear = Lc * E0 + Tc * cl.light + cl.t * (clear - Lc * E0); }
  clear += glow;
  if (d.y < 0.0) { clear = mix(clear, clear * 0.55, smoothstep(0.0, -0.06, d.y)); }         // land and water under the horizon
  if (S.tile.w == 1u) { textureStore(out_, g, vec4f(cl.n, cl.nl, 0.0, cl.t)); return; }
  if (S.tile.w == 2u) { textureStore(out_, g, vec4f(textureSampleLevel(shapeT, smp, vec3f(uv * vec2f(2.0, 1.0), 0.3), 0.0).rgb, 1.0)); return; }       // looks at the noise and the weather
  if (S.tile.w == 3u) { textureStore(out_, g, vec4f(textureSampleLevel(shapeT, smp, vec3f(uv * vec2f(2.0, 1.0), 0.3), 0.0).a, textureSampleLevel(detailT, smp, vec3f(uv * vec2f(2.0, 1.0), 0.3), 0.0).r, 0.0, 1.0)); return; }
  if (S.tile.w == 5u) { let y = vec3f(0.2126, 0.7152, 0.0722); textureStore(out_, g, vec4f(dot(clear, y) / 4e4, dot(L * E0, y) / 4e4, 1.0 - cl.t, 1.0)); return; }
  if (S.tile.w == 4u) { let w = textureSampleLevel(weatherT, smp, uv * vec2f(1.0, 2.0) * 0.25, 0.0); textureStore(out_, g, vec4f(w.x, (w.z - w.y) / 1.2, w.y / 1.5, 1.0)); return; }
  textureStore(out_, g, vec4f(min(clear, vec3f(60000.0)), cl.t));
}

