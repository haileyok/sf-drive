// What every program shares: the scene's lists, pictures, chance, noise. Prepended by src/programs.ts.
const PI = 3.14159265359;
const NONE = 0xffffffffu;
const ORIGIN = vec3f(830.0, 0.0, 2135.0);
const CUTOUT = 1u; const THIN = 2u; const GLASS = 4u; const LIT = 8u; const NOCAST = 16u; const TIMED = 32u; /* bark, given by tools/top.ts */ const BARK = 64u; const INWARD = 128u; /* a card with a whole sprig of small leaves on it */ const SPRIG = 256u;

struct Env {
  eye: vec4f,          // w: lens radius, metres
  right: vec4f,        // times half the picture's width at distance 1; w: distance in focus
  up: vec4f,           // the same for the height; w: width of a pixel at distance 1
  ahead: vec4f,        // w: frame number
  sun: vec4f,          // direction to the sun; w: cosine of its radius
  sunLight: vec4f,     // lux on a plane that faces it, at the ground; w: 1 / its solid angle
  size: vec4u,         // width, height, first line of this strip, lines
  at0: vec4u,          // where in `words`: instances, materials, records, texrefs
  at1: vec4u,          // tree of instances, lights, trees of lights, number of lights
  trees: vec4u,        // lights in the open: root, how many; lights in rooms: root, how many
  hour: f32, night: f32, wet: f32, time: f32,
  haze: vec4f,         // rgb: colour of far air, w: 1 / metres
  clamp_: f32, bounces: f32, mode: f32, frame: f32,
  // the live picture: where the eye was one frame ago, and by how much of a pixel this frame is shifted
  wasEye: vec4f, wasRight: vec4f, wasUp: vec4f, wasAhead: vec4f,
  shift: vec4f,        // this frame's x, y, last frame's x, y, in pixels
  live: vec4f,         // most frames of memory, 1 = start anew, view (0 finished, 1.. parts of it), cells - 1
  more: vec4f,         // x: width of a pixel of the finished picture in traced pixels, y: 1 = the lamps are others than one frame ago, z: where this frame begins in `seen`, w: how near to the eye things are still drawn, metres
  start: u32, moving: u32, lampsMoving: u32, firstLamp: u32,      // node at which rays begin; number of the first moving instance; how many lamps move, and the number of the first
  mist: vec4f,         // x: share of light that air turns aside in a metre, y: how many lamps shine into it, z: where they lie in `words`; w (a whole number): where the masks of cut-out pictures lie in `words`, 0: there are none
  skyMix: vec4f,       // the sky's two maps drawn last (sky_map): x share of the newer, y seconds from the older's moment to the one shown, z from it to the newer's, w km up at which the clouds are moved with the drift (0: not)
  skyLayer: vec4u,     // x the older map's layer, y the newer's, z where the means of pictures lie in `words` (counted in single numbers; 0: nowhere), w: 1 when `lampMap` is there
  full: vec4f,         // the finished picture's pixels across and down, and by how much of one of them this frame's drawing is shifted
  round: array<vec4f, 8>, // (the second one's w: how much of the open air's light there is in the air round the eye: in a tunnel next to none)
  bore: array<vec4f, 2>, // the tunnel near by: one end of its road and half its width (0: there is none), the other end colour of far air to the north, north-east, east ...: at sunset the west glows and the east is blue
}
@group(0) @binding(0) var<uniform> env: Env;
/** Whether a place is under the hill in a tunnel, where no daylight falls and lamps burn by day. */
fn in_tunnel(p: vec3f) -> bool {
  if (env.bore[0].w <= 0.0) { return false; } let a = env.bore[0].xyz; let d = env.bore[1].xyz - a; let l2 = dot(d.xz, d.xz); let t = dot(p.xz - a.xz, d.xz) / l2; if (t < 0.0 || t > 1.0) { return false; }
  let y = p.y - a.y - d.y * t; let o = p.xz - a.xz - d.xz * t; return y > -1.0 && y < 9.0 && dot(o, o) < env.bore[0].w * env.bore[0].w;
}
@group(0) @binding(1) var<storage, read> verts: array<vec4u>;
@group(0) @binding(2) var<storage, read> tris: array<vec4u>;
@group(0) @binding(3) var<storage, read> nodes: array<vec4u>;
@group(0) @binding(4) var<storage, read> btris: array<vec4u>;
@group(0) @binding(5) var<storage, read> words: array<vec4u>;
@group(1) @binding(0) var smp: sampler;
@group(1) @binding(1) var colour0: texture_2d_array<f32>;
@group(1) @binding(2) var colour1: texture_2d_array<f32>;
@group(1) @binding(3) var colour2: texture_2d_array<f32>;
@group(1) @binding(4) var colour3: texture_2d_array<f32>;
@group(1) @binding(5) var colour4: texture_2d_array<f32>;
@group(1) @binding(6) var colour5: texture_2d_array<f32>;
@group(1) @binding(7) var colour6: texture_2d_array<f32>;
@group(1) @binding(8) var plain0: texture_2d_array<f32>;
@group(1) @binding(9) var plain1: texture_2d_array<f32>;
@group(1) @binding(10) var plain2: texture_2d_array<f32>;
@group(1) @binding(11) var plain3: texture_2d_array<f32>;
@group(1) @binding(12) var plain4: texture_2d_array<f32>;
@group(1) @binding(13) var plain5: texture_2d_array<f32>;
@group(1) @binding(14) var plain6: texture_2d_array<f32>;
@group(1) @binding(15) var skyMap: texture_2d_array<f32>;        // three layers: the two drawn last and the next, drawn in tiles (renderer.ts skyTick)
@group(1) @binding(16) var skySmp: sampler;
@group(1) @binding(18) var lampMap: texture_2d<f32>;       // the light of street lamps too far off to be asked one by one (light.wgsl far_lamps)
@group(1) @binding(19) var gritMap: texture_2d_array<f32>; // painted by src/grit.ts: 0 the stones of asphalt, 4.1 m of them: lightness / 2 | slope along u and v | roughness / 2, all a half on the whole; 1 ivy, 2 dry grass, 2 m of each (undergrowth.wgsl)
@group(1) @binding(17) var noiseMap: texture_2d<f32>;       // 256 x 256 numbers by chance; g is r from 37, 17 further on

struct Material {
  id: u32, family: u32, flags: u32, color: u32, detail: u32, height: u32, emissive: u32, tex0: u32, rec0: u32,
  base: vec3f, rough: f32, metal: f32, bump: f32, when: vec2f, emit: vec3f, p: array<f32, 12>,
}
struct Hit {
  p: vec3f, ng: vec3f, ns: vec3f, t: vec3f, b: vec3f, uv: vec2f, ddx: vec2f, ddy: vec2f, px: f32,
  col: vec4f, x: u32, ix: u32, v: vec3f, mat: u32, front: bool,
  lift: f32,           // how far the rounded surface that the normals tell of stands above the flat triangle here, metres
}
struct Surface {
  base: vec3f, n: vec3f, rough: f32, metal: f32, f0: f32, coat: f32, through: vec3f, emit: vec3f,
  skin: f32,           // light goes in and comes out beside, redder: 0..1
  hair: vec3f,         // the way a hair runs, unit length; 0: no hair
  top: vec3f,          // normal of the lacquer or water on top where it is smoother than what lies under it; 0: the same
}

fn material(i: u32) -> Material {
  let a = env.at0.y + i * 8u; let w0 = words[a]; let w1 = words[a + 1u]; let w2 = bitcast<vec4f>(words[a + 2u]); let w3 = bitcast<vec4f>(words[a + 3u]); let w4 = bitcast<vec4f>(words[a + 4u]);
  var m: Material;
  m.id = i; m.family = w0.x; m.flags = w0.y; m.color = w0.z; m.detail = w0.w; m.height = w1.x; m.emissive = w1.y; m.tex0 = w1.z; m.rec0 = w1.w;
  m.base = w2.xyz; m.rough = w2.w; m.metal = w3.x; m.bump = w3.y; m.when = w3.zw; m.emit = w4.xyz;
  let p0 = bitcast<vec4f>(words[a + 5u]); let p1 = bitcast<vec4f>(words[a + 6u]); let p2 = bitcast<vec4f>(words[a + 7u]);
  m.p = array<f32, 12>(p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w);
  return m;
}
fn record(m: Material, i: u32) -> vec4u { return words[env.at0.z + m.rec0 + i]; }
fn texref(m: Material, n: u32) -> u32 { let i = m.tex0 + n; return words[env.at0.w + (i >> 2u)][i & 3u]; }

// Pictures lie in lists by size: 4096, 2048, 1024, 512, 256, and 128 twice (src/pictures.ts). While `telling`, every look at one notes in what size it would have been sharp.
var<private> telling: bool = false; var<private> told: array<vec2u, 8>; var<private> tolds: u32 = 0u;
fn tell(r: u32, dx: vec2f, dy: vec2f) {
  if (!telling || tolds >= 8u) { return; } let a = dot(dx, dx); let b = dot(dy, dy); let g = max(min(a, b), max(a, b) / 64.0);
  told[tolds] = vec2u((r >> 16u) * 2048u + (r & 0xffffu), u32(clamp(ceil(-0.5 * log2(max(g, 1e-12)) - 0.35), 0.0, 12.0)) + 1u); tolds++;
}
/** A picture that hasn't come yet: its mean, four bytes in `words` at the place the number names. Such looks are noted, too, behind those at pictures that are there. */
fn mean_of(r: u32) -> vec4f { let i = r & 0x7fffffffu; if (telling && tolds < 8u && env.skyLayer.z != 0u) { told[tolds] = vec2u(14352u + i - env.skyLayer.z, 1u); tolds++; } return unpack4x8unorm(words[i >> 2u][i & 3u]); }
fn tex_color(r: u32, uv: vec2f, dx: vec2f, dy: vec2f) -> vec4f {
  if (r >= 0x80000000u) { if (r == NONE) { return vec4f(1.0); } let q = mean_of(r); return vec4f(select(pow((q.rgb + 0.055) / 1.055, vec3f(2.4)), q.rgb / 12.92, q.rgb <= vec3f(0.04045)), q.a); }
  let l = r & 0xffffu; tell(r, dx, dy);
  switch (r >> 16u) {
    case 0u: { return textureSampleGrad(colour0, smp, uv, l, dx, dy); }
    case 1u: { return textureSampleGrad(colour1, smp, uv, l, dx, dy); }
    case 2u: { return textureSampleGrad(colour2, smp, uv, l, dx, dy); }
    case 3u: { return textureSampleGrad(colour3, smp, uv, l, dx, dy); }
    case 4u: { return textureSampleGrad(colour4, smp, uv, l, dx, dy); }
    case 5u: { return textureSampleGrad(colour5, smp, uv, l, dx, dy); }
    default: { return textureSampleGrad(colour6, smp, uv, l, dx, dy); }
  }
}
fn tex_detail(r: u32, uv: vec2f, dx: vec2f, dy: vec2f) -> vec4f {
  if (r >= 0x80000000u) { if (r == NONE) { return vec4f(0.5, 0.5, 1.0, 1.0); } return mean_of(r); }
  let l = r & 0xffffu; tell(r, dx, dy);
  switch (r >> 16u) {
    case 0u: { return textureSampleGrad(plain0, smp, uv, l, dx, dy); }
    case 1u: { return textureSampleGrad(plain1, smp, uv, l, dx, dy); }
    case 2u: { return textureSampleGrad(plain2, smp, uv, l, dx, dy); }
    case 3u: { return textureSampleGrad(plain3, smp, uv, l, dx, dy); }
    case 4u: { return textureSampleGrad(plain4, smp, uv, l, dx, dy); }
    case 5u: { return textureSampleGrad(plain5, smp, uv, l, dx, dy); }
    default: { return textureSampleGrad(plain6, smp, uv, l, dx, dy); }
  }
}
fn tex_part(m: Material, n: u32, uv: vec2f, dx: vec2f, dy: vec2f) -> vec4f { return tex_color(texref(m, n), uv, dx, dy); }
fn tex_part_detail(m: Material, n: u32, uv: vec2f, dx: vec2f, dy: vec2f) -> vec4f { return tex_detail(texref(m, n), uv, dx, dy); }
/** Only the opacity, for rays that ask in passing. `w`: width of the ray there in uv. */
/** Tufts of needles on a card with a sprig on it, two to three centimetres wide, 0..1, a half on the whole: where it is low one sees through, and what is there is light and dark in turn. The sprays of its picture are so
 *  dense that from some metres off each was one solid leaf, a hand or two wide. */
fn tufts(uv: vec2f) -> f32 { return noise2(uv * 92.0) * 0.62 + noise2(uv * 211.0 + 17.0) * 0.38; }
fn tex_alpha(r: u32, uv: vec2f, w: f32) -> f32 {
  if (r >= 0x80000000u) { if (r == NONE) { return 1.0; } return mean_of(r).a; }
  let l = r & 0xffffu; let c = r >> 16u; let lod = max(0.0, log2(max(w, 1e-9) * f32(4096u >> min(c, 5u))));
  switch (c) {
    case 0u: { return textureSampleLevel(plain0, smp, uv, l, lod).a; }
    case 1u: { return textureSampleLevel(plain1, smp, uv, l, lod).a; }
    case 2u: { return textureSampleLevel(plain2, smp, uv, l, lod).a; }
    case 3u: { return textureSampleLevel(plain3, smp, uv, l, lod).a; }
    case 4u: { return textureSampleLevel(plain4, smp, uv, l, lod).a; }
    case 5u: { return textureSampleLevel(plain5, smp, uv, l, lod).a; }
    default: { return textureSampleLevel(plain6, smp, uv, l, lod).a; }
  }
}
/** `nxy`: -1..1, along growing u and v */
fn normal_from(h: Hit, nxy: vec2f, strength: f32) -> vec3f {
  let q = nxy * strength; let z = sqrt(max(0.05, 1.0 - dot(q, q)));
  return normalize(h.t * q.x + h.b * q.y + h.ns * z);
}

fn hashu(x0: u32) -> u32 { var x = x0; x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u; return x; }
fn hash1(p: vec3f) -> f32 { let q = bitcast<vec3u>(vec3i(floor(p))); return f32(hashu(q.x ^ hashu(q.y ^ hashu(q.z ^ 0x9e3779b9u)))) * 2.3283064e-10; }
fn hash2(p: vec3f) -> vec2f { return vec2f(hash1(p), hash1(p + vec3f(57.0, 113.0, 7.0))); }
fn hash3(p: vec3f) -> vec3f { return vec3f(hash1(p), hash1(p + vec3f(57.0, 113.0, 7.0)), hash1(p + vec3f(17.0, 59.0, 83.0))); }
// Smooth noise 0..1, repeating after 256 cells: read from a picture, for worked out by hand it made the programs so long that a card took a minute and a half to compile them.
fn noise3(p: vec3f) -> f32 {
  let i = floor(p); let f = p - i; let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0); let q = i.xy + i.z * vec2f(37.0, 17.0);
  let t = textureSampleLevel(noiseMap, smp, (q - 256.0 * floor(q / 256.0) + u.xy + 0.5) / 256.0, 0.0).rg; return mix(t.x, t.y, u.z);
}
fn noise2(p: vec2f) -> f32 {
  let i = floor(p); let f = p - i; return textureSampleLevel(noiseMap, smp, (i - 256.0 * floor(i / 256.0) + f * f * (3.0 - 2.0 * f) + 0.5) / 256.0, 0.0).r;
}
fn fbm3(p0: vec3f) -> f32 { var p = p0; var a = 0.5; var s = 0.0; for (var i = 0; i < 5; i++) { s += a * noise3(p); p = p * 2.03 + vec3f(1.7, 9.2, 3.1); a *= 0.5; } return s; }

/** Is one of them no number, or endless? Asked of the bits, for a compiler may take `x != x` for never true. */
fn bad(v: vec3f) -> bool { return any((bitcast<vec3u>(v) & vec3u(0x7f800000u)) == vec3u(0x7f800000u)); }
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn to_linear(c: vec3f) -> vec3f { return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)); }
fn from_oct(w: u32) -> vec3f { let e = unpack2x16snorm(w); var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y)); let t = max(-n.z, 0.0); n.x += select(t, -t, n.x >= 0.0); n.y += select(t, -t, n.y >= 0.0); return normalize(n); }
fn basis(n: vec3f) -> mat3x3f { let s = select(-1.0, 1.0, n.z >= 0.0); let a = -1.0 / (s + n.z); let b = n.x * n.y * a; return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n); }

// the sky as a map: across by compass; up, the sky over the horizon in the upper 6/7 of the rows, by the height to the power 1/1.5 (rows thicker
// towards the horizon, where clouds lie flattened, and about as tall as a texel is wide at the top), the ground's side in the last 1/7 by the root
const SKY_UP = 0.857142857;
fn sky_uv(d: vec3f) -> vec2f { let e = asin(clamp(d.y, -1.0, 1.0)) / (0.5 * PI);
  return vec2f(atan2(d.x, d.z) / (2.0 * PI) + 0.5, select(SKY_UP * (1.0 - pow(max(e, 0.0), 0.6666667)), SKY_UP + (1.0 - SKY_UP) * sqrt(-e), e < 0.0)); }
// The clouds drift: the two maps drawn last hold two moments, and the sky shown lies between them. Each map is read where the clouds seen now
// were at its moment (moved with the drift at the height the clouds of this kind mostly have), so that the mix does not show the same cloud
// twice side by side, also in sharp reflections. The same wind as sky.wgsl's; its clouds move against it.
const SKY_WIND = vec2f(0.0064, -0.0018);
fn sky_map(d: vec3f) -> vec4f {
  var a = sky_uv(d); var b = a; let h = env.skyMix.w;
  if (h > 0.0 && d.y > 0.002) {
    let r = 6360.12; let R = 6360.0 + h; let t = -r * d.y + sqrt(max(0.0, r * r * (d.y * d.y - 1.0) + R * R));
    let p = d * t; let m = vec3f(-SKY_WIND.x, 0.0, -SKY_WIND.y); a = sky_uv(normalize(p - m * env.skyMix.y)); b = sky_uv(normalize(p + m * env.skyMix.z)); }
  return mix(textureSampleLevel(skyMap, skySmp, a, env.skyLayer.x, 0.0), textureSampleLevel(skyMap, skySmp, b, env.skyLayer.y, 0.0), env.skyMix.x); }
// the map's alpha is what the clouds let through; the stars are added per pixel behind them, as points of the right brightness
fn sky(d: vec3f) -> vec3f { let m = sky_map(d); return m.rgb + stars(d) * m.a; }
// the sky where the eye sees it directly (not for light that bounces: the moon's face would only give speckles there)
/** The colour that far things take on in this direction. */
fn air_of(d: vec3f) -> vec3f { let a = (atan2(d.x, d.z) / (2.0 * PI) + 1.0) * 8.0; let i = u32(floor(a)); let c = mix(env.round[i & 7u].rgb, env.round[(i + 1u) & 7u].rgb, fract(a)); return vec3f(c.r, min(c.g, 0.5 * (c.r + c.b)), c.b); }      // between the warm side and the blue one the mean is greenish, which no haze is
fn sky_seen(d: vec3f) -> vec3f { let m = sky_map(d); return m.rgb + (stars(d) + moon_face(d)) * m.a; }

// ---------------------------------------------------------------- the night sky (sky.wgsl draws the moon's light in the air and on the clouds)
// Stars: one place in each cell of a cube round the sky, about 6000 down to magnitude 6 (N(<m) ~ 10^(0.45 m)), each a point of light of
// 2.54e-6 * 10^(-0.4 m) lux (Allen, "Astrophysical quantities") spread over about one pixel; they turn about the pole, 37.8 degrees up in the north.
fn star_hash(c: vec3i) -> u32 { var x = (bitcast<u32>(c.x) * 0x8da6b343u) ^ (bitcast<u32>(c.y) * 0xd8163841u) ^ (bitcast<u32>(c.z) * 0xcb1ab31fu); x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u; return x; }
fn star_01(x: u32) -> f32 { return f32(x) * 2.3283064e-10; }
fn stars(d: vec3f) -> vec3f {
  if (env.night < 0.5 || d.y < -0.01) { return vec3f(0.0); }
  let lat = 0.6597; let ax = vec3f(0.0, sin(lat), cos(lat)); let th = (env.hour / 24.0) * 2.0 * PI * 1.0027;   // the sky turns once a sidereal day
  let q = d * cos(th) + cross(ax, d) * sin(th) + ax * dot(ax, d) * (1.0 - cos(th));
  let a = abs(q); var f = 0; var uv = vec2f(0.0); var m = a.x;
  if (a.x >= a.y && a.x >= a.z) { f = select(1, 0, q.x > 0.0); uv = q.yz / a.x; } else if (a.y >= a.z) { f = select(3, 2, q.y > 0.0); uv = q.xz / a.y; m = a.y; } else { f = select(5, 4, q.z > 0.0); uv = q.xy / a.z; m = a.z; }
  let N = 160.0; let cell = floor((uv * 0.5 + 0.5) * N); let h = star_hash(vec3i(vec2i(cell), f)); let u = star_01(h);
  if (u > 0.04) { return vec3f(0.0); }
  let mag = max(6.0 + log(u / 0.04) / (0.45 * log(10.0)), -1.5);
  let c = (cell + 0.15 + 0.7 * vec2f(star_01(star_hash(vec3i(vec2i(cell), f + 6))), star_01(star_hash(vec3i(vec2i(cell), f + 12))))) / N * 2.0 - 1.0;
  var p = vec3f(0.0); if (f < 2) { p = vec3f(select(-1.0, 1.0, f == 0), c.x, c.y); } else if (f < 4) { p = vec3f(c.x, select(-1.0, 1.0, f == 2), c.y); } else { p = vec3f(c.x, c.y, select(-1.0, 1.0, f == 4)); }
  let r = length(cross(normalize(p), q));                                    // angle to the star, radians
  let sg = max(env.up.w * 0.6, 1.5e-4); let air = exp(-0.28 / max(d.y, 0.035));   // about a pixel wide; dimmer low down, through more air
  let tw = 1.0 + 0.35 * sin(env.time * (9.0 + 7.0 * u * 25.0) + u * 400.0) * (1.0 - smoothstep(0.05, 0.4, d.y));   // twinkling near the horizon
  let lux = 2.54e-6 * pow(10.0, -0.4 * mag) * air * tw * (env.night - 0.5) * 2.0;
  let col = mix(vec3f(0.78, 0.88, 1.18), vec3f(1.15, 0.92, 0.7), star_01(star_hash(vec3i(vec2i(cell), f + 18))));
  return col * lux / (2.0 * PI * sg * sg) * exp(-0.5 * r * r / (sg * sg));
}
// The moon: as engine/src/sun.ts places it (moonAt), a disc of 0.26 degrees radius lit from the sun's side (Lommel-Seeliger), with darker seas.
const MOON_AGE = 10.5;
fn sun_at_hour(hour: f32, day: f32) -> vec3f {
  let lat = 37.8 * PI / 180.0; let dec = -23.44 * PI / 180.0 * cos(2.0 * PI * (day + 10.0) / 365.0); let w = (hour - 13.15) / 24.0 * 2.0 * PI;
  return normalize(vec3f(-cos(dec) * sin(w), sin(lat) * sin(dec) + cos(lat) * cos(dec) * cos(w), cos(lat) * sin(dec) - sin(lat) * cos(dec) * cos(w)));
}
fn moon_face(d: vec3f) -> vec3f {
  let E = 2.0 * PI * MOON_AGE / 29.53; let md = sun_at_hour(env.hour - E / (2.0 * PI) * 24.0, 262.0 + E / (2.0 * PI) * 365.25);
  let R = 0.00454; let c = dot(d, md); if (c < cos(R * 1.5) || md.y < -0.02) { return vec3f(0.0); }
  let u = (d - md * c) / R; let u2 = dot(u, u); let edge = 1.0 - smoothstep(1.0 - env.up.w / R, 1.0 + env.up.w / R, sqrt(u2));
  if (edge <= 0.0) { return vec3f(0.0); }
  let n = u - md * sqrt(max(1.0 - u2, 0.0)); let mu0 = max(dot(n, env.sun.xyz), 0.0); let mu = max(dot(n, -md), 0.05);
  let sea = 0.75 + 0.25 * smoothstep(-0.3, 0.4, sin(n.x * 5.0 + 1.3) * cos(n.y * 4.0 - 0.7) + 0.5 * sin(n.z * 7.0 + n.x * 3.0));   // the darker seas
  let air = exp(-0.12 / max(d.y, 0.03) * vec3f(0.6, 0.85, 1.5));            // yellower low down
  return (vec3f(5200.0) * mu0 / (mu0 + mu) * sea + vec3f(0.4)) * air * edge;   // about 2500 cd/m2 across a full moon; earthshine on the dark part
}

/** What the air between here and there sends to the eye from the lamps around: every lamp has its glow, without a ray (nobody asks what stands between). */
fn glow_of_air(o: vec3f, d: vec3f, t: f32) -> vec3f {
  var L = vec3f(0.0); let n = u32(env.mist.y); let at = u32(env.mist.z);
  for (var i = 0u; i < n; i++) {
    let a = bitcast<vec4f>(words[at + i * 2u]); let c = bitcast<vec4f>(words[at + i * 2u + 1u]); let v = a.xyz - o; let b = dot(v, d); let h = sqrt(max(dot(v, v) - b * b, 0.0) + 0.02); var s = (atan((t - b) / h) + atan(b / h)) / h;
    if (c.w > 0.0) { s *= mix(0.12, 1.0, smoothstep(-0.2, 1.2, (a.y - (o.y + d.y * clamp(b, 0.0, t))) / h + 0.4)); }            // a lamp that shines down lights the air under it
    L += c.rgb * s;
  }
  return L * env.mist.x * 0.0796;
}
// --- chance: Sobol points, shuffled and scrambled per pixel (Burley 2020), two numbers at a time
var<private> seed: u32; var<private> dim_: u32; var<private> sample_: u32;
fn owen(x0: u32, s: u32) -> u32 { var x = reverseBits(x0); x += s; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u; return reverseBits(x); }
fn sobol1(i0: u32) -> u32 { var r = 0u; var v = 0x80000000u; var i = i0; while (i != 0u) { if ((i & 1u) != 0u) { r ^= v; } i >>= 1u; v ^= v >> 1u; } return r; }
fn rnd2() -> vec2f {
  dim_ += 1u; let s = hashu(seed ^ (dim_ * 0x9e3779b9u)); let i = owen(sample_, s);
  let a = owen(reverseBits(i), hashu(s ^ 0x5bd1e995u)); let b = owen(sobol1(i), hashu(s ^ 0x1b873593u));
  return vec2f(f32(a >> 8u), f32(b >> 8u)) * 5.9604645e-8;
}
fn rnd1() -> f32 { return rnd2().x; }

/** Does a thing that burns at certain hours burn now? */
fn burns(m: Material, x: u32) -> bool {
  var a = m.when; if ((m.flags & TIMED) != 0u) { a = vec2f(f32(x & 0xffffu), f32(x >> 16u)) * 0.01; }
  if (a.x < 0.0) { return env.night > 0.35; } if (a.x == a.y) { return true; }
  if (a.x < a.y) { return env.hour >= a.x && env.hour < a.y; } return env.hour >= a.x || env.hour < a.y;
}
fn surface_of(base: vec3f, n: vec3f, rough: f32) -> Surface { return Surface(base, n, rough, 0.0, 0.04, 0.0, vec3f(0.0), vec3f(0.0), 0.0, vec3f(0.0), vec3f(0.0)); }
fn top_of(s: Surface) -> vec3f { return select(s.n, s.top, dot(s.top, s.top) > 0.5); }
fn default_surface(h: Hit) -> Surface { return surface_of(vec3f(0.5), h.ns, 0.8); }
/** Bark: a trunk is ten and more pictures high, and one sees each knot of it come again and again, and a seam where one ends. So it is woven from two looks at the picture, the second mirrored, stretched and
 *  shifted (its way round the trunk still closes), the one or the other by a noise over the trunk, never where it ends. */
fn surface_bark(h: Hit, m: Material) -> Surface {
  var s = default_surface(h); let u1 = h.uv; let u2 = vec2f(0.5 - h.uv.x, h.uv.y * 0.71 + 0.37); let turn = vec2f(-1.0, 0.71); let q = vec2f(h.p.y, h.p.x + h.p.z);
  let e = vec2f(abs(fract(u1.y + 0.5) - 0.5), abs(fract(u2.y + 0.5) - 0.5)); let a = smoothstep(0.38, 0.62, noise2(q * vec2f(1.7, 2.6)) * 0.7 + noise2(q * vec2f(6.1, 9.0) + 7.3) * 0.3); let k = vec2f(a, 1.0 - a) * smoothstep(vec2f(0.0), vec2f(0.12), e) + 1e-4; let w = k.x / (k.x + k.y);
  let c = mix(tex_color(m.color, u2, h.ddx * turn, h.ddy * turn).rgb, tex_color(m.color, u1, h.ddx, h.ddy).rgb, w); let d1 = tex_detail(m.detail, u1, h.ddx, h.ddy); var d2 = tex_detail(m.detail, u2, h.ddx * turn, h.ddy * turn); d2.x = 1.0 - d2.x; let d = mix(d2, d1, w);
  s.base = c * m.base * h.col.rgb * (0.78 + 0.44 * noise2(q * vec2f(0.45, 0.8) + 31.7)); s.n = normal_from(h, d.xy * 2.0 - 1.0, m.bump * 0.75); s.rough = clamp(d.z * m.rough, 0.02, 1.0); return s;
}
fn surface_pbr(h: Hit, m: Material) -> Surface {
  if ((m.flags & BARK) != 0u) { return surface_bark(h, m); }
  var s = default_surface(h);
  s.base = tex_color(m.color, h.uv, h.ddx, h.ddy).rgb * m.base * h.col.rgb;
  let d = tex_detail(m.detail, h.uv, h.ddx, h.ddy);
  if (m.detail != NONE) { s.n = normal_from(h, d.xy * 2.0 - 1.0, m.bump); }
  s.rough = clamp(d.z * m.rough, 0.02, 1.0); s.metal = d.w * m.metal;
  s.emit = m.emit * select(vec3f(1.0), tex_color(m.emissive, h.uv, h.ddx, h.ddy).rgb, m.emissive != NONE);
  if ((m.flags & THIN) != 0u) {
    s.through = s.base * m.p[0];
    // blades of grass and the like have no pictures; some of each mirror the sky, but as a lawn they don't glitter white against the sun
    if (m.color == NONE && m.detail == NONE) { s.f0 = 0.012; s.rough = max(s.rough, 0.8); }
  }
  if ((m.flags & GLASS) != 0u) { s.through = m.base; }
  s.coat = m.p[1];
  return s;
}
