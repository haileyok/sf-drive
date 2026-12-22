// Draws the sky into a map: clear air after Hillaire 2020 (tables from src/core/atmosphere.ts), clouds by marching, stars, the glow of the town.
struct Sky { sun: vec4f, moon: vec4f, cloud: vec4f, night: vec4f }      // cloud: cover, height km, thickness km, seed; night: rgb of the town's glow, w: stars
@group(0) @binding(0) var<uniform> S: Sky;
@group(0) @binding(1) var<storage, read> tables: array<vec4f>;          // 256x64 transmittance, then 32x32 multiple scattering
@group(0) @binding(2) var out_: texture_storage_2d<rgba16float, write>;
const PI = 3.14159265359; const RB = 6360.0; const RT = 6460.0; const HH = 1132.254388;
const E0 = 128000.0;                                                     // lux outside the air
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
fn hg(c: f32, g: f32) -> f32 { return (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * c, 1.5)); }
fn hu(x0: u32) -> u32 { var x = x0; x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u; return x; }
fn h3(p: vec3f) -> f32 { let q = bitcast<vec3u>(vec3i(floor(p))); return f32(hu(q.x ^ hu(q.y ^ hu(q.z ^ 0x9e3779b9u)))) * 2.3283064e-10; }
fn n3(p: vec3f) -> f32 { let i = floor(p); let f = p - i; let u = f * f * (3.0 - 2.0 * f); let e = vec2f(0.0, 1.0);
  return mix(mix(mix(h3(i), h3(i + e.yxx), u.x), mix(h3(i + e.xyx), h3(i + e.yyx), u.x), u.y), mix(mix(h3(i + e.xxy), h3(i + e.yxy), u.x), mix(h3(i + e.xyy), h3(i + e.yyy), u.x), u.y), u.z); }
fn fbm(p0: vec3f, n: i32) -> f32 { var p = p0; var a = 0.5; var s = 0.0; var t = 0.0; for (var i = 0; i < n; i++) { s += a * n3(p); t += a; p = p * 2.07 + vec3f(3.1, 1.7, 5.3); a *= 0.52; } return s / t; }
fn cells(p: vec3f) -> f32 { let i = floor(p); let f = p - i; var d = 1.0; for (var x = -1; x < 2; x++) { for (var y = -1; y < 2; y++) { for (var z = -1; z < 2; z++) { let g = vec3f(f32(x), f32(y), f32(z)); let q = g + vec3f(h3(i + g), h3(i + g + vec3f(31.0, 7.0, 3.0)), h3(i + g + vec3f(5.0, 41.0, 19.0))) - f; d = min(d, dot(q, q)); } } } return 1.0 - sqrt(d); }
fn cloud_at(p: vec3f, fine: bool) -> f32 {                               // km; density 0..1
  let h = (p.y - S.cloud.y) / S.cloud.z; if (h < 0.0 || h > 1.0) { return 0.0; }
  let q = vec3f(p.x, 0.0, p.z) * 0.16 + S.cloud.w; let where_ = fbm(q + vec3f(0.0, 0.3, 0.0), 4);
  let cover = smoothstep(1.0 - S.cloud.x - 0.12, 1.0 - S.cloud.x + 0.16, where_); if (cover <= 0.0) { return 0.0; }
  let shape = smoothstep(0.0, 0.12, h) * smoothstep(1.0, 0.35, h);
  var d = cover * shape - (1.0 - (cells(p * 0.9 + S.cloud.w) * 0.65 + fbm(p * 1.3, 3) * 0.5)) * 0.75; if (d <= 0.0) { return 0.0; }
  if (fine) { d -= (1.0 - (cells(p * 3.7) * 0.6 + cells(p * 8.3) * 0.4)) * 0.28 * (1.0 - d); }
  return clamp(d * 2.2, 0.0, 1.0);
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let size = vec2f(textureDimensions(out_)); let uv = (vec2f(g.xy) + 0.5) / size; let e = 0.5 - uv.y; let el = sign(e) * 4.0 * e * e * 0.5 * PI; let az = (uv.x - 0.5) * 2.0 * PI;
  let d = vec3f(sin(az) * cos(el), sin(el), cos(az) * cos(el));
  let r = RB + 0.12; let mu = max(d.y, 0.002); let far = -r * mu + sqrt(max(0.0, r * r * (mu * mu - 1.0) + RT * RT)); let sun = S.sun.xyz;
  let c = dot(d, sun); let pr = 0.0596831 * (1.0 + c * c); let gg = 0.78; let pm = 0.1193662 * ((1.0 - gg * gg) * (1.0 + c * c)) / ((2.0 + gg * gg) * pow(1.0 + gg * gg - 2.0 * gg * c, 1.5));
  // clouds first: how much of the far sky they leave, and their own light
  var cl = vec3f(0.0); var ct = 1.0; var cd = 0.0;
  if (S.cloud.x > 0.0 && d.y > 0.015) {
    let R2 = RB + 0.12; let reach = (sqrt(R2 * R2 * d.y * d.y + 2.0 * R2 * S.cloud.y) - R2 * d.y); let reach2 = (sqrt(R2 * R2 * d.y * d.y + 2.0 * R2 * (S.cloud.y + S.cloud.z)) - R2 * d.y);
    let N = 72; let dt = min(reach2 - reach, 14.0) / f32(N); let j = h3(vec3f(vec2f(g.xy), 3.0));
    let up = many(S.cloud.y, sun.y) * E0 * 4.0 * PI * 0.0; let muS = sun.y; let st = sun_through(RB + S.cloud.y, muS) * E0;
    let amb = (many(S.cloud.y, muS) * 1.0 + vec3f(0.0)) * E0; let blend = 0.6; _ = up;
    var w = 0.0;
    for (var i = 0; i < N; i++) {
      let t = reach + dt * (f32(i) + j); let pc = vec3f(d.x * t, 0.12 + d.y * t + (t * t * (1.0 - d.y * d.y)) / (2.0 * RB), d.z * t); let den = cloud_at(pc, true); if (den <= 0.0) { continue; }
      var od = 0.0; for (var k = 0; k < 6; k++) { let s = 0.05 * pow(1.9, f32(k)); od += cloud_at(pc + sun * s, k < 2) * s * 0.9; }
      let ext = den * 26.0; let hh = (pc.y - S.cloud.y) / S.cloud.z; let O = od * 26.0;
      // light that has been turned often goes further and has no direction (Wrenninge's octaves)
      let phase = exp(-O) * mix(hg(c, 0.82), hg(c, -0.2), 0.3) + 0.55 * exp(-O * 0.32) * mix(hg(c, 0.45), hg(c, -0.1), 0.4) + 0.32 * exp(-O * 0.09) * 0.0796;
      let S1 = st * phase * 1.05 + (amb * (0.55 + 0.45 * hh) * 1.35 + S.night.rgb * 1.6 * (1.0 - hh)); let a = exp(-ext * dt); cl += ct * S1 * (1.0 - a); w += ct * (1.0 - a); cd += ct * (1.0 - a) * t; ct *= a; if (ct < 0.01) { break; }
    }
    cd = cd / max(w, 1e-4); _ = blend;
  }
  var T = vec3f(1.0); var L = vec3f(0.0); var prev = 0.0; var Lc = vec3f(0.0); var Tc = vec3f(1.0); var passedCloud = ct > 0.995; 
  for (var i = 0; i < 40; i++) {
    let f = f32(i + 1) / 40.0; let t1 = far * f * f; let dt = t1 - prev; let t = 0.5 * (t1 + prev); prev = t1;
    if (!passedCloud && t > cd) { passedCloud = true; Lc = L; Tc = T; }
    let p = vec3f(d.x * t, r + mu * t, d.z * t); let rr = length(p); let ms = dot(p, sun) / rr; let a = air(rr - RB);
    let src = sun_through(rr, ms) * (a.ray * pr + a.mie * pm) + many(rr - RB, ms) * (a.ray + a.mie); let s = exp(-a.ext * dt); L += T * src * (1.0 - s) / a.ext; T *= s;
  }
  // the town lights the lower air from below
  let glow = S.night.rgb * (0.25 + 1.6 * exp(-max(d.y, 0.0) * 5.0));
  var star = 0.0; if (S.night.w > 0.0) { let q = floor(d * 420.0); let k = h3(q); if (k > 0.9985) { let c2 = (q + 0.5) / 420.0; star = S.night.w * pow((k - 0.9985) / 0.0015, 6.0) * smoothstep(0.0022, 0.0, length(d - normalize(c2))) * 0.35; } }
  var clear = L * E0 + star * T;
  if (ct < 0.995) { clear = Lc * E0 + Tc * cl + ct * (clear - Lc * E0); }
  clear += glow;
  if (d.y < 0.0) { clear = mix(clear, clear * 0.55, smoothstep(0.0, -0.06, d.y)); }         // land and water under the horizon
  textureStore(out_, g.xy, vec4f(min(clear, vec3f(60000.0)), ct));
}
