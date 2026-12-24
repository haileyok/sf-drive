// The live picture, second half: remembers what the last frames found (settle), smooths what is still rough (smooth.wgsl), puts light and colour together (compose), and gathers the shifted small pictures into a big sharp one (gather).
struct Env {
  eye: vec4f, right: vec4f, up: vec4f, ahead: vec4f, sun: vec4f, sunLight: vec4f, size: vec4u, at0: vec4u, at1: vec4u, trees: vec4u, hour: f32, night: f32, wet: f32, time: f32, haze: vec4f, clamp_: f32, bounces: f32, mode: f32, frame: f32,
  wasEye: vec4f, wasRight: vec4f, wasUp: vec4f, wasAhead: vec4f, shift: vec4f, live: vec4f, more: vec4f, start: u32, moving: u32, lampsMoving: u32, firstLamp: u32, mist: vec4f, skyMix: vec4f, skyLayer: vec4u, full: vec4f,
}
struct Step { step_: u32, w: u32, h: u32, last: u32 }
@group(0) @binding(0) var<uniform> env: Env;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> seen: array<vec4u>;
@group(0) @binding(3) var<storage, read> seenWas: array<vec4u>;
// settle: `a` is `noisy` of live.wgsl; `was` and `o` keep five places a pixel: matt light's vectors for red, green and blue, with how much light in all and the share of the sun | mirrored
// light, share of rays that met something that moves | mean and mean square of brightness, frames, sun's
@group(0) @binding(4) var<storage, read> a: array<vec4f>;
@group(0) @binding(5) var<storage, read> was: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> o: array<vec4f>;
@group(0) @binding(7) var from_: texture_2d<f32>;
@group(0) @binding(8) var old: texture_2d<f32>;
@group(0) @binding(9) var to: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var smp: sampler;
@group(0) @binding(12) var<storage, read> back: array<vec4f>;              // for each moving thing: from where a point is to where it was
const PI = 3.14159265359;
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn from_oct(w: u32) -> vec3f { let e = unpack2x16snorm(w); var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y)); let t = max(-n.z, 0.0); n.x += select(t, -t, n.x >= 0.0); n.y += select(t, -t, n.y >= 0.0); return normalize(n); }
/** Where a traced pixel looks, -1..1: the middle of the drawn pixel it lies in, so that both see the same. */
fn looks(px: vec2f) -> vec2f { let u = (px + 0.5 + env.shift.xy) / vec2f(env.size.xy); if (env.full.x < 1.0) { return u * 2.0 - 1.0; } return (floor(u * env.full.xy - env.full.zw) + 0.5 + env.full.zw) / env.full.xy * 2.0 - 1.0; }
fn ray(px: vec2f) -> vec3f { let q = looks(px); return normalize(env.ahead.xyz + env.right.xyz * q.x - env.up.xyz * q.y); }
/** Where a point of moving thing `id` (1..; 0: nothing moves) was one frame ago. */
fn moved_back(p: vec3f, id: u32) -> vec3f { if (id == 0u) { return p; } let k = (id - 1u) * 3u; let q = vec4f(p, 1.0); return vec3f(dot(back[k], q), dot(back[k + 1u], q), dot(back[k + 2u], q)); }
/** Where this place stood in the last picture, in its pixels; z: its distance then. */
fn before(p: vec3f, far: bool) -> vec3f { let v = select(p - env.wasEye.xyz, p, far); let z = dot(v, env.wasAhead.xyz); if (z <= 1e-3) { return vec3f(-1e6); } let R = env.wasRight.xyz; let U = env.wasUp.xyz; let x = dot(v, R) / dot(R, R) / z; let y = -dot(v, U) / dot(U, U) / z; return vec3f((vec2f(x, y) * 0.5 + 0.5) * vec2f(env.size.xy), length(v)); }

@compute @workgroup_size(8, 8) fn settle(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let i = (g.y * n.x + g.x) * 3u; let i5 = (g.y * n.x + g.x) * 5u; let nv = n.x * n.y * 8u; let s = seen[i]; let t = bitcast<f32>(s.x); var V0 = a[nv + i]; var V1 = a[nv + i + 1u]; var V2 = a[nv + i + 2u]; var M = a[i + 1u];
  if (t > 9e5) { for (var k = 0u; k < 5u; k++) { o[i5 + k] = vec4f(0.0); } return; }
  // sparks: nothing may outshine all its neighbours by far
  var hiD = 0.0; var hiM = 0.0; var like = 0.0; for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { if (x == 0 && y == 0) { continue; } let q = vec2u(clamp(vec2i(g.xy) + vec2i(x, y), vec2i(0), vec2i(n) - 1)); let k = (q.y * n.x + q.x) * 3u; let tk = bitcast<f32>(seen[k].x); if (abs(tk - t) > 0.03 * t || dot(from_oct(seen[k].z), from_oct(s.z)) < 0.7) { continue; } like += 1.0; hiD = max(hiD, a[nv + k].w); hiM = max(hiM, lum(a[k + 1u].rgb)); } }
  // where every pixel sends a ray of its own (grass, leaves, what has just come into sight), one that finds the sky among neighbours that don't is no spark: held to theirs, a lawn lost half its light
  if (unpack4x8unorm(seen[i + 1u].y).w > 0.0) { hiD *= 5.0; } else if ((seen[i + 1u].z & 0xc0u) != 0u) { hiD *= 1.5; }
  if (like < 3.0) { hiD = 1e9; hiM = 1e9; }                             // a lit window far away has no neighbours of its kind: nothing to measure it by
  let ng = from_oct(s.z); let hair = seen[i + 1u].z & 2u; let id = seen[i + 1u].w; let p = moved_back(env.eye.xyz + ray(vec2f(g.xy)) * t, id); let b = before(p, false); let c = b.xy - 0.5 - env.shift.zw; let c0 = floor(c); let f = c - c0; let rough = unpack4x8unorm(s.w).w;
  var h0 = vec4f(0.0); var h1 = vec4f(0.0); var h2 = vec4f(0.0); var hm = vec4f(0.0); var hx = vec4f(0.0); var w = 0.0;
  if (env.live.y < 0.5) { for (var k = 0; k < 4; k++) {
    let q = vec2i(c0) + vec2i(k & 1, k >> 1); if (any(q < vec2i(0)) || any(q >= vec2i(n))) { continue; } let j = (u32(q.y) * n.x + u32(q.x)) * 3u; let j5 = (u32(q.y) * n.x + u32(q.x)) * 5u; let z = seenWas[j]; let tz = bitcast<f32>(z.x);
    if (seenWas[j + 1u].w != id || (seenWas[j + 1u].z & 2u) != hair || abs(tz - b.z) > 0.04 * b.z + 0.02 || dot(from_oct(z.z), ng) < select(0.8, 0.2, id != 0u)) { continue; } let k2 = select(1.0 - f.x, f.x, (k & 1) == 1) * select(1.0 - f.y, f.y, k > 1); h0 += was[j5] * k2; h1 += was[j5 + 1u] * k2; h2 += was[j5 + 2u] * k2; hm += was[j5 + 3u] * k2; hx += was[j5 + 4u] * k2; w += k2;
  } }
  // a rare bright find is real light when it keeps coming: the more this place remembers, the more of it is believed
  if (w > 0.02 && hx.z / w > 3.0) { hiD = max(hiD, h0.w / w * 12.0); hiM = max(hiM, lum(hm.rgb) / w * 12.0); }
  // And a matt find that lies far outside of what this place has met so far is luck: one ray lights sixteen pixels, and a red lamp found once in a thousand looks stood as a red blot on a face for a second. What comes
  // again and again widens its own limit: only light met less than about once in forty looks is held back at first (a limit by the mean alone took a third of the light from shady places).
  // A place without memory takes the measure from four places six pixels off, whose light other rays have found. (Not a blade of grass or a leaf: another one stands there in every picture, and most of theirs see no sky.)
  if ((w <= 0.02 || hx.z / w < 4.0) && unpack4x8unorm(seen[i + 1u].y).w <= 0.0) { var ring = 0.0; var some = 0.0; for (var k = 0; k < 4; k++) { let q = vec2u(clamp(vec2i(g.xy) + select(vec2i(0, select(-6, 6, k == 0)), vec2i(select(-6, 6, k == 2), 0), k > 1), vec2i(0), vec2i(n) - 1)); let k3 = (q.y * n.x + q.x) * 3u; if (abs(bitcast<f32>(seen[k3].x) - t) > 0.05 * t) { continue; } ring = max(ring, a[nv + k3].w); some += 1.0; } if (some > 1.0) { hiD = min(hiD, ring * 3.0 + 1e-6); } }
  if (w > 0.02 && hx.z / w > 6.0) { let m = hx.x / w; hiD = min(hiD, m * 1.5 + 5.0 * sqrt(max(0.0, hx.y / w - m * m))); }
  { let k = min(1.0, (hiD + 1e-6) / max(V0.w, 1e-9)); V0 *= k; V1 = vec4f(V1.xyz * k, V1.w); V2 *= k; } M = vec4f(M.rgb * min(1.0, (hiM + 1e-6) / max(lum(M.rgb), 1e-9)), M.w);
  // sixteen pixels share a ray, so a lucky mirrored find has neighbours as bright as itself: it is measured by those six pixels away, and by what this place remembers
  if (lum(M.rgb) > 0.0) { var ring = 0.0; let odd = i32(env.frame) & 1; for (var k = 0; k < 4; k++) { let e = select(-6, 6, (k & 1) == 1); let o6 = select(select(vec2i(0, e), vec2i(e, 0), k > 1), vec2i(e, select(-6, 6, k > 1)), odd == 1); let q = vec2u(clamp(vec2i(g.xy) + o6, vec2i(0), vec2i(n) - 1)); ring = max(ring, lum(a[(q.y * n.x + q.x) * 3u + 1u].rgb)); }
    let most = max(ring * 4.0, select(0.0, lum(hm.rgb) / max(w, 1e-6) * 10.0, w > 0.02)); if (most > 0.0) { M = vec4f(M.rgb * min(1.0, most / lum(M.rgb)), M.w); } }
  let l1 = V0.w; let sun = V1.w; var len = 1.0;
  if (w > 0.02) { h0 /= w; h1 /= w; h2 /= w; hm /= w; hx /= w; len = min(hx.z + 1.0, env.live.x); } else { h0 = V0; h1 = V1; h2 = V2; hm = M; hx = vec4f(l1, l1 * l1, 1.0, sun); }
  // has the light itself changed? What the neighbourhood finds now against what the same neighbourhood remembers; if they differ by more than chance, forget faster (head lamps, shadows
  // of cars). Neighbours share their rays (share in live.wgsl), so 25 of them are no more than about five finds. A new place has only its neighbours to tell how rough the picture is.
  let there = vec2i(floor(b.xy - env.shift.zw)) - vec2i(g.xy); let young = len < 6.0; var stir = 0.0; var sum = 0.0; var sq = 0.0; var past_ = 0.0; var pn = 0.0; var cn = 0.0; var vs = 0.0; var vq = 0.0;
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let q = vec2i(g.xy) + vec2i(x, y); if (any(q < vec2i(0)) || any(q >= vec2i(n))) { continue; } let k = (u32(q.y) * n.x + u32(q.x)) * 3u; let z = seen[k]; if (abs(bitcast<f32>(z.x) - t) > 0.03 * t || dot(from_oct(z.z), ng) < 0.9 || seen[k + 1u].w != id || (seen[k + 1u].z & 2u) != hair) { continue; }
    let l = min(a[nv + k].w, hiD * 4.0 + 1e-6); let su = a[nv + k + 1u].w; sum += l; sq += l * l; cn += 1.0; vs += su; vq += su * su; stir += a[k + 1u].w; if (young) { continue; } let qw = q + there; if (any(qw < vec2i(0)) || any(qw >= vec2i(n))) { continue; } let kw = u32(qw.y) * n.x + u32(qw.x); if (was[kw * 5u + 4u].z > 3.0 && seenWas[kw * 3u + 1u].w == id) { past_ += was[kw * 5u].w; pn += 1.0; }
  } }
  let mean = sum / max(cn, 1.0); let vary = max(0.0, sq / max(cn, 1.0) - mean * mean);
  if (len > 6.0 && cn > 8.0 && pn > 8.0) { let h = past_ / pn; let off = abs(mean - h); len = mix(len, 2.0, smoothstep(3.0, 6.0, off / (sqrt(vary / cn) * select(2.8, 1.2, rough < 0.3) + 0.03 * h + 1e-6))); }
  // whether the sun reaches this place: what is remembered must fit what is found all round, or the shadows of those who walk are wiped away
  if (cn > 5.0) { let m = vs / cn; let e = sqrt(max(0.0, vq / cn - m * m)); h1.w = clamp(h1.w, m - e, m + e); }
  // light that comes from things that move, or is taken away by them, is remembered for a shorter time (M.w: the share of rays that met such things)
  M.w = mix(hm.w, min(1.0, stir / max(cn, 1.0)), 0.25); len = min(len, mix(env.live.x, 5.0, clamp(M.w * 3.0, 0.0, 1.0) * select(0.6, 1.0, id == 0u)));
  // mirrored light moves with the eye, so it may remember less the smoother the surface and the faster the eye
  let moved = length(env.eye.xyz - env.wasEye.xyz) / max(t, 0.5); let ls = min(len, mix(4.0, env.live.x, clamp(rough * 1.6 - 0.1 + select(0.6, 0.0, moved > 1e-5), 0.0, 1.0)));
  let kd = max(1.0 / len, 1.0 / env.live.x); let ks = 1.0 / max(1.0, ls); let kv = max(1.0 / len, 0.12);
  o[i5] = mix(h0, V0, kd); o[i5 + 1u] = vec4f(mix(h1.xyz, V1.xyz, kd), mix(h1.w, sun, kv)); o[i5 + 2u] = mix(h2, V2, kd); o[i5 + 3u] = vec4f(mix(hm.rgb, M.rgb, ks), M.w); var m1 = mix(hx.x, l1, kd); var m2 = mix(hx.y, l1 * l1, kd); if (young && cn > 3.0) { m1 = mean; m2 = mean * mean + vary; }
  o[i5 + 4u] = vec4f(m1, m2, len, mix(hx.w, sun * sun, kv));
}

fn env_ab(rough: f32, nv: f32) -> vec2f { let r = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04); let q = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y; return vec2f(-1.04, 1.04) * q + r.zw; }
@compute @workgroup_size(8, 8) fn compose(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let i = (g.y * n.x + g.x) * 3u; let s = seen[i]; let t = bitcast<f32>(s.x); let add = bitcast<vec4f>(seen[i + 2u]); if (t > 9e5) { textureStore(to, g.xy, vec4f(add.rgb, 1e6)); return; }
  let s1 = seen[i + 1u]; let b = unpack4x8unorm(s.w); let base = b.rgb * b.rgb; let q = unpack4x8unorm(s1.x); let f0 = q.rgb * q.rgb; let tt = unpack4x8unorm(s1.y); let T = tt.rgb * tt.rgb; let nn = from_oct(s.y); let v = -ray(vec2f(g.xy)); let nv = max(dot(nn, v), 1e-3); let L = env.sun.xyz; let nl = dot(nn, L);
  let ab = env_ab(b.w, nv); let all = f0 * ab.x + ab.y; let comp = 1.0 + f0 * (1.0 / max(ab.x + ab.y, 0.1) - 1.0); let view = u32(env.live.z); let i5 = (g.y * n.x + g.x) * 5u; let v0 = a[i5]; let v1 = a[i5 + 1u]; let v2 = a[i5 + 2u]; let D = vec4f(max(vec3f(dot(v0.xyz, nn), dot(v1.xyz, nn), dot(v2.xyz, nn)), vec3f(0.0)), v1.w); let M = a[i5 + 3u];      // only where nothing can be drawn: after the first round of smoothing
  var c = D.rgb / PI * base * (1.0 - all) + M.rgb * all * comp; var sun = vec3f(0.0);
  let hair = (s1.z & 2u) != 0u; if (hair) { c = M.rgb; }                 // hair has no one mirror colour, so its light comes as it is
  let skin = f32((s1.z >> 8u) & 255u) / 255.0;
  if (hair) { sun = hair_light(f0, b.w, nn, v, L); }
  else if (nl > 0.0) { let h = normalize(v + L); let a1 = max(b.w * b.w, 0.004); let a2 = a1 * a1; let nh = dot(nn, h); let z = nh * nh * (a2 - 1.0) + 1.0; let Di = min(a2 / (PI * z * z), 4000.0); let V = 0.5 / max(1e-6, nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2)); let F = f0 + (1.0 - f0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    let lv = dot(L, v); let sg = b.w * 0.5; let e = lv - nl * nv; let k = select(1.0, max(nl, nv), e > 0.0); let matt = (1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * sg)) * (1.0 + sg * e / max(k, 1e-3)) / PI; sun = base * (1.0 - all) * matt * mix(vec3f(nl), pow(vec3f(nl), vec3f(0.66, 0.96, 1.1)), skin) + F * Di * V * comp * nl; }
  else if (tt.w > 0.0) { sun = base * tt.w * -nl / PI * select(vec3f(1.0), vec3f(0.97, 1.05, 0.6), (s1.z & 4u) != 0u); }
  c += sun * env.sunLight.rgb * D.w; c = add.rgb + T * c * add.w;
  if (view == 1u) { c = D.rgb; } else if (view == 2u) { c = M.rgb; } else if (view == 3u) { c = vec3f(D.w) * 5000.0; } else if (view == 4u) { c = base * 5000.0; } else if (view == 5u) { c = (nn * 0.5 + 0.5) * 5000.0; } else if (view == 6u) { c = vec3f(a[i5 + 4u].z / 32.0) * 5000.0; }
  if (view == 8u) { c = vec3f(b.w) * 5000.0; } else if (view == 9u) { c = f0 * 5000.0; } else if (view == 10u) { c = add.rgb; }
  textureStore(to, g.xy, vec4f(min(c, vec3f(65000.0)), select(t, -t, M.w > 0.015 || (s1.z & 8u) != 0u)));      // a minus: something that moves has a part in its light
}

fn soft(c0: vec3f, k: f32) -> vec3f { let l = lum(c0) * k; let c = c0 * min(1.0, 80.0 / max(l, 1e-9)); return c * k / (1.0 + min(l, 80.0)); }
fn hard(c: vec3f, k: f32) -> vec3f { return min(c / max(k * (1.0 - min(lum(c), 0.988)), 1e-9), vec3f(65000.0)); }
fn past(uv: vec2f, k: f32) -> vec4f { let h = textureSampleLevel(old, smp, uv, 0.0); return vec4f(soft(h.rgb, k), h.a); }
fn ycc(c: vec3f) -> vec3f { return vec3f(dot(c, vec3f(0.25, 0.5, 0.25)), dot(c, vec3f(0.5, 0.0, -0.5)), dot(c, vec3f(-0.25, 0.5, -0.25))); }
fn rgb(c: vec3f) -> vec3f { return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
// How a found point counts for a place in the finished picture: how narrow the kernel is while nothing moves and while something does (2.26 is a Gauss as wide as one finished pixel), and for
// how many frames it is remembered. Measured against pictures traced at full size: the finest detail is twice as strong as with a kernel as wide as a traced pixel.
// While something moves a place is hit only once in so many frames as pixels are left out; finer than this the gaps would show as grain.
const KEENEST = 2.2;
const KEEN = vec4f(2.4, 2.0, 48.0, 10.0);
@group(0) @binding(11) var<storage, read_write> out_: array<vec4f>;
@compute @workgroup_size(8, 8) fn gather(@builtin(global_invocation_id) g: vec3u) {
  let N = vec2u(S.w, S.h); if (any(g.xy >= N)) { return; } let n = vec2f(env.size.xy); let uv = (vec2f(g.xy) + 0.5) / vec2f(N); let ex = bitcast<f32>(S.last) * 0.2;      // little pressed together: dark leaves before a bright wall must not swallow its light
  let at = uv * n - env.shift.xy; let c0 = floor(at); 
  // how near a found point must lie to count: `wide` in traced pixels, `keen` in pixels of the finished picture (each goes by columns times rows). What the narrow one misses the wide one fills in
  let e3 = vec3f(-0.5, 0.5, 1.5) - (at - c0).x; let f3 = vec3f(-0.5, 0.5, 1.5) - (at - c0).y; let ratio = f32(N.x) / n.x; let kw = exp(-2.9 * e3 * e3); let kv = exp(-2.9 * f3 * f3); let ks = max(2.9, KEEN.x * ratio * ratio); let km = max(2.9, KEEN.y * min(ratio, KEENEST) * min(ratio, KEENEST));
  let sx = exp(-ks * e3 * e3); let sy = exp(-ks * f3 * f3); let mx_ = exp(-km * e3 * e3); let my = exp(-km * f3 * f3); var sumS = vec3f(0.0); var sumM = vec3f(0.0); var mostS = 0.0; var mostM = 0.0;
  var sum = vec3f(0.0); var w = 0.0; var m1 = vec3f(0.0); var m2 = vec3f(0.0); var near = 1e9; var np = vec2f(0.0); var most = 0.0; var calm = true; var open_ = true;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = clamp(c0 + vec2f(f32(x), f32(y)), vec2f(0.0), n - 1.0); let c = textureLoad(from_, vec2i(q), 0); let k = kw[x + 1] * kv[y + 1]; let v = ycc(soft(c.rgb, ex)); sum += v * k; w += k; let k1 = sx[x + 1] * sy[y + 1]; let k2 = mx_[x + 1] * my[y + 1]; sumS += v * k1; sumM += v * k2; mostS += k1; mostM += k2; m1 += v; m2 += v * v; most = max(most, k); let far = abs(c.a); calm = calm && c.a > 0.0; open_ = open_ && far > 9e5; if (far < near) { near = far; np = q; } } }
  let mean = m1 / 9.0; let sd = sqrt(max(vec3f(0.0), m2 / 9.0 - mean * mean)); let now = sum / w;
  let r = ray(np + (uv * n - (np + 0.5)) * 0.0); let q0 = (uv * 2.0 - 1.0); let r1 = normalize(env.ahead.xyz + env.right.xyz * q0.x - env.up.xyz * q0.y); let far = near > 9e5; let p = select(moved_back(env.eye.xyz + r1 * near, seen[(u32(np.y) * env.size.x + u32(np.x)) * 3u + 1u].w), r1, far); let b = before(p, far); let bu = b.xy / n; _ = r;
  var c = now; var k = 1.0; var g15 = 0.0;                             // g15: for how many more frames this place counts as glowing
  if (env.live.y < 0.5 && all(bu > vec2f(0.0)) && all(bu < vec2f(1.0))) {
    // the old picture with a sharp filter (Catmull-Rom in five reads)
    let P = bu * vec2f(N); let t1 = floor(P - 0.5) + 0.5; let f = P - t1; let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f); let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f); let w12 = w1 + w2; let a0 = (t1 - 1.0) / vec2f(N); let a3 = (t1 + 2.0) / vec2f(N); let a12 = (t1 + w2 / w12) / vec2f(N);
    var h = past(vec2f(a12.x, a0.y), ex) * (w12.x * w0.y) + past(vec2f(a0.x, a12.y), ex) * (w0.x * w12.y) + past(a12, ex) * (w12.x * w12.y) + past(vec2f(a3.x, a12.y), ex) * (w3.x * w12.y) + past(vec2f(a12.x, a3.y), ex) * (w12.x * w3.y); h /= (w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y);
    let still = length((bu - uv) * vec2f(N)) < 0.02; let gm = select(1.9, 1.8, still); let lo = mean - sd * gm; let hi = mean + sd * gm; let hy = ycc(max(h.rgb, vec3f(0.0))); let mid = (lo + hi) * 0.5; let e = (hi - lo) * 0.5 + 1e-5; let dv = abs((hy - mid) / e); let mx = max(dv.x, max(dv.y, dv.z)); var hc = select(hy, mid + (hy - mid) / mx, mx > 1.0);
    // while nothing moves, what isn't there in this frame may be there in the next: tubes and wires thinner than a traced pixel
    var moves = false;
    if (still) {
      var glows = false; let me = vec2i(at);
      for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = vec2u(clamp(me + vec2i(x, y), vec2i(0), vec2i(n) - 1)); let j = (q.y * env.size.x + q.x) * 3u + 1u; let z = seen[j]; let zw = seenWas[j]; glows |= ((z.z | zw.z) & 0x10000u) != 0u; moves |= (z.w | zw.w | ((z.z | zw.z) & 8u)) != 0u; } }
      let held = floor(textureLoad(old, g.xy, 0).a / 64.0); g15 = select(max(0.0, held - 1.0), 24.0, glows); if (g15 > 0.0 && !moves) { hc = mix(hc, hy, 0.96); }
      // nor may leaves run together: what the last frames gathered is cut back to what this one happens to find round here only where something can have changed
      let was = ycc(max(past(bu, ex).rgb, vec3f(0.0))); if (calm && !open_ && !moves && abs(was.x - mean.x) < 0.5 * max(was.x, mean.x)) { hc = hy; }
    }
    let keen = select(sumM, sumS, still); let kn = select(mostM, mostS, still);  let gain = min(kn, 1.0) + 0.01;       // gain: how much this frame has to say about this very place
    let full = select(KEEN.w, KEEN.z, still) * min(1.0, 3.14159 / (select(km, ks, still))); let had = min(select(h.a % 64.0, textureLoad(old, g.xy, 0).a % 64.0, still), full);
    let thin = mix(1.5, 0.03, clamp(had * 0.5, 0.0, 1.0)); let fresh = (keen + sum * thin) / (kn + w * thin);      // a place that has gathered little yet takes from further round, or a new picture looks like a sieve
    k = gain / (had + gain); if (mx > 1.0 && !still) { k = max(k, 0.09 * min(1.0, gain * 2.0)); }
    // what is remembered has nothing to do with what is here now: something went away. Then this frame counts, even if it found nothing very near
    // did somebody stand here one frame ago who has left? Near them a place took their colours too (the nearest of nine leads), so it is asked as widely: the middle and four corners
    var left_ = false; if (seen[(u32(np.y) * env.size.x + u32(np.x)) * 3u + 1u].w == 0u) { let a = vec2i(floor(b.xy)); for (var q = 0; q < 5; q++) { let o = select(vec2i(select(-1, 1, (q & 1) == 1), select(-1, 1, q > 1)), vec2i(0), q == 4); let w = vec2u(clamp(a + o, vec2i(0), vec2i(n) - 1)); left_ |= seenWas[(w.y * env.size.x + w.x) * 3u + 1u].w != 0u; } }
    if (!still || moves) { k = max(k, smoothstep(1.6, 3.0, mx) * 0.8); } if (left_) { k = 1.0; } c = mix(hc, fresh, k); textureStore(to, g.xy, vec4f(hard(max(rgb(c), vec3f(0.0)), ex), min(select(had, had * (1.0 - k), k > 0.3) + gain, 63.0) + 64.0 * g15));
  } else { textureStore(to, g.xy, vec4f(hard(max(rgb(c), vec3f(0.0)), ex), 0.3)); }
  out_[g.y * N.x + g.x] = vec4f(hard(max(rgb(c), vec3f(0.0)), ex), 1.0);
}

// The same for a picture whose every pixel has been drawn (wgsl/fill.wgsl): each frame shows it whole, shifted by a part of a pixel, so only the edges have to be gathered.
@group(0) @binding(13) var full: texture_2d<f32>;
@group(0) @binding(14) var way: texture_2d<f32>;
@group(0) @binding(15) var wayWas: texture_2d<f32>;
@compute @workgroup_size(8, 8) fn join(@builtin(global_invocation_id) g: vec3u) {
  let N = vec2i(i32(S.w), i32(S.h)); let me = vec2i(g.xy); if (any(me >= N)) { return; } let ex = bitcast<f32>(S.last) * 3.0;      // pressed together about as the eye sees it, or an edge between dark and bright stays a staircase
  // this frame, through a filter one pixel wide round the middle of this pixel; what is here at all; and the nearest thing round here, whose way the edge goes
  var m1 = vec3f(0.0); var m2 = vec3f(0.0); var moves = false; var coarse = false; var sum = vec3f(0.0); var ws = 0.0; var w = textureLoad(way, me, 0); var lo = vec3f(1e9); var hi = vec3f(-1e9);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let q = clamp(me + vec2i(x, y), vec2i(0), N - 1); let f = textureLoad(full, q, 0); let v = ycc(soft(f.rgb, ex)); m1 += v; m2 += v * v; lo = min(lo, v); hi = max(hi, v); moves = moves || (u32(f.a + 0.5) & 1u) != 0u; coarse = coarse || f.a > 1.5; let e = vec2f(f32(x), f32(y)) + env.full.zw; let k = exp(-2.29 * dot(e, e)); sum += v * k; ws += k; let z = textureLoad(way, q, 0); if (z.z < w.z * 0.98 - 0.02) { w = z; }
  } }
  // mirrors, hair and people take their light from traced pixels, each as large as a block of these: a look at the next eight sees only one of them, so one looks at the next eight blocks
  var count = 9.0; if (coarse) { let far = max(1, i32(ceil(env.full.x / f32(env.size.x)))); for (var k = 0; k < 9; k++) { if (k == 4) { continue; } let q = clamp(me + vec2i(k % 3 - 1, k / 3 - 1) * far, vec2i(0), N - 1); let f = textureLoad(full, q, 0); if (f.a < 1.5 || abs(textureLoad(way, q, 0).z - w.z) > 0.05 * w.z + 0.1) { continue; } let v = ycc(soft(f.rgb, ex)); m1 += v; m2 += v * v; lo = min(lo, v); hi = max(hi, v); count += 1.0; } }
  let now = sum / ws; let still = dot(w.xy, w.xy) < 4e-4; let P = vec2f(me) + 0.5 + w.xy; var c = now; var had = 0.0;
  if (env.live.y < 0.5 && all(P > vec2f(0.0)) && all(P < vec2f(N))) {
    // was it here one frame ago? Asked of all nine places round there, for each frame looks a part of a pixel beside the last, and at an edge one sees now the near thing, now the far one
    var fits = 1e9; let q0 = vec2i(floor(P)); for (var k = 0; k < 9; k++) { let z = textureLoad(wayWas, clamp(q0 + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), N - 1), 0).z; fits = min(fits, abs(z - w.w)); }
    if (fits < 0.03 * w.w + 0.05) {
      let t1 = floor(P - 0.5) + 0.5; let f = P - t1; let F = vec2f(N); let a = f * (-0.5 + f * (1.0 - 0.5 * f)); let b = 1.0 + f * f * (-2.5 + 1.5 * f); let e = f * (0.5 + f * (2.0 - 1.5 * f)); let d = f * f * (-0.5 + 0.5 * f); let be = b + e; let p0 = (t1 - 1.0) / F; let p3 = (t1 + 2.0) / F; let p1 = (t1 + e / be) / F;
      var h = past(vec2f(p1.x, p0.y), ex) * (be.x * a.y) + past(vec2f(p0.x, p1.y), ex) * (a.x * be.y) + past(p1, ex) * (be.x * be.y) + past(vec2f(p3.x, p1.y), ex) * (d.x * be.y) + past(vec2f(p1.x, p3.y), ex) * (be.x * d.y); h /= (be.x * a.y + a.x * be.y + be.x * be.y + d.x * be.y + be.x * d.y);
      let calm = still && !moves; had = min(textureLoad(old, clamp(q0, vec2i(0), N - 1), 0).a % 64.0, select(select(14.0, 24.0, coarse), 48.0, calm)); let mean = m1 / count; let sd = sqrt(max(vec3f(0.0), m2 / count - mean * mean)); let hy = ycc(max(h.rgb, vec3f(0.0)));
      // no more than what is round here now, or things leave trails; while nothing moves a little beyond that, or thin things flicker
      let r = select(1.25, 3.0, calm); let L = max(mean - sd * r, lo - (hi - lo) * select(0.0, 0.5, calm)); let H = min(mean + sd * r, hi + (hi - lo) * select(0.0, 0.5, calm)); let mid = (L + H) * 0.5; let box = (H - L) * 0.5 + 1e-4; let v = hy - mid; let o3 = abs(v) / box; let o = max(o3.x, max(o3.y, o3.z)); let hc = select(hy, mid + v / o, o > 1.0); if (o > 2.0 && !still) { had *= 0.5; }
      c = mix(hc, now, 1.0 / (had + 1.0));
    }
  }
  let r = vec4f(hard(max(rgb(c), vec3f(0.0)), ex), 1.0); textureStore(to, me, vec4f(r.rgb, min(had + 1.0, 63.0))); out_[g.y * S.w + g.x] = r;
}
