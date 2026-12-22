// The live picture, second half: remembers what the last frames found (settle), smooths what is still rough along surfaces but not across edges (smooth_, after Schied et al.
// 2017, "Spatiotemporal Variance-Guided Filtering"), puts light and colour together (compose), and gathers the shifted small pictures into a big sharp one (gather).
struct Env {
  eye: vec4f, right: vec4f, up: vec4f, ahead: vec4f, sun: vec4f, sunLight: vec4f, size: vec4u, at0: vec4u, at1: vec4u, trees: vec4u, hour: f32, night: f32, wet: f32, time: f32, haze: vec4f, clamp_: f32, bounces: f32, mode: f32, frame: f32,
  wasEye: vec4f, wasRight: vec4f, wasUp: vec4f, wasAhead: vec4f, shift: vec4f, live: vec4f, more: vec4f, start: u32, moving: u32, lampsMoving: u32, firstLamp: u32, mist: vec4f,
}
struct Step { step_: u32, w: u32, h: u32, last: u32 }
@group(0) @binding(0) var<uniform> env: Env;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> seen: array<vec4u>;
@group(0) @binding(3) var<storage, read> seenWas: array<vec4u>;
@group(0) @binding(4) var<storage, read> a: array<vec4f>;                 // three per pixel: matt light, sun | mirrored light, share of rays that met something that moves | mean and mean square of brightness, frames, sun's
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
fn ray(px: vec2f) -> vec3f { let q = (px + 0.5 + env.shift.xy) / vec2f(env.size.xy) * 2.0 - 1.0; return normalize(env.ahead.xyz + env.right.xyz * q.x - env.up.xyz * q.y); }
/** Where a point of moving thing `id` (1..; 0: nothing moves) was one frame ago. */
fn moved_back(p: vec3f, id: u32) -> vec3f { if (id == 0u) { return p; } let k = (id - 1u) * 3u; let q = vec4f(p, 1.0); return vec3f(dot(back[k], q), dot(back[k + 1u], q), dot(back[k + 2u], q)); }
/** Where this place stood in the last picture, in its pixels; z: its distance then. */
fn before(p: vec3f, far: bool) -> vec3f { let v = select(p - env.wasEye.xyz, p, far); let z = dot(v, env.wasAhead.xyz); if (z <= 1e-3) { return vec3f(-1e6); } let R = env.wasRight.xyz; let U = env.wasUp.xyz; let x = dot(v, R) / dot(R, R) / z; let y = -dot(v, U) / dot(U, U) / z; return vec3f((vec2f(x, y) * 0.5 + 0.5) * vec2f(env.size.xy), length(v)); }

@compute @workgroup_size(8, 8) fn settle(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let i = (g.y * n.x + g.x) * 3u; let s = seen[i]; let t = bitcast<f32>(s.x); var D = a[i]; var M = a[i + 1u];
  if (t > 9e5) { o[i] = vec4f(0.0); o[i + 1u] = vec4f(0.0); o[i + 2u] = vec4f(0.0); return; }
  // sparks: nothing may outshine all its neighbours by far
  var hiD = 0.0; var hiM = 0.0; var like = 0.0; for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { if (x == 0 && y == 0) { continue; } let q = vec2u(clamp(vec2i(g.xy) + vec2i(x, y), vec2i(0), vec2i(n) - 1)); let k = (q.y * n.x + q.x) * 3u; let tk = bitcast<f32>(seen[k].x); if (abs(tk - t) > 0.03 * t || dot(from_oct(seen[k].z), from_oct(s.z)) < 0.7) { continue; } like += 1.0; hiD = max(hiD, lum(a[k].rgb)); hiM = max(hiM, lum(a[k + 1u].rgb)); } }
  if (like < 3.0) { hiD = 1e9; hiM = 1e9; }                             // a lit window far away has no neighbours of its kind: nothing to measure it by
  let nn = from_oct(s.y); let id = seen[i + 1u].w; let p = moved_back(env.eye.xyz + ray(vec2f(g.xy)) * t, id); let b = before(p, false); let c = b.xy - 0.5 - env.shift.zw; let c0 = floor(c); let f = c - c0; let rough = unpack4x8unorm(s.w).w;
  var hd = vec4f(0.0); var hm = vec4f(0.0); var hx = vec4f(0.0); var w = 0.0;
  if (env.live.y < 0.5) { for (var k = 0; k < 4; k++) {
    let q = vec2i(c0) + vec2i(k & 1, k >> 1); if (any(q < vec2i(0)) || any(q >= vec2i(n))) { continue; } let j = (u32(q.y) * n.x + u32(q.x)) * 3u; let z = seenWas[j]; let tz = bitcast<f32>(z.x);
    if (seenWas[j + 1u].w != id || abs(tz - b.z) > 0.04 * b.z + 0.02 || dot(from_oct(z.y), nn) < select(0.8, 0.2, id != 0u)) { continue; } let k2 = select(1.0 - f.x, f.x, (k & 1) == 1) * select(1.0 - f.y, f.y, k > 1); hd += was[j] * k2; hm += was[j + 1u] * k2; hx += was[j + 2u] * k2; w += k2;
  } }
  // a rare bright find is real light when it keeps coming: the more this place remembers, the more of it is believed
  if (w > 0.02 && hx.z / w > 3.0) { hiD = max(hiD, lum(hd.rgb) / w * 12.0); hiM = max(hiM, lum(hm.rgb) / w * 12.0); }
  D = vec4f(D.rgb * min(1.0, (hiD + 1e-6) / max(lum(D.rgb), 1e-9)), D.w); M = vec4f(M.rgb * min(1.0, (hiM + 1e-6) / max(lum(M.rgb), 1e-9)), M.w);
  let l1 = vec2f(lum(D.rgb), lum(M.rgb)); var len = 1.0;
  if (w > 0.02) { hd /= w; hm /= w; hx /= w; len = min(hx.z + 1.0, env.live.x); } else { hd = D; hm = M; hx = vec4f(l1.x, l1.x * l1.x, 1.0, D.w); }
  // has the light itself changed? What the neighbourhood finds now against what the same neighbourhood remembers; if they differ by more than chance, forget faster (head lamps, shadows
  // of cars). Neighbours share their rays (share in live.wgsl), so 25 of them are no more than about five finds. A new place has only its neighbours to tell how rough the picture is.
  let there = vec2i(floor(b.xy - env.shift.zw)) - vec2i(g.xy); let young = len < 6.0; var stir = 0.0; var sum = 0.0; var sq = 0.0; var past_ = 0.0; var pn = 0.0; var cn = 0.0;
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let q = vec2i(g.xy) + vec2i(x, y); if (any(q < vec2i(0)) || any(q >= vec2i(n))) { continue; } let k = (u32(q.y) * n.x + u32(q.x)) * 3u; let z = seen[k]; if (abs(bitcast<f32>(z.x) - t) > 0.03 * t || dot(from_oct(z.y), nn) < 0.9 || seen[k + 1u].w != id) { continue; }
    let l = min(lum(a[k].rgb), hiD * 4.0 + 1e-6); sum += l; sq += l * l; cn += 1.0; stir += a[k + 1u].w; if (young) { continue; } let qw = q + there; if (any(qw < vec2i(0)) || any(qw >= vec2i(n))) { continue; } let kw = (u32(qw.y) * n.x + u32(qw.x)) * 3u; if (was[kw + 2u].z > 3.0 && seenWas[kw + 1u].w == id) { past_ += lum(was[kw].rgb); pn += 1.0; }
  } }
  let mean = sum / max(cn, 1.0); let vary = max(0.0, sq / max(cn, 1.0) - mean * mean);
  if (len > 6.0 && cn > 8.0 && pn > 8.0) { let h = past_ / pn; let off = abs(mean - h); len = mix(len, 2.0, smoothstep(3.0, 6.0, off / (sqrt(vary / cn) * select(2.8, 1.2, rough < 0.3) + 0.03 * h + 1e-6))); }
  // light that comes from things that move, or is taken away by them, is remembered for a shorter time (M.w: the share of rays that met such things)
  M.w = mix(hm.w, min(1.0, stir / max(cn, 1.0)), 0.25); len = min(len, mix(env.live.x, 5.0, clamp(M.w * 3.0, 0.0, 1.0) * select(0.6, 1.0, id == 0u)));
  // mirrored light moves with the eye, so it may remember less the smoother the surface and the faster the eye
  let moved = length(env.eye.xyz - env.wasEye.xyz) / max(t, 0.5); let ls = min(len, mix(4.0, env.live.x, clamp(rough * 1.6 - 0.1 + select(0.6, 0.0, moved > 1e-5), 0.0, 1.0)));
  let kd = max(1.0 / len, 1.0 / env.live.x); let ks = 1.0 / max(1.0, ls); let kv = max(1.0 / len, 0.12);
  o[i] = vec4f(mix(hd.rgb, D.rgb, kd), mix(hd.w, D.w, kv)); o[i + 1u] = vec4f(mix(hm.rgb, M.rgb, ks), M.w); var m1 = mix(hx.x, l1.x, kd); var m2 = mix(hx.y, l1.x * l1.x, kd); if (young && cn > 3.0) { m1 = mean; m2 = mean * mean + vary; }
  o[i + 2u] = vec4f(m1, m2, len, mix(hx.w, D.w * D.w, kv));
}

@compute @workgroup_size(8, 8) fn smooth_(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let i = (g.y * n.x + g.x) * 3u; let s = seen[i]; let t = bitcast<f32>(s.x); if (t > 9e5) { o[i] = vec4f(0.0); o[i + 1u] = vec4f(0.0); o[i + 2u] = vec4f(0.0); return; }
  let nn = from_oct(s.y); let ng = from_oct(s.z); let p = env.eye.xyz + ray(vec2f(g.xy)) * t; let st = i32(1u << S.step_); let me = a[i]; let mm = a[i + 1u]; let x0 = a[i + 2u]; let l0 = lum(me.rgb); let m0 = lum(mm.rgb); let rough = unpack4x8unorm(s.w).w;
  // how rough the picture still is here: from memory if there is any, else from the neighbours
  var vr = 0.0; var vw = 0.0; for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = vec2u(clamp(vec2i(g.xy) + vec2i(x, y), vec2i(0), vec2i(n) - 1)); let m = a[(q.y * n.x + q.x) * 3u + 2u]; let k = select(0.5, 1.0, x == 0) * select(0.5, 1.0, y == 0); vr += max(0.0, m.y - m.x * m.x) * k; vw += k; } }
  let sd = sqrt(vr / vw) / sqrt(max(1.0, min(x0.z, 32.0) * 0.5)); let fresh = clamp(1.0 - x0.z / 6.0, 0.0, 1.0);
  // a new place that found nothing by bad luck must not take itself for the measure: there the neighbours' mean is it
  var m1 = m0; if (fresh > 0.0) { var c = 0.0; var k = 0.0; for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = vec2u(clamp(vec2i(g.xy) + vec2i(x, y) * st, vec2i(0), vec2i(n) - 1)); let j = (q.y * n.x + q.x) * 3u; if (abs(bitcast<f32>(seen[j].x) - t) < 0.03 * t) { c += lum(a[j + 1u].rgb); k += 1.0; } } } m1 = mix(m0, max(m0, c / max(k, 1.0)), fresh); }
  let dark = 0.2 / max(bitcast<f32>(S.last), 1e-9);                         // what is hardly lighter than black in the picture is no edge for a new place
  let l1 = mix(l0, max(l0, x0.x), fresh); let sl = 1.0 / (sd * mix(3.0, 12.0, fresh) + l1 * mix(0.03, 0.6, fresh) + 1e-4 + dark * fresh); let sm = 1.0 / (m1 * mix(0.25, 1.2, fresh) + sd * 2.0 + 1e-4 + 2.0 * dark * fresh);
  let svar = sqrt(max(0.0, x0.w - me.w * me.w)); let sv = 1.0 / (svar * 1.2 + 0.02); let px = env.up.w * t * f32(st);
  var D = vec4f(me.rgb, 0.0); var Mi = mm; var w = 1.0; var wm = 1.0; var V = me.w; var wv = 1.0; let tight = 1.0 + 60.0 * (1.0 - clamp(rough * 1.5, 0.0, 1.0)); const K = array<f32, 3>(0.375, 0.25, 0.0625);
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    if (x == 0 && y == 0) { continue; } let q = vec2i(g.xy) + vec2i(x, y) * st; if (any(q < vec2i(0)) || any(q >= vec2i(n))) { continue; } let j = (u32(q.y) * n.x + u32(q.x)) * 3u; let z = seen[j]; let tz = bitcast<f32>(z.x); if (tz > 9e5) { continue; }
    let pq = env.eye.xyz + ray(vec2f(q)) * tz; let off = abs(dot(pq - p, ng)); let nz = max(0.0, dot(nn, from_oct(z.y))); let k = K[abs(x)] * K[abs(y)] / (0.375 * 0.375); let e = exp(-off / (px * 0.7 + 0.004)); let c = a[j]; let cm = a[j + 1u];
    let wd = k * e * pow(nz, 48.0) * exp(-abs(lum(c.rgb) - l0) * sl); D += vec4f(c.rgb * wd, 0.0); w += wd;
    let ws = k * e * pow(nz, 48.0 * tight) * exp(-abs(lum(cm.rgb) - m0) * sm); Mi += vec4f(cm.rgb * ws, 0.0); wm += ws;
    if (S.step_ < 2u) { let wq = k * e * pow(nz, 16.0) * exp(-abs(c.w - me.w) * sv); V += c.w * wq; wv += wq; }
  } }
  o[i] = vec4f(D.rgb / w, V / wv); o[i + 1u] = vec4f(Mi.rgb / wm, mm.w); o[i + 2u] = x0;
}

fn env_ab(rough: f32, nv: f32) -> vec2f { let r = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04); let q = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y; return vec2f(-1.04, 1.04) * q + r.zw; }
@compute @workgroup_size(8, 8) fn compose(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let i = (g.y * n.x + g.x) * 3u; let s = seen[i]; let t = bitcast<f32>(s.x); let add = bitcast<vec4f>(seen[i + 2u]); if (t > 9e5) { textureStore(to, g.xy, vec4f(add.rgb, 1e6)); return; }
  let s1 = seen[i + 1u]; let b = unpack4x8unorm(s.w); let base = b.rgb * b.rgb; let q = unpack4x8unorm(s1.x); let f0 = q.rgb * q.rgb; let tt = unpack4x8unorm(s1.y); let T = tt.rgb * tt.rgb; let nn = from_oct(s.y); let v = -ray(vec2f(g.xy)); let nv = max(dot(nn, v), 1e-3); let L = env.sun.xyz; let nl = dot(nn, L);
  let ab = env_ab(b.w, nv); let all = f0 * ab.x + ab.y; let comp = 1.0 + f0 * (1.0 / max(ab.x + ab.y, 0.1) - 1.0); let D = a[i]; let M = a[i + 1u]; let view = u32(env.live.z);
  var c = D.rgb / PI * base * (1.0 - all) + M.rgb * all * comp; var sun = vec3f(0.0);
  let hair = (s1.z & 2u) != 0u; if (hair) { c = M.rgb; }                 // hair has no one mirror colour, so its light comes as it is
  let skin = f32((s1.z >> 8u) & 255u) / 255.0;
  if (hair) { sun = hair_light(f0, b.w, nn, v, L); }
  else if (nl > 0.0) { let h = normalize(v + L); let a1 = max(b.w * b.w, 0.004); let a2 = a1 * a1; let nh = dot(nn, h); let z = nh * nh * (a2 - 1.0) + 1.0; let Di = min(a2 / (PI * z * z), 4000.0); let V = 0.5 / max(1e-6, nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2)); let F = f0 + (1.0 - f0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    let lv = dot(L, v); let sg = b.w * 0.5; let e = lv - nl * nv; let k = select(1.0, max(nl, nv), e > 0.0); let matt = (1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * sg)) * (1.0 + sg * e / max(k, 1e-3)) / PI; sun = base * (1.0 - all) * matt * mix(vec3f(nl), pow(vec3f(nl), vec3f(0.66, 0.96, 1.1)), skin) + F * Di * V * comp * nl; }
  else if (tt.w > 0.0) { sun = base * tt.w * -nl / PI; }
  c += sun * env.sunLight.rgb * D.w; c = add.rgb + T * c * add.w;
  if (view == 1u) { c = D.rgb; } else if (view == 2u) { c = M.rgb; } else if (view == 3u) { c = vec3f(D.w) * 5000.0; } else if (view == 4u) { c = base * 5000.0; } else if (view == 5u) { c = (nn * 0.5 + 0.5) * 5000.0; } else if (view == 6u) { c = vec3f(a[i + 2u].z / 32.0) * 5000.0; }
  if (view == 8u) { c = vec3f(b.w) * 5000.0; } else if (view == 9u) { c = f0 * 5000.0; } else if (view == 10u) { c = add.rgb; }
  textureStore(to, g.xy, vec4f(min(c, vec3f(65000.0)), t));
}

fn soft(c0: vec3f, k: f32) -> vec3f { let l = lum(c0) * k; let c = c0 * min(1.0, 80.0 / max(l, 1e-9)); return c * k / (1.0 + min(l, 80.0)); }
fn hard(c: vec3f, k: f32) -> vec3f { return min(c / max(k * (1.0 - min(lum(c), 0.988)), 1e-9), vec3f(65000.0)); }
fn past(uv: vec2f, k: f32) -> vec4f { let h = textureSampleLevel(old, smp, uv, 0.0); return vec4f(soft(h.rgb, k), h.a); }
fn ycc(c: vec3f) -> vec3f { return vec3f(dot(c, vec3f(0.25, 0.5, 0.25)), dot(c, vec3f(0.5, 0.0, -0.5)), dot(c, vec3f(-0.25, 0.5, -0.25))); }
fn rgb(c: vec3f) -> vec3f { return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
@group(0) @binding(11) var<storage, read_write> out_: array<vec4f>;
@compute @workgroup_size(8, 8) fn gather(@builtin(global_invocation_id) g: vec3u) {
  let N = vec2u(S.w, S.h); if (any(g.xy >= N)) { return; } let n = vec2f(env.size.xy); let uv = (vec2f(g.xy) + 0.5) / vec2f(N); let ex = bitcast<f32>(S.last); let at = uv * n - env.shift.xy; let c0 = floor(at); 
  var sum = vec3f(0.0); var w = 0.0; var m1 = vec3f(0.0); var m2 = vec3f(0.0); var near = 1e9; var np = vec2f(0.0); var most = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = clamp(c0 + vec2f(f32(x), f32(y)), vec2f(0.0), n - 1.0); let c = textureLoad(from_, vec2i(q), 0); let d = q + 0.5 - at; let k = exp(-2.9 * dot(d, d)); let v = ycc(soft(c.rgb, ex)); sum += v * k; w += k; m1 += v; m2 += v * v; most = max(most, k); if (c.a < near) { near = c.a; np = q; } } }
  let mean = m1 / 9.0; let sd = sqrt(max(vec3f(0.0), m2 / 9.0 - mean * mean)); let now = sum / w;
  let r = ray(np + (uv * n - (np + 0.5)) * 0.0); let q0 = (uv * 2.0 - 1.0); let r1 = normalize(env.ahead.xyz + env.right.xyz * q0.x - env.up.xyz * q0.y); let far = near > 9e5; let p = select(moved_back(env.eye.xyz + r1 * near, seen[(u32(np.y) * env.size.x + u32(np.x)) * 3u + 1u].w), r1, far); let b = before(p, far); let bu = b.xy / n; _ = r;
  var c = now; var k = 1.0; var g15 = 0.0;                             // g15: for how many more frames this place counts as glowing
  if (env.live.y < 0.5 && all(bu > vec2f(0.0)) && all(bu < vec2f(1.0))) {
    // the old picture with a sharp filter (Catmull-Rom in five reads)
    let P = bu * vec2f(N); let t1 = floor(P - 0.5) + 0.5; let f = P - t1; let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f); let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f); let w12 = w1 + w2; let a0 = (t1 - 1.0) / vec2f(N); let a3 = (t1 + 2.0) / vec2f(N); let a12 = (t1 + w2 / w12) / vec2f(N);
    var h = past(vec2f(a12.x, a0.y), ex) * (w12.x * w0.y) + past(vec2f(a0.x, a12.y), ex) * (w0.x * w12.y) + past(a12, ex) * (w12.x * w12.y) + past(vec2f(a3.x, a12.y), ex) * (w3.x * w12.y) + past(vec2f(a12.x, a3.y), ex) * (w12.x * w3.y); h /= (w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y);
    let still = length((bu - uv) * vec2f(N)) < 0.02; let gm = select(1.25, 1.8, still); let lo = mean - sd * gm; let hi = mean + sd * gm; let hy = ycc(max(h.rgb, vec3f(0.0))); let mid = (lo + hi) * 0.5; let e = (hi - lo) * 0.5 + 1e-5; let dv = abs((hy - mid) / e); let mx = max(dv.x, max(dv.y, dv.z)); var hc = select(hy, mid + (hy - mid) / mx, mx > 1.0);
    // while nothing moves, what isn't there in this frame may be there in the next: tubes and wires thinner than a traced pixel
    if (still) {
      var glows = false; var moves = false; let me = vec2i(at);
      for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = vec2u(clamp(me + vec2i(x, y), vec2i(0), vec2i(n) - 1)); let j = (q.y * env.size.x + q.x) * 3u + 1u; let z = seen[j]; let zw = seenWas[j]; glows |= ((z.z | zw.z) & 0x10000u) != 0u; moves |= (z.w | zw.w) != 0u; } }
      let held = floor(textureLoad(old, g.xy, 0).a / 64.0); g15 = select(max(0.0, held - 1.0), 24.0, glows); if (g15 > 0.0 && !moves) { hc = mix(hc, hy, 0.96); }
    }
    let len = min(select(h.a % 64.0, textureLoad(old, g.xy, 0).a % 64.0, still) + 1.0, select(12.0, 32.0, still)); k = clamp(max(1.0 / len, 0.02) * mix(0.35, 1.0, most) , 0.015, 1.0); if (mx > 1.0 && !still) { k = max(k, 0.09); } c = mix(hc, now, k); textureStore(to, g.xy, vec4f(hard(max(rgb(c), vec3f(0.0)), ex), len + 64.0 * g15));
  } else { textureStore(to, g.xy, vec4f(hard(max(rgb(c), vec3f(0.0)), ex), 1.0)); }
  out_[g.y * N.x + g.x] = vec4f(hard(max(rgb(c), vec3f(0.0)), ex), 1.0);
}
