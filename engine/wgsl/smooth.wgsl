// Smooths what is still rough in the light along surfaces but not across edges, in five rounds with ever wider steps (after Schied et al. 2017, "Spatiotemporal Variance-Guided Filtering").
// Each round looks at 25 places far apart for every pixel, so what it reads lies packed in pictures: 24 bytes a look instead of 96, for many cards wait for their memory longest here.
//   tight: packs what `settle` left | first: round 0, which is also what the next frame remembers | next_: rounds 1 to 4
struct Env {
  eye: vec4f, right: vec4f, up: vec4f, ahead: vec4f, sun: vec4f, sunLight: vec4f, size: vec4u, at0: vec4u, at1: vec4u, trees: vec4u, hour: f32, night: f32, wet: f32, time: f32, haze: vec4f, clamp_: f32, bounces: f32, mode: f32, frame: f32,
  wasEye: vec4f, wasRight: vec4f, wasUp: vec4f, wasAhead: vec4f, shift: vec4f, live: vec4f, more: vec4f, start: u32, moving: u32, lampsMoving: u32, firstLamp: u32, mist: vec4f, skyMix: vec4f, skyLayer: vec4u, full: vec4f,
}
struct Step { step_: u32, w: u32, h: u32, scale: f32 }                    // scale: light is kept times this, near 1 in the finished picture, so that it fits into 16 bits by day and by night
@group(0) @binding(0) var<uniform> env: Env;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> seen: array<vec4u>;
@group(0) @binding(3) var<storage, read> a: array<vec4f>;                 // what `settle` left, three a pixel (clean.wgsl)
@group(0) @binding(4) var<storage, read_write> o: array<vec4f>;           // the same after round 0, for the next frame
@group(0) @binding(5) var guide: texture_2d<u32>;                         // distance, normal
@group(0) @binding(6) var matt: texture_2d<f32>;                          // matt light, sun
@group(0) @binding(7) var mirror: texture_2d<f32>;                        // mirrored light, share of rays that met something that moves
@group(0) @binding(8) var rough_: texture_2d<f32>;                        // how rough the matt light still is here, frames remembered, mean brightness round here, mean square of the sun
@group(0) @binding(9) var toMatt: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var toMirror: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var toRough: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var toGuide: texture_storage_2d<rg32uint, write>;
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn from_oct(w: u32) -> vec3f { let e = unpack2x16snorm(w); var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y)); let t = max(-n.z, 0.0); n.x += select(t, -t, n.x >= 0.0); n.y += select(t, -t, n.y >= 0.0); return normalize(n); }
/** Where a traced pixel looks, -1..1: the middle of the drawn pixel it lies in, so that both see the same. */
fn looks(px: vec2f) -> vec2f { let u = (px + 0.5 + env.shift.xy) / vec2f(env.size.xy); if (env.full.x < 1.0) { return u * 2.0 - 1.0; } return (floor(u * env.full.xy - env.full.zw) + 0.5 + env.full.zw) / env.full.xy * 2.0 - 1.0; }
fn way(px: vec2f) -> vec3f { let q = looks(px); return env.ahead.xyz + env.right.xyz * q.x - env.up.xyz * q.y; }
fn fit(c: vec3f) -> vec3f { return min(c * S.scale, vec3f(60000.0)); }

@compute @workgroup_size(8, 8) fn tight(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let i = (g.y * n.x + g.x) * 3u; let s = seen[i]; let D = a[i]; let M = a[i + 1u]; let x0 = a[i + 2u];
  // from memory if there is any, else from the neighbours
  var vr = 0.0; var vw = 0.0; for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = vec2u(clamp(vec2i(g.xy) + vec2i(x, y), vec2i(0), vec2i(n) - 1)); let m = a[(q.y * n.x + q.x) * 3u + 2u]; let k = select(0.5, 1.0, x == 0) * select(0.5, 1.0, y == 0); vr += max(0.0, m.y - m.x * m.x) * k; vw += k; } }
  let sd = sqrt(vr / vw) / sqrt(max(1.0, min(x0.z, 32.0) * 0.5));
  textureStore(toGuide, g.xy, vec4u(s.x, s.y, 0u, 0u)); textureStore(toMatt, g.xy, vec4f(fit(D.rgb), D.w)); textureStore(toMirror, g.xy, vec4f(fit(M.rgb), M.w)); textureStore(toRough, g.xy, vec4f(min(vec2f(sd, x0.x) * S.scale, vec2f(60000.0)), x0.z, x0.w).xzyw);
}
struct Two { D: vec4f, M: vec4f }
fn round(g: vec2u, i: u32, t: f32, sunToo: bool) -> Two {
  let n = vec2i(env.size.xy); let s = seen[i]; let nn = from_oct(s.y); let ng = from_oct(s.z); let p = normalize(way(vec2f(g))) * t; let st = i32(1u << S.step_); let me = textureLoad(matt, g, 0); let mm = textureLoad(mirror, g, 0); let x0 = textureLoad(rough_, g, 0); let l0 = lum(me.rgb); let m0 = lum(mm.rgb); let rough = unpack4x8unorm(s.w).w;
  let sd = x0.x; let fresh = clamp(1.0 - x0.y / 6.0, 0.0, 1.0);
  // a new place that found nothing by bad luck must not take itself for the measure: there the neighbours' mean is it
  var m1 = m0; if (fresh > 0.0) { var c = 0.0; var k = 0.0; for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = clamp(vec2i(g) + vec2i(x, y) * st, vec2i(0), n - 1); if (abs(bitcast<f32>(textureLoad(guide, q, 0).x) - t) < 0.03 * t) { c += lum(textureLoad(mirror, q, 0).rgb); k += 1.0; } } } m1 = mix(m0, max(m0, c / max(k, 1.0)), fresh); }
  const dark = 0.2; let little = 1e-4 * S.scale;                             // what is hardly lighter than black in the picture is no edge for a new place
  let l1 = mix(l0, max(l0, x0.z), fresh); let sl = 1.0 / (sd * mix(3.0, 12.0, fresh) + l1 * mix(0.03, 0.6, fresh) + little + dark * fresh); let sm = 1.0 / (m1 * mix(0.25, 1.2, fresh) + sd * 2.0 + little + 2.0 * dark * fresh);
  let sv = 1.0 / (sqrt(max(0.0, x0.w - me.w * me.w)) * 1.2 + 0.02); 
  // a place that remembers little and finds hardly anything of its own kind round it (a chair's leg, the edge of a board) takes the light of what is round it: its own one ray would stand there as a dot
  var kin = 0.0; if (fresh > 0.0) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = clamp(vec2i(g) + vec2i(x, y), vec2i(0), n - 1); let z = textureLoad(guide, q, 0).xy; if (abs(bitcast<f32>(z.x) - t) < 0.03 * t && dot(nn, from_oct(z.y)) > 0.85) { kin += 1.0; } } } }
  let lone = fresh * (1.0 - smoothstep(3.0, 7.0, kin)); let turned = mix(48.0, 3.0, lone);
  let flat = mix(1.0, 0.06, lone) / (env.up.w * t * f32(st) * 0.7 + 0.004); let tight_ = 48.0 * (1.0 + 60.0 * (1.0 - clamp(rough * 1.5, 0.0, 1.0)));
  var D = vec4f(me.rgb, 1.0); var M = vec4f(mm.rgb, 1.0); var V = vec2f(me.w, 1.0); const K = array<f32, 3>(0.0, -0.405465, -1.791759);      // logarithms of 1, 2/3, 1/6
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    if ((x == 0 && y == 0) || (S.step_ > 0u && abs(x) + abs(y) > 2)) { continue; } let q = vec2i(g) + vec2i(x, y) * st; if (any(q < vec2i(0)) || any(q >= n)) { continue; } let z = textureLoad(guide, q, 0).xy; let tz = bitcast<f32>(z.x); if (tz > 9e5) { continue; }
    let nz = dot(nn, from_oct(z.y)); if (nz < mix(0.6, 0.05, lone)) { continue; } let r = way(vec2f(q)); let off = abs(dot(r * (tz * inverseSqrt(dot(r, r))) - p, ng)); let e = K[abs(x)] + K[abs(y)] - off * flat; if (e < -12.0) { continue; } let u = log(min(nz, 1.0));
    let c = textureLoad(matt, q, 0); let cm = textureLoad(mirror, q, 0); D += vec4f(c.rgb, 1.0) * exp(e + turned * u - abs(lum(c.rgb) - l0) * sl * mix(1.0, 0.25, lone)); M += vec4f(cm.rgb, 1.0) * exp(e + tight_ * u - abs(lum(cm.rgb) - m0) * sm);
    if (sunToo) { V += vec2f(c.w, 1.0) * exp(e + 16.0 * u - abs(c.w - me.w) * sv); }
  } }
  return Two(vec4f(D.rgb / D.w, V.x / V.y), vec4f(M.rgb / M.w, mm.w));
}
@compute @workgroup_size(8, 8) fn first(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let i = (g.y * n.x + g.x) * 3u; let t = bitcast<f32>(seen[i].x); var r = Two(vec4f(0.0), vec4f(0.0)); if (t <= 9e5) { r = round(g.xy, i, t, true); }
  o[i] = vec4f(r.D.rgb / S.scale, r.D.w); o[i + 1u] = vec4f(r.M.rgb / S.scale, r.M.w); o[i + 2u] = select(a[i + 2u], vec4f(0.0), t > 9e5); textureStore(toMatt, g.xy, r.D); textureStore(toMirror, g.xy, r.M);
}
@compute @workgroup_size(8, 8) fn next_(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let i = (g.y * n.x + g.x) * 3u; let t = bitcast<f32>(seen[i].x); var r = Two(vec4f(0.0), vec4f(0.0)); if (t <= 9e5) { r = round(g.xy, i, t, S.step_ < 2u); } textureStore(toMatt, g.xy, r.D); textureStore(toMirror, g.xy, r.M);
}
