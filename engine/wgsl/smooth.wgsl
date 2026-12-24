// Smooths what is still rough in the light along surfaces but not across edges, in five rounds with ever wider steps (after Schied et al. 2017, "Spatiotemporal Variance-Guided Filtering").
// Each round looks at 13 to 25 places far apart for every pixel, so what it reads lies packed in pictures: 40 bytes a look instead of 128, for many cards wait for their memory longest here.
// Matt light is three vectors (wgsl/live.wgsl `fall`), which know nothing of what the surface's pictures bend: only the shape of things stops the smoothing.
//   tight, note: pack what `settle` left | first: round 0, which is also what the next frame remembers | next_: rounds 1 to 4
struct Env {
  eye: vec4f, right: vec4f, up: vec4f, ahead: vec4f, sun: vec4f, sunLight: vec4f, size: vec4u, at0: vec4u, at1: vec4u, trees: vec4u, hour: f32, night: f32, wet: f32, time: f32, haze: vec4f, clamp_: f32, bounces: f32, mode: f32, frame: f32,
  wasEye: vec4f, wasRight: vec4f, wasUp: vec4f, wasAhead: vec4f, shift: vec4f, live: vec4f, more: vec4f, start: u32, moving: u32, lampsMoving: u32, firstLamp: u32, mist: vec4f, skyMix: vec4f, skyLayer: vec4u, full: vec4f,
}
struct Step { step_: u32, w: u32, h: u32, scale: f32 }                    // scale: light is kept times this, near 1 in the finished picture, so that it fits into 16 bits by day and by night
@group(0) @binding(0) var<uniform> env: Env;
@group(0) @binding(1) var<uniform> S: Step;
@group(0) @binding(2) var<storage, read> seen: array<vec4u>;
@group(0) @binding(3) var<storage, read> a: array<vec4f>;                 // what `settle` left, five a pixel (clean.wgsl)
@group(0) @binding(4) var<storage, read_write> o: array<vec4f>;           // the same after round 0, for the next frame
@group(0) @binding(5) var guide: texture_2d<u32>;                         // distance, the surface's own normal, the triangle's (packed_)
@group(0) @binding(6) var matt0: texture_2d<f32>;                         // red's vector, light in all
@group(0) @binding(7) var matt1: texture_2d<f32>;                         // green's, share of the sun
@group(0) @binding(8) var matt2: texture_2d<f32>;                         // blue's, lamps right beside
@group(0) @binding(9) var mirror: texture_2d<f32>;                        // mirrored light, share of rays that met something that moves
@group(0) @binding(10) var rough_: texture_2d<f32>;                       // how rough the matt light still is here, frames remembered, mean brightness round here, mean square of the sun
@group(0) @binding(11) var to0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var to1: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var to2: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var toMirror: texture_storage_2d<rgba16float, write>;
@group(0) @binding(15) var toGuide: texture_storage_2d<rg32uint, write>;
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn from_oct(w: u32) -> vec3f { let e = unpack2x16snorm(w); var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y)); let t = max(-n.z, 0.0); n.x += select(t, -t, n.x >= 0.0); n.y += select(t, -t, n.y >= 0.0); return normalize(n); }
/** Where a traced pixel looks, -1..1: the middle of the drawn pixel it lies in, so that both see the same. */
fn looks(px: vec2f) -> vec2f { let u = (px + 0.5 + env.shift.xy) / vec2f(env.size.xy); if (env.full.x < 1.0) { return u * 2.0 - 1.0; } return (floor(u * env.full.xy - env.full.zw) + 0.5 + env.full.zw) / env.full.xy * 2.0 - 1.0; }
fn way(px: vec2f) -> vec3f { let q = looks(px); return env.ahead.xyz + env.right.xyz * q.x - env.up.xyz * q.y; }
fn fit(c: vec4f) -> vec4f { return clamp(c * S.scale, vec4f(-60000.0), vec4f(60000.0)); }
// distance in 19 bits (a thirty-thousandth of it), whether it is hair, the surface's normal in 24, the triangle's in 20
fn oct_of(n: vec3f) -> vec2f { let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z)); return select(p, (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0)), n.z < 0.0) * 0.5 + 0.5; }
fn of_oct(e0: vec2f) -> vec3f { let e = e0 * 2.0 - 1.0; var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y)); let t = max(-n.z, 0.0); n.x += select(t, -t, n.x >= 0.0); n.y += select(t, -t, n.y >= 0.0); return normalize(n); }
fn packed_(t: f32, n: vec3f, ng: vec3f, hair: bool) -> vec2u { let d = u32(clamp((log2(max(t, 0.03125)) + 5.0) * 20971.0, 0.0, 524287.0)) | select(0u, 0x80000u, hair); let a = vec2u(oct_of(n) * 4095.0 + 0.5); let b = vec2u(oct_of(ng) * 1023.0 + 0.5); return vec2u(d | (a.x << 20u), a.y | (b.x << 12u) | (b.y << 22u)); }
fn deep_of(z: vec2u) -> f32 { return exp2(f32(z.x & 0x7ffffu) / 20971.0 - 5.0); }
fn own_of(z: vec2u) -> vec3f { return of_oct(vec2f(f32(z.x >> 20u), f32(z.y & 0xfffu)) / 4095.0); }
fn flat_of(z: vec2u) -> vec3f { return of_oct(vec2f(f32((z.y >> 12u) & 0x3ffu), f32(z.y >> 22u)) / 1023.0); }

/** How bright it is, by the vectors, the way a rough surface mirrors, against all round (as in wgsl/fill.wgsl). What it mirrors is kept divided by that: then neighbours that lean another way (the
 *  other side of a tube, the next stone of a relief) say the same and can be smoothed together. 1 for smooth surfaces: they mirror one place, and no more is known of it. */
fn from_there(a: vec3f, b: vec3f, c: vec3f, flood: f32, r: vec3f, ng: vec3f, rough: f32) -> f32 { let m = (a * 0.2126 + b * 0.7152 + c * 0.0722) / max(flood, 1e-9) - 0.5 * ng; return mix(1.0, clamp(1.0 + 3.0 * dot(m, r) * mix(1.0, 0.25, smoothstep(0.4, 0.9, rough)), 0.2, 4.0), smoothstep(0.18, 0.42, rough)); }      // cloth mirrors from everywhere before it, polished stone from one side
fn is_hair(i: u32) -> bool { return (seen[i + 1u].z & 2u) != 0u; }
@compute @workgroup_size(8, 8) fn tight(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let i = (g.y * n.x + g.x) * 5u; let v1 = a[i + 1u]; var M = a[i + 3u]; let k = (g.y * n.x + g.x) * 3u; let s = seen[k];
  if (bitcast<f32>(s.x) <= 9e5 && !is_hair(k)) { M = vec4f(M.rgb / from_there(a[i].xyz, v1.xyz, a[i + 2u].xyz, a[i].w, reflect(normalize(way(vec2f(g.xy))), from_oct(s.y)), from_oct(s.z), unpack4x8unorm(s.w).w), M.w); }
  textureStore(to0, g.xy, fit(a[i])); textureStore(to1, g.xy, vec4f(fit(v1).xyz, v1.w)); textureStore(to2, g.xy, vec4f(fit(a[i + 2u]).xyz, a[i + 2u].w)); textureStore(toMirror, g.xy, vec4f(fit(M).rgb, M.w));
}
/** the rest of it: more than four pictures at once not every card can write */
@compute @workgroup_size(8, 8) fn note(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let at = (g.y * n.x + g.x) * 3u; let s = seen[at]; let x0 = a[(g.y * n.x + g.x) * 5u + 4u];
  // from memory if there is any, else from the neighbours
  var vr = 0.0; var vw = 0.0; for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = vec2u(clamp(vec2i(g.xy) + vec2i(x, y), vec2i(0), vec2i(n) - 1)); let m = a[(q.y * n.x + q.x) * 5u + 4u]; let k = select(0.5, 1.0, x == 0) * select(0.5, 1.0, y == 0); vr += max(0.0, m.y - m.x * m.x) * k; vw += k; } }
  let sd = sqrt(vr / vw) / sqrt(max(1.0, min(x0.z, 32.0) * 0.5));
  textureStore(toGuide, g.xy, vec4u(packed_(bitcast<f32>(s.x), from_oct(s.y), from_oct(s.z), (seen[at + 1u].z & 2u) != 0u), 0u, 0u)); textureStore(to0, g.xy, vec4f(min(vec2f(sd, x0.x) * S.scale, vec2f(60000.0)), x0.z, x0.w).xzyw);
}
struct Four { a: vec4f, b: vec4f, c: vec4f, M: vec4f }
fn round(g: vec2u, i: u32, t: f32, sunToo: bool) -> Four {
  let n = vec2i(env.size.xy); let s = seen[i]; let nn = from_oct(s.y); let ng = from_oct(s.z); let p = normalize(way(vec2f(g))) * t; let st = i32(1u << S.step_); let a0 = textureLoad(matt0, g, 0); let a1 = textureLoad(matt1, g, 0); let a2 = textureLoad(matt2, g, 0); let mm = textureLoad(mirror, g, 0); let x0 = textureLoad(rough_, g, 0); let l0 = a0.w; let m0 = lum(mm.rgb); let rough = unpack4x8unorm(s.w).w;
  let hair = seen[i + 1u].z & 2u; let sd = x0.x; let fresh = clamp(1.0 - x0.y / 6.0, 0.0, 1.0);
  // a new place that found nothing by bad luck must not take itself for the measure: there the neighbours' mean is it
  var m1 = m0; if (fresh > 0.0) { var c = 0.0; var k = 0.0; for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = clamp(vec2i(g) + vec2i(x, y) * st, vec2i(0), n - 1); if (abs(deep_of(textureLoad(guide, q, 0).xy) - t) < 0.03 * t) { c += lum(textureLoad(mirror, q, 0).rgb); k += 1.0; } } } m1 = mix(m0, max(m0, c / max(k, 1.0)), fresh); }
  const dark = 0.05; let little = 1e-4 * S.scale;                             // what is hardly lighter than black in the picture is no edge for a new place
  let l1 = mix(l0, max(l0, x0.z), fresh); let calm = exp2(-mix(0.7, 1.15, fresh) * f32(S.step_)); /* every round leaves less to smooth: what still differs in the last and widest ones is the shade under a car, no longer chance */ let sl = 1.0 / ((sd * mix(3.0, 8.0, fresh) + l1 * mix(0.03, 0.4, fresh) + dark * fresh) * calm + little); let dull = select(smoothstep(0.18, 0.42, rough), 0.0, hair != 0u); let sm = 1.0 / (m1 * mix(select(mix(0.25, 1.0, dull), 0.6, hair != 0u), 1.2, fresh) + sd * 2.0 + little + 2.0 * dark * fresh);
  let sv = 1.0 / (sqrt(max(0.0, x0.w - a1.w * a1.w)) * 1.2 + 0.02);
  // a place that remembers little and finds hardly anything of its own kind round it (a chair's leg, the edge of a board) takes the light of what is round it: its own one ray would stand there as a dot
  var kin = 0.0; if (fresh > 0.0) { for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = clamp(vec2i(g) + vec2i(x, y), vec2i(0), n - 1); let z = textureLoad(guide, q, 0).xy; if (abs(deep_of(z) - t) < 0.03 * t && dot(ng, flat_of(z)) > 0.85) { kin += 1.0; } } } }
  let lone = fresh * (1.0 - smoothstep(3.0, 7.0, kin)); let turned = mix(16.0, 3.0, lone);
  let flat = mix(1.0, 0.06, lone) / (env.up.w * t * f32(st) * 0.7 + 0.004); let tight_ = select(mix(48.0 * (1.0 + 60.0 * (1.0 - clamp(rough * 1.5, 0.0, 1.0))), 5.0, dull), 2.5, hair != 0u);      // one hair lies this way, the next that way: a head of hair has one light, and each drawn hair puts its own colour to it (wgsl/fill.wgsl)
  var A = mat3x4f(a0, vec4f(a1.xyz, 0.0), a2); var w = 1.0; var M = vec4f(mm.rgb, 1.0); var V = vec2f(a1.w, 1.0); const K = array<f32, 3>(0.0, -0.405465, -1.791759);      // logarithms of 1, 2/3, 1/6
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    if ((x == 0 && y == 0) || (S.step_ > 0u && abs(x) + abs(y) > 2)) { continue; } let q = vec2i(g) + vec2i(x, y) * st; if (any(q < vec2i(0)) || any(q >= n)) { continue; } let z = textureLoad(guide, q, 0).xy; let tz = deep_of(z); if (tz > 9e5 || ((z.x >> 18u) & 2u) != hair) { continue; }      // hair keeps its light whole, everything else by what it mirrors: the two must not mix
    let nz = dot(ng, flat_of(z)); if (nz < mix(0.6, 0.05, lone)) { continue; } let r = way(vec2f(q)); let off = abs(dot(r * (tz * inverseSqrt(dot(r, r))) - p, ng)); let e = K[abs(x)] + K[abs(y)] - off * flat; if (e < -12.0) { continue; } let u = log(min(nz, 1.0)); let um = log(clamp(dot(nn, own_of(z)), 1e-3, 1.0));
    let c0 = textureLoad(matt0, q, 0); let c1 = textureLoad(matt1, q, 0); let c2 = textureLoad(matt2, q, 0); let cm = textureLoad(mirror, q, 0); let k = exp(e + turned * u - abs(c0.w - l0) * sl * mix(1.0, 0.25, lone)); A += mat3x4f(c0, vec4f(c1.xyz, 0.0), c2) * k; w += k; M += vec4f(cm.rgb, 1.0) * exp(e + tight_ * um - abs(lum(cm.rgb) - m0) * sm);
    if (sunToo) { V += vec2f(c1.w, 1.0) * exp(e + 16.0 * u - abs(c1.w - a1.w) * sv); }
  } }
  let q = 1.0 / w; return Four(A[0] * q, vec4f(A[1].xyz * q, V.x / V.y), A[2] * q, vec4f(M.rgb / M.w, mm.w));
}
@compute @workgroup_size(8, 8) fn first(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let i = (g.y * n.x + g.x) * 3u; let i5 = (g.y * n.x + g.x) * 5u; let t = bitcast<f32>(seen[i].x); var r: Four; if (t <= 9e5) { r = round(g.xy, i, t, true); }
  let q = 1.0 / S.scale; o[i5] = r.a * q; o[i5 + 1u] = vec4f(r.b.xyz * q, r.b.w); o[i5 + 2u] = vec4f(r.c.xyz * q, r.c.w); var back = 1.0; if (t <= 9e5 && !is_hair(i)) { let s = seen[i]; back = from_there(r.a.xyz, r.b.xyz, r.c.xyz, r.a.w, reflect(normalize(way(vec2f(g.xy))), from_oct(s.y)), from_oct(s.z), unpack4x8unorm(s.w).w); } o[i5 + 3u] = vec4f(r.M.rgb * (q * back), r.M.w); o[i5 + 4u] = select(a[i5 + 4u], vec4f(0.0), t > 9e5); textureStore(to0, g.xy, r.a); textureStore(to1, g.xy, r.b); textureStore(to2, g.xy, r.c); textureStore(toMirror, g.xy, r.M);
}
@compute @workgroup_size(8, 8) fn next_(@builtin(global_invocation_id) g: vec3u) {
  let n = env.size.xy; if (any(g.xy >= n)) { return; } let i = (g.y * n.x + g.x) * 3u; let t = bitcast<f32>(seen[i].x); var r: Four; if (t <= 9e5) { r = round(g.xy, i, t, S.step_ < 2u); } textureStore(to0, g.xy, r.a); textureStore(to1, g.xy, r.b); textureStore(to2, g.xy, r.c); textureStore(toMirror, g.xy, r.M);
}
