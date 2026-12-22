// Pictures arrive as ordinary files; here they get their smaller steps and are packed into BC7 blocks (mode 6: one line through all four channels; mode 5: one through three and
// the fourth by itself, four ways), the closest wins. The same method as src/core/bc7.ts, for a compute shader.
struct How { size: u32, use_: u32, gain: f32, first: u32, row: u32, a: u32, b: u32, c: u32 }     // row: the line of blocks (or of pixels) this piece of the work begins with
                 // use_: 0 colour, 1 cut-out, 2 detail, 3 linear
@group(0) @binding(0) var<uniform> H: How;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<storage, read_write> blocks: array<vec4u>;
fn lin(c: vec3f) -> vec3f { return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)); }
fn srgb(c: vec3f) -> vec3f { return select(1.055 * pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308)); }
@compute @workgroup_size(8, 8) fn half_(@builtin(global_invocation_id) g0: vec3u) {
  let g = g0 + vec3u(0u, H.row, 0u);
  if (any(g.xy >= vec2u(H.size))) { return; } var s = vec4f(0.0); var w = 0.0; var n = vec3f(0.0); let last = textureDimensions(src) - 1u;
  for (var k = 0u; k < 4u; k++) { let q = textureLoad(src, min(g.xy * 2u + vec2u(k & 1u, k >> 1u), last), 0);
    if (H.use_ == 2u) { let e = q.xy * 2.0 - 1.0; n += vec3f(e, sqrt(max(0.0, 1.0 - dot(e, e)))); let r = q.z * q.z; s += vec4f(0.0, 0.0, r * r, q.w); w += 1.0; }
    else { let a = select(1.0, max(q.a, 0.001), H.use_ == 1u); s += vec4f(select(q.rgb, lin(q.rgb), H.use_ < 2u) * a, q.a); w += a; } }
  if (H.use_ == 2u) { let l = max(length(n) / 4.0, 1e-3); let v = min(0.2, (1.0 - l) / l); textureStore(dst, g.xy, vec4f(n.xy / 4.0 / l * 0.5 + 0.5, pow(min(1.0, s.z / 4.0 + v), 0.25), s.w / 4.0)); }
  else { let c = s.rgb / w; textureStore(dst, g.xy, vec4f(select(c, srgb(c), H.use_ < 2u), s.a / 4.0)); }
}
// A block's sixteen pixels lie as four matrices, one for each channel, four pixels a column; so all is done on four at once and nothing is looked up by a changing number: lists of a thread's own
// are slow on some cards (an Apple one packed 5,000 blocks a millisecond that way, where another did 100,000).
fn all4(m: mat4x4f) -> f32 { return dot(m[0] + m[1] + m[2] + m[3], vec4f(1.0)); }
fn both(a: mat4x4f, b: mat4x4f) -> f32 { return dot(a[0], b[0]) + dot(a[1], b[1]) + dot(a[2], b[2]) + dot(a[3], b[3]); }
fn less(m: mat4x4f, s: f32) -> mat4x4f { let v = vec4f(s); return mat4x4f(m[0] - v, m[1] - v, m[2] - v, m[3] - v); }
fn nearest(m: mat4x4f) -> mat4x4f { let h = vec4f(0.5); return mat4x4f(floor(m[0] + h), floor(m[1] + h), floor(m[2] + h), floor(m[3] + h)); }
fn within(m: mat4x4f) -> mat4x4f { let o = vec4f(0.0); let i = vec4f(1.0); return mat4x4f(clamp(m[0], o, i), clamp(m[1], o, i), clamp(m[2], o, i), clamp(m[3], o, i)); }
fn low(m: mat4x4f) -> f32 { let v = min(min(m[0], m[1]), min(m[2], m[3])); return min(min(v.x, v.y), min(v.z, v.w)); }
fn high(m: mat4x4f) -> f32 { let v = max(max(m[0], m[1]), max(m[2], m[3])); return max(max(v.x, v.y), max(v.z, v.w)); }
fn put(o: ptr<function, vec4u>, v: u32, pos: u32, n: u32) { let w = pos >> 5u; let s = pos & 31u; (*o)[w] |= v << s; if (s + n > 32u) { (*o)[w + 1u] |= v >> (32u - s); } }
fn seven(v: vec4f) -> vec4f { let k = clamp(floor(v * (127.0 / 255.0) + 0.5), vec4f(0.0), vec4f(127.0)); return k * 2.0 + floor(k / 64.0); }
fn shared7(v: vec4f) -> vec4f { let a = clamp(floor(v * 0.5 + 0.5), vec4f(0.0), vec4f(127.0)) * 2.0; let b = clamp(floor((v - 1.0) * 0.5 + 0.5), vec4f(0.0), vec4f(127.0)) * 2.0 + 1.0; let da = a - v; let db = b - v; return select(b, a, dot(da, da) <= dot(db, db)); }
struct Fit { err: f32, a: vec4f, b: vec4f, i: mat4x4f }                    // how far off, the two ends, each pixel's step between them
/** A line through all pixels in the space of their channels; `steps`: 15 or 3 between its ends. */
fn line(X: mat4x4f, Y: mat4x4f, Z: mat4x4f, W: mat4x4f, steps: f32) -> Fit {
  let mean = vec4f(all4(X), all4(Y), all4(Z), all4(W)) / 16.0; let x = less(X, mean.x); let y = less(Y, mean.y); let z = less(Z, mean.z); let w = less(W, mean.w);
  let xy = both(x, y); let xz = both(x, z); let xw = both(x, w); let yz = both(y, z); let yw = both(y, w); let zw = both(z, w); let g = vec4f(both(x, x), both(y, y), both(z, z), both(w, w)); let C = mat4x4f(vec4f(g.x, xy, xz, xw), vec4f(xy, g.y, yz, yw), vec4f(xz, yz, g.z, zw), vec4f(xw, yw, zw, g.w));
  let most = max(max(g.x, g.y), max(g.z, g.w)); var v = select(select(select(C[3], C[2], g.z == most), C[1], g.y == most), C[0], g.x == most) + 1e-4; for (var k = 0; k < 6; k++) { v = C * v; v /= max(length(v), 1e-9); }
  let t = x * v.x + y * v.y + z * v.z + w * v.w; var e0 = mean + v * low(t); var e1 = mean + v * high(t); var F: Fit; F.err = 1e18;
  for (var k = 0; k < 3; k++) {
    var a = clamp(e0, vec4f(0.0), vec4f(255.0)); var b = clamp(e1, vec4f(0.0), vec4f(255.0)); if (steps > 4.0) { a = shared7(a); b = shared7(b); } else { a = seven(a); b = seven(b); }
    let d = b - a; let L = 1.0 / max(dot(d, d), 1e-6); let j = nearest(within((less(X, a.x) * d.x + less(Y, a.y) * d.y + less(Z, a.z) * d.z + less(W, a.w) * d.w) * L) * steps); let q = nearest(j * (64.0 / steps)) * (1.0 / 64.0);
    let rx = nearest(less(q * d.x, -a.x)) - X; let ry = nearest(less(q * d.y, -a.y)) - Y; let rz = nearest(less(q * d.z, -a.z)) - Z; let rw = nearest(less(q * d.w, -a.w)) - W; let err = both(rx, rx) + both(ry, ry) + both(rz, rz) + both(rw, rw);
    if (err < F.err) { F = Fit(err, a, b, j); } let bb = both(q, q); let sw = all4(q); let aa = 16.0 - 2.0 * sw + bb; let ab = sw - bb; let det = aa * bb - ab * ab; if (det < 1e-6) { break; }
    let to = vec4f(both(q, X), both(q, Y), both(q, Z), both(q, W)); let fro = mean * 16.0 - to; e0 = (bb * fro - ab * to) / det; e1 = (aa * to - ab * fro) / det;
  }
  return F;
}
/** The same for one channel by itself, four steps. */
fn lone(S: mat4x4f) -> Fit {
  var s0 = low(S); var s1 = high(S); let sum = all4(S); var F: Fit; F.err = 1e18;
  for (var k = 0; k < 3; k++) {
    let a = floor(clamp(s0, 0.0, 255.0) + 0.5); let b = floor(clamp(s1, 0.0, 255.0) + 0.5); let d = b - a; let j = nearest(within(less(S, a) * select(1.0 / d, 0.0, abs(d) < 0.5)) * 3.0); let q = nearest(j * (64.0 / 3.0)) * (1.0 / 64.0); let r = nearest(less(q * d, -a)) - S; let err = both(r, r);
    if (err < F.err) { F = Fit(err, vec4f(a), vec4f(b), j); } let bb = both(q, q); let sw = all4(q); let aa = 16.0 - 2.0 * sw + bb; let ab = sw - bb; let det = aa * bb - ab * ab; if (det < 1e-6) { break; } let to = both(q, S); let fro = sum - to; s0 = (bb * fro - ab * to) / det; s1 = (aa * to - ab * fro) / det;
  }
  return F;
}
fn turned(m: mat4x4f, top: f32) -> mat4x4f { let v = vec4f(top); return mat4x4f(v - m[0], v - m[1], v - m[2], v - m[3]); }
/** Sixteen numbers of two bits, of the first only the lower one: 31 bits. */
fn twos(m: mat4x4f) -> u32 { let k = vec4f(1.0, 4.0, 16.0, 64.0); let q = u32(dot(m[0], k)) | (u32(dot(m[1], k)) << 8u) | (u32(dot(m[2], k)) << 16u) | (u32(dot(m[3], k)) << 24u); return (q & 1u) | ((q >> 2u) << 1u); }
fn row(g: vec2u, y: u32, last: vec2u) -> mat4x4f {
  let p = g * 4u + vec2u(0u, y); var c = mat4x4f(textureLoad(src, min(p, last), 0), textureLoad(src, min(p + vec2u(1u, 0u), last), 0), textureLoad(src, min(p + vec2u(2u, 0u), last), 0), textureLoad(src, min(p + vec2u(3u, 0u), last), 0));
  var t = transpose(c); if (H.use_ == 1u) { t[3] = min(vec4f(1.0), t[3] * H.gain); } return nearest(t * 255.0);
}
@compute @workgroup_size(4, 4) fn pack(@builtin(global_invocation_id) g0: vec3u) {
  let g = g0.xy + vec2u(0u, H.row); let across = max(1u, H.size / 4u); if (any(g >= vec2u(across))) { return; } let last = vec2u(H.size - 1u); let r0 = row(g, 0u, last); let r1 = row(g, 1u, last); let r2 = row(g, 2u, last); let r3 = row(g, 3u, last);
  let R = mat4x4f(r0[0], r1[0], r2[0], r3[0]); let G = mat4x4f(r0[1], r1[1], r2[1], r3[1]); let B = mat4x4f(r0[2], r1[2], r2[2], r3[2]); let A = mat4x4f(r0[3], r1[3], r2[3], r3[3]); let none = mat4x4f();
  // mode 6: one line through all four channels
  var F = line(R, G, B, A, 15.0); var best = F.err; if (F.i[0].x > 7.5) { F = Fit(F.err, F.b, F.a, turned(F.i, 15.0)); }
  var u0 = vec4u(F.a); var u1 = vec4u(F.b); var o = vec4u(0u); put(&o, 64u, 0u, 7u); put(&o, u0.x >> 1u, 7u, 7u); put(&o, u1.x >> 1u, 14u, 7u); put(&o, u0.y >> 1u, 21u, 7u); put(&o, u1.y >> 1u, 28u, 7u); put(&o, u0.z >> 1u, 35u, 7u); put(&o, u1.z >> 1u, 42u, 7u); put(&o, u0.w >> 1u, 49u, 7u); put(&o, u1.w >> 1u, 56u, 7u); put(&o, u0.x & 1u, 63u, 1u);
  { let k = vec4f(1.0, 16.0, 256.0, 4096.0); let q = u32(dot(F.i[0], k)) | (u32(dot(F.i[1], k)) << 16u); o.z = (u1.x & 1u) | ((q & 7u) << 1u) | (q & 0xfffffff0u); o.w = u32(dot(F.i[2], k)) | (u32(dot(F.i[3], k)) << 16u); }
  var block = o;
  // mode 5: a line through three channels, and the fourth by itself, four ways
  for (var turn = 0u; turn < 4u; turn++) {
    if (best < 8.0) { break; } var x = R; var y = G; var z = B; var w = A; if (turn == 1u) { x = A; w = R; } else if (turn == 2u) { y = A; w = G; } else if (turn == 3u) { z = A; w = B; }
    var K = lone(w); if (K.err >= best) { continue; } F = line(x, y, z, none, 3.0); if (F.err + K.err >= best) { continue; } best = F.err + K.err;
    if (F.i[0].x > 1.5) { F = Fit(F.err, F.b, F.a, turned(F.i, 3.0)); } if (K.i[0].x > 1.5) { K = Fit(K.err, K.b, K.a, turned(K.i, 3.0)); } u0 = vec4u(F.a); u1 = vec4u(F.b);
    o = vec4u(0u); put(&o, 32u, 0u, 6u); put(&o, turn, 6u, 2u); put(&o, u0.x >> 1u, 8u, 7u); put(&o, u1.x >> 1u, 15u, 7u); put(&o, u0.y >> 1u, 22u, 7u); put(&o, u1.y >> 1u, 29u, 7u); put(&o, u0.z >> 1u, 36u, 7u); put(&o, u1.z >> 1u, 43u, 7u); put(&o, u32(K.a.x), 50u, 8u); put(&o, u32(K.b.x), 58u, 8u);
    put(&o, twos(F.i), 66u, 31u); put(&o, twos(K.i), 97u, 31u); block = o;
  }
  blocks[H.first + g.y * max(16u, across) + g.x] = block;
}
/** The mask of a cut-out picture: a line of 128 bits each, set where something is. */
@compute @workgroup_size(32) fn mask(@builtin(global_invocation_id) g: vec3u) {
  var l = vec4u(0u); for (var x = 0u; x < 128u; x++) { if (textureLoad(src, vec2u(x, g.x), 0).a >= 0.5) { l[x >> 5u] |= 1u << (x & 31u); } } blocks[g.x] = l;
}
