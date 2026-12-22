// Pictures arrive as ordinary files; here they get their smaller steps and are packed into BC7 blocks (mode 6: one line through all four channels; mode 5: one through three and
// the fourth by itself, four ways), the closest wins. The same method as src/core/bc7.ts, for a compute shader.
struct How { size: u32, use_: u32, gain: f32, first: u32, row: u32, a: u32, b: u32, c: u32 }     // row: the line of blocks this piece of the work begins with
                 // use_: 0 colour, 1 cut-out, 2 detail, 3 linear
@group(0) @binding(0) var<uniform> H: How;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<storage, read_write> blocks: array<vec4u>;
fn lin(c: vec3f) -> vec3f { return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)); }
fn srgb(c: vec3f) -> vec3f { return select(1.055 * pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308)); }
@compute @workgroup_size(8, 8) fn copy(@builtin(global_invocation_id) g: vec3u) { if (any(g.xy >= vec2u(H.size))) { return; } textureStore(dst, g.xy, textureLoad(src, g.xy, 0)); }
@compute @workgroup_size(8, 8) fn half_(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= vec2u(H.size))) { return; } var s = vec4f(0.0); var w = 0.0; var n = vec3f(0.0); let last = textureDimensions(src) - 1u;
  for (var k = 0u; k < 4u; k++) { let q = textureLoad(src, min(g.xy * 2u + vec2u(k & 1u, k >> 1u), last), 0);
    if (H.use_ == 2u) { let e = q.xy * 2.0 - 1.0; n += vec3f(e, sqrt(max(0.0, 1.0 - dot(e, e)))); let r = q.z * q.z; s += vec4f(0.0, 0.0, r * r, q.w); w += 1.0; }
    else { let a = select(1.0, max(q.a, 0.001), H.use_ == 1u); s += vec4f(select(q.rgb, lin(q.rgb), H.use_ < 2u) * a, q.a); w += a; } }
  if (H.use_ == 2u) { let l = max(length(n) / 4.0, 1e-3); let v = min(0.2, (1.0 - l) / l); textureStore(dst, g.xy, vec4f(n.xy / 4.0 / l * 0.5 + 0.5, pow(min(1.0, s.z / 4.0 + v), 0.25), s.w / 4.0)); }
  else { let c = s.rgb / w; textureStore(dst, g.xy, vec4f(select(c, srgb(c), H.use_ < 2u), s.a / 4.0)); }
}
const W16 = array<f32, 16>(0.0, 4.0, 9.0, 13.0, 17.0, 21.0, 26.0, 30.0, 34.0, 38.0, 43.0, 47.0, 51.0, 55.0, 60.0, 64.0);
const W4 = array<f32, 4>(0.0, 21.0, 43.0, 64.0);
var<private> B: array<vec4f, 16>; var<private> I: array<u32, 16>; var<private> E0: vec4f; var<private> E1: vec4f; var<private> o: array<u32, 4>;
fn bits(v: u32, pos: u32, n: u32) { let w = pos >> 5u; let s = pos & 31u; o[w] |= v << s; if (s + n > 32u) { o[w + 1u] |= v >> (32u - s); } }
fn seven(v: vec4f) -> vec4f { let k = clamp(floor(v * (127.0 / 255.0) + 0.5), vec4f(0.0), vec4f(127.0)); return k * 2.0 + floor(k / 64.0); }
fn shared7(v: vec4f) -> vec4f { let a = clamp(floor(v * 0.5 + 0.5), vec4f(0.0), vec4f(127.0)) * 2.0; let b = clamp(floor((v - 1.0) * 0.5 + 0.5), vec4f(0.0), vec4f(127.0)) * 2.0 + 1.0; let da = a - v; let db = b - v; return select(b, a, dot(da, da) <= dot(db, db)); }
fn line(fine: bool) -> f32 {
  var mean = vec4f(0.0); for (var i = 0; i < 16; i++) { mean += B[i]; } mean /= 16.0; var C = mat4x4f(); for (var i = 0; i < 16; i++) { let d = B[i] - mean; C += mat4x4f(d * d.x, d * d.y, d * d.z, d * d.w); }
  let g = vec4f(C[0][0], C[1][1], C[2][2], C[3][3]); let most = max(max(g.x, g.y), max(g.z, g.w)); var v = C[3]; if (g.x == most) { v = C[0]; } else if (g.y == most) { v = C[1]; } else if (g.z == most) { v = C[2]; } v += 1e-4;
  for (var k = 0; k < 6; k++) { v = C * v; v /= max(length(v), 1e-9); } var lo = 1e9; var hi = -1e9; for (var i = 0; i < 16; i++) { let t = dot(B[i] - mean, v); lo = min(lo, t); hi = max(hi, t); }
  var e0 = mean + v * lo; var e1 = mean + v * hi; var best = 1e18; let steps = select(3.0, 15.0, fine); var J: array<u32, 16>;
  for (var k = 0; k < 3; k++) {
    var a = clamp(e0, vec4f(0.0), vec4f(255.0)); var b = clamp(e1, vec4f(0.0), vec4f(255.0)); if (fine) { a = shared7(a); b = shared7(b); } else { a = seven(a); b = seven(b); }
    let d = b - a; let L = max(dot(d, d), 1e-6); var err = 0.0; var aa = 0.0; var bb = 0.0; var ab = 0.0; var x = vec4f(0.0); var y = vec4f(0.0);
    for (var i = 0; i < 16; i++) { J[i] = u32(clamp(dot(B[i] - a, d) / L, 0.0, 1.0) * steps + 0.5); let w = select(W4[J[i] & 3u], W16[J[i]], fine) / 64.0; let r = floor(a + d * w + 0.5) - B[i]; err += dot(r, r); aa += (1.0 - w) * (1.0 - w); bb += w * w; ab += w * (1.0 - w); x += (1.0 - w) * B[i]; y += w * B[i]; }
    if (err < best) { best = err; E0 = a; E1 = b; I = J; } let det = aa * bb - ab * ab; if (det < 1e-6) { break; } e0 = (bb * x - ab * y) / det; e1 = (aa * y - ab * x) / det;
  }
  return best;
}
@compute @workgroup_size(4, 4) fn pack(@builtin(global_invocation_id) g0: vec3u) {
  let g = g0 + vec3u(0u, H.row, 0u);
  let across = max(1u, H.size / 4u); if (any(g.xy >= vec2u(across))) { return; } let last = vec2u(H.size - 1u); var P: array<vec4f, 16>;
  for (var i = 0u; i < 16u; i++) { var c = textureLoad(src, min(g.xy * 4u + vec2u(i & 3u, i >> 2u), last), 0); if (H.use_ == 1u) { c.a = min(1.0, c.a * H.gain); } P[i] = floor(c * 255.0 + 0.5); B[i] = P[i]; }
  var best = line(true); o = array<u32, 4>(0u, 0u, 0u, 0u); if (I[0] > 7u) { let t = E0; E0 = E1; E1 = t; for (var i = 0; i < 16; i++) { I[i] = 15u - I[i]; } }
  var u0 = vec4u(E0); var u1 = vec4u(E1); bits(64u, 0u, 7u); for (var c = 0u; c < 4u; c++) { bits(u0[c] >> 1u, 7u + c * 14u, 7u); bits(u1[c] >> 1u, 14u + c * 14u, 7u); } bits(u0.x & 1u, 63u, 1u); bits(u1.x & 1u, 64u, 1u); bits(I[0], 65u, 3u); for (var i = 1u; i < 16u; i++) { bits(I[i], 64u + i * 4u, 4u); }
  var block = o;
  for (var turn = 0u; turn < 4u; turn++) {
    if (best < 8.0) { break; } var S: array<f32, 16>; var lo = 255.0; var hi = 0.0;
    for (var i = 0; i < 16; i++) { var p = P[i]; if (turn == 1u) { p = p.agbr; } else if (turn == 2u) { p = p.rabg; } else if (turn == 3u) { p = p.rgab; } S[i] = p.a; lo = min(lo, p.a); hi = max(hi, p.a); B[i] = vec4f(p.rgb, 0.0); }
    let err = line(false); var one = 1e18; var K: array<u32, 16>; var M: array<u32, 16>; var s0 = lo; var s1 = hi; var a0 = lo; var a1 = hi;
    for (var k = 0; k < 3; k++) {
      let p0 = floor(clamp(s0, 0.0, 255.0) + 0.5); let p1 = floor(clamp(s1, 0.0, 255.0) + 0.5); let d = p1 - p0; var e = 0.0; var aa = 0.0; var bb = 0.0; var ab = 0.0; var x = 0.0; var y = 0.0;
      for (var i = 0; i < 16; i++) { M[i] = select(u32(clamp((S[i] - p0) / select(d, 1.0, abs(d) < 0.5), 0.0, 1.0) * 3.0 + 0.5), 0u, abs(d) < 0.5); let w = W4[M[i]] / 64.0; let r = floor(p0 + d * w + 0.5) - S[i]; e += r * r; aa += (1.0 - w) * (1.0 - w); bb += w * w; ab += w * (1.0 - w); x += (1.0 - w) * S[i]; y += w * S[i]; }
      if (e < one) { one = e; a0 = p0; a1 = p1; K = M; } let det = aa * bb - ab * ab; if (det < 1e-6) { break; } s0 = (bb * x - ab * y) / det; s1 = (aa * y - ab * x) / det;
    }
    if (err + one >= best) { continue; } best = err + one; if (I[0] > 1u) { let t = E0; E0 = E1; E1 = t; for (var i = 0; i < 16; i++) { I[i] = 3u - I[i]; } } if (K[0] > 1u) { let t = a0; a0 = a1; a1 = t; for (var i = 0; i < 16; i++) { K[i] = 3u - K[i]; } }
    o = array<u32, 4>(0u, 0u, 0u, 0u); u0 = vec4u(E0); u1 = vec4u(E1); bits(32u, 0u, 6u); bits(turn, 6u, 2u); for (var c = 0u; c < 3u; c++) { bits(u0[c] >> 1u, 8u + c * 14u, 7u); bits(u1[c] >> 1u, 15u + c * 14u, 7u); }
    bits(u32(a0), 50u, 8u); bits(u32(a1), 58u, 8u); bits(I[0], 66u, 1u); bits(K[0], 97u, 1u); for (var i = 1u; i < 16u; i++) { bits(I[i], 65u + i * 2u, 2u); bits(K[i], 96u + i * 2u, 2u); } block = o;
  }
  blocks[H.first + g.y * max(16u, across) + g.x] = vec4u(block[0], block[1], block[2], block[3]);
}
/** The mask of a cut-out picture: a line of 128 bits each, set where something is. */
@compute @workgroup_size(32) fn mask(@builtin(global_invocation_id) g: vec3u) {
  var l = vec4u(0u); for (var x = 0u; x < 128u; x++) { if (textureLoad(src, vec2u(x, g.x), 0).a >= 0.5) { l[x >> 5u] |= 1u << (x & 31u); } } blocks[g.x] = l;
}
