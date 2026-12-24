/** What was drawn there (wgsl/draw.wgsl; `id` isn't 0), as if the ray had found it. A ray that runs a hair beside the triangle meets its nearest edge. */
fn drawn(id: u32, eye: vec3f, d: vec3f) -> Found {
  let e = lists[(id - 1u) >> 7u]; var f: Found; f.tri = e.y + ((id - 1u) & 127u); f.inst = e.x & 0x1ffffu; let ii = env.at0.x + f.inst * 8u; let r0 = bitcast<vec4f>(words[ii]); let r1 = bitcast<vec4f>(words[ii + 1u]); let r2 = bitcast<vec4f>(words[ii + 2u]);
  let O = vec3f(dot(r0, vec4f(eye, 1.0)), dot(r1, vec4f(eye, 1.0)), dot(r2, vec4f(eye, 1.0))); let D = vec3f(dot(r0.xyz, d), dot(r1.xyz, d), dot(r2.xyz, d)); let k = f.tri * 3u; let e1 = bitcast<vec3f>(btris[k].xyz); let e2 = bitcast<vec3f>(btris[k + 1u].xyz); let A = bitcast<vec3f>(btris[k + 2u].xyz);
  let P = cross(D, e2); let det = dot(e1, P); let id_ = 1.0 / det; let T = O - A; let Q = cross(T, e1); let u = dot(T, P) * id_; let v = dot(D, Q) * id_; f.t = dot(e2, Q) * id_; f.u = u; f.v = v;
  if (!(u >= 0.0 && v >= 0.0 && u + v <= 1.0 && f.t > 0.0)) { let ok = abs(det) > 1e-20; f.u = clamp(select(0.33, u, ok), 0.0, 1.0); f.v = clamp(select(0.33, v, ok), 0.0, 1.0 - f.u); f.t = max(1e-3, dot(A + e1 * f.u + e2 * f.v - O, D) / dot(D, D)); }
  return f;
}
/** What was drawn at a place of the picture. Where the ground doesn't close (two levels of it meet) one would see the sky below the horizon: there the nearest thing that stands still goes on. */
fn drawn_at(q: vec2u, d: vec3f) -> u32 {
  let v = textureLoad(vis, q, 0).x; if (v != 0u || d.y > -0.015) { return v; } let n = vec2i(env.full.xy) - 1;
  for (var k = 0u; k < 28u; k++) { let r = i32(2u << (k >> 2u)); if (r > 128) { break; } let o = select(vec2i(select(-r, r, (k & 1u) == 1u), 0), vec2i(0, select(-r, r, (k & 1u) == 1u)), (k & 2u) != 0u); let w = textureLoad(vis, clamp(vec2i(q) + o, vec2i(0), n), 0).x; if (w != 0u && (lists[(w - 1u) >> 7u].x & 0x1ffffu) < env.moving) { return w; } } return 0u;
}
