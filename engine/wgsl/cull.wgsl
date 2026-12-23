// Which blocks of 128 triangles are drawn (src/raster.ts). What is outside the picture or hidden goes; hidden is what lies behind the farthest thing that was drawn there one frame ago (first round), and
// what that throws out is asked again once this frame's own near things stand (second round), so nothing is missing where one has just come round a corner.
struct How { from_: u32, round: u32, still: u32, levels: u32 }                  // from_: which list is worked through; still: how many things stand still
@group(2) @binding(0) var<uniform> how: How;
@group(2) @binding(1) var<storage, read_write> pairs: array<vec2u>;              // thing | triangles - 1 << 17, first triangle: of what stands still, then of what moves
@group(2) @binding(2) var<storage, read_write> tally: array<atomic<u32>>;        // how many pairs of either and how many to ask again | from 4 on: jobs, three each | from 16 on: four for each drawing: round * 3 + kind
@group(2) @binding(3) var<storage, read_write> lists: array<vec2u>;              // what is drawn, by round and kind, then what is asked again
@group(2) @binding(4) var<storage, read> clusters: array<vec4f>;
@group(2) @binding(5) var<storage, read> counts: array<u32>;
@group(2) @binding(6) var far_: texture_2d<f32>;                                // nearness (env.more.w / distance along the view) of the farthest thing in each square, in steps of half the size
const STILL = 524288u; const MOVE = 131072u; const EACH = 262144u; const AGAIN = EACH * 6u;
/** Every thing's blocks. */
@compute @workgroup_size(64) fn spread_(@builtin(global_invocation_id) g: vec3u) {
  let moves = how.from_ == 1u; var inst = g.x; var n = 0u; if (moves) { if (g.x >= 1024u) { return; } inst += env.moving; n = words[env.at0.x + inst * 8u + 7u].z; } else { if (g.x >= how.still) { return; } n = counts[g.x]; }
  if (n == 0u) { return; } let blocks = (n + 127u) >> 7u; let at = atomicAdd(&tally[how.from_], blocks); let first = words[env.at0.x + inst * 8u + 6u].y; let most = select(STILL, MOVE, moves); let to = select(0u, STILL, moves);
  for (var k = 0u; k < blocks && at + k < most; k++) { pairs[to + at + k] = vec2u(inst | ((min(128u, n - k * 128u) - 1u) << 17u), first + k * 128u); }
}
@compute @workgroup_size(1) fn jobs() {
  for (var k = 0u; k < 3u; k++) { let n = min(atomicLoad(&tally[k]), select(MOVE, STILL, k == 0u)); atomicStore(&tally[4u + k * 3u], (n + 63u) >> 6u); atomicStore(&tally[5u + k * 3u], 1u); atomicStore(&tally[6u + k * 3u], 1u); }
}
fn hidden(c: vec3f, h: vec3f, E: vec3f, R: vec3f, U: vec3f, A: vec3f) -> bool {
  let r = R / dot(R, R); let u = U / dot(U, U); var lo = vec2f(1e9); var hi = vec2f(-1e9); var z = 1e9;
  for (var k = 0u; k < 8u; k++) { let p = c + h * select(vec3f(-1.0), vec3f(1.0), (vec3u(k, k >> 1u, k >> 2u) & vec3u(1u)) == vec3u(1u)) - E; let q = dot(p, A); if (q < env.more.w * 2.0) { return false; } let s = vec2f(dot(p, r), -dot(p, u)) / q; lo = min(lo, s); hi = max(hi, s); z = min(z, q); }
  if (any(lo < vec2f(-1.0)) || any(hi > vec2f(1.0))) { if (how.round == 0u || any(hi < vec2f(-1.0)) || any(lo > vec2f(1.0))) { return false; } }     // what wasn't in the picture is not known
  let S = vec2f(textureDimensions(far_, 0)); let pad = 1.5 / env.full.xy; let a = clamp(lo * 0.5 + 0.5 - pad, vec2f(0.0), vec2f(1.0)); let b = clamp(hi * 0.5 + 0.5 + pad, vec2f(0.0), vec2f(1.0)); let w = (b - a) * S;
  let l = min(u32(ceil(log2(max(max(w.x, w.y), 1.0)))), how.levels - 1u); let D = textureDimensions(far_, l); let i = min(vec2u(a * vec2f(D)), D - 1u); let j = min(vec2u(b * vec2f(D)), D - 1u);
  let f = min(min(textureLoad(far_, i, l).x, textureLoad(far_, j, l).x), min(textureLoad(far_, vec2u(i.x, j.y), l).x, textureLoad(far_, vec2u(j.x, i.y), l).x)); return env.more.w / z < f * 0.999;
}
fn note(round: u32, kind: u32, e: vec2u) { let k = round * 3u + kind; let at = atomicAdd(&tally[17u + k * 4u], 1u); if (at < EACH) { lists[k * EACH + at] = e; } }
@compute @workgroup_size(64) fn cull(@builtin(global_invocation_id) g: vec3u) {
  let n = atomicLoad(&tally[how.from_]); if (g.x >= n) { return; } var e: vec2u; if (how.from_ == 2u) { if (g.x >= EACH) { return; } e = lists[AGAIN + g.x]; } else { if (g.x >= select(STILL, MOVE, how.from_ == 1u)) { return; } e = pairs[select(0u, STILL, how.from_ == 1u) + g.x]; }
  let ii = env.at0.x + (e.x & 0x1ffffu) * 8u; let w7 = words[ii + 7u]; let moves = (e.x & 0x1ffffu) >= env.moving; let m0 = bitcast<vec4f>(words[ii + 3u]); let m1 = bitcast<vec4f>(words[ii + 4u]); let m2 = bitcast<vec4f>(words[ii + 5u]); var c: vec3f; var h: vec3f; var kinds = 0u;
  if (moves && w7.y != 0u) { c = vec3f(m0.w, m1.w + 0.95, m2.w); h = vec3f(1.2); kinds = 3u; }                                          // a body that bends has no boxes of its own
  else { let k = (e.y >> 7u) * 2u; let a = clusters[k]; let b = clusters[k + 1u]; kinds = u32(a.w); let p = vec4f((a.xyz + b.xyz) * 0.5, 1.0); let q = (b.xyz - a.xyz) * 0.5; c = vec3f(dot(m0, p), dot(m1, p), dot(m2, p)); h = vec3f(dot(abs(m0.xyz), q), dot(abs(m1.xyz), q), dot(abs(m2.xyz), q)) + 1e-3; }
  let v = c - env.eye.xyz; let A = env.ahead.xyz; let R = env.right.xyz; let U = env.up.xyz; if (dot(v, A) + dot(abs(A), h) < env.more.w) { return; }
  let a = A * dot(R, R); let b = A * dot(U, U); for (var k = 0; k < 4; k++) { let N = select(b, a, k < 2) + select(U, R, k < 2) * select(-1.0, 1.0, (k & 1) == 1); if (dot(v, N) + dot(abs(N), h) < 0.0) { return; } }
  if (how.round == 0u) { if (env.live.y < 0.5 && hidden(c, h, env.wasEye.xyz, env.wasRight.xyz, env.wasUp.xyz, env.wasAhead.xyz)) { let at = atomicAdd(&tally[2], 1u); if (at < EACH) { lists[AGAIN + at] = e; } return; } }
  else if (hidden(c, h, env.eye.xyz, R, U, A)) { return; }
  // of a cell that has given way in part every triangle is looked at piece by piece, like what is cut out
  let holed = !moves && w7.w != 0u; if ((kinds & 1u) != 0u && !holed) { note(how.round, 0u, e); } if ((kinds & 2u) != 0u || (holed && (kinds & 1u) != 0u)) { note(how.round, 1u, e); } if ((kinds & 4u) != 0u) { note(how.round, 2u, e); }
}
