// Gives moving things their places for this frame: the matrix there and back, a small tree over them, and for the picture's memory the way from now to one frame ago.
struct Slot { m: array<vec4f, 3>, what: vec4u }                        // what: number of the mesh + 1 (0: empty), x, tint, 1 + number of its first bone in `back` (0: it is stiff)
struct How { slots: u32, inst: u32, table: u32, firstInst: u32, top: u32, words_: u32, b: u32, c: u32 }      // inst: where in `words` the things lie; table: the first of our places in the tree's list of things; top: node above all
@group(0) @binding(0) var<uniform> H: How;
@group(0) @binding(1) var<storage, read> now: array<Slot>;
@group(0) @binding(2) var<storage, read_write> was: array<Slot>;
@group(0) @binding(3) var<storage, read> meshes: array<vec4u>;          // three each: node, triangle, how many triangles, - | low corner | high corner
@group(0) @binding(4) var<storage, read_write> words: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> back: array<vec4f>;      // three rows for each slot: from where a point is now to where it was
@group(0) @binding(6) var<storage, read_write> box: array<vec4f>;       // two for each slot (w of the first: its key), then two for each node of the tree
@group(0) @binding(7) var<storage, read_write> nodes: array<vec4u>;
const N = 1024u;                                                        // slots, a power of two
fn inverse3(a: vec3f, b: vec3f, c: vec3f) -> array<vec3f, 3> { let x = cross(b, c); let y = cross(c, a); let z = cross(a, b); let d = 1.0 / dot(a, x); return array<vec3f, 3>(vec3f(x.x, y.x, z.x) * d, vec3f(x.y, y.y, z.y) * d, vec3f(x.z, y.z, z.z) * d); }
fn part1(v0: u32) -> u32 { var v = v0 & 1023u; v = (v | (v << 16u)) & 0x030000ffu; v = (v | (v << 8u)) & 0x0300f00fu; v = (v | (v << 4u)) & 0x030c30c3u; return (v | (v << 2u)) & 0x09249249u; }
@compute @workgroup_size(64) fn put(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= H.slots) { return; } let s = now[i]; let a = H.inst + i * 8u; let far = vec4f(1e18, 2e18, 3e18, 0.0);
  if (s.what.x == 0u) { box[i * 2u] = vec4f(far.xyz, bitcast<f32>(0x3fffffffu)); box[i * 2u + 1u] = far; was[i] = s; words[a + 7u] = vec4u(0u); return; }
  // the three rows are a, b, c: the inverse's columns are their cross products
  let r = inverse3(s.m[0].xyz, s.m[1].xyz, s.m[2].xyz); let t = vec3f(s.m[0].w, s.m[1].w, s.m[2].w); let k = (s.what.x - 1u) * 3u; let mesh = meshes[k]; let lo = bitcast<vec3f>(meshes[k + 1u].xyz); let hi = bitcast<vec3f>(meshes[k + 2u].xyz);
  for (var j = 0u; j < 3u; j++) { words[a + j] = bitcast<vec4u>(vec4f(r[j], -dot(r[j], t))); words[a + 3u + j] = bitcast<vec4u>(s.m[j]); }
  words[a + 6u] = vec4u(mesh.x, mesh.y, s.what.y, s.what.z); words[a + 7u] = vec4u(0u, s.what.w, mesh.z, 0u);
  let c = (lo + hi) * 0.5; let e = (hi - lo) * 0.5; var p: vec3f; var q: vec3f; for (var j = 0; j < 3; j++) { p[j] = dot(s.m[j].xyz, c) + s.m[j].w; q[j] = dot(abs(s.m[j].xyz), e) + 0.002; }
  let cell = vec3u(clamp((p + vec3f(512.0, 128.0, 512.0)) * vec3f(1.0, 4.0, 1.0), vec3f(0.0), vec3f(1023.0))); box[i * 2u] = vec4f(p - q, bitcast<f32>(part1(cell.x) | (part1(cell.y) << 1u) | (part1(cell.z) << 2u))); box[i * 2u + 1u] = vec4f(p + q, 0.0);
  // one frame ago: if the slot was empty or held something else, it stands still
  var o = was[i]; if (o.what.x == 0u) { o = s; } for (var j = 0; j < 3; j++) { let w = o.m[j]; let row = vec3f(dot(w.xyz, vec3f(r[0].x, r[1].x, r[2].x)), dot(w.xyz, vec3f(r[0].y, r[1].y, r[2].y)), dot(w.xyz, vec3f(r[0].z, r[1].z, r[2].z))); back[i * 3u + u32(j)] = vec4f(row, w.w - dot(row, t)); }
  // does it really move? Its middle counts: the light near what moves is remembered for a shorter time
  let c1 = vec4f(p, 1.0); let gone = vec3f(dot(back[i * 3u], c1), dot(back[i * 3u + 1u], c1), dot(back[i * 3u + 2u], c1)) - p; words[a + 7u] = vec4u(select(0u, 1u, dot(gone, gone) > 2.5e-7), s.what.w, mesh.z, 0u);
  was[i] = s;
}
// in the order of a curve through space, by counting how many come before
var<workgroup> order: array<u32, 1024>;
fn key(i: u32) -> u32 { return select(0x3fffffffu, bitcast<u32>(box[i * 2u].w), i < H.slots); }
@compute @workgroup_size(256) fn tree(@builtin(local_invocation_index) l: u32) {
  for (var i = l; i < N; i += 256u) { let mine = key(i); var n = 0u; for (var j = 0u; j < N; j++) { let other = key(j); n += select(0u, 1u, other < mine || (other == mine && j < i)); } order[n] = i; }
  workgroupBarrier();
  // two full trees with eight branches, each over half of them: 64 nodes over eight things each, 8 over those, one over all; each named by its place, so an empty one is only left out
  if (l < 128u) { let h = (l >> 6u) * 73u; join(h + (l & 63u) + 9u, 0u, l * 8u, true); } storageBarrier();
  if (l < 16u) { let h = (l >> 3u) * 73u; join(h + (l & 7u) + 1u, h + (l & 7u) * 8u + 9u, 0u, false); } storageBarrier();
  if (l < 2u) { join(l * 73u, l * 73u + 1u, 0u, false); }
  if (l == 0u) {
    for (var i = 0u; i < N; i++) { let at = H.words_ * 4u + H.table + i; words[at >> 2u][at & 3u] = H.firstInst + order[i]; }
    // above both what stands still and the two halves of what moves
    let a = H.top * 5u; nodes[a] = vec4u(bitcast<vec3u>(vec3f(-65536.0)), 136u | (136u << 8u) | (136u << 16u) | (7u << 24u)); nodes[a + 1u] = vec4u(1u, 0u, 56u | (57u << 8u) | (58u << 16u), 0u); nodes[a + 2u] = vec4u(0u); nodes[a + 3u] = vec4u(0u, 0u, 0xffffffu, 0u); nodes[a + 4u] = vec4u(0xffffffu, 0u, 0xffffffu, 0u);
  }
}
/** Where node `k` lies behind the topmost one: the two roots side by side after what stands still, then the rest of each. */
fn lies(k: u32) -> u32 { let h = k / 73u; let i = k % 73u; return select(4u + h * 72u + i - 1u, 2u + h, i == 0u); }
/** Makes node `k` of what moves (0: over the first half, 1..8, 9..72; 73 more for the second) from its eight branches: things from `first` on in the order, or nodes from `below` on. */
fn join(k: u32, below: u32, first: u32, things: bool) {
  var lo = vec3f(1e30); var hi = vec3f(-1e30); var a: array<vec3f, 8>; var b: array<vec3f, 8>; var some: array<bool, 8>;
  for (var i = 0u; i < 8u; i++) {
    var p: vec4f; var q: vec4f; if (things) { let s = order[first + i]; some[i] = s < H.slots; let o = select(0u, s, some[i]); p = box[o * 2u]; q = box[o * 2u + 1u]; } else { let o = N * 2u + (below + i) * 2u; p = box[o]; q = box[o + 1u]; some[i] = true; }
    some[i] = some[i] && p.x < 9e17; if (!some[i]) { continue; } a[i] = p.xyz; b[i] = q.xyz; lo = min(lo, a[i]); hi = max(hi, b[i]);
  }
  let any_ = lo.x <= hi.x; let o = N * 2u + k * 2u; box[o] = select(vec4f(1e18, 2e18, 3e18, 0.0), vec4f(lo, 0.0), any_); box[o + 1u] = box[o]; if (any_) { box[o + 1u] = vec4f(hi, 0.0); } else { lo = vec3f(0.0); hi = vec3f(0.0); }
  let e = ceil(log2(max(hi - lo, vec3f(1e-3)) / 254.0)); let g = exp2(e); var w: array<u32, 14>;
  for (var i = 0u; i < 8u; i++) { if (!some[i]) { continue; } let x = i >> 2u; let sh = (i & 3u) * 8u; w[x] |= (32u | select(24u + i, i, things)) << sh; let l8 = vec3u(clamp(floor((a[i] - lo) / g), vec3f(0.0), vec3f(255.0))); let h8 = vec3u(clamp(ceil((b[i] - lo) / g), vec3f(0.0), vec3f(255.0))); for (var c = 0u; c < 3u; c++) { w[2u + c * 2u + x] |= l8[c] << sh; w[8u + c * 2u + x] |= h8[c] << sh; } }
  let n = (H.top + lies(k)) * 5u; let q = vec3u(vec3i(e) + 127); let to = select(lies(below), 0u, things);
  nodes[n] = vec4u(bitcast<vec3u>(lo), q.x | (q.y << 8u) | (q.z << 16u) | select(0xff000000u, 0u, things)); nodes[n + 1u] = vec4u(to, H.table + first, w[0], w[1]); nodes[n + 2u] = vec4u(w[2], w[3], w[4], w[5]); nodes[n + 3u] = vec4u(w[6], w[7], w[8], w[9]); nodes[n + 4u] = vec4u(w[10], w[11], w[12], w[13]);
}
