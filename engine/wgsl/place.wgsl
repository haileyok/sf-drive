// Gives moving things their places for this frame: the matrix there and back, a small tree of twos over them, and for the picture's memory the way from now to one frame ago.
struct Slot { m: array<vec4f, 3>, what: vec4u }                        // what: number of the mesh + 1 (0: empty), x, tint, -
struct How { slots: u32, inst: u32, tree: u32, firstInst: u32, firstNode: u32, a: u32, b: u32, c: u32 }      // inst, tree: where in `words` they lie; the firsts: their numbers as rays count them
@group(0) @binding(0) var<uniform> H: How;
@group(0) @binding(1) var<storage, read> now: array<Slot>;
@group(0) @binding(2) var<storage, read_write> was: array<Slot>;
@group(0) @binding(3) var<storage, read> meshes: array<vec4u>;          // three each: node, triangle, -, - | low corner | high corner
@group(0) @binding(4) var<storage, read_write> words: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> back: array<vec4f>;      // three rows for each slot: from where a point is now to where it was
@group(0) @binding(6) var<storage, read_write> box: array<vec4f>;       // two for each slot (w of the first: its key), then two for each node of the tree
const N = 512u;                                                         // slots, a power of two
fn inverse3(a: vec3f, b: vec3f, c: vec3f) -> array<vec3f, 3> { let x = cross(b, c); let y = cross(c, a); let z = cross(a, b); let d = 1.0 / dot(a, x); return array<vec3f, 3>(vec3f(x.x, y.x, z.x) * d, vec3f(x.y, y.y, z.y) * d, vec3f(x.z, y.z, z.z) * d); }
fn part1(v0: u32) -> u32 { var v = v0 & 1023u; v = (v | (v << 16u)) & 0x030000ffu; v = (v | (v << 8u)) & 0x0300f00fu; v = (v | (v << 4u)) & 0x030c30c3u; return (v | (v << 2u)) & 0x09249249u; }
@compute @workgroup_size(64) fn put(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= H.slots) { return; } let s = now[i]; let a = H.inst + i * 8u; let far = vec4f(1e18, 2e18, 3e18, 0.0);
  if (s.what.x == 0u) { box[i * 2u] = vec4f(far.xyz, bitcast<f32>(0x3fffffffu)); box[i * 2u + 1u] = far; was[i] = s; return; }
  // the three rows are a, b, c: the inverse's columns are their cross products
  let r = inverse3(s.m[0].xyz, s.m[1].xyz, s.m[2].xyz); let t = vec3f(s.m[0].w, s.m[1].w, s.m[2].w); let k = (s.what.x - 1u) * 3u; let mesh = meshes[k]; let lo = bitcast<vec3f>(meshes[k + 1u].xyz); let hi = bitcast<vec3f>(meshes[k + 2u].xyz);
  for (var j = 0u; j < 3u; j++) { words[a + j] = bitcast<vec4u>(vec4f(r[j], -dot(r[j], t))); words[a + 3u + j] = bitcast<vec4u>(s.m[j]); }
  words[a + 6u] = vec4u(mesh.x, mesh.y, s.what.y, s.what.z); words[a + 7u] = vec4u(0u);
  let c = (lo + hi) * 0.5; let e = (hi - lo) * 0.5; var p: vec3f; var q: vec3f; for (var j = 0; j < 3; j++) { p[j] = dot(s.m[j].xyz, c) + s.m[j].w; q[j] = dot(abs(s.m[j].xyz), e) + 0.002; }
  let cell = vec3u(clamp((p + vec3f(512.0, 128.0, 512.0)) * vec3f(1.0, 4.0, 1.0), vec3f(0.0), vec3f(1023.0))); box[i * 2u] = vec4f(p - q, bitcast<f32>(part1(cell.x) | (part1(cell.y) << 1u) | (part1(cell.z) << 2u))); box[i * 2u + 1u] = vec4f(p + q, 0.0);
  // one frame ago: if the slot was empty or held something else, it stands still
  var o = was[i]; if (o.what.x == 0u) { o = s; } for (var j = 0; j < 3; j++) { let w = o.m[j]; let row = vec3f(dot(w.xyz, vec3f(r[0].x, r[1].x, r[2].x)), dot(w.xyz, vec3f(r[0].y, r[1].y, r[2].y)), dot(w.xyz, vec3f(r[0].z, r[1].z, r[2].z))); back[i * 3u + u32(j)] = vec4f(row, w.w - dot(row, t)); }
  // does it really move? Its middle counts: the light near what moves is remembered for a shorter time
  let c1 = vec4f(p, 1.0); let gone = vec3f(dot(back[i * 3u], c1), dot(back[i * 3u + 1u], c1), dot(back[i * 3u + 2u], c1)) - p; words[a + 7u] = vec4u(select(0u, 1u, dot(gone, gone) > 2.5e-7), 0u, 0u, 0u);
  was[i] = s;
}
// in the order of a curve through space, by counting how many come before
var<workgroup> order: array<u32, 512>;
fn key(i: u32) -> u32 { return select(0x3fffffffu, bitcast<u32>(box[i * 2u].w), i < H.slots); }
@compute @workgroup_size(256) fn tree(@builtin(local_invocation_index) l: u32) {
  for (var i = l; i < N; i += 256u) { let mine = key(i); var n = 0u; for (var j = 0u; j < N; j++) { let other = key(j); n += select(0u, 1u, other < mine || (other == mine && j < i)); } order[n] = i; }
  workgroupBarrier(); let T = N * 2u;
  // a full tree: the children of k are 2k + 1 and 2k + 2, the leaves are the last 512
  for (var i = l; i < N; i += 256u) { let s = order[i]; let k = T + (N - 1u + i) * 2u; let ok = s < H.slots; box[k] = select(vec4f(1e18, 2e18, 3e18, 0.0), box[s * 2u], ok); box[k + 1u] = select(vec4f(1e18, 2e18, 3e18, 0.0), box[s * 2u + 1u], ok); }
  storageBarrier();
  for (var n = N / 2u; n >= 1u; n >>= 1u) {
    for (var i = l; i < n; i += 256u) { let k = n - 1u + i; let a = T + (2u * k + 1u) * 2u; let none = box[a + 2u].x > 9e17; box[T + k * 2u] = select(min(box[a], box[a + 2u]), box[a], none); box[T + k * 2u + 1u] = select(max(box[a + 1u], box[a + 3u]), box[a + 1u], none); }
    storageBarrier();
  }
  for (var k = l; k < N - 1u; k += 256u) { let c = 2u * k + 1u; let a = T + c * 2u; let o = H.tree + (k + 1u) * 4u; words[o] = vec4u(bitcast<vec3u>(box[a].xyz), child(c)); words[o + 1u] = vec4u(bitcast<vec3u>(box[a + 1u].xyz), child(c + 1u)); words[o + 2u] = vec4u(bitcast<vec3u>(box[a + 2u].xyz), 0u); words[o + 3u] = vec4u(bitcast<vec3u>(box[a + 3u].xyz), 0u); }
  // above both: on the left what stands still, on the right what moves
  if (l == 0u) { let o = H.tree; words[o] = vec4u(bitcast<vec3u>(vec3f(-1e5)), 0u); words[o + 1u] = vec4u(bitcast<vec3u>(vec3f(1e5)), H.firstNode + 1u); words[o + 2u] = vec4u(bitcast<vec3u>(box[T].xyz), 0u); words[o + 3u] = vec4u(bitcast<vec3u>(box[T + 1u].xyz), 0u); }
}
fn child(k: u32) -> u32 { if (k >= N - 1u) { return 0x80000000u | (H.firstInst + order[k - (N - 1u)]); } return H.firstNode + 1u + k; }
