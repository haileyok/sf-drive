// One unit of the city (a cell or a thing at one level of detail) as it came over the line gets its full size and its place in the big lists. engine/tools/unitpack.ts wrote it and says what lies where.
struct How { nc: u32, nt: u32, nn: u32, mats: u32, toC: u32, toT: u32, toN: u32, begin: u32, count: u32, a: u32, b: u32, c: u32 }      // how many corners, triangles, nodes; where materials lie in `words`; first places; where this piece of the work begins, and how long it is
@group(0) @binding(0) var<uniform> H: How;
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> verts: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> tris: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> nodes: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> btris: array<vec4u>;
@group(0) @binding(6) var<storage, read> words: array<vec4u>;
@group(0) @binding(8) var<storage, read_write> clusters: array<vec4f>;   // two for every 128 triangles, by where they lie in `tris`: low corner and what kinds are among them, high corner (wgsl/cull.wgsl)
@group(0) @binding(7) var<storage, read_write> boxes: array<vec4f>;      // two for each node of this unit, while its tree is worked out
const HEAD = 48u; const NONE = 0xffffffffu;
fn byte(i: u32) -> u32 { return (raw[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
/** Number `i` of a list of `n`, whose four planes of bytes begin at byte `o`. */
fn plane(o: u32, n: u32, i: u32) -> u32 { let b = o + i; return byte(b) | (byte(b + n) << 8u) | (byte(b + n * 2u) << 16u) | (byte(b + n * 3u) << 24u); }
fn zag(v: u32) -> u32 { return (v >> 1u) ^ (0u - (v & 1u)); }
fn high_at() -> u32 { return HEAD + ((H.nc + 255u) >> 8u) * 12u; }
fn blocks_at() -> u32 { return high_at() + ((H.nt + 255u) >> 8u); }
fn bytes_at() -> u32 { return (blocks_at() + ((H.nn + 63u) >> 6u) * 3u) * 4u; }
fn lists_at() -> u32 { return bytes_at() + H.nc * 16u; }
fn tris_at() -> u32 { return lists_at() + (raw[42] + raw[43] + raw[44] + raw[45]) * 4u; }
fn kinds_at() -> u32 { return tris_at() + H.nt * 16u; }
@compute @workgroup_size(32) fn corners(@builtin(global_invocation_id) g: vec3u) {          // 256 each
  let n = H.nc; let bl = g.x + (H.begin >> 8u); if (bl * 256u >= n) { return; } let b = HEAD + bl * 12u; let step = exp2(f32(raw[b + 3u])) / 4096.0; let low = bitcast<vec3i>(vec3u(raw[b], raw[b + 1u], raw[b + 2u])); let uv0 = bitcast<vec2f>(vec2u(raw[b + 4u], raw[b + 5u])); let uvs = bitcast<vec2f>(vec2u(raw[b + 6u], raw[b + 7u])) * f32(1u << min(raw[47], 15u));
  let blunt = i32(1u << raw[46]); let o = bytes_at(); let m = o + n * 12u; var next = vec4u(raw[b + 8u], raw[b + 9u], raw[b + 10u], raw[b + 11u]); let count = vec4u(raw[42], raw[43], raw[44], raw[45]); let l0 = lists_at(); let lists = vec4u(l0, l0 + count.x * 4u, l0 + (count.x + count.y) * 4u, l0 + (count.x + count.y + count.z) * 4u); var q = vec3i(0);
  let fixed = raw[47] == 255u; let fine = exp2(f32(raw[b + 6u]) - 16.0); var qu = bitcast<vec2i>(vec2u(raw[b + 4u], raw[b + 5u]));        // uv in steps from the corner before; else in the older form
  for (var i = bl * 256u; i < min(n, bl * 256u + 256u); i++) {
    q += bitcast<vec3i>(vec3u(zag(plane(o, n, i)), zag(plane(o + n * 4u, n, i)), zag(plane(o + n * 8u, n, i)))); let k = (H.toC + i) * 2u;
    // as that of a corner shortly before, or its own
    let d = vec4u(byte(m + i), byte(m + n + i), byte(m + n * 2u + i), byte(m + n * 3u + i)); var normal: u32; var uv: vec2u; var colour: u32; var own: u32;
    if (d.x != 0u) { uv = verts[k + 1u - d.x * 2u].xy; } else if (fixed) { qu += bitcast<vec2i>(vec2u(zag(plane(lists.x, count.x, next.x)), zag(plane(lists.x, count.x, next.x + (count.x >> 1u))))); next.x++; uv = bitcast<vec2u>(vec2f(qu) * fine); } else { let c = plane(lists.x, count.x, next.x); next.x++; uv = bitcast<vec2u>(uv0 + vec2f(f32(c & 0xffffu), f32(c >> 16u)) * uvs); }
    if (d.y != 0u) { normal = verts[k - d.y * 2u].w; } else { let c = plane(lists.y, count.y, next.y); next.y++; let e = clamp(vec2i(i32(c << 16u) >> 16u, i32(c) >> 16u) * blunt, vec2i(-32767), vec2i(32767)); normal = (u32(e.x) & 0xffffu) | (u32(e.y) << 16u); }
    if (d.z != 0u) { colour = verts[k + 1u - d.z * 2u].z; } else { colour = plane(lists.z, count.z, next.z); next.z++; }
    if (d.w != 0u) { own = verts[k + 1u - d.w * 2u].w; } else { own = plane(lists.w, count.w, next.w); next.w++; }
    verts[k] = vec4u(bitcast<vec3u>(vec3f(low + q) * step), normal); verts[k + 1u] = vec4u(uv, colour, own);
  }
}
@compute @workgroup_size(32) fn triangles(@builtin(global_invocation_id) g: vec3u) {        // 256 each: each corner counted back from the newest so far
  let n = H.nt; let bl = g.x + (H.begin >> 8u); if (bl * 256u >= n) { return; } let o = tris_at(); var high = raw[high_at() + bl];
  for (var i = bl * 256u; i < min(n, bl * 256u + 256u); i++) {
    var t = vec3u(0u); for (var c = 0u; c < 3u; c++) { let d = plane(o + n * 4u * c, n, i); if (d == 0u) { t[c] = high; high++; } else { t[c] = high - d; } }
    tris[H.toT + i] = vec4u(t + H.toC, plane(o + n * 12u, n, i));
  }
}
@compute @workgroup_size(32) fn branches(@builtin(global_invocation_id) g: vec3u) {         // 64 nodes each: who hangs where; the boxes come later
  let n = H.nn; let bl = g.x + (H.begin >> 6u); if (bl * 64u >= n) { return; } let b = blocks_at() + bl * 3u; var child = raw[b]; var tri = raw[b + 1u]; var clip = raw[b + 2u]; let o = kinds_at(); let bases = o + n * 8u; let masks = bases + n * 4u;
  for (var i = bl * 64u; i < min(n, bl * 64u + 64u); i++) {
    var what = vec2u(0u); var inner = 0u; var some = 0u; for (var s = 0u; s < 8u; s++) { let k = byte(o + s * n + i); if (k == 0u) { continue; } var m = 32u | (24u + s); if (k == 4u) { inner |= 1u << s; } else { m = (((1u << k) - 1u) << 5u) | some; some += k; } what[s >> 2u] |= m << ((s & 3u) * 8u); }
    if (some > 0u) { tri += zag(plane(bases, n, i)); } let mask = byte(masks + i); let at = (H.toN + i) * 5u;
    nodes[at] = vec4u(clip, mask, 0u, inner << 24u); nodes[at + 1u] = vec4u(child, tri, what); child += countOneBits(inner); clip += countOneBits(mask);
  }
}
// what the rays test: two edges and a corner, with flags, material and number
fn corner(i: u32) -> vec3f { return bitcast<vec3f>(verts[i * 2u].xyz); }
@compute @workgroup_size(256) fn edges(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + H.begin; if (i >= H.nt) { return; } let q = tris[H.toT + i]; let A = corner(q.x); let o = (H.toT + i) * 3u;
  btris[o] = vec4u(bitcast<vec3u>(corner(q.y) - A), words[H.mats + q.w * 8u].y); btris[o + 1u] = vec4u(bitcast<vec3u>(corner(q.z) - A), q.w); btris[o + 2u] = vec4u(bitcast<vec3u>(A), H.toT + i);
}
/** The box round 128 triangles in a row, and whether some of them are solid (1), cut out (2) or glass (4). */
@compute @workgroup_size(32) fn bound(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + H.begin; let a = i * 128u; if (a >= H.nt) { return; } var lo = vec3f(1e30); var hi = vec3f(-1e30); var kinds = 0u;
  for (var t = a; t < min(a + 128u, H.nt); t++) { let o = (H.toT + t) * 3u; let A = bitcast<vec3f>(btris[o + 2u].xyz); let B = A + bitcast<vec3f>(btris[o].xyz); let C = A + bitcast<vec3f>(btris[o + 1u].xyz); lo = min(lo, min(A, min(B, C))); hi = max(hi, max(A, max(B, C))); let f = btris[o].w; kinds |= select(select(1u, 2u, (f & 1u) != 0u), 4u, (f & 4u) != 0u); }
  let at = ((H.toT >> 7u) + i) * 2u; clusters[at] = vec4f(lo, f32(kinds)); clusters[at + 1u] = vec4f(hi, 0.0);
}
/** The boxes of one tier of the tree, the lowest first: round a node's triangles, or round what the nodes below it have. */
@compute @workgroup_size(64) fn grow(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= H.count) { return; } let i = g.x + H.begin; let at = (H.toN + i) * 5u; let n0 = nodes[at]; let n1 = nodes[at + 1u]; let inner = n0.w >> 24u; let quads = kinds_at() + H.nn * 13u; let nq = raw[0]; let T = H.toT + n1.y;
  var lo = vec3f(1e30); var hi = vec3f(-1e30); var p: array<vec3f, 8>; var q: array<vec3f, 8>; var some = 0u;
  for (var k = 0u; k < 8u; k++) {
    let what = (select(n1.z, n1.w, k > 3u) >> ((k & 3u) * 8u)) & 255u; if (what == 0u) { continue; } var A = vec3f(1e30); var Z = vec3f(-1e30);
    if (((inner >> k) & 1u) != 0u) { let o = (n1.x + countOneBits(inner & ((1u << k) - 1u))) * 2u; A = boxes[o].xyz; Z = boxes[o + 1u].xyz; }
    else {
      let c = countOneBits(what >> 5u); for (var t = 0u; t < c; t++) { let v = tris[T + (what & 31u) + t]; let a = corner(v.x); let b = corner(v.y); let d = corner(v.z); A = min(A, min(a, min(b, d))); Z = max(Z, max(a, max(b, d))); }
      if (((n0.y >> k) & 1u) != 0u) { let e = quads + n0.x + countOneBits(n0.y & ((1u << k) - 1u)); let w = (Z - A) / 255.0; let cut0 = vec3f(f32(byte(e)), f32(byte(e + nq)), f32(byte(e + nq * 2u))) * w; let cut1 = vec3f(f32(byte(e + nq * 3u)), f32(byte(e + nq * 4u)), f32(byte(e + nq * 5u))) * w; A += cut0; Z -= cut1; }
      A -= 1e-4; Z += 1e-4;
    }
    p[k] = A; q[k] = Z; some |= 1u << k; lo = min(lo, A); hi = max(hi, Z);
  }
  boxes[i * 2u] = vec4f(lo, 0.0); boxes[i * 2u + 1u] = vec4f(hi, 0.0);
  let e = ceil(log2(max(hi - lo, vec3f(1e-5)) / 254.0)); let step = exp2(e); var w: array<u32, 12>;
  for (var k = 0u; k < 8u; k++) { if (((some >> k) & 1u) == 0u) { continue; } let x = k >> 2u; let sh = (k & 3u) * 8u; let l8 = vec3u(clamp(floor((p[k] - lo) / step), vec3f(0.0), vec3f(255.0))); let h8 = vec3u(clamp(ceil((q[k] - lo) / step), vec3f(0.0), vec3f(255.0))); for (var c = 0u; c < 3u; c++) { w[c * 2u + x] |= l8[c] << sh; w[6u + c * 2u + x] |= h8[c] << sh; } }
  let ex = vec3u(vec3i(e) + 127); nodes[at] = vec4u(bitcast<vec3u>(lo), ex.x | (ex.y << 8u) | (ex.z << 16u) | (inner << 24u)); nodes[at + 2u] = vec4u(w[0], w[1], w[2], w[3]); nodes[at + 3u] = vec4u(w[4], w[5], w[6], w[7]); nodes[at + 4u] = vec4u(w[8], w[9], w[10], w[11]);
}
