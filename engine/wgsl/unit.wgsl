// One unit of the city (a cell or a thing at one level of detail) as it came over the line gets its full size and its place in the big lists. engine/tools/cells.ts wrote it:
// blocks of corners, blocks of triangles, then corners, triangles and nodes with each word in four planes of bytes, all lowest bytes first.
struct How { nc: u32, nt: u32, nn: u32, mats: u32, toC: u32, toT: u32, toN: u32, begin: u32 }      // how many corners, triangles, nodes; where materials lie in `words`; first places; where this piece of the work begins
@group(0) @binding(0) var<uniform> H: How;
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> verts: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> tris: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> nodes: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> btris: array<vec4u>;
@group(0) @binding(6) var<storage, read> words: array<vec4u>;
fn byte(i: u32) -> u32 { return (raw[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
/** Word `i` of the `w`th list of `n` words, from word `o` on. */
fn plane(o: u32, n: u32, w: u32, i: u32) -> u32 { let b = (o + w * n) * 4u + i; return byte(b) | (byte(b + n) << 8u) | (byte(b + n * 2u) << 16u) | (byte(b + n * 3u) << 24u); }
fn blocksC() -> u32 { return ((H.nc + 255u) >> 8u) * 8u; }
const WORDS = 7u;                                                        // of a corner: x, y, z as steps from the one before in its block, uv, normal, colour, its own word
fn startC() -> u32 { return blocksC() + ((H.nt + 255u) >> 8u); }
fn zag(v: u32) -> u32 { return (v >> 1u) ^ (0u - (v & 1u)); }
@compute @workgroup_size(32) fn corners(@builtin(global_invocation_id) g: vec3u) {          // one block each
  let n = H.nc; let bl = g.x + (H.begin >> 8u); let b = bl * 8u; let o = startC(); if (bl * 256u >= n) { return; } let step = exp2(f32(raw[b + 3u])) / 4096.0; let low = bitcast<vec3i>(vec3u(raw[b], raw[b + 1u], raw[b + 2u])); let uv0 = bitcast<vec2f>(vec2u(raw[b + 4u], raw[b + 5u])); let uvs = bitcast<vec2f>(vec2u(raw[b + 6u], raw[b + 7u])); var q = vec3i(0);
  for (var i = bl * 256u; i < min(n, bl * 256u + 256u); i++) {
    q += bitcast<vec3i>(vec3u(zag(plane(o, n, 0u, i)), zag(plane(o, n, 1u, i)), zag(plane(o, n, 2u, i)))); let c = plane(o, n, 3u, i); let uv = uv0 + vec2f(f32(c & 0xffffu), f32(c >> 16u)) * uvs;
    let k = (H.toC + i) * 2u; verts[k] = vec4u(bitcast<vec3u>(vec3f(low + q) * step), plane(o, n, 4u, i)); verts[k + 1u] = vec4u(bitcast<vec2u>(uv), plane(o, n, 5u, i), plane(o, n, 6u, i));
  }
}
@compute @workgroup_size(256) fn triangles(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + H.begin; let n = H.nt; if (i >= n) { return; } let o = startC() + H.nc * WORDS; let a = plane(o, n, 0u, i) + raw[blocksC() + (i >> 8u)] + H.toC;
  tris[H.toT + i] = vec4u(a, a + zag(plane(o, n, 1u, i)), a + zag(plane(o, n, 2u, i)), plane(o, n, 3u, i));
}
@compute @workgroup_size(64) fn branches(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + H.begin; let n = H.nn; if (i >= n) { return; } let o = startC() + H.nc * WORDS + H.nt * 4u;
  for (var k = 0u; k < 5u; k++) { nodes[(H.toN + i) * 5u + k] = vec4u(plane(o, n, k * 4u, i), plane(o, n, k * 4u + 1u, i), plane(o, n, k * 4u + 2u, i), plane(o, n, k * 4u + 3u, i)); }
}
// what the rays test: two edges and a corner, with flags, material and number
fn corner(i: u32) -> vec3f { return bitcast<vec3f>(verts[i * 2u].xyz); }
@compute @workgroup_size(256) fn edges(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + H.begin; if (i >= H.nt) { return; } let q = tris[H.toT + i]; let A = corner(q.x); let o = (H.toT + i) * 3u;
  btris[o] = vec4u(bitcast<vec3u>(corner(q.y) - A), words[H.mats + q.w * 8u].y); btris[o + 1u] = vec4u(bitcast<vec3u>(corner(q.z) - A), q.w); btris[o + 2u] = vec4u(bitcast<vec3u>(A), H.toT + i);
}
