// What came small over the line gets its full size here (engine/tools/ship.ts wrote it).
struct How { count: u32, first: u32, kind: u32, spare: u32 }
@group(0) @binding(0) var<uniform> H: How;
@group(0) @binding(1) var<storage, read> from_: array<u32>;
@group(0) @binding(2) var<storage, read_write> to: array<u32>;
@group(0) @binding(3) var<storage, read> blocks: array<vec4u>;
@group(0) @binding(4) var<storage, read> v: array<u32>;
@group(0) @binding(5) var<storage, read> t: array<vec4u>;
// words that came as four planes of bytes, the lowest first
fn byte(i: u32) -> u32 { return (from_[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
@compute @workgroup_size(256) fn weave(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) l: u32) {
  let i = (w.x + w.y * 32768u) * 256u + l; let n = H.count; if (i >= n) { return; } to[H.first + i] = byte(i) | (byte(n + i) << 8u) | (byte(n * 2u + i) << 16u) | (byte(n * 3u + i) << 24u);
}
// nodes come with all their first words, then all their second ones
@compute @workgroup_size(256) fn turn(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) l: u32) { let i = (w.x + w.y * 32768u) * 256u + l; if (i >= H.count) { return; } let n = H.count / 20u; to[(i % n) * 20u + i / n] = from_[i]; }
// corners: 6 words each in planes of one word after the other, 256 to a block; a block says where its corner lies, how coarse its grid is, and what its uv span
@compute @workgroup_size(256) fn corners(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) l: u32) {
  let i = (w.x + w.y * 32768u) * 256u + l; if (i >= H.count) { return; } let n = H.count; let b0 = blocks[(i >> 8u) * 2u]; let b1 = bitcast<vec4f>(blocks[(i >> 8u) * 2u + 1u]);
  let a = from_[i]; let b = from_[n + i]; let q = vec3u(a & 0x1fffffu, (a >> 21u) | ((b & 0x3ffu) << 11u), (b >> 10u) & 0x1fffffu); let g = exp2(f32(b0.w)) / 4096.0; let p = vec3f(bitcast<vec3i>(b0.xyz) + vec3i(q)) * g;
  let c = from_[n * 2u + i]; let uv = b1.xy + vec2f(f32(c & 0xffffu), f32(c >> 16u)) * b1.zw; let o = i * 8u;
  to[o] = bitcast<u32>(p.x); to[o + 1u] = bitcast<u32>(p.y); to[o + 2u] = bitcast<u32>(p.z); to[o + 3u] = from_[n * 3u + i]; to[o + 4u] = bitcast<u32>(uv.x); to[o + 5u] = bitcast<u32>(uv.y); to[o + 6u] = from_[n * 4u + i]; to[o + 7u] = from_[n * 5u + i];
}
// triangles: 4 words each: the first corner counted from the block's lowest, the others from the first, the material
fn zag(v: u32) -> u32 { return (v >> 1u) ^ (0u - (v & 1u)); }
@compute @workgroup_size(256) fn triangles(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) l: u32) {
  let i = (w.x + w.y * 32768u) * 256u + l; if (i >= H.count) { return; } let n = H.count; let a = from_[i] + blocks[(i >> 8u) >> 2u][(i >> 8u) & 3u]; let o = i * 4u;
  to[o] = a; to[o + 1u] = a + zag(from_[n + i]); to[o + 2u] = a + zag(from_[n * 2u + i]); to[o + 3u] = from_[n * 3u + i];
}
// what the rays test: two edges and a corner, with flags, material and number
@compute @workgroup_size(256) fn edges(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) l: u32) {
  let i = (w.x + w.y * 32768u) * 256u + l; if (i >= H.count) { return; } let q = t[i]; let A = corner(q.x); let B = corner(q.y) - A; let C = corner(q.z) - A; let o = i * 12u;
  to[o] = bitcast<u32>(B.x); to[o + 1u] = bitcast<u32>(B.y); to[o + 2u] = bitcast<u32>(B.z); to[o + 3u] = from_[q.w * 32u + 1u]; to[o + 4u] = bitcast<u32>(C.x); to[o + 5u] = bitcast<u32>(C.y); to[o + 6u] = bitcast<u32>(C.z); to[o + 7u] = q.w;
  to[o + 8u] = bitcast<u32>(A.x); to[o + 9u] = bitcast<u32>(A.y); to[o + 10u] = bitcast<u32>(A.z); to[o + 11u] = i;
}
fn corner(i: u32) -> vec3f { return bitcast<vec3f>(vec3u(v[i * 8u], v[i * 8u + 1u], v[i * 8u + 2u])); }
