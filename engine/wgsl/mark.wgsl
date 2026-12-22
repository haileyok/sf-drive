// Which triangles does anybody inside the block ever see? Rays from random places in the open, through glass, and on for two more bounces; what they hit gets a mark.
@group(2) @binding(0) var<storage, read_write> marks: array<atomic<u32>>;       // one bit for 16 triangles in a row, then one for every instance
@group(2) @binding(1) var<storage, read> floor_: array<f32>;                     // 513 x 513 heights, 2 m apart
// what is seen from where: for each of 10 x 8 squares of 32 m in the block, how often a look ended in each of 64 x 64 squares of 64 m round the origin
@group(2) @binding(2) var<storage, read_write> sight: array<atomic<u32>>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  sample_ = u32(env.frame) * 4096u + g.y; seed = hashu(hashu(g.x + g.y * 65536u) ^ hashu(u32(env.frame) + 77u)); dim_ = 0u; let a = vec2f(f32(hashu(seed + 1u)), f32(hashu(seed + 2u))) * 2.3283064e-10; let b = vec2f(f32(hashu(seed + 3u)), f32(hashu(seed + 4u))) * 2.3283064e-10; let c = f32(hashu(seed + 5u)) * 2.3283064e-10;
  let xz = vec2f(mix(-130.0, 130.0, a.x), mix(-125.0, 125.0, a.y)); let i = vec2u(clamp(xz * 0.5 + 256.0, vec2f(0.0), vec2f(511.0))); let h = max(floor_[i.y * 513u + i.x], floor_[i.y * 513u + i.x + 1u]); var o = vec3f(xz.x, h + select(mix(0.5, 2.4, c * 1.11), mix(2.4, 9.0, c * 10.0 - 9.0), c > 0.9), xz.y);
  spread = vec2f(0.0, 0.001); let up = closest(o, vec3f(0.0, 1.0, 0.0), 1e30); if (up.tri != NONE && (words[env.at0.y + tris[up.tri].w * 8u].y & (THIN | CUTOUT)) == 0u && up.t < 60.0) { return; }     // inside a house
  // more rays go flat: there is most to see
  let z = select(b.x * 2.0 - 1.0, (b.x * 2.0 - 1.0) * 0.12, (seed & 3u) != 0u); let r = sqrt(max(0.0, 1.0 - z * z)); var d = vec3f(r * cos(b.y * 2.0 * PI), z, r * sin(b.y * 2.0 * PI)); let n = arrayLength(&marks) * 32u;
  var solid = 0; let from_ = vec2u(clamp(vec2i(floor(o.xz / 32.0)) + vec2i(5, 4), vec2i(0), vec2i(9, 7)));
  for (var k = 0; k < 9 && solid < 3; k++) {
    let f = closest(o, d, 1e30); if (f.tri == NONE) { return; } let t = f.tri >> 4u; atomicOr(&marks[t >> 5u], 1u << (t & 31u)); let q = env.size.w + f.inst; if (q < n) { atomicOr(&marks[q >> 5u], 1u << (q & 31u)); }
    let H = hit_of(f, o, d, 0.01); if ((words[env.at0.y + H.mat * 8u].y & GLASS) != 0u) { if ((hashu(seed + u32(k) * 77u) & 3u) == 0u) { d = reflect(d, H.ng); o = away(H.p, H.ng); } else { o = away(H.p, -H.ng); } continue; }
    if (solid == 0) { let to = vec2u(clamp(vec2i(floor(H.p.xz / 64.0)) + 32, vec2i(0), vec2i(63))); atomicAdd(&sight[(from_.y * 10u + from_.x) * 4096u + to.y * 64u + to.x], 1u); }
    solid++; let e = vec2f(f32(hashu(seed + 11u + u32(k) * 5u)), f32(hashu(seed + 12u + u32(k) * 5u))) * 2.3283064e-10; o = away(H.p, H.ng); d = select(basis(H.ng) * cosine(e), reflect(d, H.ng), (seed & 7u) == 1u);
  }
}
