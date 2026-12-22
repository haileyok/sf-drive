// Which triangles does anybody inside the block ever see? Rays from random places in the open, through glass, and on for two more bounces; what they hit gets a mark.
@group(2) @binding(0) var<storage, read_write> marks: array<atomic<u32>>;       // one bit for 16 triangles in a row, then one for every instance
@group(2) @binding(1) var<storage, read> eyes: array<vec4f>;                   // places where one can stand (tools/eyes.ts)
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  sample_ = u32(env.frame) * 4096u + g.y; seed = hashu(hashu(g.x + g.y * 65536u) ^ hashu(u32(env.frame) + 77u)); dim_ = 0u; let a = vec2f(f32(hashu(seed + 1u)), f32(hashu(seed + 2u))) * 2.3283064e-10; let b = vec2f(f32(hashu(seed + 3u)), f32(hashu(seed + 4u))) * 2.3283064e-10; let c = f32(hashu(seed + 5u)) * 2.3283064e-10;
  let e0 = eyes[min(u32(a.x * f32(arrayLength(&eyes))), arrayLength(&eyes) - 1u)]; var o = vec3f(e0.x + a.y * 0.25 - 0.125, e0.y + select(mix(0.5, 2.4, c * 1.18), select(mix(2.4, 9.0, c * 10.0 - 8.5), mix(9.0, 28.0, c * 20.0 - 19.0), c > 0.95), c > 0.85), e0.z + fract(a.y * 64.0) * 0.25 - 0.125);      // some from windows and hills
  spread = vec2f(0.0, 0.001); let up = closest(o, vec3f(0.0, 1.0, 0.0), 1e30); if (up.tri != NONE && (words[env.at0.y + tris[up.tri].w * 8u].y & (THIN | CUTOUT)) == 0u && up.t < 60.0) { return; }     // inside a house
  // more rays go flat: there is most to see
  let z = select(b.x * 2.0 - 1.0, (b.x * 2.0 - 1.0) * 0.12, (seed & 3u) != 0u); let r = sqrt(max(0.0, 1.0 - z * z)); var d = vec3f(r * cos(b.y * 2.0 * PI), z, r * sin(b.y * 2.0 * PI)); let n = arrayLength(&marks) * 32u;
  var solid = 0; 
  for (var k = 0; k < 9 && solid < 3; k++) {
    let f = closest(o, d, 1e30); if (f.tri == NONE) { return; } let t = f.tri >> 4u; atomicOr(&marks[t >> 5u], 1u << (t & 31u)); let q = env.size.w + f.inst; if (q < n) { atomicOr(&marks[q >> 5u], 1u << (q & 31u)); }
    let H = hit_of(f, o, d, 0.01); if ((words[env.at0.y + H.mat * 8u].y & GLASS) != 0u) { if ((hashu(seed + u32(k) * 77u) & 3u) == 0u) { d = reflect(d, H.ng); o = away(H.p, H.ng); } else { o = away(H.p, -H.ng); } continue; }
    solid++; let e = vec2f(f32(hashu(seed + 11u + u32(k) * 5u)), f32(hashu(seed + 12u + u32(k) * 5u))) * 2.3283064e-10; o = away(H.p, H.ng); d = select(basis(H.ng) * cosine(e), reflect(d, H.ng), (seed & 7u) == 1u);
  }
}
