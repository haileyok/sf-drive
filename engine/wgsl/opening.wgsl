// Which triangles make the first picture? Rays from where a visitor starts, through glass, on for two bounces, and from every place to the sun; what they meet gets a bit.
@group(2) @binding(0) var<storage, read_write> marks: array<atomic<u32>>;       // one bit for every triangle on the card
@group(2) @binding(1) var<storage, read_write> things: array<atomic<u32>>;      // how often each thing or cell was met
@group(2) @binding(2) var<uniform> how: vec4f;                                  // compass of the look, how far the eye may stray, share of looks that go on for light, share of looks all round
fn got(f: Found) { atomicOr(&marks[f.tri >> 5u], 1u << (f.tri & 31u)); atomicAdd(&things[f.inst], 1u); }
fn chance(k: u32) -> vec2f { return vec2f(f32(hashu(seed + k)), f32(hashu(seed + k + 1000u))) * 2.3283064e-10; }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  sample_ = u32(env.frame) * 4096u + g.y; seed = hashu(hashu(g.x + g.y * 65536u) ^ hashu(u32(env.frame) + 77u)); dim_ = 0u; let a = chance(1u); let b = chance(2u); let c = chance(3u); spread = vec2f(0.0, 0.0005);
  var o = env.eye.xyz + vec3f(cos(a.x * 6.2831853) * sqrt(a.y) * how.y, (c.x - 0.6) * 0.6, sin(a.x * 6.2831853) * sqrt(a.y) * how.y);
  // most looks go where the picture is, some all round
  let look = select(how.x + (b.x - 0.5) * 2.2, b.x * 6.2831853, c.y < how.w); let z = select((b.y - 0.5) * 1.1 + 0.08, b.y * 2.0 - 1.0, c.y < how.w * 0.3); let w = sqrt(max(0.0, 1.0 - z * z)); var d = vec3f(sin(look) * w, z, cos(look) * w); var solid = 0;
  for (var k = 0u; k < 8u && solid < 3; k++) {
    let f = closest(o, d, 1e30); if (f.tri == NONE) { return; } got(f); let H = hit_of(f, o, d, 0.01); let e = chance(11u + k * 5u);
    if ((words[env.at0.y + H.mat * 8u].y & GLASS) != 0u) { if ((hashu(seed + k * 77u) & 3u) == 0u) { d = reflect(d, H.ng); o = away(H.p, H.ng); } else { o = away(H.p, -H.ng); } continue; }
    if (solid == 0 && fract(c.y * 61.0) > how.z) { return; } solid++; o = away(H.p, H.ng); if (dot(H.ng, env.sun.xyz) > 0.0 && env.sun.y > 0.0) { let s = closest(o, env.sun.xyz, 1e30); if (s.tri != NONE) { got(s); } }
    d = select(basis(H.ng) * cosine(e), reflect(d, H.ng), (seed & 3u) == 1u);
  }
}
