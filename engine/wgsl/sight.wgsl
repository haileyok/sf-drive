// From where does one see what? Looks from places where one can stand; for each square of 32 m they start in, how often one ended in each of 64 x 64 squares of 64 m round the middle of the area.
@group(2) @binding(0) var<storage, read_write> sight: array<atomic<u32>>;
@group(2) @binding(1) var<storage, read> eyes: array<vec4f>;
@group(2) @binding(2) var<uniform> how: vec4f;                                        // low corner of the area (x, z), how many squares across and down
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  seed = hashu(hashu(g.x + g.y * 65536u) ^ hashu(u32(env.frame) + 77u)); sample_ = 0u; dim_ = 0u; let a = vec2f(f32(hashu(seed + 1u)), f32(hashu(seed + 2u))) * 2.3283064e-10; let b = vec2f(f32(hashu(seed + 3u)), f32(hashu(seed + 4u))) * 2.3283064e-10; let c = f32(hashu(seed + 5u)) * 2.3283064e-10;
  let e = eyes[min(u32(a.x * f32(arrayLength(&eyes))), arrayLength(&eyes) - 1u)]; var o = vec3f(e.x, e.y + mix(1.0, 2.6, c), e.z); let q = vec2i(floor((o.xz - how.xy) / 32.0)); if (any(q < vec2i(0)) || any(q >= vec2i(how.zw))) { return; }
  let z = select((b.x * 2.0 - 1.0) * 0.9, (b.x * 2.0 - 1.0) * 0.12, (seed & 3u) != 0u); let r = sqrt(max(0.0, 1.0 - z * z)); let d = vec3f(r * cos(b.y * 2.0 * PI), z, r * sin(b.y * 2.0 * PI)); spread = vec2f(0.0, 0.001);
  for (var k = 0; k < 5; k++) {
    let f = closest(o, d, 1e30); if (f.tri == NONE) { return; } let H = hit_of(f, o, d, 0.01); if ((words[env.at0.y + H.mat * 8u].y & GLASS) != 0u) { o = away(H.p, -H.ng); continue; }
    let to = vec2u(clamp(vec2i(floor((H.p.xz - how.xy - how.zw * 16.0) / 64.0)) + 32, vec2i(0), vec2i(63))); atomicAdd(&sight[(u32(q.y) * u32(how.z) + u32(q.x)) * 4096u + to.y * 64u + to.x], 1u); return;
  }
}
