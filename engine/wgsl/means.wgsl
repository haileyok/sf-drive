// What colour a material has on the whole, with everything its program does to it: for rays that only gather light (come in live.wgsl) that is enough, and they needn't run the program. Goes into the last
// free number of each material's 32: the root of the colour, and how much of it comes through. Asked again now and then while pictures come in. Here `words` may be written (src/live.ts).
@group(2) @binding(0) var<uniform> from_: vec4u;                                // first material, how many
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = from_.x + g.x; if (g.x >= from_.y) { return; } let m = material(i); var sum = vec3f(0.0); var out_ = 0.0; const N = 24u;
  for (var k = 0u; k < N; k++) {
    let r = vec3f(f32(hashu(i * 97u + k)), f32(hashu(i * 97u + k + 1000u)), f32(hashu(i * 97u + k + 2000u))) * 2.3283064e-10; var h: Hit; let up = (k & 3u) == 0u; let a = r.x * 2.0 * PI; h.ng = select(vec3f(cos(a), 0.0, sin(a)), vec3f(0.0, 1.0, 0.0), up); h.ns = h.ng; h.v = h.ng; h.p = vec3f(r.y * 40.0 - 20.0, 3.0 + r.z * 8.0, r.x * 40.0 - 20.0);
    h.t = select(vec3f(-sin(a), 0.0, cos(a)), vec3f(1.0, 0.0, 0.0), up); h.b = cross(h.ng, h.t); h.uv = vec2f(fract(r.x * 7.0), fract(r.y * 5.0)) * select(1.0, 4.0, (k & 1u) == 1u); h.ddx = vec2f(0.05, 0.0); h.ddy = vec2f(0.0, 0.05); h.px = 0.1; h.col = vec4f(1.0, 1.0, 1.0, 0.5); h.mat = i; h.front = true; h.lift = 0.0;
    let s = surface(h, m); let c = clamp(mix(s.base, s.base * 0.9, s.metal), vec3f(0.0), vec3f(1.0)); if (bad(c)) { continue; } sum += c; out_ += clamp(lum(s.through) / max(lum(c), 0.02), 0.0, 1.0);
  }
  words[env.at0.y + i * 8u + 4u].w = max(1u, pack4x8unorm(vec4f(sqrt(sum / f32(N)), out_ / f32(N))));
}
