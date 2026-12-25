// Every lamp of the city as a point of light, for whoever sees it from so far that its glass is smaller than a pixel. Behind lib.wgsl.
@group(1) @binding(0) var<storage, read> points: array<u32>;                     // three numbers each: x and z in thirds of a metre | height in tenths, share that goes up and aside | colour, strength
struct Point { @builtin(position) at: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) light: vec3f }
@vertex fn point(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> Point {
  var o: Point; o.at = vec4f(2.0, 2.0, 2.0, 1.0); let a = points[k * 3u]; let b = points[k * 3u + 1u]; let c = unpack4x8unorm(points[k * 3u + 2u]); let p = vec3f(f32(bitcast<i32>(a << 16u) >> 16u) / 3.0, f32(b & 0xffffu) * 0.1, f32(bitcast<i32>(a) >> 16u) / 3.0);
  let v = p - env.eye.xyz; let z = dot(v, env.ahead.xyz); let d2 = dot(v, v); if (z < 50.0 || d2 < 140.0 * 140.0) { return o; } let d = sqrt(d2);
  // near by one sees the lamp itself; what shines down is seen from below in full, from above only as far as its glass scatters it
  let aside = f32((b >> 16u) & 255u) / 255.0; let below = smoothstep(0.1, 0.8, v.y / d); let cd = exp2(c.w * 255.0 / 12.0) * mix(aside, 1.0, below) * smoothstep(140.0, 300.0, d); let wide = env.up.w * env.more.x;
  o.light = min(c.rgb * cd / (d2 * wide * wide) * 0.477 * exp(-d * env.haze.w), vec3f(9000.0));          // over a spot whose sum is 1 / 0.477 pixels
  o.q = vec2f(select(-2.5, 2.5, (vi & 1u) == 1u), select(-2.5, 2.5, vi > 1u)); let w = v * (1.0 - 1.5 / d); let zw = dot(w, env.ahead.xyz);        // a little nearer, or its own post hides it
  o.at = vec4f(dot(w, env.right.xyz) / dot(env.right.xyz, env.right.xyz) + (o.q.x - env.full.z) * 2.0 / env.full.x * zw, dot(w, env.up.xyz) / dot(env.up.xyz, env.up.xyz) + (o.q.y + env.full.w) * 2.0 / env.full.y * zw, env.more.w, zw); return o;
}
@fragment fn shine(i: Point) -> @location(0) vec4f { return vec4f(i.light * exp(-1.5 * dot(i.q, i.q)), 0.0); }
