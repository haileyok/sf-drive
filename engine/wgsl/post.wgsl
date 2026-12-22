// From light to a photograph: exposure, glare of the lens, film.
struct Post { size: vec2u, step_: u32, mode: u32, ev: f32, bloom: f32, grain: f32, auto_: f32 }
@group(0) @binding(0) var<uniform> P: Post;
@group(0) @binding(1) var<storage, read> sum: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> meter: array<f32, 8>;           // -, mean of the logarithms, exposure, -, white balance r g b, -
@group(0) @binding(3) var from_: texture_2d<f32>;
@group(0) @binding(4) var add: texture_2d<f32>;
@group(0) @binding(5) var to: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var smp: sampler;
@group(0) @binding(7) var done: texture_storage_2d<rgba8unorm, write>;
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

@compute @workgroup_size(1) fn measure() {                              // what a camera would choose: mean of the logarithms, the middle counts more, extremes less
  var bins: array<f32, 64>; var all = 0.0; var hue = vec3f(0.0); var hw = 0.0;
  for (var y = 0u; y < 72u; y++) { for (var x = 0u; x < 128u; x++) {
    let q = vec2u((vec2f(f32(x), f32(y)) + 0.5) / vec2f(128.0, 72.0) * vec2f(P.size)); let s = sum[q.y * P.size.x + q.x]; let l = log2(max(lum(s.rgb / max(s.w, 1.0)), 1e-5));
    let c = (vec2f(f32(x), f32(y)) + 0.5) / vec2f(128.0, 72.0) - vec2f(0.5, 0.55); let w = exp(-dot(c, c) * 3.0); let v = s.rgb / max(s.w, 1.0); let y = max(lum(v), 1e-6); let g = sqrt(y); hue += v / y * w * g; hw += w * g; bins[u32(clamp((l + 16.0) * 2.0, 0.0, 63.0))] += w; all += w; } }
  var acc = 0.0; var m = 0.0; var t = 0.0; let lo = all * 0.35; let hi = all * 0.92;
  for (var i = 0; i < 64; i++) { let a = max(lo, acc); acc += bins[i]; let b = min(hi, acc); if (b > a) { m += (b - a) * ((f32(i) + 0.5) / 2.0 - 16.0); t += b - a; } }
  let mean = m / max(t, 1e-6);
  // the eye leaves evenings darker than noon
  let key = 0.27 * exp2(clamp((mean - 10.0) * 0.19, -2.7, 0.15)); meter[0] = select(P.ev, 0.0, P.auto_ > 0.5); meter[1] = mean;
  // a camera takes some of the light's own colour for white, not all: evenings stay warm, lamps golden
  let tinge = max(hue / max(hw, 1e-9), vec3f(0.05)); let gain = pow(tinge, vec3f(-0.42)); let even = gain / lum(gain); meter[4] = clamp(even.r, 0.6, 1.6); meter[5] = clamp(even.g, 0.6, 1.6); meter[6] = clamp(even.b, 0.6, 1.8);
  meter[2] = select(exp2(-P.ev) / 1.2, key / exp2(mean) * exp2(-P.ev), P.auto_ > 0.5);
}
@compute @workgroup_size(8, 8) fn expose(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= P.size)) { return; } let s = sum[g.y * P.size.x + g.x]; textureStore(to, g.xy, vec4f(min(s.rgb / max(s.w, 1.0) * meter[2] * vec3f(meter[4], meter[5], meter[6]), vec3f(900.0)), 1.0));
}
@compute @workgroup_size(8, 8) fn down(@builtin(global_invocation_id) g: vec3u) {
  let n = textureDimensions(to); if (any(g.xy >= n)) { return; } let uv = (vec2f(g.xy) + 0.5) / vec2f(n); let d = 1.0 / vec2f(textureDimensions(from_)); var c = vec3f(0.0); var w = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let q = textureSampleLevel(from_, smp, uv + vec2f(f32(x), f32(y)) * d * 1.5, 0.0).rgb; let k = (2.0 - abs(f32(x))) * (2.0 - abs(f32(y))) * select(1.0, 1.0 / (1.0 + lum(q) * 0.05), P.step_ == 0u); c += q * k; w += k; } }
  textureStore(to, g.xy, vec4f(c / w, 1.0));
}
@compute @workgroup_size(8, 8) fn up(@builtin(global_invocation_id) g: vec3u) {
  let n = textureDimensions(to); if (any(g.xy >= n)) { return; } let uv = (vec2f(g.xy) + 0.5) / vec2f(n); let d = 1.0 / vec2f(textureDimensions(from_)); var c = vec3f(0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { c += textureSampleLevel(from_, smp, uv + vec2f(f32(x), f32(y)) * d, 0.0).rgb * (2.0 - abs(f32(x))) * (2.0 - abs(f32(y))) / 16.0; } }
  textureStore(to, g.xy, vec4f(textureLoad(add, g.xy, 0).rgb + c * 0.82, 1.0));
}
/** Film: colours lean on each other a little, then every layer answers for itself, softly at both ends; so very bright colours run to white by themselves. Gives linear light. */
fn film(c0: vec3f) -> vec3f {
  let c1 = max(c0, vec3f(0.0)); let c = c1 * 0.925 + vec3f(c1.r + c1.g + c1.b) * 0.025; const N = 1.28; const K = 0.42;       // steepness, and where the middle lies: 0.18 becomes 0.21
  let p = pow(c, vec3f(N)); let o = p / (p + K); let l = lum(o); return max(vec3f(0.0), l + (o - l) * mix(1.26, 1.0, smoothstep(0.45, 0.97, l)));
}
fn shown(c: vec3f) -> vec3f { return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308)); }
fn hashu(x0: u32) -> u32 { var x = x0; x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u; return x; }
@compute @workgroup_size(8, 8) fn finish(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= P.size)) { return; } let uv = (vec2f(g.xy) + 0.5) / vec2f(P.size); var c = textureLoad(from_, g.xy, 0).rgb;
  let b = textureSampleLevel(add, smp, uv, 0.0).rgb / 5.2; c = mix(c, b, P.bloom); let q = (uv - 0.5) * vec2f(f32(P.size.x) / f32(P.size.y), 1.0); let r = dot(q, q); c *= 1.0 / pow(1.0 + r * 0.16, 2.0);
  var o = shown(min(film(c), vec3f(1.0))); let h = hashu(g.x + hashu(g.y)); let n = f32(h & 0xffffu) / 65536.0 + f32(h >> 16u) / 65536.0 - 1.0; o += n * (P.grain * sqrt(max(lum(o), 0.0)) * (1.0 - lum(o)) + 0.5 / 255.0);
  textureStore(done, g.xy, vec4f(clamp(o, vec3f(0.0), vec3f(1.0)), 1.0));
}
