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
@group(0) @binding(8) var way: texture_2d<f32>;                                // how many pixels away it was one frame ago, how far off it is; 1 x 1: nobody knows
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

// What a camera would choose: mean of the logarithms, the middle counts more, extremes less. 9216 places of the picture, shared by 256 threads, for one alone took longer than the whole smoothing.
var<workgroup> heap: array<atomic<u32>, 64>; var<workgroup> hues: array<vec4f, 256>;
@compute @workgroup_size(256) fn measure(@builtin(local_invocation_index) me: u32) {
  var mine = vec4f(0.0);
  for (var i = me; i < 9216u; i += 256u) {
    let at = (vec2f(f32(i % 128u), f32(i / 128u)) + 0.5) / vec2f(128.0, 72.0); let q = vec2u(at * vec2f(P.size)); let s = sum[q.y * P.size.x + q.x]; let v = s.rgb / max(s.w, 1.0); let l = log2(max(lum(v), 1e-5));
    let c = at - vec2f(0.5, 0.55); let w = exp(-dot(c, c) * 3.0); let y = max(lum(v), 1e-6); let g = sqrt(y); mine += vec4f(v / y, 1.0) * w * g; atomicAdd(&heap[u32(clamp((l + 16.0) * 2.0, 0.0, 63.0))], u32(w * 65536.0));
  }
  hues[me] = mine; workgroupBarrier(); if (me != 0u) { return; }
  var hue = vec3f(0.0); var hw = 0.0; for (var i = 0u; i < 256u; i++) { hue += hues[i].rgb; hw += hues[i].w; } var bins: array<f32, 64>; var all = 0.0; for (var i = 0; i < 64; i++) { bins[i] = f32(atomicLoad(&heap[i])) / 65536.0; all += bins[i]; }
  var acc = 0.0; var m = 0.0; var t = 0.0; let lo = all * 0.35; let hi = all * 0.92;
  for (var i = 0; i < 64; i++) { let a = max(lo, acc); acc += bins[i]; let b = min(hi, acc); if (b > a) { m += (b - a) * ((f32(i) + 0.5) / 2.0 - 16.0); t += b - a; } }
  let mean = m / max(t, 1e-6);
  // and how bright the bright tenth is: a photographer sees to it that a sunny wall keeps its colour, and lets the shade be shade
  var past = 0.0; var high = mean; for (var i = 0; i < 64; i++) { past += bins[i]; if (past >= all * 0.86) { high = (f32(i) + 0.5) / 2.0 - 16.0; break; } }
  let day = smoothstep(4.0, 9.0, mean);
  // the eye leaves evenings darker than noon
  let key = 0.235 * exp2(clamp((mean - 10.0) * 0.19, -2.7, 0.15)); meter[0] = select(P.ev, 0.0, P.auto_ > 0.5); meter[1] = mean;
  // a camera takes some of the light's own colour for white, not all: evenings stay warm, lamps golden; by day it is set for daylight, so that the sun is warm; where one stands in the shade, which only the blue sky lights, it corrects half of that, as the eye does
  let tinge = max(hue / max(hw, 1e-9), vec3f(0.05)); let gain = pow(tinge, vec3f(-mix(0.42, mix(0.1, 0.5, smoothstep(0.98, 1.3, tinge.b / tinge.r)), day))); let even = gain / lum(gain); meter[4] = clamp(even.r, 0.6, 1.6); meter[5] = clamp(even.g, 0.6, 1.6); meter[6] = clamp(even.b, 0.6, 1.8);
  meter[2] = select(exp2(-P.ev) / 1.2, min(key / exp2(mean), mix(1e9, 0.66 / exp2(high), step(0.01, day))) * exp2(-P.ev), P.auto_ > 0.5);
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
  let c1 = max(c0, vec3f(0.0)); let c = c1 * 0.925 + vec3f(c1.r + c1.g + c1.b) * 0.025; const N = 1.52; const K = 0.266;       // steepness, and where the middle lies: 0.18 becomes 0.23
  let p = pow(c, vec3f(N)); let o = p / (p + K); let l = lum(o); return max(vec3f(0.0), l + (o - l) * mix(1.24, 1.08, smoothstep(0.5, 0.98, l)));
}
fn shown(c: vec3f) -> vec3f { return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308)); }
fn hashu(x0: u32) -> u32 { var x = x0; x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u; x *= 0x846ca68bu; x ^= x >> 16u; return x; }
/** Where one thing passes before another, both going their own way, no earlier frame knows what stands there now, and the edge is a staircase: there, and only there, it is smoothed along itself (after Lottes 2009,
 *  "FXAA"). What stands still has its edges from many frames and is left alone. */
fn eased(g: vec2u, c0: vec3f) -> vec3f {
  let D = vec2i(textureDimensions(way)); if (D.x < 2) { return c0; } let p = vec2i(g); let me = textureLoad(way, p, 0).xy; var apart = 0.0; for (var k = 0; k < 4; k++) { let q = clamp(p + vec2i(select(-1, 1, (k & 1) == 1), select(-1, 1, k > 1)), vec2i(0), D - 1); apart = max(apart, distance(textureLoad(way, q, 0).xy, me)); } if (apart < 0.6) { return c0; }
  let F = vec2f(D); let u = (vec2f(g) + 0.5) / F; let a = eye(textureSampleLevel(from_, smp, u + vec2f(-0.5, -0.5) / F, 0.0).rgb); let b = eye(textureSampleLevel(from_, smp, u + vec2f(0.5, -0.5) / F, 0.0).rgb); let c = eye(textureSampleLevel(from_, smp, u + vec2f(-0.5, 0.5) / F, 0.0).rgb); let d = eye(textureSampleLevel(from_, smp, u + vec2f(0.5, 0.5) / F, 0.0).rgb); let m = eye(c0);
  let lo = min(m, min(min(a, b), min(c, d))); let hi = max(m, max(max(a, b), max(c, d))); if (hi - lo < 0.04) { return c0; } var w = vec2f((c + d) - (a + b), (a + c) - (b + d)); w = clamp(w / (min(abs(w.x), abs(w.y)) + max((a + b + c + d) * 0.03125, 0.0078)), vec2f(-8.0), vec2f(8.0)) / F;
  let A = calm(u - w / 6.0) + calm(u + w / 6.0); let B = A * 0.5 + (calm(u - w * 0.5) + calm(u + w * 0.5)) * 0.5; let cB = B.rgb / B.a; let e = eye(cB); return select(cB, A.rgb / A.a, e < lo || e > hi);
}
/** about how bright the eye finds it */
fn eye(c: vec3f) -> f32 { let l = lum(c); return sqrt(l / (1.0 + l)); }
fn calm(u: vec2f) -> vec4f { let c = textureSampleLevel(from_, smp, u, 0.0).rgb; return vec4f(c, 1.0) / (1.0 + lum(c)); }
/** What the film sees while the shutter is open, a two hundredth of a second and at most a third of a frame, for more hides what there is to see (P.mode, thousandths of a frame): along the way each place has gone. She, whom the camera follows, stays sharp, and what runs past behind her takes nothing from her. */
fn smeared(g: vec2u) -> vec3f {
  let c0 = eased(g, textureLoad(from_, g, 0).rgb); let D = textureDimensions(way); if (D.x < 2u) { return c0; } let me = textureLoad(way, g, 0); let l0 = length(me.xy) * f32(P.mode) * 0.001; if (!(l0 > 1.2)) { return c0; }
  let l = min(l0, f32(D.x) * 0.03); let m = me.xy * (f32(P.mode) * 0.001) * (l / l0); let n = i32(clamp(l / 3.0, 4.0, 14.0)); let r = fract(52.9829189 * fract(dot(vec2f(g), vec2f(0.06711056, 0.00583715)))); let F = vec2f(D); var c = c0; var w = 1.0;
  for (var k = 0; k < n; k++) { let q = vec2f(g) + 0.5 + m * ((f32(k) + r) / f32(n) - 0.5); if (any(q < vec2f(0.0)) || any(q >= F)) { continue; } let z = textureLoad(way, vec2i(q), 0); if (z.z < me.z * 0.95 - 0.05 && distance(z.xy, me.xy) > 0.4 * length(me.xy)) { continue; } c += textureSampleLevel(from_, smp, q / F, 0.0).rgb; w += 1.0; }
  return c / w;
}
const LOCAL = 0.44;
@compute @workgroup_size(8, 8) fn finish(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= P.size)) { return; } let uv = (vec2f(g.xy) + 0.5) / vec2f(P.size); var c = smeared(g.xy);
  let b = textureSampleLevel(add, smp, uv, 0.0).rgb / 5.2;
  // the eye takes in a sunny wall and the shade beside it at once: what is bright all round is printed a little darker, what lies in shade a little lighter, by how bright it is thereabouts (the lens's glare is that already)
  let far = log2(max(lum(b), 1e-4) / 0.26); c *= exp2(-LOCAL * clamp(far, -2.6, 3.0));
  // by day what lies deeper still is lifted further: a lawn against the morning sky is green to whoever stands on it, and to any phone; at night the dark stays dark
  c *= exp2(0.6 * clamp(-far - 2.6, 0.0, 2.6) * smoothstep(5.0, 8.0, meter[1]));
  // and it gets used to the colour of the shade it looks into, which only the blue sky lights, though the street beside it lies in the sun
  let cool = max(b, vec3f(1e-5)); c *= pow(vec3f(lum(cool)) / cool, vec3f(0.42 * smoothstep(1.0, 1.7, cool.b / cool.r))); c = mix(c, b, P.bloom); let q = (uv - 0.5) * vec2f(f32(P.size.x) / f32(P.size.y), 1.0); let r = dot(q, q); c *= 1.0 / pow(1.0 + r * 0.16, 2.0);
  let f = film(c); let k = smoothstep(0.0, 0.75, lum(f)); /* warm where it is bright, cool where it is dark, as prints are made */ var o = shown(min(f * mix(vec3f(0.97, 0.985, 1.05), vec3f(1.035, 0.985, 0.955), k), vec3f(1.0))); let h = hashu(g.x + hashu(g.y)); let n = f32(h & 0xffffu) / 65536.0 + f32(h >> 16u) / 65536.0 - 1.0; o += n * (P.grain * sqrt(max(lum(o), 0.0)) * (1.0 - lum(o)) + 0.5 / 255.0);
  textureStore(done, g.xy, vec4f(clamp(o, vec3f(0.0), vec3f(1.0)), 1.0));
}
