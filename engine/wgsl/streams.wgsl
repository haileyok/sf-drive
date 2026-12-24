// The cars of the city by night for whoever sees them from afar: on the lanes of its busier streets (src/streamfile.ts) each car moves on the card alone, by
// the movers' clock, and is drawn as its two headlamps, or its two tail lamps, as points of light however small they are (as wgsl/glow.wgsl its lamps).
// Each instance is one lamp: car k's are 2k and 2k + 1. A car's hash: bits 0-7 its speed, 8-15 its lamps' strength, 16 halogen or LED, 17-31 whether the hour
// has it. Behind lib.wgsl.
struct Lane { first: u32, n: u32, step: f32, speed: f32, share: f32, cycle: f32, start: f32, flow: u32 }
@group(1) @binding(0) var<storage, read> pts: array<vec4f>;            // x, y, z, 0
@group(1) @binding(1) var<storage, read> lanes: array<Lane>;           // n: points | kind << 16 (0 freeway, 1 ramp, 2 trunk, 3 primary ... 6 small)
@group(1) @binding(2) var<storage, read> cars: array<vec2u>;           // lane, where on it at time 0 (0-1, f32 bits)
const KEEP = 0.8;                                                      // src/streamfile.ts KEEP
// how busy the streets are at an hour (src/streamfile.ts busy() before it is divided), and at the busiest
fn busy(h: f32) -> f32 { let hh = select(h, h + 24.0, h < 4.0); let a = (h - 8.0) / 1.3; let b = (h - 17.5) / 1.6; return 0.2 + 1.1 * smoothstep(4.0, 7.5, hh) * (1.0 - smoothstep(20.0, 28.0, hh)) + 0.5 * exp(-a * a) + 0.6 * exp(-b * b); }
const BUSIEST = 1.9;
struct Lamp { @builtin(position) at: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) light: vec3f }
@vertex fn car(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Lamp {
  var o: Lamp; o.at = vec4f(2.0, 2.0, 2.0, 1.0);
  let k = ii >> 1u; let c = cars[k]; let l = lanes[c.x]; let h = hashu(k ^ 0x5bd1e995u); let n = l.n & 0xffffu; let kind = l.n >> 16u; let len = f32(n - 1u) * l.step;
  // where: some a little faster than others, so that the groups that the lights let go draw apart as they go
  let v = l.speed * (0.93 + 0.14 * f32(h & 255u) / 255.0); let rate = v / len; let o0 = bitcast<f32>(c.y); let run = o0 + env.time * rate; let lap = floor(run); let s = (run - lap) * len;
  // when it came onto the lane: with signals only those that came while they let them go are there, and they come in groups; elsewhere in groups by chance
  let came = (lap - o0) / rate;
  // as many as the hour has: the cars are those of the busiest
  if (f32(h >> 17u) / 32768.0 >= busy(env.hour) / BUSIEST) { return o; }
  if (l.share < 1.0) { if (fract((came - l.start) / l.cycle) >= l.share) { return o; } }
  else if (f32(hashu((c.x * 0x9e3779b9u) ^ bitcast<u32>(i32(floor(came / 6.0))))) * 2.3283064e-10 >= KEEP) { return o; }
  let f = s / l.step; let i = min(u32(f), n - 2u); let a = pts[l.first + i].xyz; let b = pts[l.first + i + 1u].xyz; let p0 = mix(a, b, f - f32(i));
  let e = b - a; let ahead = normalize(vec3f(e.x, 0.0, e.z)); let side = vec3f(-ahead.z, 0.0, ahead.x);
  let v0 = p0 - env.eye.xyz; let d0 = length(v0); let to = -v0 / d0; let ca = dot(ahead, to);
  // freeways have no cars of part traffic near by, so their lights come nearer
  let near = select(340.0, 180.0, kind <= 1u);
  if (dot(v0, env.ahead.xyz) < 50.0 || d0 < near) { return o; }
  // headlamps when it comes this way, some 1500-3000 cd straight ahead, falling off to the sides and above (low beams); tail lamps 15-40 cd when it goes
  let u = f32((h >> 8u) & 255u) / 255.0; let head = ca > 0.0;
  let cd = select((15.0 + 25.0 * u) * pow(max(-ca, 1e-4), 1.5) + 2.0, (1500.0 + 1500.0 * u) * pow(max(ca, 1e-4), 6.0) * mix(1.0, 0.3, smoothstep(0.03, 0.25, to.y)) + 20.0 * ca, head);
  let colour = select(vec3f(1.0, 0.06, 0.03), select(vec3f(1.0, 0.86, 0.66), vec3f(0.92, 0.96, 1.0), (h & 0x10000u) != 0u), head);
  let p = p0 + ahead * select(-2.2, 2.2, head) + side * select(-0.72, 0.72, (ii & 1u) == 1u) + vec3f(0.0, select(0.85, 0.65, head), 0.0);
  let vv = p - env.eye.xyz; let d2 = dot(vv, vv); let d = sqrt(d2); let wide = env.up.w * env.more.x;
  let fade = smoothstep(near, near + 120.0, d) * smoothstep(0.0, 8.0, min(s, len - s)) * smoothstep(0.3, 0.6, env.night);
  o.light = min(colour * cd * fade / (d2 * wide * wide) * 0.477 * exp(-d * env.haze.w), vec3f(9000.0));           // over a spot whose sum is 1 / 0.477 pixels
  o.q = vec2f(select(-2.5, 2.5, (vi & 1u) == 1u), select(-2.5, 2.5, vi > 1u)); let w = vv * (1.0 - 1.5 / d); let zw = dot(w, env.ahead.xyz);   // a little nearer, as the lamps'
  o.at = vec4f(dot(w, env.right.xyz) / dot(env.right.xyz, env.right.xyz) + (o.q.x - env.full.z) * 2.0 / env.full.x * zw, dot(w, env.up.xyz) / dot(env.up.xyz, env.up.xyz) + (o.q.y + env.full.w) * 2.0 / env.full.y * zw, env.more.w, zw); return o;
}
@fragment fn lamp(i: Lamp) -> @location(0) vec4f { return vec4f(i.light * exp(-1.5 * dot(i.q, i.q)), 0.0); }
