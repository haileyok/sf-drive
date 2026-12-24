// The live picture, first half: what each pixel sees, and a few rays for its light. The second half (clean.wgsl) takes the noise out.
//   see: the first surface through panes of glass, with sharp reflections traced at once
//   lit: one ray to the sun, one to a lamp
//   send: rays for what is mirrored and for light from everywhere; the places these hit remember their light in cells in the world, so that one ray has seen many bounces
// A pixel of `seen`: 0: distance, normal, normal of the triangle, colour + roughness | 1: mirror colour + coat, what panes let through + flags, -, - | 2: light that is ready (rgb), share of matt light
@group(2) @binding(0) var<storage, read_write> seen: array<vec4u>;          // this frame's and the last one's, one behind the other
@group(2) @binding(1) var<storage, read_write> cells: array<atomic<u32>>;      // key, last used, samples, light r, g, b, how much of the sun gets there, asked how often
@group(2) @binding(2) var<storage, read_write> noisy: array<vec4f>;            // matt light, sun seen | mirrored light, whether something that moves had a part in it | -

@group(2) @binding(3) var vis: texture_2d<u32>;                             // what was drawn (wgsl/draw.wgsl), and the nearest pane of glass before it; 0: nothing
@group(2) @binding(4) var pane_: texture_2d<u32>;
@group(2) @binding(5) var<storage, read> lists: array<vec2u>;
// Which pixels send rays. A list of single numbers of its own: as parts of `noisy`'s fours they got lost on Apple's cards, which write all four where one is meant, so that neighbours who write at the same time
// wipe each other out (mirrors came in stripes). So never let two threads write parts of one vector.
@group(2) @binding(6) var<storage, read_write> turns: array<u32>;

/** Where in `seen` a pixel lies: in this frame, and in the last. */
fn seen_at(px: vec2u) -> u32 { return (px.y * env.size.x + px.x) * 3u + u32(env.more.z); }
fn seen_was(px: vec2u) -> u32 { let n = env.size.x * env.size.y * 3u; return (px.y * env.size.x + px.x) * 3u + n - u32(env.more.z); }
fn to_oct(n: vec3f) -> u32 { let q = n.xy / (abs(n.x) + abs(n.y) + abs(n.z)); let e = select(q, (1.0 - abs(q.yx)) * select(vec2f(-1.0), vec2f(1.0), q >= vec2f(0.0)), n.z < 0.0); return pack2x16snorm(e); }
/** Where a traced pixel looks, -1..1: the middle of the drawn pixel it lies in, so that both see the same. */
fn looks(px: vec2f) -> vec2f { let u = (px + 0.5 + env.shift.xy) / vec2f(env.size.xy); if (env.full.x < 1.0) { return u * 2.0 - 1.0; } return (floor(u * env.full.xy - env.full.zw) + 0.5 + env.full.zw) / env.full.xy * 2.0 - 1.0; }
fn eye_ray(px: vec2u) -> vec3f { let q = looks(vec2f(px)); return normalize(env.ahead.xyz + env.right.xyz * q.x - env.up.xyz * q.y); }

// --- the world's memory of light: for a cell of space and a direction it faces, the light that falls there, except straight from the sun
fn cell_size(p: vec3f) -> f32 { let d = distance(p, env.eye.xyz); return 0.12 * exp2(floor(log2(max(1.0, d * 0.12)))); }
fn cell_key(p: vec3f, n: vec3f, u: vec2f) -> vec2u {
  let s = cell_size(p); let B = basis(n); let q = vec3i(floor((p + n * s * 0.25 + (B[0] * (u.x - 0.5) + B[1] * (u.y - 0.5)) * s) / s)); let a = abs(n);
  let f = select(select(select(4u, 5u, n.z < 0.0), select(2u, 3u, n.y < 0.0), a.y > a.z), select(0u, 1u, n.x < 0.0), a.x > a.y && a.x > a.z);
  let h = hashu(bitcast<u32>(q.x) ^ hashu(bitcast<u32>(q.y) ^ hashu(bitcast<u32>(q.z) ^ hashu(f + u32(s * 1000.0) * 8u)))); return vec2u(h, hashu(h ^ (bitcast<u32>(q.x) * 73856093u) ^ (bitcast<u32>(q.z) * 19349663u) ^ (bitcast<u32>(q.y) * 83492791u) ^ f) | 1u);
}
fn find(k: vec2u, make: bool) -> u32 {
  let mask = u32(env.live.w); let now = u32(env.frame); var spare = NONE;
  for (var i = 0u; i < 6u; i++) {
    let c = ((k.x + i) & mask) * 8u; let q = atomicLoad(&cells[c]);
    if (q == k.y) { return c; }
    if (spare == NONE && (q == 0u || now - atomicLoad(&cells[c + 1u]) > 240u)) { spare = c; if (q == 0u) { break; } }
  }
  if (!make || spare == NONE) { return NONE; }
  atomicStore(&cells[spare], k.y); atomicStore(&cells[spare + 1u], now); atomicStore(&cells[spare + 2u], 0u); atomicStore(&cells[spare + 7u], 0u); return spare;
}
fn remembered(c: u32) -> vec4f {
  if (c == NONE) { return vec4f(0.0); } let m = atomicLoad(&cells[c + 2u]); if (m == 0u) { return vec4f(0.0); }
  atomicStore(&cells[c + 1u], u32(env.frame)); return vec4f(bitcast<f32>(atomicLoad(&cells[c + 3u])), bitcast<f32>(atomicLoad(&cells[c + 4u])), bitcast<f32>(atomicLoad(&cells[c + 5u])), f32(m));
}
fn learn(p: vec3f, n: vec3f, u: vec2f, e: vec3f, most: u32) {
  let c = find(cell_key(p, n, u), true); if (c == NONE || bad(e)) { return; } let m = atomicLoad(&cells[c + 2u]) + 1u; let k = max(1.0 / f32(min(m, most)), min(env.bounces, 1.0) * select(1.0, 0.0, env.bounces >= 1.0));
  let old = vec3f(bitcast<f32>(atomicLoad(&cells[c + 3u])), bitcast<f32>(atomicLoad(&cells[c + 4u])), bitcast<f32>(atomicLoad(&cells[c + 5u]))); let v = select(mix(old, e, k), e, m == 1u);
  atomicStore(&cells[c + 3u], bitcast<u32>(v.x)); atomicStore(&cells[c + 4u], bitcast<u32>(v.y)); atomicStore(&cells[c + 5u], bitcast<u32>(v.z)); atomicStore(&cells[c + 1u], u32(env.frame)); atomicStore(&cells[c + 2u], min(m, 1000u));
}

/** Whether this pixel's light in this frame came from, or was blocked by, something that moves. */
var<private> stirred: bool = false;
/** Which row of what moves tells where this place was one frame ago (+ 1; 0: it stands still): the thing's own, or that of the bone it hangs on most (wgsl/figure.wgsl). */
fn who_moves(inst: u32, x: u32) -> u32 { if (inst < env.moving) { return 0u; } let b = words[env.at0.x + inst * 8u + 7u].y; return select(select(inst + 1u - env.moving, b + (x & 63u), b != 0u), b & 0x7fffffffu, b >= 0x80000000u); }
/** Where a point of moving thing `id` (1..; 0: nothing moves) was one frame ago: those rows lie at the end of `words`, copied there in every frame, for a program may read no more than ten lists (src/live.ts). */
const BACKS = 12288u;
fn moved_back(p: vec3f, id: u32) -> vec3f { if (id == 0u) { return p; } let k = arrayLength(&words) - BACKS * 3u + (id - 1u) * 3u; let q = vec4f(p, 1.0); return vec3f(dot(bitcast<vec4f>(words[k]), q), dot(bitcast<vec4f>(words[k + 1u]), q), dot(bitcast<vec4f>(words[k + 2u]), q)); }
fn stirs(inst: u32) -> bool { return inst >= env.moving && words[env.at0.x + inst * 8u + 7u].x != 0u; }
struct Far { L: vec3f, t: f32, p: vec3f, n: vec3f, some: bool, base: vec3f }
/** What comes along a ray, with one ray to the sun where it ends and the cell's memory for the rest. `sharp`: the reflection itself will be seen. */
/** How far rays look that only gather light: beyond that it is the sky's, or the air's where they go level. */
const REACH = 80.0;
const PLAIN = true;                                                              // gathered light takes a material's colour on the whole (wgsl/means.wgsl)
fn come(o0: vec3f, d: vec3f, w0: f32, fan: f32, sharp: bool) -> Far {
  var o = o0; var T = vec3f(1.0); var r: Far; var t = 0.0;
  for (var i = 0u; i < 4u; i++) {
    spread = vec2f(w0 + fan * t, fan); through_ = i > 0u; let f = closest(o, d, select(select(REACH, 500.0, env.bore[0].w > 0.0), 1e30, sharp)); through_ = false; if (paned > 0u) { let q = through_panes(f.t); T *= q.rgb; if (q.w > 0.5) { indoors = !indoors; } }
    if (f.tri == NONE) { r.L += T * select(mix(air_of(d) * 0.6, sky(d), smoothstep(0.02, 0.35, d.y)), sky(d), sharp); r.t = 1e4; return r; } if (stirs(f.inst)) { stirred = true; }
    t += f.t; var h: Hit; var m: Material; var s: Surface; let mean = words[env.at0.y + tris[f.tri].w * 8u + 4u].w;
    if (PLAIN && !sharp && mean != 0u && (words[env.at0.y + tris[f.tri].w * 8u].y & GLASS) == 0u) {
      let q = tris[f.tri]; let ii = env.at0.x + f.inst * 8u; let v = verts[q.x * 2u + 1u]; let go = cross(bitcast<vec3f>(btris[f.tri * 3u].xyz), bitcast<vec3f>(btris[f.tri * 3u + 1u].xyz)); let g = go * mat3x3f(bitcast<vec3f>(words[ii + 3u].xyz), bitcast<vec3f>(words[ii + 4u].xyz), bitcast<vec3f>(words[ii + 5u].xyz));
      let n = g / max(max(abs(g.x), max(abs(g.y), abs(g.z))), 1e-37); h.ng = select(-d, normalize(n), dot(n, n) > 1e-6); h.front = dot(h.ng, d) < 0.0; if (!h.front) { h.ng = -h.ng; } h.ns = h.ng; h.v = -d; h.p = o + d * f.t; h.mat = q.w; h.x = v.w; h.ix = words[ii + 6u].z; m = material(q.w);
      let c = unpack4x8unorm(mean); s = surface_of(c.rgb * c.rgb * to_linear(unpack4x8unorm(v.z).rgb) * to_linear(unpack4x8unorm(words[ii + 6u].w).rgb), h.ng, 0.9); s.through = s.base * c.w; if (any(m.emit > vec3f(0.0)) && burns(m, h.x)) { s.emit = m.emit; }
    } else { h = hit_of(f, o, d, w0 + fan * t); m = material(h.mat); s = surface(h, m); }
    if ((m.flags & GLASS) != 0u) { if (sharp || (m.flags & LIT) == 0u) { r.L += T * s.emit; } let c = max(dot(h.ng, h.v), 0.0); let q = 0.04 + 0.96 * pow(1.0 - c, 5.0); let R = 2.0 * q / (1.0 + q); if (sharp) { r.L += T * R * sky(reflect(d, h.ng)) * 0.7; } T *= s.through * (1.0 - R); o = away(h.p, -h.ng); indoors = !indoors; continue; }
    r.t = t; r.p = h.p; r.n = h.ng; r.some = true; let col = mix(s.base, s.base * 0.9, s.metal); r.base = col;
    if (sharp || (m.flags & LIT) == 0u) { r.L += T * s.emit; }
    var E = vec3f(0.0); let ns = select(h.ng, s.n, sharp); let c = dot(ns, env.sun.xyz);
    // which side is towards the sun? What is thin, a leaf or an awning, shines on its other side too
    let thin = !((m.flags & THIN) == 0u) && any(s.through > vec3f(0.0)); let side = select(-1.0, 1.0, dot(h.ng, env.sun.xyz) > 0.0); let n = h.ng * side; let cell = find(cell_key(h.p, n, rnd2()), false); var B = vec3f(0.0);
    // for light that comes round a corner it is enough to know how much of the sun gets to that cell; it is asked again now and then
    if (env.sunLight.y > 1e-6 && c * side > 0.0 && (side > 0.0 || thin)) {
      var gets = vec3f(0.0); var asked = 0u; if (!sharp && cell != NONE) { asked = atomicLoad(&cells[cell + 7u]); }
      if (asked >= 8u && rnd1() > 0.12) { gets = vec3f(bitcast<f32>(atomicLoad(&cells[cell + 6u]))); }
      else {
        passed = vec3f(1.0); spread = vec2f(0.02, 0.0093); if (shadow(away(h.p + n * h.lift, n), sun_way(rnd2()), 1e30).tri == NONE) { gets = passed; }
        if (!sharp && cell != NONE) { let was = select(bitcast<f32>(atomicLoad(&cells[cell + 6u])), 0.0, asked == 0u); atomicStore(&cells[cell + 6u], bitcast<u32>(mix(was, gets.y, 1.0 / f32(min(asked + 1u, 32u))))); atomicStore(&cells[cell + 7u], asked + 1u); }
      }
      if (side > 0.0) { E = env.sunLight.rgb * gets * c; } else { B = env.sunLight.rgb * gets * -c; }
    }
    // the rest of the light from memory: this side's, and for what is thin the other's
    E += far_lamps(h.p, h.ng); var mine = cell; if (side < 0.0) { mine = find(cell_key(h.p, h.ng, rnd2()), false); } var q = remembered(mine);
    // what one sees mirrored takes the mean of four cells round it: single ones know little of a wall that no ray has been to for long, and showed as blotches in the paint
    if (sharp) { let R = basis(h.ng); let w = cell_size(h.p) * 5.0; var all = vec4f(q.rgb, 1.0) * min(q.w, 24.0); for (var k = 0u; k < 4u; k++) { let u = rnd2() - 0.5; let z = remembered(find(cell_key(h.p + (R[0] * u.x + R[1] * u.y) * w, h.ng, vec2f(0.5)), false)); all += vec4f(z.rgb, 1.0) * min(z.w, 24.0); } q = vec4f(all.rgb / max(all.w, 1e-6), all.w); }
    E += select(env.haze.rgb * PI * select(0.25, 0.012, indoors || in_tunnel(h.p)), q.rgb, q.w > 0.0);
    if (thin) { var other = cell; if (side > 0.0) { other = find(cell_key(h.p, -h.ng, rnd2()), false); } let p = remembered(other); B += select(E * 0.6 * select(1.0, 0.0, side > 0.0), p.rgb, p.w > 0.0); }
    r.L += T * (col * E + s.through * B) / PI; return r;
  }
  return r;
}

/** Hands on in what sizes pictures were needed: behind the cells, one number for each place in the lists of pictures. */
fn note() { let at = (u32(env.live.w) + 1u) * 8u; for (var i = 0u; i < tolds; i++) { atomicMax(&cells[at + told[i].x], told[i].y); } tolds = 0u; }
/** Notes a ray for what a pane or lacquer mirrors, the `k`th of this pixel (at most two): how far off it begins, the surface there, its direction, what it counts and whether it begins in a room. */
fn mirror_at(px: vec2u, k: u32) -> u32 { let n = env.size.x * env.size.y; return n * (5u + k) + px.y * env.size.x + px.x; }
// Lists of rays to be sent, so that the card works through them without gaps: how many groups of 64 and how many in all stand behind the pictures' sizes in `cells`, the entries in `turns`. List 0: mirrors (pixel * 2 + which), list 1: pixels that want a ray of their own or send one for four.
fn enlist(list: u32, what: u32) {
  let c = (u32(env.live.w) + 1u) * 8u + 14336u + list * 4u; let i = atomicAdd(&cells[c + 1u], 1u); atomicMax(&cells[c], (i >> 6u) + 1u); let at = list_at(list, i); turns[at] = what;
}
fn list_at(list: u32, i: u32) -> u32 { let n = env.size.x * env.size.y; return select(0u, n * 2u, list == 1u) + i; }
fn listed(list: u32, i: u32) -> u32 { if (i >= atomicLoad(&cells[(u32(env.live.w) + 1u) * 8u + 14336u + list * 4u + 1u])) { return NONE; } let at = list_at(list, i); return turns[at]; }
fn note_mirror(px: vec2u, k: u32, t: f32, ng: vec3f, l: vec3f, w: vec3f, inside: bool) { enlist(0u, (px.y * env.size.x + px.x) * 2u + k); noisy[mirror_at(px, k)] = bitcast<vec4f>(vec4u(bitcast<u32>(t), to_oct(ng), to_oct(l), pack4x8unorm(vec4f(sqrt(clamp(w, vec3f(0.0), vec3f(1.0))), select(0.0, 1.0, inside))))); }
/** On a slow card (`env.mode` above 1) what panes and lacquer mirror faintly is asked by every other pixel only, the black squares of a board in one frame, the white ones in the next: on Apple's cards rays are
 *  more than half of all work, and half of them went there. The neighbours that did ask stand in (fill.wgsl). */
fn rests(px: vec2u) -> bool { return env.mode > 1.5 && env.live.y < 0.5 && ((px.x + px.y + u32(env.frame)) & 1u) == 1u; }
/** For how many frames more a place that has just come into sight (behind a car that drives on, somebody who walks by, at the picture's edge) sends a ray of its own in every frame, 3 at first: one for sixteen pixels in
 *  every second frame said too little, the smoothing filled it with what was round it, and a driving car hovered over a bright road. */
fn newness(t: f32, d: vec3f, ng: vec3f, id: u32) -> u32 {
  if (env.live.y > 0.5) { return 3u; } let to = moved_back(env.eye.xyz + d * t, id) - env.wasEye.xyz; let z = dot(to, env.wasAhead.xyz); if (z <= 1e-3) { return 3u; } let R = env.wasRight.xyz; let U = env.wasUp.xyz; let far = length(to);
  let q = vec2i(floor((vec2f(dot(to, R) / dot(R, R), -dot(to, U) / dot(U, U)) / z * 0.5 + 0.5) * vec2f(env.size.xy) - env.shift.zw)); if (any(q < vec2i(0)) || any(q >= vec2i(env.size.xy))) { return 3u; }
  let j = seen_was(vec2u(q)); let g = seen[j]; let w = seen[j + 1u]; if (abs(bitcast<f32>(g.x) - far) > 0.04 * far + 0.02 || (w.w != 0u) != (id != 0u) || dot(from_oct(g.z), ng) < select(0.8, 0.2, id != 0u)) { return 3u; } let age = (w.z >> 6u) & 3u; return select(age - 1u, 0u, age == 0u);
}
@compute @workgroup_size(8, 8) fn see(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= env.size.xy)) { return; } let at = seen_at(g.xy); sample_ = u32(env.frame); seed = hashu(g.x + g.y * 65537u); dim_ = 0u;
  telling = ((g.x + g.y * 7u + u32(env.frame) * 5u) & 31u) == 0u; let d = eye_ray(g.xy); var o = env.eye.xyz; var T = vec3f(1.0); var add = vec3f(0.0); var t = 0.0; let fan = env.up.w * env.more.x; var inside = false; var glows = false; var under = 0.0;
  // what mirrors is only noted; `send` follows it
  var A = vec4u(bitcast<u32>(1e6), 0u, 0u, 0u); var B = vec4u(0u); var n = 0u; var pane = false; let rest = rests(g.xy); var unasked = false; var known = vec3f(0.0);      // known: what of `add` every pixel of the finished picture works out by itself (wgsl/fill.wgsl)
  for (var i = 0u; i < 6u; i++) {
    if (tolds > 0u) { note(); } spread = vec2f(fan * t, fan); through_ = pane; var f: Found; if (i == 0u && env.full.x > 0.5) { paned = 0u; let q = vec2u(clamp((looks(vec2f(g.xy)) * 0.5 + 0.5) * env.full.xy, vec2f(0.0), env.full.xy - 1.0)); var id = textureLoad(pane_, q, 0).x; if (id == 0u) { id = drawn_at(q, d); } if (id == 0u) { f = Found(1e30, 0.0, 0.0, NONE, 0u); } else { f = drawn(id, o, d); } } else { f = closest(o, d, 1e30); } if (paned > 0u) { let q = through_panes(f.t); T *= q.rgb; if (q.w > 0.5) { inside = !inside; } }
    if (f.tri == NONE) { var e = sky_seen(d); if (dot(d, env.sun.xyz) > env.sun.w) { e += min(env.sunLight.rgb * env.sunLight.w, vec3f(4e5)); } add += T * e + glow_of_air(env.eye.xyz, d, 400.0); known = T * e; break; }
    t += f.t; let h = hit_of(f, o, d, fan * t); let m = material(h.mat); let s = surface(h, m); let v = h.v; let nv = max(dot(s.n, v), 1e-3); if (lum(s.emit) > env.clamp_ * 0.05) { glows = true; }
    if ((m.flags & GLASS) != 0u) {
      add += T * s.emit; let q = 0.04 + 0.96 * pow(1.0 - clamp(nv, 0.0, 1.0), 5.0); let R = 2.0 * q / (1.0 + q);
      if (!pane) { var l = reflect(d, s.n); if (dot(l, h.ng) <= 0.0) { l = normalize(l - h.ng * (dot(l, h.ng) - 0.01)); } if (rest && lum(T) * R < 0.3) { unasked = true; } else { note_mirror(g.xy, n, t, h.ng, l, T * R, inside); } n++; pane = true; }
      T *= s.through * (1.0 - R); o = away(h.p, -h.ng); inside = !inside; continue;
    }
    let air = exp(-t * env.haze.w); known = T * (air_of(d) * (1.0 - air) + air * s.emit); add += known; T *= air; add += glow_of_air(env.eye.xyz, d, t); under = 1.0;
    if (s.coat > 0.0) { let tn = top_of(s); let Fc = s.coat * fresnel(vec3f(0.04), max(dot(tn, v), 1e-3)).x; let l = reflect(d, tn); if (dot(l, h.ng) > 0.0) { if (rest && lum(T) * Fc < 0.3) { unasked = true; } else { note_mirror(g.xy, n, t, h.ng, l, T * Fc, inside); } } under = 1.0 - Fc; }
    let k = select(mix(vec3f(s.f0), s.base, s.metal), s.base, is_hair(s)); let thin = lum(s.through) / max(lum(s.base), 0.02);
    A = vec4u(bitcast<u32>(t), to_oct(select(s.n, s.hair, is_hair(s))), to_oct(h.ng), pack4x8unorm(vec4f(sqrt(s.base * (1.0 - s.metal)), s.rough)));
    B = vec4u(pack4x8unorm(vec4f(sqrt(k), s.coat)), pack4x8unorm(vec4f(sqrt(clamp(T, vec3f(0.0), vec3f(1.0))), clamp(thin, 0.0, 1.0))), select(0u, 1u, inside) | select(0u, 2u, is_hair(s)) | select(0u, 4u, s.through.b * s.base.g < s.through.g * s.base.b * 0.8) | (u32(clamp(s.skin, 0.0, 1.0) * 255.0) << 8u) | select(0u, 0x10000u, glows) | (u32(clamp(h.lift * 100000.0, 0.0, 16383.0)) << 17u), who_moves(f.inst, h.x)); B.z |= newness(t, d, h.ng, B.w) << 6u;
    break;
  }
  through_ = false; if (tolds > 0u) { note(); }
  if (bad(add) || bad(known)) { add = vec3f(0.0); known = add; } noisy[env.size.x * env.size.y * 7u + g.y * env.size.x + g.x] = vec4f(known, select(1.0, 2.0, pane)); if (unasked) { B.z |= 0x20u; } /* what it mirrors is not in `add` this time */ seen[at] = A; seen[at + 1u] = B; seen[at + 2u] = bitcast<vec4u>(vec4f(add, under));
}

struct Parts { matt: f32, mirror: vec3f }                                 // both with the cosine; matt without the surface's colour
fn parts(s: Surface, k: Lobes, v: vec3f, l: vec3f, thin: f32) -> Parts {
  if (is_hair(s)) { return Parts(0.0, hair_light(s.base, s.rough, s.hair, v, l)); }
  let nl = dot(s.n, l); let nv = max(dot(s.n, v), 1e-3); if (nl <= 0.0) { return Parts(thin * -nl / PI, vec3f(0.0)); }
  let h = normalize(v + l); return Parts(matt(k.sigma, nl, nv, dot(l, v)) * nl, fresnel(k.f0, max(dot(v, h), 0.0)) * ggx_d(k.a2, dot(s.n, h)) * ggx_v(k.a2, nl, nv) * nl * k.comp);
}
/** The lamp that gives most, by chance; with one ray to it. `D`, `S`: matt and mirrored light. */
fn lamp_parts(at: vec3f, ng: vec3f, s: Surface, k: Lobes, v: vec3f, thin: f32, D: ptr<function, vec3f>, S: ptr<function, vec3f>) {
  if (!indoors && env.sunLight.y * env.sun.y > 800.0 && !in_tunnel(at)) { return; }                                // nobody sees a lamp's light in the sun
  let tree = which_tree(rnd1()); if (tree.x == 0.0) { return; } const M = 8u; let both = thin > 0.0 || is_hair(s); var ws = 0.0; var bd = vec3f(0.0); var bs = vec3f(0.0); var bt = vec4f(0.0); var bw = 0.0; let r0 = rnd2(); var pick = r0.x; let u = rnd2();
  for (var i = 0u; i < M; i++) {
    let c = draw_from(tree, at, ng, both, (f32(i) + r0.y) / f32(M)); if (c.y <= 0.0) { continue; } var to: vec4f; let e = lamp_light(lamp(u32(c.x)), at, u, &to); if (dot(ng, to.xyz) <= 0.0 && !both) { continue; }
    let f = parts(s, k, v, to.xyz, thin); let l = lum(e * (s.base * f.matt + f.mirror)); let w = l / c.y; if (!(w > 0.0)) { continue; } ws += w; let q = w / ws; if (pick < q) { bd = e * f.matt / l; bs = e * f.mirror / l; bt = to; bw = w; pick /= q; } else { pick = (pick - q) / (1.0 - q); }
  }
  if (!(bw > 0.0)) { return; } passed = vec3f(1.0); spread = vec2f(0.01, 0.005); if (shadow(away(at, select(-ng, ng, dot(ng, bt.xyz) > 0.0)), bt.xyz, bt.w - 0.02).tri != NONE) { return; }
  let g = ws / f32(M) * passed * tree.y; *D += bd * g; *S += bs * g;
}

// Matt light is kept as a vector for each colour: the sum over all light that falls in of how much times whence, over the half space above the *triangle* (`ng`), not above the surface that
// its pictures bend. How bright a surface is that leans any way n is then just n times that vector, so every pixel of the finished picture works it out for its own joint, dent or thread
// (wgsl/fill.wgsl), though rays are only sent for every eighth of them; and smoothing need not stop at what is only painted relief. Beside it `flood`: how much light in all, from wherever.
// Kept in three places a pixel behind the ten others of `noisy`: red's vector, flood | green's, share of the sun | blue's, whether a lamp hangs right beside it (wgsl/light.wgsl `close_lamps`).
var<private> inR: vec3f; var<private> inG: vec3f; var<private> inB: vec3f; var<private> flood: f32;
fn vectors(px: vec2u) -> u32 { return env.size.x * env.size.y * 8u + (px.y * env.size.x + px.x) * 3u; }
fn fall(x: Spot, l0: vec3f, e0: vec3f) { var l = l0; var e = e0; let d = dot(l, x.ng); if (d < 0.0) { if (x.thin <= 0.0) { return; } l -= x.ng * (2.0 * d); e *= x.thin * x.tint; } inR += l * e.r; inG += l * e.g; inB += l * e.b; flood += lum(e); }
/** Light that has gone through a leaf (surfaces/tree.wgsl), without making it more or less. */
const LEAF = vec3f(0.97, 1.05, 0.6);
/** What a pixel of `seen` says about its surface, ready for light. */
struct Spot { p: vec3f, d: vec3f, t: f32, ng: vec3f, s: Surface, k: Lobes, thin: f32, o: vec3f, hair: bool, inside: bool, to_spec: vec3f, own: bool, tint: vec3f }      // tint: of light that comes through
fn spot(px: vec2u) -> Spot {
  var x: Spot; let at = seen_at(px); let s0 = seen[at]; x.t = bitcast<f32>(s0.x); x.d = eye_ray(px); if (x.t > 9e5) { return x; }
  let s1 = seen[at + 1u]; let a = unpack4x8unorm(s0.w); let f0 = unpack4x8unorm(s1.x); x.thin = unpack4x8unorm(s1.y).w; x.p = env.eye.xyz + x.d * x.t; x.ng = from_oct(s0.z); x.s = surface_of(a.rgb * a.rgb, from_oct(s0.y), a.w); x.hair = (s1.z & 2u) != 0u; if (x.hair) { x.s.hair = x.s.n; x.s.n = x.ng; }
  let ar = max(x.s.rough * x.s.rough, 0.002); x.k.a2 = ar * ar; x.k.f0 = f0.rgb * f0.rgb; let ab = env_ab(x.s.rough, max(dot(x.s.n, -x.d), 1e-3)); x.k.comp = 1.0 + x.k.f0 * (1.0 / max(ab.x + ab.y, 0.1) - 1.0); x.k.sigma = x.s.rough * 0.5; x.to_spec = select(1.0 / max(x.k.f0 * ab.x + ab.y * edge(x.k.f0), vec3f(0.002)) / x.k.comp, vec3f(1.0), x.hair);
  x.tint = select(vec3f(1.0), LEAF, (s1.z & 4u) != 0u); x.inside = (s1.z & 1u) != 0u; x.o = away(x.p + x.ng * f32((s1.z >> 17u) & 0x3fffu) * 1e-5, x.ng);
  x.own = x.hair || x.thin > 0.0 || x.s.rough < 0.3 || (s1.z & 0xc0u) != 0u;                              // smooth, thin and new things get a ray of their own
  return x;
}
// --- lamps that are remembered (after Bitterli et al. 2020, "Spatiotemporal Reservoir Resampling"): a pixel keeps the lamp that reached it, with how much it stood for; in the next frame
// it goes on from there, asks two neighbours for theirs, and draws eight new ones. Kept behind the three places of `noisy`: number of the lamp, place on it, weight, how many it stands for.
fn kept_at(px: vec2u, old: bool) -> u32 { let n = env.size.x * env.size.y; return n * 3u + select(0u, n, ((u32(env.frame) & 1u) == 1u) != old) + px.y * env.size.x + px.x; }
struct Worth { d: vec3f, s: vec3f, to: vec4f, l: f32 }
fn worth(id: u32, u: vec2f, x: Spot, both: bool) -> Worth {
  var w: Worth; let la = lamp(id); let e = lamp_light(la, x.p, u, &w.to) * select(1.0, 1.0 - close_part(la, x.p), env.size.z == 1u && !x.hair); if (dot(x.ng, w.to.xyz) <= 0.0 && !both) { return w; } let f = parts(x.s, x.k, -x.d, w.to.xyz, x.thin); let c = dot(x.ng, w.to.xyz); w.d = e; w.s = e * f.mirror; w.l = lum(x.s.base * e) * select((0.15 + 0.85 * abs(c)) / PI * select(x.thin, 1.0, c > 0.0), 0.0, x.hair) + lum(w.s); return w;
}
fn packed(u: vec2f) -> f32 { return floor(u.x * 255.99) * 256.0 + floor(u.y * 255.99); }
fn unpacked(f: f32) -> vec2f { return (vec2f(floor(f / 256.0), f % 256.0) + 0.5) / 256.0; }
/** Whether what a pixel remembers of the last frame is about the same surface; `loose`: a neighbour's may lie a little deeper. */
fn same_as(j: u32, far: f32, x: Spot, loose: f32) -> bool { let g = seen[j]; return abs(bitcast<f32>(g.x) - far) <= loose * far && dot(from_oct(g.z), x.ng) >= 0.9 && ((seen[j + 1u].z & 1u) != 0u) == x.inside; }
// One ray a pixel and frame, whatever it is for, at one place in the program, so that the card's threads walk together: in every second frame to the best of four lamps drawn anew,
// in the others in turn to the lamp the pixel has kept (something may have come between) and to one a neighbour has kept. What has no memory yet draws sixteen.
fn lamps_kept(px: vec2u, x: Spot, S: ptr<function, vec3f>) {
  let mine = kept_at(px, false); noisy[mine] = vec4f(0.0); if (!indoors && env.sunLight.y * env.sun.y > 800.0 && !in_tunnel(x.p)) { return; } let tree = which_tree(rnd1()); if (tree.x == 0.0) { return; }
  let both = x.thin > 0.0 || x.hair;
  // where did this place stand in the last frame, and what did it keep?
  var own = vec4f(0.0); var known = false; let id_ = seen[seen_at(px) + 1u].w; let still = env.live.y < 0.5 && env.more.y < 0.5; let long = select(200.0, 40.0, id_ != 0u); let to = moved_back(x.p, id_) - env.wasEye.xyz; let z = dot(to, env.wasAhead.xyz); let R = env.wasRight.xyz; let U = env.wasUp.xyz; let c = (vec2f(dot(to, R) / dot(R, R), -dot(to, U) / dot(U, U)) / max(z, 1e-3) * 0.5 + 0.5) * vec2f(env.size.xy) - env.shift.zw; let far = length(to);
  let some = still && z > 0.0; if (some) { let q = vec2i(floor(c)); if (all(q >= vec2i(0)) && all(q < vec2i(env.size.xy)) && same_as(seen_was(vec2u(q)), far, x, 0.02)) { own = noisy[kept_at(vec2u(q), true)]; known = own.w > 0.0; } }
  let phase = (px.x + px.y * 3u + (px.y >> 1u) + u32(env.frame)) & 3u; let anew = !known || (phase & 1u) == 0u; let again = !anew && phase == 1u && own.z > 0.0;
  // the lamp to be asked: v what it weighs, n how many it stands for
  var w: Worth; var id = 0u; var u = vec2f(0.0); var v = 0.0; var n = 0.0; let r0 = rnd2(); var pick = r0.x;
  if (anew) {
    let M = select(16u, 4u, known); n = f32(M); u = unpacked(packed(rnd2()));
    for (var i = 0u; i < M; i++) {
      let c = draw_from(tree, x.p, x.ng, both, (f32(i) + r0.y) / f32(M)); if (c.y <= 0.0) { continue; } let e = worth(u32(c.x), u, x, both); let q = e.l * tree.y / c.y; if (!(q > 0.0)) { continue; }
      v += q; let p = q / v; if (pick < p) { w = e; id = u32(c.x); pick /= p; } else { pick = (pick - p) / (1.0 - p); }
    }
  } else if (again) { n = min(own.w, long); u = unpacked(own.y); id = u32(own.x); w = worth(id, u, x, both); v = w.l * own.z * n; own = vec4f(0.0); }
  else {
    let e = rnd2(); let q = vec2i(floor(c + vec2f(cos(e.x * 2.0 * PI), sin(e.x * 2.0 * PI)) * (2.0 + 18.0 * sqrt(e.y))));
    if (all(q >= vec2i(0)) && all(q < vec2i(env.size.xy)) && same_as(seen_was(vec2u(q)), far, x, 0.05)) { let k = noisy[kept_at(vec2u(q), true)]; n = min(k.w, 40.0); if (k.z > 0.0) { u = unpacked(k.y); id = u32(k.x); w = worth(id, u, x, both); v = w.l * k.z * n; } }
  }
  // what is blocked counts as looked at, but gives nothing
  if (v > 0.0) { if (free(x, w.to)) { w.d *= passed; w.s *= passed; } else { v = 0.0; w.l = 0.0; if (again) { n = 0.0; } } }
  if (own.w > 0.0) {
    let m = min(own.w, long); n += m;
    if (own.z > 0.0) { let uo = unpacked(own.y); let e = worth(u32(own.x), uo, x, both); let q = e.l * own.z * m; if (q > 0.0) { v += q; if (pick < q / v) { w = e; id = u32(own.x); u = uo; } } }
  }
  if (!(w.l > 0.0) || !(v > 0.0)) { noisy[mine] = vec4f(0.0, 0.0, 0.0, min(n, 200.0)); return; } let W = v / (n * w.l);
  if (env.lampsMoving > 0u && id >= env.firstLamp) { stirred = true; } noisy[mine] = vec4f(f32(id), packed(u), W, min(n, 200.0)); if (!x.hair) { fall(x, w.to.xyz, w.d * W); } *S += w.s * W;
}
fn free(x: Spot, to: vec4f) -> bool { passed = vec3f(1.0); spread = vec2f(0.01, 0.005); let f = shadow(select(away(x.p, -x.ng), x.o, dot(x.ng, to.xyz) > 0.0), to.xyz, to.w - 0.02); if (f.tri != NONE && stirs(f.inst)) { stirred = true; } return f.tri == NONE; }

struct Ray { l: vec3f, pdf: f32, back: bool }
const EVENLY = 0.3;
/** One ray for all the rest of the light: by the cosine, or towards the mirrored side for smoother things. */
fn ray_from(x: Spot) -> Ray {
  let s = x.s; let k = x.k; let v = -x.d; let nv = max(dot(s.n, v), 1e-3); let B = basis(s.n); let pick = rnd1(); let q = rnd2(); var pm = clamp(select(0.35, 0.5, s.rough < 0.35) * select(1.0, 1.6, lum(k.f0) > 0.2), 0.0, 0.9) * select(1.0, 0.0, s.rough > 0.85); if (lum(s.base) < 0.012 && lum(k.f0) > 0.2 && s.rough <= 0.85) { pm = 0.86; } var r: Ray;      // bare metal has no matt light to look for
  if (x.hair) { let z = 1.0 - 2.0 * q.x; let w = sqrt(max(0.0, 1.0 - z * z)); r.l = vec3f(w * cos(q.y * 2.0 * PI), w * sin(q.y * 2.0 * PI), z); r.back = dot(r.l, x.ng) <= 0.0; r.pdf = 0.25 / PI; return r; }
  if (pick < pm) { r.l = reflect(-v, B * ggx_normal(v * B, sqrt(k.a2), q)); } else {
    // for matt light by the cosine to the triangle, three in ten evenly: a vector wants what comes from the side as well
    let C = basis(x.ng); if ((pick - pm) / (1.0 - pm) < EVENLY) { let w = sqrt(max(0.0, 1.0 - q.x * q.x)); r.l = C * vec3f(w * cos(q.y * 2.0 * PI), w * sin(q.y * 2.0 * PI), q.x); } else { r.l = C * cosine(q); } if (x.thin > 0.0 && fract(pick * 97.0) < x.thin * 0.5) { r.l = -r.l; r.back = true; } }
  let nl = dot(s.n, r.l); if ((dot(x.ng, r.l) > 0.0) == r.back) { return r; }
  r.pdf = (1.0 - pm) * ((1.0 - EVENLY) * abs(dot(x.ng, r.l)) + EVENLY * 0.5) / PI; if (x.thin > 0.0) { r.pdf *= select(1.0 - x.thin * 0.5, x.thin * 0.5, r.back); }
  if (!r.back && nl > 0.0) { let h = normalize(v + r.l); let lam = 2.0 * nv / (nv + sqrt(k.a2 + (1.0 - k.a2) * nv * nv)); r.pdf += pm * ggx_d(k.a2, dot(s.n, h)) * lam / max(4.0 * nv, 1e-6); }
  return r;
}
fn tame(L: vec3f) -> vec3f { return L * min(1.0, env.clamp_ / max(lum(L), 1e-9)); }

@compute @workgroup_size(8, 8) fn lit(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= env.size.xy)) { return; } let at = (g.y * env.size.x + g.x) * 3u; let x = spot(g.xy); if (x.t > 9e5) { let va = vectors(g.xy); noisy[va] = vec4f(0.0); noisy[va + 1u] = vec4f(0.0); noisy[va + 2u] = vec4f(0.0); noisy[at] = vec4f(0.0); noisy[at + 1u] = vec4f(0.0); noisy[kept_at(g.xy, false)] = vec4f(0.0); let q = g.xy / 2u; if (all(q * 2u + 1u < env.size.xy) && all(of_four(q) == g.xy)) { noisy[third(q * 2u + vec2u(0u, 1u))] = vec4f(0.0); } return; }
  sample_ = u32(env.frame); seed = hashu(g.x + g.y * 65537u); dim_ = 40u; indoors = x.inside; var S = vec3f(0.0); var sun = 0.0; let W = env.up.w * x.t; let ls = sun_way(rnd2()); let toward = dot(x.ng, ls) > 0.0;
  if (env.sunLight.y > 1e-6 && ((toward && dot(x.s.n, ls) > 0.0) || x.thin > 0.0 || x.hair)) { passed = vec3f(1.0); spread = vec2f(W, 0.0093); if (shadow(select(away(x.p, -x.ng), x.o, toward), ls, 1e30).tri == NONE) { sun = passed.y; } }
  lamps_kept(g.xy, x, &S);
  let four = g.xy / 2u; if (x.own || (all(four * 2u + 1u < env.size.xy) && all(of_four(four) == g.xy) && turn(four))) { enlist(1u, g.y * env.size.x + g.x); }
  if (bad(inR + inG + inB) || bad(vec3f(flood))) { inR = vec3f(0.0); inG = inR; inB = inR; flood = 0.0; } if (bad(S)) { S = vec3f(0.0); }
  let va = vectors(g.xy); noisy[va] = vec4f(inR, flood); noisy[va + 1u] = vec4f(inG, sun); let night = env.size.z == 1u && !x.hair && (indoors || env.sunLight.y * env.sun.y <= 800.0); noisy[va + 2u] = vec4f(inB, select(0.0, 1.0, night && close_lamps(x.p, x.ng, x.ng, -x.d, 1.0, vec3f(0.0), false).some)); noisy[at + 1u] = vec4f(S * x.to_spec, select(0.0, 1.0, stirred));
}

// One ray for four pixels, another of them in every frame. What it found lies in the third places of the four: 0 the place that was hit, its normal and side | 1 light, chance |
// 2 the pixel (1..4; 0 nothing), length of the ray, -, -
fn third(px: vec2u) -> u32 { return (px.y * env.size.x + px.x) * 3u + 2u; }
fn of_four(q: vec2u) -> vec2u { let k = (hashu(q.x + q.y * 4099u) + u32(env.frame)) & 3u; return min(q * 2u + vec2u(k & 1u, k >> 1u), env.size.xy - 1u); }
/** On a slow card only every second or fourth four sends its ray in a frame (`env.mode`); the others keep what theirs found last. */
fn turn(q: vec2u) -> bool { let n = u32(env.mode); return n < 2u || (q.x + q.y * (n / 2u) + u32(env.frame)) % n == 0u; }
/** Every pixel takes what the rays of its own four and of the three nearest fours found, as seen from its own place and by its own surface. */
@compute @workgroup_size(8, 8) fn share(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= env.size.xy)) { return; } let x = spot(g.xy); if (x.t > 9e5 || x.own) { return; } let at = (g.y * env.size.x + g.x) * 3u; let v = -x.d; var S = vec3f(0.0); var w = 0.0; var stir = 0.0; let side = vec2i(select(-1, 1, (g.x & 1u) == 1u), select(-1, 1, (g.y & 1u) == 1u)); let q0 = vec2i(g.xy / 2u); let n = vec2i(env.size.xy);
  for (var i = 0; i < 4; i++) {
    let q = q0 + vec2i(i & 1, i >> 1) * side; let b = q * 2; if (any(q < vec2i(0)) || any(b + 1 >= n)) { continue; } let bu = vec2u(b); let c = noisy[third(bu + vec2u(0u, 1u))]; if (c.x == 0.0) { continue; }
    let k1 = u32(c.x) - 1u; let px = bu + vec2u(k1 & 1u, k1 >> 1u); let z = seen[seen_at(px)]; let tc = bitcast<f32>(z.x); let pc = env.eye.xyz + eye_ray(px) * tc; let same = max(0.0, dot(from_oct(z.z), x.ng)); var k = exp(-abs(dot(pc - x.p, x.ng)) / (env.up.w * x.t * 1.5 + 0.002)) * pow(same, 8.0) * select(0.6, 1.0, i == 0); if (tc > 9e5 || k < 0.02) { continue; }
    w += k; let e = noisy[third(bu + vec2u(1u, 0u))]; if (e.w <= 0.0) { continue; } let h = noisy[third(bu)]; var l = h.xyz; var J = 1.0;
    if (c.z > 0.5) { let to = h.xyz - x.p; let d2 = max(dot(to, to), 1e-6); l = to / sqrt(d2); let hn = from_oct(bitcast<u32>(h.w)); let tc2 = pc - h.xyz; let dc2 = max(dot(tc2, tc2), 1e-6); J = clamp(dc2 / d2 * abs(dot(hn, l)) / max(abs(dot(hn, tc2 / sqrt(dc2))), 0.05), 0.1, 4.0); }
    if (dot(l, x.ng) <= 0.0) { continue; } let f = parts(x.s, x.k, v, l, 0.0); fall(x, l, e.rgb * (J / e.w * k)); let m = f.mirror * (J / e.w) * x.to_spec; S += e.rgb * m * min(1.0, 3.5 / max(lum(m), 1e-9)) * k; stir += c.w * k;      // at its own place a ray counts at most some three times; a neighbour's, seen from here, could count for a hundred
  }
  // no find is cut back to what the others found, though a lucky one lights sixteen pixels at once: that took a third of the light from shady places, where it comes from a few bright ones
  if (!(w > 0.0)) { return; }
  S /= w; let q1 = 1.0 / w; if (bad(inR + inG + inB) || bad(S) || bad(vec3f(flood))) { return; } let va = vectors(g.xy); noisy[va] += vec4f(inR, flood) * q1; noisy[va + 1u] += vec4f(inG * q1, 0.0); noisy[va + 2u] += vec4f(inB * q1, 0.0); noisy[at + 1u] += vec4f(S, stir / w);
}

/** Counts how many groups `send` needs in all, behind the two lists' numbers. */
fn sixteenths() -> vec2u { return (env.size.xy + 31u) / 32u; }
@compute @workgroup_size(1) fn tally() { let c = (u32(env.live.w) + 1u) * 8u + 14336u; var s = sixteenths(); if (env.mode > 1.0 && (u32(env.frame) & 1u) == 1u) { s = vec2u(0u); } atomicStore(&cells[c + 8u], atomicLoad(&cells[c]) + atomicLoad(&cells[c + 4u]) + s.x * s.y); }
/** Sends the rays of the second order, all from this one place, for what they need is long and would be compiled anew wherever it is called; and all at once, for at the end of every pass the card waits for its
 *  slowest rays, and so it waits only once. By their group:
 *  0 what panes and lacquer mirror (up to two a pixel, noted by `see`) | 1 light from everywhere: a ray for each pixel that wants its own, and one for every four of the others |
 *  2 one of every sixteen places those rays met in the last frame looks round itself and tells its cell what falls there */
/** For src/bench.ts, which leaves out one kind of ray after the other. */
fn send_(what0: u32) -> bool { return true; }
@compute @workgroup_size(8, 8) fn send(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let c = (u32(env.live.w) + 1u) * 8u + 14336u; var group = wg.x; var what = 0u; let n0 = atomicLoad(&cells[c]); if (group >= n0) { group -= n0; what = 1u; let n1 = atomicLoad(&cells[c + 4u]); if (group >= n1) { group -= n1; what = 2u; } }
  var px: vec2u; var which = 0u; if (what < 2u) { var e = listed(what, group * 64u + li); if (e == NONE) { return; } if (what == 0u) { which = e & 1u; e >>= 1u; } px = vec2u(e % env.size.x, e / env.size.x); }
  if (what == 2u) { let k = hashu(u32(env.frame)) & 3u; let s = sixteenths(); let g = vec2u(group % s.x, group / s.x) * 8u + vec2u(li & 7u, li >> 3u); px = (g * 2u + vec2u(k & 1u, k >> 1u)) * 2u; if (any(px + 1u >= env.size.xy)) { return; } } if (any(px >= env.size.xy)) { return; }
  let at = (px.y * env.size.x + px.x) * 3u; let four = px / 2u; let b = four * 2u; let whole = all(b + 1u < env.size.xy); sample_ = u32(env.frame); seed = hashu(px.x + px.y * 65537u); dim_ = 80u;
  var o: vec3f; var l: vec3f; var width = 0.1; var fan = 0.3; var weight = vec3f(1.0); var x: Spot; var r: Ray; var n = vec3f(0.0); var place = vec3f(0.0); var mine = false; var room = false;
  if (what == 0u) {
    telling = ((px.x + px.y * 7u + u32(env.frame) * 5u) & 31u) == 0u; let q = bitcast<vec4u>(noisy[mirror_at(px, which)]); let w = unpack4x8unorm(q.w); let t = bitcast<f32>(q.x); room = w.w > 0.5; weight = w.rgb * w.rgb; o = away(env.eye.xyz + eye_ray(px) * t, from_oct(q.y)); l = from_oct(q.z); fan = env.up.w * env.more.x; width = fan * t; dim_ = 60u + which * 20u;
  }
  else if (what == 1u) {
    let chosen = whole && all(of_four(four) == px) && turn(four); let k1 = 1.0 + f32((px.x & 1u) + (px.y & 1u) * 2u); let i2 = third(b + vec2u(0u, 1u)); x = spot(px);
    r = ray_from(x); if (chosen) { noisy[i2] = vec4f(k1, 0.0, 0.0, 0.0); noisy[third(b + vec2u(1u, 0u))] = vec4f(0.0); } if (!(r.pdf > 1e-6) || (r.back && !x.own)) { return; }
    mine = chosen && !r.back; room = x.inside; o = select(x.o, away(x.p, -x.ng), r.back); l = r.l; width = env.up.w * x.t; fan = 0.03 + x.s.rough * 0.25;
  } else {
    if (!(noisy[third(b + vec2u(0u, 1u))].z > 0.5)) { return; } let q = noisy[third(b)]; let w = bitcast<u32>(q.w); n = from_oct(w); place = q.xyz; room = (w & 1u) != 0u; sample_ = u32(env.frame) / 4u; seed = hashu(b.x + b.y * 65537u + 99u); dim_ = 0u; o = away(place, n); l = basis(n) * cosine(rnd2());
  }
  if (!send_(what)) { return; }
  {
    indoors = room; let c = come(o, l, width, fan, what == 0u); var L = c.L; if (bad(L)) { L = vec3f(0.0); }
    if (what == 0u) { if (tolds > 0u) { note(); } let i = seen_at(px) + 2u; let was = bitcast<vec4f>(seen[i]); seen[i] = bitcast<vec4u>(was + vec4f(weight * L, 0.0)); if (stirred) { seen[i - 1u].z |= 8u; } return; }      // 8: what one sees mirrored here moves
    if (what == 1u) {
      L = tame(L); if (x.own) { let f = parts(x.s, x.k, -x.d, l, x.thin); let S = L * f.mirror / r.pdf * x.to_spec; if (!x.hair) { fall(x, l, L / r.pdf); } if (!bad(inR + inG + inB) && !bad(S)) { let va = vectors(px); noisy[va] += vec4f(inR, flood); noisy[va + 1u] += vec4f(inG, 0.0); noisy[va + 2u] += vec4f(inB, 0.0); let was = noisy[at + 1u]; noisy[at + 1u] = vec4f(was.rgb + S, max(was.w, select(0.0, 1.0, stirred))); } }
      if (mine) { noisy[third(b)] = select(vec4f(l, 0.0), vec4f(c.p, bitcast<f32>((to_oct(c.n) & 0xfffffffeu) | select(0u, 1u, indoors))), c.some); noisy[third(b + vec2u(1u, 0u))] = vec4f(L, r.pdf); noisy[third(b + vec2u(0u, 1u))] = vec4f(1.0 + f32((px.x & 1u) + (px.y & 1u) * 2u), c.t, select(0.0, 1.0, c.some), select(0.0, 1.0, stirred)); }
      return;
    }
    indoors = room; var D = vec3f(0.0); var S = vec3f(0.0); var f: Lobes; f.a2 = 1.0; f.comp = vec3f(1.0); lamp_parts(place, n, default_surface_n(n), f, n, 0.0, &D, &S);
    learn(place, n, rnd2(), min((L + D) * PI, vec3f(env.clamp_ * 3.0)), select(160u, 24u, stirred));
  }
}
fn default_surface_n(n: vec3f) -> Surface { return surface_of(vec3f(1.0), n, 1.0); }
