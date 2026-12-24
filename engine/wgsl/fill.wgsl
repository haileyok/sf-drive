// What every pixel of the finished picture looks like: its own surface (the triangle wgsl/draw.wgsl found there, with all its pictures), in the light that the traced pixels round it found. Behind the shared code.
@group(2) @binding(0) var vis: texture_2d<u32>;
@group(2) @binding(1) var pane: texture_2d<u32>;                                // the nearest pane of glass before it; 0: none
@group(2) @binding(2) var<storage, read> lists: array<vec2u>;
@group(2) @binding(3) var<storage, read> seen: array<vec4u>;                    // the traced pixels, as in live.wgsl
@group(2) @binding(4) var<storage, read> noisy: array<vec4f>;                   // from 7 places a pixel on: what of `add` anybody can work out by himself (the air's own light, the surface's), and whether a pane stands before it (2) or not (1)
@group(2) @binding(5) var matt0: texture_2d<f32>;                               // matt light: a vector for each colour (wgsl/live.wgsl `fall`), how much in all, the share of the sun
@group(2) @binding(12) var matt1: texture_2d<f32>;
@group(2) @binding(13) var matt2: texture_2d<f32>;
@group(2) @binding(6) var mirrored: texture_2d<f32>;
@group(2) @binding(8) var full: texture_storage_2d<rgba16float, write>;         // light; 1: something moves here or in its light, + 2: much of its light comes from traced pixels as it is (mirrors, hair, people)
@group(2) @binding(9) var way: texture_storage_2d<rgba16float, write>;          // how many pixels away it was one frame ago, how far off it is, and was
@group(2) @binding(10) var<storage, read> back: array<vec4f>;
@group(2) @binding(7) var depth_: texture_depth_2d;                              // how near what was drawn is, panes too: env.more.w through the distance ahead
struct Dim { ex: vec4f }
@group(2) @binding(11) var<uniform> dim: Dim;                                   // x: by how much wgsl/smooth.wgsl has darkened its light
fn mine(k: u32) -> u32 { return k * 3u + u32(env.more.z); }
fn looks(px: vec2f) -> vec2f { let u = (px + 0.5 + env.shift.xy) / vec2f(env.size.xy); return (floor(u * env.full.xy - env.full.zw) + 0.5 + env.full.zw) / env.full.xy * 2.0 - 1.0; }      // as in live.wgsl
fn way_of(q: vec2f) -> vec3f { return normalize(env.ahead.xyz + env.right.xyz * q.x - env.up.xyz * q.y); }
fn who_moves(inst: u32, x: u32) -> u32 { if (inst < env.moving) { return 0u; } let b = words[env.at0.x + inst * 8u + 7u].y; return select(select(inst + 1u - env.moving, b + (x & 63u), b != 0u), b & 0x7fffffffu, b >= 0x80000000u); }
fn moved_back(p: vec3f, id: u32) -> vec3f { if (id == 0u) { return p; } let k = (id - 1u) * 3u; let q = vec4f(p, 1.0); return vec3f(dot(back[k], q), dot(back[k + 1u], q), dot(back[k + 2u], q)); }
/** Where a place stood in the last picture, 0..1; z: how far off. */
fn before(p: vec3f, far: bool) -> vec3f { let v = select(p - env.wasEye.xyz, p, far); let z = dot(v, env.wasAhead.xyz); if (z <= 1e-3) { return vec3f(-9.0); } let R = env.wasRight.xyz; let U = env.wasUp.xyz; return vec3f(vec2f(dot(v, R) / dot(R, R), -dot(v, U) / dot(U, U)) / z * 0.5 + 0.5, length(v)); }
/** The sun on a surface, as wgsl/clean.wgsl does it. */
fn sunlit(base: vec3f, f0: vec3f, rough: f32, all: vec3f, comp: vec3f, n: vec3f, v: vec3f, thin: f32, leaf: bool, skin: f32) -> vec3f {
  let L = env.sun.xyz; let nl = dot(n, L); let nv = max(dot(n, v), 1e-3); if (nl <= 0.0) { return base * thin * -nl / PI * select(vec3f(1.0), vec3f(0.97, 1.05, 0.6), leaf); }
  let h = normalize(v + L); let a1 = max(rough * rough, 0.004); let a2 = a1 * a1; let nh = dot(n, h); let z = nh * nh * (a2 - 1.0) + 1.0; let Di = min(a2 / (PI * z * z), 4000.0); let V = 0.5 / max(1e-6, nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2)); let F = fresnel(f0, max(dot(v, h), 0.0));
  let lv = dot(L, v); let sg = rough * 0.5; let e = lv - nl * nv; let k = select(1.0, max(nl, nv), e > 0.0); let m = (1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * sg)) * (1.0 + sg * e / max(k, 1e-3)) / PI; return base * (1.0 - all) * m * mix(vec3f(nl), pow(vec3f(nl), vec3f(0.66, 0.96, 1.1)), skin) + F * Di * V * comp * nl;
}
/** Where that stands which was drawn at a place of the picture, seen from the eye. */
fn stands(q: vec2i) -> vec3f { let z = env.more.w / max(textureLoad(depth_, q, 0), 1e-7); let u = (vec2f(q) + 0.5 + env.full.zw) / env.full.xy * 2.0 - 1.0; return (env.ahead.xyz + env.right.xyz * u.x - env.up.xyz * u.y) * z; }
/** How much light falls on a surface that leans the way `n`, where the triangle under it leans `ng`: n times each colour's vector. That is exact for light above both horizons; what a leaning place no longer
 *  sees of the sky it sees of the surface beside it, about as bright: a quarter of all light times how much it leans, as far as light comes from everywhere (then the vectors are half as long as the light in all). */
fn falls_on(A: mat3x4f, nr: vec3f, n: vec3f, nb: vec3f, ng: vec3f) -> vec3f {
  let all = max(A[0].w, 1e-9); let size = vec3f(length(A[0].xyz), length(A[1].xyz), length(A[2].xyz)); let hue = size / max(lum(size), 1e-9); let even = clamp(2.0 - 2.0 * length(A[0].xyz * 0.2126 + A[1].xyz * 0.7152 + A[2].xyz * 0.0722) / all, 0.0, 1.0);
  return max(vec3f(dot(A[0].xyz, nr), dot(A[1].xyz, n), dot(A[2].xyz, nb)) + hue * (all * even * 0.25 * (1.0 - dot(n, ng))), hue * all * 0.015);
}
/** How bright it is, by those vectors, the way `r` against all round: 1 when light comes evenly. Good to about sixty degrees, no more; but what a rough surface mirrors is hardly sharper. */
fn from_there(A: mat3x4f, r: vec3f, ng: vec3f, rough: f32) -> f32 { let m = (A[0].xyz * 0.2126 + A[1].xyz * 0.7152 + A[2].xyz * 0.0722) / max(A[0].w, 1e-9) - 0.5 * ng; return clamp(1.0 + 3.0 * dot(m, r) * mix(1.0, 0.25, smoothstep(0.4, 0.9, rough)), 0.2, 4.0); }
fn dither(g: vec2u) -> f32 { return fract(52.9829189 * fract(dot(vec2f(g) + 5.588238 * f32(u32(env.frame) & 63u), vec2f(0.06711056, 0.00583715)))); }
/** How open a place is to what lies round it within a hand's breadth or two: 1 open, 0 shut in. The light of the traced pixels is right on the whole, but it has been smoothed over more than that, so shoes, chairs,
 *  window frames and lapels seemed to float. Two cuts through the picture in a frame, each to both sides: how high does what lies there stand above the horizon, and how much of the light that falls evenly from all
 *  sides is left between the two (after Jimenez et al. 2016, "Practical Realtime Strategies for Accurate Indirect Occlusion"). `p` from the eye; `one`: metres a pixel there. */
const REACH = 0.36;
fn nook(g: vec2u, p: vec3f, n: vec3f, one: f32) -> f32 {
  let most = min(REACH / one, 170.0); if (most < 2.5) { return 1.0; } let last = vec2i(env.full.xy) - 1; let r = dither(g); let r2 = dither(g + 37u); let R = most * one; let v = -normalize(p); var sum = 0.0; let right = normalize(env.right.xyz); let up = normalize(env.up.xyz);
  for (var c = 0; c < 2; c++) {
    let a = (f32(c) + r) * 1.5707963; let w = vec2f(cos(a), sin(a)); let to = right * w.x - up * w.y; let across = normalize(cross(to, v)); let along = cross(v, across);
    let m = n - across * dot(n, across); let size = max(length(m), 1e-4); let lean = atan2(dot(m, along), dot(m, v)); var high = vec2f(-1.0);
    for (var side = 0; side < 2; side++) {
      let turn = select(-1.0, 1.0, side == 1); let low = cos(clamp(lean + turn * 1.5707963, -3.1415926, 3.1415926)); var h = low;
      for (var k = 0; k < 4; k++) { let far = 1.0 + (most - 1.0) * pow((f32(k) + r2) * 0.25, 1.7); let q = vec2i(g) + vec2i(round(w * (turn * far))); if (any(q < vec2i(0)) || any(q > last)) { break; } let d = stands(q) - p; let l2 = dot(d, d); let l = sqrt(l2 + 1e-10); if (l2 < one * one * 0.25) { continue; }
        h = max(h, mix(low, dot(d, v) / l, clamp(2.0 - 2.0 * l / R, 0.0, 1.0))); }
      high[side] = h;
    }
    let h0 = lean + max(-acos(clamp(high.x, -1.0, 1.0)) - lean, -1.5707963); let h1 = lean + min(acos(clamp(high.y, -1.0, 1.0)) - lean, 1.5707963);
    sum += size * 0.25 * (2.0 * cos(lean) - cos(2.0 * h0 - lean) - cos(2.0 * h1 - lean) + 2.0 * (h0 + h1) * sin(lean));
  }
  return clamp(sum * 0.5, 0.06, 1.0);
}
/** No edge that was built is razor sharp: within half a centimetre of one the surface leans over towards where it falls away, and catches the light there that neither of its two faces has. Looks at eight
 *  places round this one; xyz: how far to lean, w: how much of an edge it is. */
const ROUND = 0.0055;
fn edge_of(g: vec2u, p: vec3f, n: vec3f, one: f32) -> vec4f {
  let r = ROUND / one; if (r < 0.8) { return vec4f(0.0); } let last = vec2i(env.full.xy) - 1; let some = smoothstep(0.8, 1.6, r); let far = min(r, 14.0); let turn = dither(g) * 0.785398; var o = vec4f(0.0);
  for (var k = 0; k < 8; k++) { let a = f32(k) * 0.785398 + turn; let q = vec2i(g) + vec2i(round(vec2f(cos(a), sin(a)) * max(far, 1.0))); if (any(q < vec2i(0)) || any(q > last)) { continue; } let d = stands(q) - p; let h = dot(d, n); let side = d - n * h; let l = length(side); if (l < 1e-6) { continue; }
    // falls away: another face of the same thing, or its rim before something further off
    let fall = clamp((-h - 0.12 * l) / (l + 1e-5), 0.0, 1.0); o += vec4f(side / l * fall, fall); }
  return o * (some / 8.0);
}
/** Does something close by stand before the sun? The traced shadow is as wide as a traced pixel at its edge, and gone where a chair's foot meets the ground. */
fn sun_free(g: vec2u, p: vec3f, n: vec3f, one: f32) -> f32 {
  let L = env.sun.xyz; if (dot(n, L) <= 0.02 || one > 0.03) { return 1.0; } let long = min(0.45, one * 90.0); let r = dither(g + 17u); let last = vec2i(env.full.xy) - 1; let o = p + n * (one * 1.5 + 0.002); let R = env.right.xyz / dot(env.right.xyz, env.right.xyz); let U = env.up.xyz / dot(env.up.xyz, env.up.xyz);
  for (var k = 0; k < 8; k++) { let P = o + L * long * pow((f32(k) + 0.3 + r * 0.7) / 8.0, 1.4); let z = dot(P, env.ahead.xyz); if (z < 0.05) { break; } let q = vec2i(floor((vec2f(dot(P, R), -dot(P, U)) / z * 0.5 + 0.5) * env.full.xy - env.full.zw)); if (any(q < vec2i(0)) || any(q > last)) { break; }
    let deep = z - env.more.w / max(textureLoad(depth_, q, 0), 1e-7); if (deep > one * 2.0 + 0.004 && deep < 0.22) { return 0.0; } }
  return 1.0;
}
/** The same for all other light. The smoothing (wgsl/smooth.wgsl) wipes the thin shadow under a kerb, a lapel or a crate away: by night a traced pixel meets its lamp too seldom to tell shadow from chance. But the
 *  vectors say how the light lies: evenly from all sides it makes one half as long as itself, straight up from the face, from one side one as long as itself. So any is a share f from one side and the rest from
 *  everywhere; that share is looked for on its way through the picture, in a narrow cone, and `nook` tells how much of the rest gets in. x: how much of the one-sided light comes through, y: its share of what falls here. */
fn side_free(g: vec2u, p: vec3f, n: vec3f, one: f32, A: mat3x4f) -> vec2f {
  let b = (A[0].xyz * 0.2126 + A[1].xyz * 0.7152 + A[2].xyz * 0.0722) / max(A[0].w, 1e-9) - 0.5 * n; let bn = dot(b, n); let f = clamp((bn + sqrt(bn * bn + 3.0 * dot(b, b))) / 1.5, 0.0, 1.0); if (f < 0.12) { return vec2f(1.0, 0.0); }
  let l0 = normalize(b + 0.5 * f * n); let up_ = max(dot(n, l0), 0.0); let share = f * up_ / max(f * up_ + (1.0 - f) * 0.5, 1e-3); if (share < 0.06 || one > 0.03) { return vec2f(1.0, 0.0); }
  let r = dither(g + 17u); let a = dither(g + 71u) * 6.2831853; let B = basis(l0); let L = normalize(l0 + (B[0] * cos(a) + B[1] * sin(a)) * (0.22 * sqrt(dither(g + 113u)))); if (dot(n, L) <= 0.02) { return vec2f(1.0, share); }
  let long = min(0.42, one * 130.0); let last = vec2i(env.full.xy) - 1; let o = p + n * (one * 1.5 + 0.002); let R = env.right.xyz / dot(env.right.xyz, env.right.xyz); let U = env.up.xyz / dot(env.up.xyz, env.up.xyz);
  for (var i = 0; i < 8; i++) { let far = long * pow((f32(i) + 0.3 + r * 0.7) / 8.0, 1.5); let P = o + L * far; let z = dot(P, env.ahead.xyz); if (z < 0.05) { break; } let q = vec2i(floor((vec2f(dot(P, R), -dot(P, U)) / z * 0.5 + 0.5) * env.full.xy - env.full.zw)); if (any(q < vec2i(0)) || any(q > last)) { break; }
    let deep = z - env.more.w / max(textureLoad(depth_, q, 0), 1e-7); if (deep > one * 2.0 + 0.004 && deep < 0.25) { return vec2f(smoothstep(0.65, 1.0, far / long), share); } }
  return vec2f(1.0, share);
}
/** How much a neighbour counts that is `d` traced pixels away, one and a half at most: comes to nothing there by itself, so nothing jumps where another neighbour takes its turn (a square spline). */
fn soft_(d: f32) -> f32 { let a = abs(d); return select(0.5 * max(0.0, 1.5 - a) * max(0.0, 1.5 - a), 0.75 - a * a, a < 0.5); }
/** Two programs, compiled side by side (src/raster.ts), each in half the time of one: 1 paints the ground, whose surface is the longest, 2 the rest and the sky. 0: all in one. BULBS: with lamps right beside what they light; by day that part is left out. */
const PART = 0u; const GROUND = 1u; const BULBS = false;
@compute @workgroup_size(8, 8) fn fill(@builtin(global_invocation_id) g: vec3u) {
  let N = env.full.xy; if (any(vec2f(g.xy) >= N)) { return; } let u = (vec2f(g.xy) + 0.5 + env.full.zw) / N; let d = way_of(u * 2.0 - 1.0); let eye = env.eye.xyz; let v0 = drawn_at(g.xy, d); let glass = textureLoad(pane, g.xy, 0).x != 0u;
  let n = vec2f(env.size.xy); let at = u * n - env.shift.xy; let c0 = floor(at); let e0 = c0 + 0.5 - at; sample_ = u32(env.frame); seed = hashu(g.x + g.y * 65537u); dim_ = 0u;
  var add = vec3f(0.0); var ws = 0.0;
  if (v0 == 0u) {
    if (PART == 1u) { return; }
    var c = select(sky_seen(d), vec3f(0.0), glass); if (!glass && dot(d, env.sun.xyz) > env.sun.w) { c += min(env.sunLight.rgb * env.sunLight.w, vec3f(4e5)); }
    for (var k = 0; k < 9; k++) { let o = vec2f(f32(k % 3 - 1), f32(k / 3 - 1)); let q = vec2u(clamp(c0 + o, vec2f(0.0), n - 1.0)); let i = q.y * env.size.x + q.x; let b = noisy[env.size.x * env.size.y * 7u + i]; if ((b.w > 1.5) != glass || bitcast<f32>(seen[mine(i)].x) < 9e5 || (seen[mine(i) + 1u].z & 0x20u) != 0u) { continue; } let e = e0 + o; let x = exp(-1.2 * dot(e, e)); let a = max(bitcast<vec4f>(seen[mine(i) + 2u]).rgb - select(b.rgb, vec3f(0.0), glass), vec3f(0.0)); let xa = x / (1.0 + lum(a) * dim.ex.x * 6.0); add += a * xa; ws += xa; }
    if (ws > 0.0) { c += add / ws; } let b = before(d, true); textureStore(full, g.xy, vec4f(min(c, vec3f(65000.0)), select(0.0, 2.0, glass))); textureStore(way, g.xy, vec4f((b.xy - u) * N, 60000.0, 60000.0)); return;
  }
  // the triangle, and where in it this pixel's ray meets it
  let f = drawn(v0, eye, d);
  if (PART != 0u && (words[env.at0.y + tris[f.tri].w * 8u].x == GROUND) != (PART == 1u)) { return; }
  let t = f.t; let h = hit_of(f, eye, d, env.up.w * env.more.x * t); let m = material(h.mat); var s = surface(h, m); let v = h.v; let hair = is_hair(s); var nn = select(s.n, s.hair, hair); let p = eye + d * t; let own = env.up.w * t; let m1 = own * env.more.x; let ns = select(-h.ns, h.ns, dot(h.ns, d) < 0.0); let solid = !glass && !hair && lum(s.through) <= 0.0;
  if (solid && m1 < ROUND * 0.8 && f.inst < env.moving) {
    let e = edge_of(g.xy, p - eye, select(-h.ng, h.ng, dot(h.ng, d) < 0.0), m1); if (e.w > 0.0) { nn = normalize(nn + e.xyz * 1.5);
      // there paint is rubbed off first, and stone is chipped: in places, not all along
      let w0 = (p + ORIGIN) * 9.0; let rub = smoothstep(0.1, 0.32, e.w) * smoothstep(0.5, 0.72, noise3(w0) * 0.65 + noise3(w0 * 5.3) * 0.35) * smoothstep(0.25, 0.5, s.rough) * (1.0 - s.metal); s.base = mix(s.base, mix(s.base, vec3f(lum(s.base)), 0.45) * 1.25 + 0.03, rub * 0.7); s.rough = mix(s.rough, max(s.rough, 0.8), rub); } }
  let base = s.base * (1.0 - s.metal); let f0 = clamp(select(mix(vec3f(s.f0), s.base, s.metal), s.base, hair), vec3f(0.0), vec3f(1.0)); let thin = clamp(lum(s.through) / max(lum(s.base), 0.02), 0.0, 1.0); let nv = max(dot(nn, v), 1e-3); let ab = env_ab(s.rough, nv); let all = f0 * ab.x + ab.y * edge(f0); let comp = 1.0 + f0 * (1.0 / max(ab.x + ab.y, 0.1) - 1.0);
  // light: from the nine traced pixels round it, as far as they lie on the same surface; where hardly one does (the edge of a board, a window bar) from all of them, those that face the same way most: from the
  // nearest alone such edges came out dotted, light and dark
  let who = who_moves(f.inst, h.x); const NIL = mat3x4f(vec4f(0.0), vec4f(0.0), vec4f(0.0)); var D = NIL; var M = vec4f(0.0); var near = 1e9; var nd = NIL; var nm = vec4f(0.0); var na = vec3f(0.0); var wa = 0.0; var wb = 0.0; var T = vec3f(0.0); var nT = vec3f(0.85); var stirred = who != 0u; var someHair = false; var hb = vec3f(0.0); var hl = vec3f(0.0); var hw = 0.0; let one = 1.0 / dim.ex.x; var D2 = NIL; var M2 = vec4f(0.0); var w2 = 0.0;
  // while the view moves nothing has been gathered yet: a mirrored find much brighter than those round it is luck, not light
  let moving = smoothstep(0.0005, 0.004, length(env.ahead.xyz - env.wasAhead.xyz) + length(eye - env.wasEye.xyz) * 0.12); var bright = 0.0; var all_ = 0.0; var many = 0.0;
  if (moving > 0.0) { for (var k = 0; k < 9; k++) { let q = vec2u(clamp(c0 + vec2f(f32(k % 3 - 1), f32(k / 3 - 1)), vec2f(0.0), n - 1.0)); let i = q.y * env.size.x + q.x; if (bitcast<f32>(seen[mine(i)].x) > 9e5 || (seen[mine(i) + 1u].z & 0x20u) != 0u) { continue; } let a = lum(max(bitcast<vec4f>(seen[mine(i) + 2u]).rgb - noisy[env.size.x * env.size.y * 7u + i].rgb, vec3f(0.0))); if (a > 1e-3) { bright = max(bright, a); all_ += a; many += 1.0; } } }
  // (not in panes: they mirror one place exactly, and cut back letter by letter a neon sign in a shop window fell into blocks)
  let most = select(mix(1e9, select(1e9, (all_ - bright) / max(many - 1.0, 1.0) * 2.5 + 1e-4, many > 3.5), moving), 1e9, glass);
  // what a pane mirrors is averaged as the eye sees it, bright places pressed together: else a sign's light swamps its neighbours and its letters stand there in steps
  // what a rough surface mirrors goes from pixel to pixel as it leans: the traced ones tell how much more or less comes than the vectors say for their own way (wgsl/smooth.wgsl), and this one asks for its own
  let relief = select(smoothstep(0.18, 0.42, s.rough), 0.0, hair);
  for (var k = 0; k < 9; k++) {
    let o = vec2f(f32(k % 3 - 1), f32(k / 3 - 1)); let q = vec2u(clamp(c0 + o, vec2f(0.0), n - 1.0)); let i = q.y * env.size.x + q.x; let z = seen[mine(i)]; let tq = bitcast<f32>(z.x); if (tq > 9e5) { continue; } let z1 = seen[mine(i) + 1u]; let b = noisy[env.size.x * env.size.y * 7u + i];
    let pq = eye + way_of(looks(vec2f(q))) * tq; let off = abs(dot(pq - p, h.ng)); let same = max(0.0, dot(from_oct(z.z), h.ng)); let strands = hair && (z1.z & 2u) != 0u; someHair = someHair || strands; if (strands) { let c1 = unpack4x8unorm(z1.x).rgb; let e1 = e0 + o; let y1 = exp(-1.6 * dot(e1, e1)); hb += c1 * c1 * y1; hl += textureLoad(mirrored, q, 0).rgb * y1; hw += y1; } let like = select(select(0.05, 1.0, (z1.w != 0u) == (who != 0u)), select(0.01, 1.0, strands), hair) * select(0.02, 1.0, (b.w > 1.5) == glass); let tt = unpack4x8unorm(z1.y).rgb; let through = select(vec3f(1.0), min(tt * tt / exp(-tq * env.haze.w), vec3f(1.0)), glass && b.w > 1.5); let e = e0 + o; let far = length(pq - p) / own + (1.0 - same) * 6.0 + (1.0 - like) * 30.0;
    let x = exp(-1.6 * dot(e, e)) * select(exp(-off / (own * 1.2 + 0.003)) * pow(same, 6.0), 1.0, strands) * like; let l = mat3x4f(textureLoad(matt0, q, 0), textureLoad(matt1, q, 0), textureLoad(matt2, q, 0)); let r = textureLoad(mirrored, q, 0); var a = max(bitcast<vec4f>(seen[mine(i) + 2u]).rgb - b.rgb, vec3f(0.0)); a *= min(1.0, most / max(lum(a), 1e-9));
    if (far < near) { near = far; nd = l; nm = r; na = a; nT = through; } D += l * x; M += r * x; ws += x; let y = mix(exp(-2.2 * dot(e, e)), soft_(e.x) * soft_(e.y), moving) * select(0.0, 1.0, (b.w > 1.5) == glass) * select(x + 1e-4, 1.0, glass) * select(1.0, 0.0, (z1.z & 0x20u) != 0u); let ya = y * select(1.0, 1.0 / (1.0 + lum(a) * dim.ex.x * 6.0), glass); add += a * ya; T += through * y; wa += y; wb += ya; stirred = stirred || (z1.z & 8u) != 0u;
  }
  // only where hardly a neighbour lies on the same surface: the light of all nine, looked up once more
  if (ws <= 0.05) { for (var k = 0; k < 9; k++) {
    let o = vec2f(f32(k % 3 - 1), f32(k / 3 - 1)); let q = vec2u(clamp(c0 + o, vec2f(0.0), n - 1.0)); let i = q.y * env.size.x + q.x; let z = seen[mine(i)]; let tq = bitcast<f32>(z.x); if (tq > 9e5) { continue; } let z1 = seen[mine(i) + 1u]; let e = e0 + o;
    let pq = eye + way_of(looks(vec2f(q))) * tq; let off = abs(dot(pq - p, h.ng)); let same = max(0.0, dot(from_oct(z.z), h.ng)); let like = select(select(0.05, 1.0, (z1.w != 0u) == (who != 0u)), select(0.01, 1.0, (z1.z & 2u) != 0u), hair) * select(0.02, 1.0, (noisy[env.size.x * env.size.y * 7u + i].w > 1.5) == glass);
    let x2 = exp(-0.8 * dot(e, e)) * (0.08 + same) / (1.0 + off / (own * 8.0 + 0.03)) * (0.1 + like); D2 += mat3x4f(textureLoad(matt0, q, 0), textureLoad(matt1, q, 0), textureLoad(matt2, q, 0)) * x2; M2 += textureLoad(mirrored, q, 0) * x2; w2 += x2;
  } }
  if (ws > 0.05) { D *= 1.0 / ws; M /= ws; } else if (w2 > 1e-6) { let k = ws / 0.05; D = D2 * ((1.0 - k) / w2) + D * (k / max(ws, 1e-9)); M = mix(M2 / w2, M / max(ws, 1e-9), k); } else { D = nd; M = nm; } if (wa > 1e-6) { add /= max(wb, 1e-9); T /= wa; } else { add = na * select(0.0, 1.0, near < 1e8); T = select(vec3f(1.0), nT, glass); } stirred = stirred || M.w > 0.015; var sunny = D[1].w; let face = select(-h.ng, h.ng, dot(h.ng, d) < 0.0);
  // light goes into skin and comes out beside, red the furthest: red sees less of its pores and folds, blue the most
  let round_ = select(-h.ns, h.ns, dot(h.ns, d) < 0.0); let k_ = clamp(s.skin, 0.0, 1.0) * 0.6; var dl = falls_on(D, normalize(mix(nn, round_, k_)), normalize(mix(nn, round_, k_ * 0.5)), nn, face) * one; var ml = M.rgb * one; if (relief > 0.0) { ml *= mix(1.0, from_there(D, reflect(d, nn), face, s.rough), relief); } if (hair && hw > 0.0) { ml = hl / hw * one * clamp(s.base / max(hb / hw, vec3f(1e-3)), vec3f(0.35), vec3f(2.6)); }      // the traced hairs' light has their colours in it: this one has its own, or a head of hair is a smear
  if (!glass && !hair && t < 90.0) { let o = select(nook(g.xy, p - eye, ns, m1), 1.0, thin > 0.05);      /* not what light goes through: a blade of grass among blades gets it from all sides, it stood there black */ let q = select(vec2f(1.0, 0.0), side_free(g.xy, p - eye, ns, m1, D), thin <= 0.0);
    // what is shut in gets some light back from its own walls, the more the lighter they are (Jimenez et al. 2016); those beside it are on the whole darker than a white shirt
    let b1 = min(s.base, 0.3 + 0.4 * s.base); dl *= mix(max(vec3f(o), ((o * (2.0404 * b1 - 0.3324) + (-4.7951 * b1 + 0.6417)) * o + (2.7552 * b1 + 0.6903)) * o), vec3f(q.x), q.y); ml *= mix(1.0, mix(o, q.x, q.y), 0.35 + 0.5 * s.rough); if (sunny > 0.02 && thin <= 0.05) { sunny *= sun_free(g.xy, p - eye, ns, m1); } }
  let matt = dl / PI * base * (1.0 - all) + ml * all * comp; var c = select(matt + far_lamps(p, h.ng) / PI * base * (1.0 - all), select(dl / PI * s.base, ml, someHair), hair);      // a hair whose neighbours were all something else has at least their light
  if (BULBS && D[2].w > 1e-4 && !hair) { let ar = max(s.rough * s.rough, 0.002); let q = close_lamps(p, nn, face, v, ar * ar, f0, true); c += q.matt / PI * base * (1.0 - all) + q.mirror * comp; }
  let sun = select(sunlit(base, f0, s.rough, all, comp, nn, v, thin, s.through.b * s.base.g < s.through.g * s.base.b * 0.8, clamp(s.skin, 0.0, 1.0)), hair_light(f0, s.rough, nn, v, env.sun.xyz), hair); c += sun * env.sunLight.rgb * sunny;
  if (s.coat > 0.0) { c *= 1.0 - s.coat * fresnel(vec3f(0.04), max(dot(top_of(s), v), 1e-3)).x; }
  let air = exp(-t * env.haze.w); c = T * (air_of(d) * (1.0 - air) + air * (s.emit + c)) + add; if (bad(c)) { c = vec3f(0.0); }
  if ((m.flags & 64u) != 0u) { let part = 0.006 / max(0.55 * env.up.w * env.more.x * t, 0.006); if (part < 0.99) { let o = 3; let F = vec2i(N) - 1; let i = vec2i(g.xy); if (textureLoad(vis, clamp(i + vec2i(o, o), vec2i(0), F), 0).x == 0u || textureLoad(vis, clamp(i - vec2i(o, o), vec2i(0), F), 0).x == 0u || textureLoad(vis, clamp(i + vec2i(-o, o), vec2i(0), F), 0).x == 0u || textureLoad(vis, clamp(i + vec2i(o, -o), vec2i(0), F), 0).x == 0u) { c = mix(sky_seen(d), c, part); } } }      // a wire is drawn one pixel wide at least; how much of that is wire and how much sky
  let b = before(moved_back(p, who), false); textureStore(full, g.xy, vec4f(min(c, vec3f(65000.0)), select(0.0, 1.0, stirred) + select(0.0, 2.0, glass || hair || who != 0u || s.coat > 0.02 || s.rough < 0.3))); textureStore(way, g.xy, vec4f(clamp((b.xy - u) * N, vec2f(-30000.0), vec2f(30000.0)), min(t, 60000.0), min(b.z, 60000.0)));
}
