// The live picture, first half: what each pixel sees, and a few rays for its light. The second half (clean.wgsl) takes the noise out.
//   see: the first surface through panes of glass, with sharp reflections traced at once
//   lit: one ray to the sun, one to a lamp, one for light from everywhere; the places these hit remember their light in cells in the world, so that one ray has seen many bounces
// A pixel of `seen`: 0: distance, normal, normal of the triangle, colour + roughness | 1: mirror colour + coat, what panes let through + flags, -, - | 2: light that is ready (rgb), share of matt light
@group(2) @binding(0) var<storage, read_write> seen: array<vec4u>;
@group(2) @binding(1) var<storage, read_write> cells: array<atomic<u32>>;      // key, last used, samples, light r, g, b, -, -
@group(2) @binding(2) var<storage, read_write> noisy: array<vec4f>;            // matt light, sun seen | mirrored light, distance | -

fn to_oct(n: vec3f) -> u32 { let q = n.xy / (abs(n.x) + abs(n.y) + abs(n.z)); let e = select(q, (1.0 - abs(q.yx)) * select(vec2f(-1.0), vec2f(1.0), q >= vec2f(0.0)), n.z < 0.0); return pack2x16snorm(e); }
fn eye_ray(px: vec2u) -> vec3f { let q = (vec2f(px) + 0.5 + env.shift.xy) / vec2f(env.size.xy) * 2.0 - 1.0; return normalize(env.ahead.xyz + env.right.xyz * q.x - env.up.xyz * q.y); }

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
  atomicStore(&cells[spare], k.y); atomicStore(&cells[spare + 1u], now); atomicStore(&cells[spare + 2u], 0u); return spare;
}
fn remembered(p: vec3f, n: vec3f, u: vec2f) -> vec4f {
  let c = find(cell_key(p, n, u), false); if (c == NONE) { return vec4f(0.0); } let m = atomicLoad(&cells[c + 2u]); if (m == 0u) { return vec4f(0.0); }
  atomicStore(&cells[c + 1u], u32(env.frame)); return vec4f(bitcast<f32>(atomicLoad(&cells[c + 3u])), bitcast<f32>(atomicLoad(&cells[c + 4u])), bitcast<f32>(atomicLoad(&cells[c + 5u])), f32(m));
}
fn learn(p: vec3f, n: vec3f, u: vec2f, e: vec3f) {
  let c = find(cell_key(p, n, u), true); if (c == NONE || bad(e)) { return; } let m = atomicLoad(&cells[c + 2u]) + 1u; let k = 1.0 / f32(min(m, 160u));
  let old = vec3f(bitcast<f32>(atomicLoad(&cells[c + 3u])), bitcast<f32>(atomicLoad(&cells[c + 4u])), bitcast<f32>(atomicLoad(&cells[c + 5u]))); let v = select(mix(old, e, k), e, m == 1u);
  atomicStore(&cells[c + 3u], bitcast<u32>(v.x)); atomicStore(&cells[c + 4u], bitcast<u32>(v.y)); atomicStore(&cells[c + 5u], bitcast<u32>(v.z)); atomicStore(&cells[c + 1u], u32(env.frame)); atomicStore(&cells[c + 2u], min(m, 1000u));
}

struct Far { L: vec3f, t: f32, p: vec3f, n: vec3f, some: bool, base: vec3f }
/** What comes along a ray, with one ray to the sun where it ends and the cell's memory for the rest. `sharp`: the reflection itself will be seen. */
fn come(o0: vec3f, d: vec3f, w0: f32, fan: f32, sharp: bool) -> Far {
  var o = o0; var T = vec3f(1.0); var r: Far; var t = 0.0;
  for (var i = 0u; i < 4u; i++) {
    spread = vec2f(w0 + fan * t, fan); let f = closest(o, d, 1e30);
    if (f.tri == NONE) { r.L += T * sky(d); r.t = 1e4; return r; }
    t += f.t; let h = hit_of(f, o, d, w0 + fan * t); let m = material(h.mat); let s = surface(h, m);
    if ((m.flags & GLASS) != 0u) { if (sharp || (m.flags & LIT) == 0u) { r.L += T * s.emit; } let c = max(dot(h.ng, h.v), 0.0); let q = 0.04 + 0.96 * pow(1.0 - c, 5.0); let R = 2.0 * q / (1.0 + q); if (sharp) { r.L += T * R * sky(reflect(d, h.ng)) * 0.7; } T *= s.through * (1.0 - R); o = away(h.p, -h.ng); indoors = !indoors; continue; }
    r.t = t; r.p = h.p; r.n = h.ng; r.some = true; let col = mix(s.base, s.base * 0.9, s.metal); r.base = col;
    if (sharp || (m.flags & LIT) == 0u) { r.L += T * s.emit; }
    var E = vec3f(0.0); let ns = select(h.ng, s.n, sharp); let c = dot(ns, env.sun.xyz);
    if (env.sunLight.y > 1e-6 && c > 0.0 && dot(h.ng, env.sun.xyz) > 0.0) { passed = vec3f(1.0); spread = vec2f(0.02, 0.0093); if (shadow(away(h.p + h.ng * h.lift, h.ng), sun_way(rnd2()), 1e30).tri == NONE) { E = env.sunLight.rgb * passed * c; } }
    let q = remembered(h.p, h.ng, rnd2()); E += select(env.haze.rgb * PI * select(0.25, 0.012, indoors), q.rgb, q.w > 0.0);
    r.L += T * col * E / PI; return r;
  }
  return r;
}

@compute @workgroup_size(8, 8) fn see(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= env.size.xy)) { return; } let at = (g.y * env.size.x + g.x) * 3u; sample_ = u32(env.frame); seed = hashu(g.x + g.y * 65537u); dim_ = 0u;
  let d = eye_ray(g.xy); var o = env.eye.xyz; var T = vec3f(1.0); var add = vec3f(0.0); var t = 0.0; let fan = env.up.w * env.more.x; var mirrored = false; var inside = false; var glows = false;
  for (var i = 0u; i < 6u; i++) {
    spread = vec2f(fan * t, fan); let f = closest(o, d, 1e30);
    if (f.tri == NONE) { var e = sky(d); if (dot(d, env.sun.xyz) > env.sun.w) { e += min(env.sunLight.rgb * env.sunLight.w, vec3f(4e5)); } seen[at] = vec4u(bitcast<u32>(1e6), 0u, 0u, 0u); seen[at + 1u] = vec4u(0u); seen[at + 2u] = bitcast<vec4u>(vec4f(add + T * e + glow_of_air(env.eye.xyz, d, 400.0), 0.0)); return; }
    t += f.t; let h = hit_of(f, o, d, fan * t); let m = material(h.mat); let s = surface(h, m); let v = h.v; let nv = max(dot(s.n, v), 1e-3);
    if ((m.flags & GLASS) != 0u) {
      if (lum(s.emit) > env.clamp_ * 0.05) { glows = true; } add += T * s.emit; let q = 0.04 + 0.96 * pow(1.0 - clamp(nv, 0.0, 1.0), 5.0); let R = 2.0 * q / (1.0 + q);
      if (!mirrored) { var l = reflect(d, s.n); if (dot(l, h.ng) <= 0.0) { l = normalize(l - h.ng * (dot(l, h.ng) - 0.01)); } add += T * R * come(away(h.p, h.ng), l, fan * t, fan, true).L; mirrored = true; }
      T *= s.through * (1.0 - R); o = away(h.p, -h.ng); inside = !inside; indoors = inside; continue;
    }
    let air = exp(-t * env.haze.w); add += T * env.haze.rgb * (1.0 - air); T *= air; if (lum(s.emit) > env.clamp_ * 0.05) { glows = true; } add += T * s.emit; add += glow_of_air(env.eye.xyz, d, t); var under = 1.0; var coat = s.coat;
    if (s.coat > 0.0) { let Fc = s.coat * fresnel(vec3f(0.04), nv).x; let l = reflect(d, s.n); if (dot(l, h.ng) > 0.0) { add += T * Fc * come(away(h.p, h.ng), l, fan * t, fan, true).L; } under = 1.0 - Fc; }
    let k = select(mix(vec3f(s.f0), s.base, s.metal), s.base, is_hair(s)); let thin = lum(s.through) / max(lum(s.base), 0.02);
    seen[at] = vec4u(bitcast<u32>(t), to_oct(select(s.n, s.hair, is_hair(s))), to_oct(h.ng), pack4x8unorm(vec4f(sqrt(s.base * (1.0 - s.metal)), s.rough)));
    seen[at + 1u] = vec4u(pack4x8unorm(vec4f(sqrt(k), coat)), pack4x8unorm(vec4f(sqrt(clamp(T, vec3f(0.0), vec3f(1.0))), clamp(thin, 0.0, 1.0))), select(0u, 1u, inside) | select(0u, 2u, is_hair(s)) | (u32(clamp(s.skin, 0.0, 1.0) * 255.0) << 8u) | select(0u, 0x10000u, glows) | (u32(clamp(h.lift * 100000.0, 0.0, 16383.0)) << 17u), select(0u, f.inst + 1u - env.moving, f.inst >= env.moving));
    if (bad(add)) { add = vec3f(0.0); } seen[at + 2u] = bitcast<vec4u>(vec4f(add, under)); return;
  }
  seen[at] = vec4u(bitcast<u32>(1e6), 0u, 0u, 0u); seen[at + 1u] = vec4u(0u); seen[at + 2u] = bitcast<vec4u>(vec4f(add, 0.0));
}

struct Parts { matt: f32, mirror: vec3f }                                 // both with the cosine; matt without the surface's colour
fn parts(s: Surface, k: Lobes, v: vec3f, l: vec3f, thin: f32) -> Parts {
  if (is_hair(s)) { return Parts(0.0, hair_light(s.base, s.rough, s.hair, v, l)); }
  let nl = dot(s.n, l); let nv = max(dot(s.n, v), 1e-3); if (nl <= 0.0) { return Parts(thin * -nl / PI, vec3f(0.0)); }
  let h = normalize(v + l); return Parts(matt(k.sigma, nl, nv, dot(l, v)) * nl, fresnel(k.f0, max(dot(v, h), 0.0)) * ggx_d(k.a2, dot(s.n, h)) * ggx_v(k.a2, nl, nv) * nl * k.comp);
}
/** The lamp that gives most, by chance; with one ray to it. `D`, `S`: matt and mirrored light. */
fn lamp_parts(at: vec3f, ng: vec3f, s: Surface, k: Lobes, v: vec3f, thin: f32, D: ptr<function, vec3f>, S: ptr<function, vec3f>) {
  if (!indoors && env.sunLight.y * env.sun.y > 800.0) { return; }                                // nobody sees a lamp's light in the sun
  let tree = which_tree(rnd1()); if (tree.x == 0.0) { return; } const M = 8u; let both = thin > 0.0 || is_hair(s); var ws = 0.0; var bd = vec3f(0.0); var bs = vec3f(0.0); var bt = vec4f(0.0); var bw = 0.0; let r0 = rnd2(); var pick = r0.x; let u = rnd2();
  for (var i = 0u; i < M; i++) {
    let c = draw_from(tree, at, ng, both, (f32(i) + r0.y) / f32(M)); if (c.y <= 0.0) { continue; } var to: vec4f; let e = lamp_light(lamp(u32(c.x)), at, u, &to); if (dot(ng, to.xyz) <= 0.0 && !both) { continue; }
    let f = parts(s, k, v, to.xyz, thin); let l = lum(e * (s.base * f.matt + f.mirror)); let w = l / c.y; if (!(w > 0.0)) { continue; } ws += w; let q = w / ws; if (pick < q) { bd = e * f.matt / l; bs = e * f.mirror / l; bt = to; bw = w; pick /= q; } else { pick = (pick - q) / (1.0 - q); }
  }
  if (!(bw > 0.0)) { return; } passed = vec3f(1.0); spread = vec2f(0.01, 0.005); if (shadow(away(at, select(-ng, ng, dot(ng, bt.xyz) > 0.0)), bt.xyz, bt.w - 0.02).tri != NONE) { return; }
  let g = ws / f32(M) * passed * tree.y; *D += bd * g; *S += bs * g;
}

@compute @workgroup_size(8, 8) fn lit(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= env.size.xy)) { return; } let at = (g.y * env.size.x + g.x) * 3u; let s0 = seen[at]; let t = bitcast<f32>(s0.x);
  if (t > 9e5) { noisy[at] = vec4f(0.0); noisy[at + 1u] = vec4f(0.0); return; }
  sample_ = u32(env.frame); seed = hashu(g.x + g.y * 65537u); dim_ = 40u; let d = eye_ray(g.xy); let p = env.eye.xyz + d * t; let ng = from_oct(s0.z); let s1 = seen[at + 1u]; let a = unpack4x8unorm(s0.w); let f0 = unpack4x8unorm(s1.x); let thin = unpack4x8unorm(s1.y).w;
  var s = surface_of(a.rgb * a.rgb, from_oct(s0.y), a.w); let hair = (s1.z & 2u) != 0u; if (hair) { s.hair = s.n; s.n = ng; } let v = -d; let nv = max(dot(s.n, v), 1e-3); var k: Lobes; let ar = max(s.rough * s.rough, 0.002); k.a2 = ar * ar; k.f0 = f0.rgb * f0.rgb; let ab = env_ab(s.rough, nv); k.comp = 1.0 + k.f0 * (1.0 / max(ab.x + ab.y, 0.1) - 1.0); k.sigma = s.rough * 0.5;
  indoors = (s1.z & 1u) != 0u; let o = away(p + ng * f32((s1.z >> 17u) & 0x3fffu) * 1e-5, ng); var D = vec3f(0.0); var S = vec3f(0.0); var sun = 0.0; let W = env.up.w * t;
  let ls = sun_way(rnd2()); let toward = dot(ng, ls) > 0.0;
  let cut = u32(env.time);
  if ((cut & 1u) == 0u && env.sunLight.y > 1e-6 && ((toward && dot(s.n, ls) > 0.0) || thin > 0.0 || hair)) { passed = vec3f(1.0); spread = vec2f(W, 0.0093); if (shadow(select(away(p, -ng), o, toward), ls, 1e30).tri == NONE) { sun = passed.y; } }
  lamp_parts(p, ng, s, k, v, thin, &D, &S);
  // one ray for all the rest: by the cosine, or towards the mirrored side for smoother things; both kinds of light learn from it
  let B = basis(s.n); let pick = rnd1(); let q = rnd2(); let pm = clamp(select(0.35, 0.5, s.rough < 0.35) * select(1.0, 1.6, lum(k.f0) > 0.2), 0.0, 0.9) * select(1.0, 0.0, s.rough > 0.85); var l: vec3f; var back = false;
  if (pick < pm) { l = reflect(-v, B * ggx_normal(v * B, sqrt(k.a2), q)); } else { l = B * cosine(q); if (thin > 0.0 && fract(pick * 97.0) < thin * 0.5) { l = -l; back = true; } }
  if (hair) { let z = 1.0 - 2.0 * q.x; let r = sqrt(max(0.0, 1.0 - z * z)); l = vec3f(r * cos(q.y * 2.0 * PI), r * sin(q.y * 2.0 * PI), z); back = dot(l, ng) <= 0.0; }
  let nl = dot(s.n, l); var dist = 1e4; var probe = vec4f(0.0); var hit = 0.0;
  if ((cut & 2u) == 0u && (dot(ng, l) > 0.0) != back) {
    var pdf = (1.0 - pm) * abs(nl) / PI; if (thin > 0.0) { pdf *= select(1.0 - thin * 0.5, thin * 0.5, back); }
    if (!back && nl > 0.0) { let h = normalize(v + l); let lam = 2.0 * nv / (nv + sqrt(k.a2 + (1.0 - k.a2) * nv * nv)); pdf += pm * ggx_d(k.a2, dot(s.n, h)) * lam / max(4.0 * nv, 1e-6); }
    if (hair) { pdf = 0.25 / PI; }
    let r = come(select(o, away(p, -ng), back), l, W, 0.03 + s.rough * 0.25, false); let L = r.L * min(1.0, env.clamp_ / max(lum(r.L), 1e-9)); dist = r.t; let f = parts(s, k, v, l, thin); if (pdf > 1e-6) { D += L * f.matt / pdf; S += L * f.mirror / pdf; }
    if (r.some) { probe = vec4f(r.p, bitcast<f32>((to_oct(r.n) & 0xfffffffeu) | select(0u, 1u, indoors))); hit = 1.0; }
  }
  let to_spec = 1.0 / max(k.f0 * ab.x + ab.y, vec3f(0.01)) / k.comp;                 // without the mirror's own colour, so that the cleaning doesn't blur it
  if (bad(D)) { D = vec3f(0.0); } if (bad(S)) { S = vec3f(0.0); }
  noisy[at] = vec4f(D * PI, sun); noisy[at + 1u] = vec4f(S * to_spec, dist * select(-1.0, 1.0, hit > 0.0)); noisy[at + 2u] = probe;
}

/** One of every sixteen places that the last step hit looks round itself and tells its cell what falls there. A step of its own, so that all rays of a group have work. */
@compute @workgroup_size(8, 8) fn learn_(@builtin(global_invocation_id) g: vec3u) {
  let k = hashu(u32(env.frame)) & 15u; let px = g.xy * 4u + vec2u(k & 3u, k >> 2u); if (any(px >= env.size.xy)) { return; } let at = (px.y * env.size.x + px.x) * 3u; if (!(noisy[at + 1u].w > 0.0)) { return; }
  let q = noisy[at + 2u]; let w = bitcast<u32>(q.w); let n = from_oct(w); indoors = (w & 1u) != 0u; sample_ = u32(env.frame) / 16u; seed = hashu(px.x + px.y * 65537u + 99u); dim_ = 0u;
  let was = indoors; let r = come(away(q.xyz, n), basis(n) * cosine(rnd2()), 0.1, 0.3, false); var E = r.L * PI; indoors = was; var D = vec3f(0.0); var S = vec3f(0.0); var f: Lobes; f.a2 = 1.0; f.comp = vec3f(1.0); lamp_parts(q.xyz, n, default_surface_n(n), f, n, 0.0, &D, &S);
  learn(q.xyz, n, rnd2(), min(E + D * PI, vec3f(env.clamp_ * 3.0)));
}
fn default_surface_n(n: vec3f) -> Surface { return surface_of(vec3f(1.0), n, 1.0); }
