// How surfaces answer light, and how lamps and the sun are asked. Shared by the reference and the live picture.
/** How much is mirrored at a grazing look: all, but not by grass, moss and cloth, whose f0 is given below 0.02 for that: there one looks into the blades. */
fn edge(f0: vec3f) -> f32 { return clamp(50.0 * max(f0.r, max(f0.g, f0.b)), 0.0, 1.0); }
fn fresnel(f0: vec3f, c: f32) -> vec3f { let e = edge(f0); return f0 + (max(vec3f(e), f0) - f0) * pow(clamp(1.0 - c, 0.0, 1.0), 5.0); }
fn ggx_d(a2: f32, nh: f32) -> f32 { let q = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * q * q); }
fn ggx_v(a2: f32, nl: f32, nv: f32) -> f32 { return 0.5 / max(1e-7, nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2)); }
/** How much a rough mirror reflects in all, for every direction light comes from (Lazarov's fit); gives back what several bounces inside the relief would. */
fn env_ab(rough: f32, nv: f32) -> vec2f { let r = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04); let a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y; return vec2f(-1.04, 1.04) * a + r.zw; }
/** Rough matt surfaces, after Fujii's Oren-Nayar without lost light. */
fn matt(sigma: f32, nl: f32, nv: f32, lv: f32) -> f32 { let s = lv - nl * nv; let t = select(1.0, max(nl, nv), s > 0.0); let A = 1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * sigma); return A * (1.0 + sigma * s / max(t, 1e-3)) / PI; }

struct Lobes { f0: vec3f, dif: vec3f, a2: f32, ps: f32, pd: f32, pt: f32, pc: f32, comp: vec3f, sigma: f32 }
const COAT_A2 = 0.0004;
fn lobes(s: Surface, nv: f32) -> Lobes {
  var l: Lobes; let a = max(s.rough * s.rough, 0.002); l.a2 = a * a;
  l.f0 = mix(vec3f(s.f0), s.base, s.metal); let ab = env_ab(s.rough, nv); let all = l.f0 * ab.x + ab.y * edge(l.f0); l.comp = 1.0 + l.f0 * (1.0 / max(ab.x + ab.y, 0.1) - 1.0);
  l.dif = s.base * (1.0 - s.metal) * (1.0 - all); l.sigma = clamp(s.rough, 0.0, 1.0) * 0.5;
  let fc = s.coat * fresnel(vec3f(0.04), nv).x; let ws = lum(all * l.comp) * (1.0 - fc); let wd = lum(l.dif) * (1.0 - fc); let wt = lum(s.through) * (1.0 - fc); let w = max(1e-6, ws + wd + wt + fc);
  l.pc = fc / w; l.ps = max(ws / w, 0.08); l.pd = wd / w; l.pt = wt / w; let k = 1.0 / (l.pc + l.ps + l.pd + l.pt); l.pc *= k; l.ps *= k; l.pd *= k; l.pt *= k; return l;
}
fn is_hair(s: Surface) -> bool { return dot(s.hair, s.hair) > 0.5; }
/** Skin: near the edge of the light red is left longest (what comes out beside where it went in). */
fn skin_edge(nl: f32, k: f32) -> vec3f { return mix(vec3f(nl), pow(vec3f(max(nl, 1e-4)), vec3f(0.66, 0.96, 1.1)), k); }
struct Eval { f: vec3f, pdf: f32 }                                       // f includes the cosine
fn eval(s: Surface, k: Lobes, v: vec3f, l: vec3f, sharp: bool) -> Eval {
  if (is_hair(s)) { return Eval(hair_light(s.base, s.rough, s.hair, v, l), 0.25 / PI); }
  let nl = dot(s.n, l); let nv = max(dot(s.n, v), 1e-3); var e = Eval(vec3f(0.0), 0.0);
  if (nl <= 0.0) { if (k.pt > 0.0) { e.f = s.through * (-nl) / PI; e.pdf = k.pt * (-nl) / PI; } return e; }
  let h = normalize(v + l); let nh = dot(s.n, h); let vh = max(dot(v, h), 0.0); let F = fresnel(k.f0, vh); var under = 1.0;
  if (s.coat > 0.0) { let Fc = s.coat * fresnel(vec3f(0.04), vh).x; under = 1.0 - s.coat * fresnel(vec3f(0.04), nl).x; if (sharp) { let tn = top_of(s); let th = dot(tn, h); let tl = max(dot(tn, l), 0.0); let D = ggx_d(COAT_A2, th); e.f += Fc * D * ggx_v(COAT_A2, tl, max(dot(tn, v), 1e-3)) * tl; e.pdf += k.pc * D * th / max(4.0 * vh, 1e-6); } }
  e.f += k.dif * matt(k.sigma, nl, nv, dot(l, v)) * skin_edge(nl, s.skin) * under; e.pdf += k.pd * nl / PI;
  if (sharp || k.a2 > 0.003) { let D = ggx_d(k.a2, nh); e.f += F * D * ggx_v(k.a2, nl, nv) * nl * k.comp * under; let lam = 2.0 * nv / (nv + sqrt(k.a2 + (1.0 - k.a2) * nv * nv)); e.pdf += k.ps * D * lam * vh / max(4.0 * vh * nv, 1e-6); }
  return e;
}
fn ggx_normal(v: vec3f, a: f32, u: vec2f) -> vec3f {                     // visible normals by spherical caps (Dupuy and Benyoub 2023), in the surface's own axes
  let w = normalize(vec3f(v.xy * a, v.z)); let ph = 2.0 * PI * u.x; let z = (1.0 - u.y) * (1.0 + w.z) - w.z; let r = sqrt(clamp(1.0 - z * z, 0.0, 1.0)); let c = vec3f(r * cos(ph), r * sin(ph), z) + w; return normalize(vec3f(c.xy * a, max(c.z, 1e-5)));
}
fn cosine(u: vec2f) -> vec3f { let r = sqrt(u.x); let p = 2.0 * PI * u.y; return vec3f(r * cos(p), r * sin(p), sqrt(max(0.0, 1.0 - u.x))); }

/** What the lamps beyond some 400 m give there, lux: by a map of the whole city (tools/glow.ts), for each by itself is asked only nearer (src/burning.ts, NEAR and OPEN). Above the lamps it gets dark. */
fn far_lamps(p: vec3f, n: vec3f) -> vec3f {
  if (env.skyLayer.w == 0u || env.night < 0.35) { return vec3f(0.0); } let near = smoothstep(370.0, 420.0, distance(p.xz, env.eye.xz)); if (near <= 0.0) { return vec3f(0.0); }
  let uv = (p.xz - vec2f(-4480.0, -5504.0)) / 5888.0; if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec3f(0.0); } let m = textureSampleLevel(lampMap, skySmp, uv + n.xz * (3.0 / 5888.0), 0.0); if (m.a <= 0.0) { return vec3f(0.0); }
  let up = max(0.0, p.y - m.a * 306.0 - 7.0); return m.rgb * m.rgb * 64.0 * near * exp(-up / 6.0) * (0.6 + 0.4 * max(n.y, 0.0));
}
struct Lamp { p: vec3f, kind: f32, d: vec3f, radius: f32, c: vec3f, cin: f32, r: vec3f, cout: f32, hw: f32, hh: f32 }
fn lamp(i: u32) -> Lamp { let a = env.at1.y + i * 4u; let x = bitcast<vec4f>(words[a]); let y = bitcast<vec4f>(words[a + 1u]); let z = bitcast<vec4f>(words[a + 2u]); let w = bitcast<vec4f>(words[a + 3u]);
  let hw = length(w.xyz); return Lamp(x.xyz, x.w, y.xyz, y.w, z.xyz, z.w, w.xyz / max(hw, 1e-6), w.w, hw, w.w); }
/** Light of a lamp at p, without looking for what stands between. to: the way there; w: its length. */
fn lamp_light(l: Lamp, at: vec3f, u: vec2f, to: ptr<function, vec4f>) -> vec3f {
  var q = l.p;
  if (l.kind > 1.5) { q += l.r * ((u.x * 2.0 - 1.0) * l.hw) + cross(l.d, l.r) * ((u.y * 2.0 - 1.0) * l.hh); }
  else { let z = 1.0 - 2.0 * u.x; let r = sqrt(max(0.0, 1.0 - z * z)); let f = 2.0 * PI * u.y; q += vec3f(r * cos(f), r * sin(f), z) * l.radius; }
  let v = q - at; let d2 = max(dot(v, v), 1e-4); let d = sqrt(d2); let w = v / d; *to = vec4f(w, d);
  if (l.kind > 1.5) { return l.c * max(0.0, dot(-w, l.d)) * 4.0 * l.hw * l.hh / d2; }
  var k = 1.0 / d2;
  if (l.kind > 0.5) {
    let c = dot(-w, l.d); var cone = smoothstep(l.cout, l.cin, c);
    // a head lamp is no point: nearer than `hw` metres its light lies more evenly over the cone, the same in all
    if (l.hw > 0.0) { let flat = select(0.0, (1.0 - 0.5 * (l.cin + l.cout)) / max(1.0 - l.cout, 1e-4), c > l.cout); cone = mix(flat, cone, smoothstep(0.0, l.hw, d)); }
    k *= cone;
  }
  return l.c * k;
}
// --- lamps right beside what they light: bulbs under a canopy, neon letters on their board, a lamp on its wall. Their pools of light are smaller than the smoothing is wide, so rays leave them to
// each pixel of the finished picture (wgsl/fill.wgsl), which works them out exactly: all of it up to 30 cm, less and less of it up to 90, and the rays find the rest.
const CLOSE = 0.9;
fn close_part(l: Lamp, at: vec3f) -> f32 { return select(0.0, 1.0 - smoothstep(0.3, CLOSE, distance(l.p, at)), l.kind < 1.5 && l.radius < 0.25 && (l.kind < 0.5 || l.hw <= 0.0)); }
struct Close { matt: vec3f, mirror: vec3f, some: bool }
/** `all`: what they give there; else only whether there are any. */
fn close_lamps(at: vec3f, n: vec3f, face: vec3f, v: vec3f, a2: f32, f0: vec3f, all: bool) -> Close {
  var o = Close(vec3f(0.0), vec3f(0.0), false); var st: array<u32, 24>; var sp = 0u; if (env.trees.y > 0u) { st[0] = (env.trees.x - env.at1.z) / 2u; sp = 1u; } if (env.trees.w > 0u) { st[sp] = (env.trees.z - env.at1.z) / 2u; sp++; }
  for (var i = 0; i < 160 && sp > 0u; i++) {
    sp--; let k = st[sp]; let a = bitcast<vec4f>(words[env.at1.z + k * 2u]); let bw = words[env.at1.z + k * 2u + 1u]; let d = max(max(a.xyz - at, at - bitcast<vec3f>(bw.xyz)), vec3f(0.0)); if (dot(d, d) > CLOSE * CLOSE) { continue; }
    if ((bw.w & 0x80000000u) == 0u) { if (sp < 22u) { st[sp] = bw.w; st[sp + 1u] = bw.w + 1u; sp += 2u; } continue; }
    let l = lamp(bw.w & 0x7fffffffu); let part = close_part(l, at); if (part <= 0.0) { continue; } let w = l.p - at; let d2 = dot(w, w); let to = w * inverseSqrt(max(d2, 1e-8)); if (dot(to, face) <= 0.0) { continue; } o.some = true; if (!all) { return o; }
    var e = l.c * (part / (d2 + l.radius * l.radius + 1e-5)); if (l.kind > 0.5) { e *= smoothstep(l.cout, l.cin, dot(-to, l.d)); } let nl = dot(n, to); if (nl <= 0.0) { continue; } o.matt += e * nl;
    let h = normalize(to + v); let nv = max(dot(n, v), 1e-3); let r = sqrt(a2) + l.radius * inverseSqrt(max(d2, 1e-6)) * 0.5; let wide = min(r * r, 1.0); o.mirror += e * fresnel(f0, max(dot(v, h), 0.0)) * (ggx_d(wide, dot(n, h)) * ggx_v(wide, nl, nv) * nl);
  }
  return o;
}
/** Draws one lamp of all by its strength and distance, walking down their tree. x: its number, y: the chance it had. */
fn draw_lamp(root: u32, at: vec3f, n: vec3f, both: bool, r0: f32) -> vec2f {
  var k = (root - env.at1.z) / 2u; var r = r0; var chance = 1.0;
  for (var i = 0; i < 48; i++) {
    let w = words[env.at1.z + k * 2u + 1u].w; if ((w & 0x80000000u) != 0u) { return vec2f(f32(w & 0x7fffffffu), chance); }
    let a = reach(w, at, n, both); let b = reach(w + 1u, at, n, both); let s = a + b; if (!(s > 0.0)) { return vec2f(0.0); }
    let q = a / s; if (r < q) { k = w; r /= q; chance *= q; } else { k = w + 1u; r = (r - q) / (1.0 - q); chance *= 1.0 - q; }
  }
  return vec2f(0.0);
}
fn reach(k: u32, at: vec3f, n: vec3f, both: bool) -> f32 {
  let a = bitcast<vec4f>(words[env.at1.z + k * 2u]); let b = bitcast<vec3f>(words[env.at1.z + k * 2u + 1u].xyz); let half_ = (b - a.xyz) * 0.5; let v = a.xyz + half_ - at;
  if (!both && dot(v, n) + dot(half_, abs(n)) <= -0.05) { return 0.0; }                       // all of it lies behind the surface
  let d2 = dot(v, v); let r2 = dot(half_, half_); return a.w / max(d2, max(r2, 0.04));
}
/** Which lamps are asked: those in rooms, those in the open, or those that move; and one over the chance of that: mostly the ones on this side of the glass.
 *  x: 0 none, 1 a tree, 2 the moving ones; y: weight; z: root of the tree */
var<private> indoors: bool;
fn which_tree(r0: f32) -> vec3f {
  var r = r0; var w = 1.0;
  if (env.lampsMoving > 0u) { let q = select(0.3, 0.05, indoors); if (r < q) { return vec3f(2.0, 1.0 / q, 0.0); } r = (r - q) / (1.0 - q); w = 1.0 / (1.0 - q); }
  if (env.trees.y == 0u && env.trees.w == 0u) { return vec3f(0.0); } if (env.trees.w == 0u) { return vec3f(1.0, w, f32(env.trees.x)); } if (env.trees.y == 0u) { return vec3f(1.0, w, f32(env.trees.z)); }
  let q = select(0.18, 0.85, indoors); if (r < q) { return vec3f(1.0, w / q, f32(env.trees.z)); } return vec3f(1.0, w / (1.0 - q), f32(env.trees.x));
}
/** One lamp of those. x: its number, y: the chance it had. */
fn draw_from(tree: vec3f, at: vec3f, n: vec3f, both: bool, r: f32) -> vec2f {
  if (tree.x > 1.5) { return vec2f(f32(env.firstLamp + min(env.lampsMoving - 1u, u32(r * f32(env.lampsMoving)))), 1.0 / f32(env.lampsMoving)); }
  return draw_lamp(u32(tree.z), at, n, both, r);
}
/** Light from the lamps: eight drawn, one of them taken by what it would give, one ray to it. */
fn lamps(at: vec3f, ng: vec3f, s: Surface, k: Lobes, v: vec3f) -> vec3f {
  let tree = which_tree(rnd1()); if (tree.x == 0.0) { return vec3f(0.0); } let both = k.pt > 0.0 || is_hair(s); const M = 8u; var ws = 0.0; var best = vec3f(0.0); var bt = vec4f(0.0); var bw = 0.0; let r0 = rnd2(); var pick = r0.x; let u = rnd2();
  for (var i = 0u; i < M; i++) {
    let c = draw_from(tree, at, ng, both, (f32(i) + r0.y) / f32(M)); if (c.y <= 0.0) { continue; } var to: vec4f; let e = lamp_light(lamp(u32(c.x)), at, u, &to); if (dot(ng, to.xyz) <= 0.0 && !both) { continue; }
    let f = eval(s, k, v, to.xyz, false).f * e; let w = lum(f) / c.y; if (!(w > 0.0)) { continue; }
    ws += w; let q = w / ws; if (pick < q) { best = f / lum(f); bt = to; bw = w; pick = pick / q; } else { pick = (pick - q) / (1.0 - q); }
  }
  if (!(bw > 0.0)) { return vec3f(0.0); }
  passed = vec3f(1.0); let o = away(at, select(-ng, ng, dot(ng, bt.xyz) > 0.0)); if (shadow(o, bt.xyz, bt.w - 0.02).tri != NONE) { return vec3f(0.0); }
  return best * (ws / f32(M)) * passed * tree.y;
}
fn away(p: vec3f, n: vec3f) -> vec3f { return p + n * (2e-4 + 2e-6 * max(abs(p.x), max(abs(p.y), abs(p.z)))); }
fn sun_way(u: vec2f) -> vec3f { let c = 1.0 - u.x * (1.0 - env.sun.w); let s = sqrt(max(0.0, 1.0 - c * c)); let p = 2.0 * PI * u.y; return basis(env.sun.xyz) * vec3f(s * cos(p), s * sin(p), c); }

fn clip(c: vec3f, b: u32) -> vec3f { if (b == 0u) { return c; } let l = lum(c); return c * min(1.0, env.clamp_ / max(l, 1e-9)); }
