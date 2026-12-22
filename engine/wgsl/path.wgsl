// The reference: one path per pixel and pass, light by light. What it settles on is what the live picture is measured against.
@group(2) @binding(0) var<storage, read_write> sum: array<vec4f>;      // rgb: light so far; w: passes
@group(2) @binding(1) var<storage, read_write> aux: array<vec4f>;      // first thing seen: normal, distance; then colour, -

fn fresnel(f0: vec3f, c: f32) -> vec3f { return f0 + (max(vec3f(1.0), f0) - f0) * pow(clamp(1.0 - c, 0.0, 1.0), 5.0); }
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
  l.f0 = mix(vec3f(s.f0), s.base, s.metal); let ab = env_ab(s.rough, nv); let all = l.f0 * ab.x + ab.y; l.comp = 1.0 + l.f0 * (1.0 / max(ab.x + ab.y, 0.1) - 1.0);
  l.dif = s.base * (1.0 - s.metal) * (1.0 - all); l.sigma = clamp(s.rough, 0.0, 1.0) * 0.5;
  let fc = s.coat * fresnel(vec3f(0.04), nv).x; let ws = lum(all * l.comp) * (1.0 - fc); let wd = lum(l.dif) * (1.0 - fc); let wt = lum(s.through) * (1.0 - fc); let w = max(1e-6, ws + wd + wt + fc);
  l.pc = fc / w; l.ps = max(ws / w, 0.08); l.pd = wd / w; l.pt = wt / w; let k = 1.0 / (l.pc + l.ps + l.pd + l.pt); l.pc *= k; l.ps *= k; l.pd *= k; l.pt *= k; return l;
}
struct Eval { f: vec3f, pdf: f32 }                                       // f includes the cosine
fn eval(s: Surface, k: Lobes, v: vec3f, l: vec3f, sharp: bool) -> Eval {
  let nl = dot(s.n, l); let nv = max(dot(s.n, v), 1e-3); var e = Eval(vec3f(0.0), 0.0);
  if (nl <= 0.0) { if (k.pt > 0.0) { e.f = s.through * (-nl) / PI; e.pdf = k.pt * (-nl) / PI; } return e; }
  let h = normalize(v + l); let nh = dot(s.n, h); let vh = max(dot(v, h), 0.0); let F = fresnel(k.f0, vh); var under = 1.0;
  if (s.coat > 0.0) { let Fc = s.coat * fresnel(vec3f(0.04), vh).x; under = 1.0 - s.coat * fresnel(vec3f(0.04), nl).x; if (sharp) { let D = ggx_d(COAT_A2, nh); e.f += Fc * D * ggx_v(COAT_A2, nl, nv) * nl; e.pdf += k.pc * D * nh / max(4.0 * vh, 1e-6); } }
  e.f += k.dif * matt(k.sigma, nl, nv, dot(l, v)) * nl * under; e.pdf += k.pd * nl / PI;
  if (sharp || k.a2 > 0.003) { let D = ggx_d(k.a2, nh); e.f += F * D * ggx_v(k.a2, nl, nv) * nl * k.comp * under; let lam = 2.0 * nv / (nv + sqrt(k.a2 + (1.0 - k.a2) * nv * nv)); e.pdf += k.ps * D * lam * vh / max(4.0 * vh * nv, 1e-6); }
  return e;
}
fn ggx_normal(v: vec3f, a: f32, u: vec2f) -> vec3f {                     // visible normals by spherical caps (Dupuy and Benyoub 2023), in the surface's own axes
  let w = normalize(vec3f(v.xy * a, v.z)); let ph = 2.0 * PI * u.x; let z = (1.0 - u.y) * (1.0 + w.z) - w.z; let r = sqrt(clamp(1.0 - z * z, 0.0, 1.0)); let c = vec3f(r * cos(ph), r * sin(ph), z) + w; return normalize(vec3f(c.xy * a, max(c.z, 1e-5)));
}
fn cosine(u: vec2f) -> vec3f { let r = sqrt(u.x); let p = 2.0 * PI * u.y; return vec3f(r * cos(p), r * sin(p), sqrt(max(0.0, 1.0 - u.x))); }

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
  var k = 1.0 / d2; if (l.kind > 0.5) { k *= smoothstep(l.cout, l.cin, dot(-w, l.d)); }
  return l.c * k;
}
/** One lamp out of those that reach this place: sixteen looked at, one taken by how much it would give (resampling). */
fn lamps(at: vec3f, ng: vec3f, s: Surface, k: Lobes, v: vec3f) -> vec3f {
  let n = env.at1.w; if (n == 0u) { return vec3f(0.0); }
  let cell = vec2i(floor((at.xz - env.grid.xy) * env.grid.z)); let side = i32(env.grid.w); if (any(cell < vec2i(0)) || any(cell >= vec2i(side))) { return vec3f(0.0); }
  let c = env.at1.z * 4u + u32(cell.y * side + cell.x) * 2u; let first = words[c >> 2u][c & 3u]; let many = words[(c + 1u) >> 2u][(c + 1u) & 3u]; if (many == 0u) { return vec3f(0.0); }
  let M = min(16u, many); var ws = 0.0; var best = vec3f(0.0); var bt = vec4f(0.0); var bw = 0.0; let r0 = rnd2(); var pick = r0.x; let start = r0.y; let u = rnd2();
  for (var i = 0u; i < M; i++) {
    let j = first + min(many - 1u, u32((f32(i) + start) / f32(M) * f32(many))); let id = words[j >> 2u][j & 3u]; let l = lamp(id); var to: vec4f; let e = lamp_light(l, at, u, &to);
    if (dot(ng, to.xyz) <= 0.0 && k.pt <= 0.0) { continue; }
    let f = eval(s, k, v, to.xyz, false).f * e; let w = lum(f); if (!(w > 0.0)) { continue; }
    ws += w; let q = w / ws; if (pick < q) { best = f; bt = to; bw = w; pick = pick / q; } else { pick = (pick - q) / (1.0 - q); }
  }
  if (!(bw > 0.0)) { return vec3f(0.0); }
  let side_ = select(-ng, ng, dot(ng, bt.xyz) > 0.0); passed = vec3f(1.0); let o = away(at, side_);
  if (shadow(o, bt.xyz, bt.w - 0.02 - 0.0).tri != NONE) { return vec3f(0.0); }
  return best * (ws / bw) * f32(many) / f32(M) * passed;
}
fn away(p: vec3f, n: vec3f) -> vec3f { return p + n * (2e-4 + 2e-6 * max(abs(p.x), max(abs(p.y), abs(p.z)))); }
fn sun_way(u: vec2f) -> vec3f { let c = 1.0 - u.x * (1.0 - env.sun.w); let s = sqrt(max(0.0, 1.0 - c * c)); let p = 2.0 * PI * u.y; return basis(env.sun.xyz) * vec3f(s * cos(p), s * sin(p), c); }

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g0: vec3u) {
  let px = vec2u(g0.x, g0.y + env.size.z); if (px.x >= env.size.x || px.y >= env.size.y) { return; }
  let at = px.y * env.size.x + px.x; sample_ = u32(env.ahead.w); seed = hashu(px.x + px.y * 65537u); dim_ = 0u;
  // through the lens: a soft filter over neighbouring pixels, a round opening
  let j = rnd2(); let gr = sqrt(-2.0 * log(max(1e-6, 1.0 - j.x * 0.9889))) * 0.42; let jit = vec2f(cos(j.y * 2.0 * PI), sin(j.y * 2.0 * PI)) * gr;
  let ndc = (vec2f(px) + 0.5 + jit) / vec2f(env.size.xy) * 2.0 - 1.0; var d = env.ahead.xyz + env.right.xyz * ndc.x - env.up.xyz * ndc.y; let lens = rnd2(); let lr = sqrt(lens.x) * env.eye.w;
  let off = normalize(env.right.xyz) * (cos(lens.y * 2.0 * PI) * lr) + normalize(env.up.xyz) * (sin(lens.y * 2.0 * PI) * lr); var o = env.eye.xyz + off; d = normalize(d * env.right.w - off);
  var T = vec3f(1.0); var L = vec3f(0.0); var pdf = -1.0; var soft = false; var width = 0.0; var fan = env.up.w; var bounces = 0u; var first = true; var rough = 0.0;
  var n1 = vec4f(0.0); var c1 = vec3f(0.0); let most = u32(env.bounces);
  for (var i = 0u; i < 24u; i++) {
    spread = vec2f(width, fan); let f = closest(o, d, 1e30);
    if (f.tri == NONE) {
      var e = sky(d); if (dot(d, env.sun.xyz) > env.sun.w) { var w = 1.0; let ps = env.sunLight.w; if (pdf >= 0.0) { w = pdf * pdf / (pdf * pdf + ps * ps); } e += env.sunLight.rgb * ps * w; }
      if (first) { n1 = vec4f(0.0, 0.0, 0.0, 1e6); c1 = vec3f(1.0); e = min(e, vec3f(4e5)); }
      L += clip(T * e, bounces); break;
    }
    width += fan * f.t; let h = hit_of(f, o, d, width); let m = material(h.mat); var s = surface(h, m);
    if (first || bounces == 0u) {                                       // far things fade into the air
      let a = exp(-f.t * env.haze.w); L += T * env.haze.rgb * (1.0 - a); T *= a;
    }
    if (first) { n1 = vec4f(s.n, f.t); c1 = mix(s.base, vec3f(1.0), s.metal); }
    if (!(soft && (m.flags & LIT) != 0u)) { L += clip(T * s.emit, bounces); }
    let v = h.v;
    if ((m.flags & GLASS) != 0u) {                                        // a thin pane: both sides reflect
      let c = clamp(dot(s.n, v), 0.0, 1.0); let r1 = 0.04 + 0.96 * pow(1.0 - c, 5.0); let r = 2.0 * r1 / (1.0 + r1); let u = rnd1(); let pr = clamp(r, 0.1, 0.9);
      if (u < pr) { T *= r / pr; d = reflect(d, s.n); if (dot(d, h.ng) <= 0.0) { d = normalize(d - h.ng * (dot(d, h.ng) - 0.01)); } o = away(h.p, h.ng); if (s.rough > 0.03) { let q = rnd2(); d = normalize(d + basis(d) * vec3f((q - 0.5) * s.rough * s.rough * 2.0, 0.0)); } }
      else { T *= s.through * (1.0 - r) / (1.0 - pr); o = away(h.p, -h.ng); }
      first = false; if (pdf < 0.0) { pdf = -1.0; } continue;
    }
    if (bounces > 0u && soft) { s.rough = max(s.rough, 0.3); }           // mirrors seen from matt walls make sparks that never settle
    let nv = max(dot(s.n, v), 1e-3); let k = lobes(s, nv);
    let ls = sun_way(rnd2());
    if (env.sunLight.y > 1e-6 && (dot(ls, h.ng) > 0.0 || k.pt > 0.0)) {
      let e = eval(s, k, v, ls, true);
      if (lum(e.f) > 0.0) { passed = vec3f(1.0); let sd = select(-h.ng, h.ng, dot(ls, h.ng) > 0.0); spread = vec2f(width, 0.0093); if (shadow(away(h.p, sd), ls, 1e30).tri == NONE) { let ps = env.sunLight.w; L += clip(T * e.f * env.sunLight.rgb * passed * (ps * ps / (ps * ps + e.pdf * e.pdf)), bounces); } }
    }
    spread = vec2f(width, 0.01); L += clip(T * lamps(h.p, h.ng, s, k, v), bounces);
    if (bounces >= most) { break; }
    // on from here
    let u = rnd1(); let q = rnd2(); let B = basis(s.n); var l: vec3f; var sharp = false;
    if (u < k.pc) { let hn = B * ggx_normal(v * B, 0.02, q); l = reflect(-v, hn); sharp = true; }
    else if (u < k.pc + k.ps) { let hn = B * ggx_normal(v * B, sqrt(k.a2), q); l = reflect(-v, hn); sharp = k.a2 < 0.0039; }
    else if (u < k.pc + k.ps + k.pd) { l = B * cosine(q); } else { l = -(B * cosine(q)); }
    let e = eval(s, k, v, l, true); let through = dot(l, s.n) < 0.0; if (!(e.pdf > 1e-9) || (dot(l, h.ng) > 0.0) == through) { break; }
    T *= e.f / e.pdf; pdf = e.pdf; soft = !sharp; o = away(h.p, select(h.ng, -h.ng, through)); d = l; first = false; bounces++; fan = max(fan, select(0.35, 0.02 + s.rough * 0.3, u < k.pc + k.ps)); fan = min(fan, 0.35);
    if (bounces > 2u) { let p = clamp(max(T.x, max(T.y, T.z)), 0.05, 1.0); if (rnd1() > p) { break; } T /= p; }
  }
  if (any(L != L)) { L = vec3f(0.0); }
  let keep = env.mode > 0.5; let old = sum[at]; sum[at] = select(vec4f(L, 1.0), old + vec4f(L, 1.0), keep);
  let k = at * 2u; if (!keep) { aux[k] = n1; aux[k + 1u] = vec4f(c1, 1.0); } else { aux[k] += n1; aux[k + 1u] += vec4f(c1, 1.0); }
}
fn clip(c: vec3f, b: u32) -> vec3f { if (b == 0u) { return c; } let l = lum(c); return c * min(1.0, env.clamp_ / max(l, 1e-9)); }
