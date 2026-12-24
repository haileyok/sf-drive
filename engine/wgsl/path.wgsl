// The reference: one path per pixel and pass, light by light. What it settles on is what the live picture is measured against.
@group(2) @binding(0) var<storage, read_write> sum: array<vec4f>;      // rgb: light so far; w: passes
@group(2) @binding(1) var<storage, read_write> aux: array<vec4f>;      // first thing seen: normal, distance; then colour, -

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
      if (first) { n1 = vec4f(0.0, 0.0, 0.0, 1e6); c1 = vec3f(1.0); e = min(e, vec3f(4e5)); L += glow_of_air(o, d, 400.0); }
      L += clip(T * e, bounces); break;
    }
    width += fan * f.t; let h = hit_of(f, o, d, width); let m = material(h.mat); var s = surface(h, m);
    if (first || bounces == 0u) {                                       // far things fade into the air
      let a = exp(-f.t * env.haze.w); L += T * env.haze.rgb * env.round[1].w * (1.0 - a); T *= a;
    }
    if (first) { L += glow_of_air(o, d, f.t); n1 = vec4f(s.n, f.t); c1 = mix(s.base, vec3f(1.0), s.metal); }
    if (!(soft && (m.flags & LIT) != 0u)) { L += clip(T * s.emit, bounces); }
    let v = h.v; let up = h.p + h.ng * h.lift;
    if ((m.flags & GLASS) != 0u) {                                        // a thin pane: both sides reflect
      let c = clamp(dot(s.n, v), 0.0, 1.0); let r1 = 0.04 + 0.96 * pow(1.0 - c, 5.0); let r = 2.0 * r1 / (1.0 + r1); let u = rnd1(); let pr = clamp(r, 0.1, 0.9);
      if (u < pr) { T *= r / pr; d = reflect(d, s.n); if (dot(d, h.ng) <= 0.0) { d = normalize(d - h.ng * (dot(d, h.ng) - 0.01)); } o = away(h.p, h.ng); if (s.rough > 0.03) { let q = rnd2(); d = normalize(d + basis(d) * vec3f((q - 0.5) * s.rough * s.rough * 2.0, 0.0)); } }
      else { T *= s.through * (1.0 - r) / (1.0 - pr); o = away(h.p, -h.ng); indoors = !indoors; }
      first = false; if (pdf < 0.0) { pdf = -1.0; } continue;
    }
    if (bounces > 0u && soft) { s.rough = max(s.rough, 0.3); }           // mirrors seen from matt walls make sparks that never settle
    let nv = max(dot(s.n, v), 1e-3); let k = lobes(s, nv);
    let ls = sun_way(rnd2()); let hair = is_hair(s);
    if (env.sunLight.y > 1e-6 && (dot(ls, h.ng) > 0.0 || k.pt > 0.0 || hair)) {
      let e = eval(s, k, v, ls, true);
      if (lum(e.f) > 0.0) { passed = vec3f(1.0); let sd = select(-h.ng, h.ng, dot(ls, h.ng) > 0.0); spread = vec2f(width, 0.0093); if (shadow(away(select(h.p, up, dot(sd, h.ng) > 0.0), sd), ls, 1e30).tri == NONE) { let ps = env.sunLight.w; L += clip(T * e.f * env.sunLight.rgb * passed * (ps * ps / (ps * ps + e.pdf * e.pdf)), bounces); } }
    }
    spread = vec2f(width, 0.01); L += clip(T * lamps(up, h.ng, s, k, v), bounces);
    if (bounces >= most) { break; }
    // on from here
    let u = rnd1(); let q = rnd2(); let B = basis(s.n); var l: vec3f; var sharp = false;
    if (hair) { let z = 1.0 - 2.0 * q.x; let r = sqrt(max(0.0, 1.0 - z * z)); l = vec3f(r * cos(q.y * 2.0 * PI), r * sin(q.y * 2.0 * PI), z); }
    else if (u < k.pc) { let C = basis(top_of(s)); let hn = C * ggx_normal(v * C, 0.02, q); l = reflect(-v, hn); sharp = true; }
    else if (u < k.pc + k.ps) { let hn = B * ggx_normal(v * B, sqrt(k.a2), q); l = reflect(-v, hn); sharp = k.a2 < 0.0039; }
    else if (u < k.pc + k.ps + k.pd) { l = B * cosine(q); } else { l = -(B * cosine(q)); }
    let e = eval(s, k, v, l, true); var through = dot(l, s.n) < 0.0; if (hair) { through = dot(l, h.ng) <= 0.0; } if (!(e.pdf > 1e-9) || (dot(l, h.ng) > 0.0) == through) { break; }
    T *= e.f / e.pdf; pdf = e.pdf; soft = !sharp; o = away(select(up, h.p, through), select(h.ng, -h.ng, through)); d = l; first = false; bounces++; fan = max(fan, select(0.35, 0.02 + s.rough * 0.3, u < k.pc + k.ps)); fan = min(fan, 0.35);
    if (bounces > 2u) { let p = clamp(max(T.x, max(T.y, T.z)), 0.05, 1.0); if (rnd1() > p) { break; } T /= p; }
  }
  if (bad(L)) { L = vec3f(0.0); }
  let keep = env.mode > 0.5; let old = sum[at]; sum[at] = select(vec4f(L, 1.0), old + vec4f(L, 1.0), keep);
  let k = at * 2u; if (!keep) { aux[k] = n1; aux[k + 1u] = vec4f(c1, 1.0); } else { aux[k] += n1; aux[k + 1u] += vec4f(c1, 1.0); }
}
