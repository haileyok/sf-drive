// Hair as ribbons: uv.y from root (0) to tip (1), uv.x across. x: number of the strand | lightness << 16.  p: melanin, redness, roughness along, roughness across,
// then (if p4 > 0) the colour of the lightest strand (p4..6; base is the darkest's, the lightness picks between them), how much darker the roots are (p7, the tips
// lighter by 0.4 of it), how far a strand's own tangent tilts (p8; 0: 0.12).
// p9 = 1: a sheet of hair instead (the crowd's heads, painted with their locks): its colour from the picture (times base and the corner's colour), the way
// the hairs run from the detail's r,g (along u and v, kept as the cloth's normals are; flat: along v)
fn surface_hair(h: Hit, m: Material) -> Surface {
  var s = default_surface(h);
  // a pixel that holds many hairs shows their mean, not one of them by chance
  let many = clamp(h.px / 0.0009, 0.0, 0.85); let tilt = select(0.12, m.p[8], m.p[8] > 0.0);
  if (m.p[9] > 0.5) {
    let t = tex_color(m.color, h.uv, h.ddx, h.ddy); let d = tex_detail(m.detail, h.uv, h.ddx, h.ddy); let f = d.xy * 2.0 - 1.0;
    let way = select(h.b, normalize(h.t * f.x + h.b * f.y), dot(f, f) > 0.04);
    // single hairs are finer than a texel: each turns a little its own way, which breaks the shine up along the lock
    let r = mix(noise2(h.uv * 1400.0), 0.5, many);
    s.base = clamp(t.rgb * m.base * h.col.rgb, vec3f(0.002), vec3f(0.9)); s.rough = clamp(m.p[2] * mix(0.9, 1.15, r) + 0.14 * many, 0.1, 0.8);
    s.hair = normalize(way + h.ns * (r - 0.5) * tilt); s.n = h.ns; return s;
  }
  let id = f32(h.x & 0xffffu); let own = f32((h.x >> 16u) & 0xffu) / 255.0; let r0 = hash1(vec3f(id, 3.0, 7.0));
  let r = mix(r0, 0.5, many);
  // one hair is lighter than the next, and its tip has seen more sun than its root
  let k = mix(select(r0, own, own > 0.0), 0.5, many); let light = vec3f(m.p[4], m.p[5], m.p[6]);
  let c = select(m.base * mix(0.72, 1.35, k) * mix(0.82, 1.18, h.uv.y), mix(m.base, light, k) * mix(1.0 - m.p[7], 1.0 + 0.4 * m.p[7], h.uv.y), light.r > 0.0);
  s.base = clamp(c * h.col.rgb, vec3f(0.002), vec3f(0.9)); s.rough = clamp(m.p[2] * mix(0.9, 1.15, r) + 0.14 * many, 0.1, 0.8);
  s.hair = normalize(h.b + h.ns * (r - 0.5) * tilt); s.n = h.ns; return s;
}
