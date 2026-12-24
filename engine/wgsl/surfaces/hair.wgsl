// Hair as ribbons: uv.y from root (0) to tip (1), uv.x across. x: number of the strand | lightness << 16.  p: melanin, redness, roughness along, roughness across,
// then (if p4 > 0) the colour of the lightest strand (p4..6; base is the darkest's, the lightness picks between them: that of the strand's lock, each strand
// near by a little lighter or darker than it, now and then one much so), how much darker the roots are (p7, the tips lighter by 0.4 of it), how far a strand's
// own tangent tilts (p8; 0: 0.12), how much lighter the last part of each strand is (p10, a share of the way to the lightest: a ponytail's ends).
// The corners' colour multiplies (the shade where hair is drawn together).
// p9 = 1: a sheet of hair instead (the crowd's heads, painted with their locks): its colour from the picture (times base and the corner's colour), the way
// the hairs run from the detail's r,g (along u and v, kept as the cloth's normals are; flat: along v)
/** About -0.5 to 0.5: locks some 5 mm wide and strands of 1.5, long along `f`, the way the hair runs in the picture. */
fn hair_strands(h: Hit, f: vec2f) -> f32 {
  if (h.px > 0.003 || dot(f, f) < 0.04) { return 0.0; } let one = exp2(round(log2(max(length(h.ddy) / h.px, 1e-4)))); let along = normalize(f); var a = 0.0; var b = 0.0;      // one: of the picture, how much a metre is, in steps, so that neighbouring triangles agree
  for (var k = -3; k <= 3; k++) { let q = h.uv / one + along * (f32(k) * 0.004); a += noise2(q / 0.0015); b += noise2(q / 0.005 + 37.0 + along * f32(k) * 0.6); }
  return clamp((a / 7.0 - 0.5) * 1.5 + (b / 7.0 - 0.5) * 1.5, -0.5, 0.5);
}
fn surface_hair(h: Hit, m: Material) -> Surface {
  var s = default_surface(h);
  // a pixel that holds many hairs shows their mean, not one of them by chance
  let many = clamp(h.px / 0.0009, 0.0, 0.85); let tilt = select(0.12, m.p[8], m.p[8] > 0.0);
  if (m.p[9] > 0.5) {
    let t = tex_color(m.color, h.uv, h.ddx, h.ddy); let d = tex_detail(m.detail, h.uv, h.ddx, h.ddy); let f = d.xy * 2.0 - 1.0;
    let way = select(h.b, normalize(h.t * f.x + h.b * f.y), dot(f, f) > 0.04);
    // single hairs are finer than a texel: each turns a little its own way, which breaks the shine up along the lock
    let r = mix(noise2(h.uv * 1400.0), 0.5, many);
    // close up the picture is too coarse for strands: locks and strands are drawn along the way the hair runs (chance, drawn out along it), lighter and darker, each lying a little higher or lower
    let k = hair_strands(h, f); let see = k * (1.0 - smoothstep(0.0008, 0.003, h.px));
    s.base = clamp(t.rgb * m.base * h.col.rgb * max(1.0 + see * 1.5, 0.25), vec3f(0.002), vec3f(0.9)); s.rough = clamp(m.p[2] * mix(0.95, 1.1, r) + 0.1 + 0.1 * many, 0.1, 0.8);      // a sheet stands for a whole layer of hairs, each lying a little its own way: a wider, duller shine, or black hair looks snowed on against the sun
    s.hair = normalize(way + h.ns * ((r - 0.5) * tilt * 0.6 + see * 0.22)); s.n = h.ns; return s;
  }
  let id = f32(h.x & 0xffffu); let own = f32((h.x >> 16u) & 0xffu) / 255.0; let r0 = hash1(vec3f(id, 3.0, 7.0));
  let r = mix(r0, 0.5, many);
  // the layer under her strands (number 0xfffe) where it thins out: its uv belongs to its cut-out, so it is taken as a little way from the root (0.3),
  // and the hairs' way is in bits 24..31 (1 + 254 parts of a turn from t towards b)
  let turn = select(0u, (h.x >> 24u) & 0xffu, (h.x & 0xffffu) == 0xfffeu); let at = select(h.uv.y, 0.3, turn > 0u);
  // one hair is lighter than the next, and its tip has seen more sun than its root. With the colours of the lightest and darkest: where a pixel holds many
  // strands their lock's lightness (their mean), not the middle one, so that light and dark locks show from afar; the layer under the strands has its own
  let k0 = select(r0, own, own > 0.0); let light = vec3f(m.p[4], m.p[5], m.p[6]);
  var c = m.base * mix(0.72, 1.35, mix(k0, 0.5, many)) * mix(0.82, 1.18, at);
  if (light.r > 0.0) {
    let odd = hash1(vec3f(id, 5.0, 1.0)); let j = select(select((r0 - 0.5) * 0.26, 0.4, odd > 0.96), -0.75 * k0, odd < 0.04);
    let k = select(clamp(k0 + j * (1.0 - many) + m.p[10] * smoothstep(0.45, 1.0, at), 0.0, 1.0), k0, (h.x & 0xffffu) == 0xfffeu);
    c = mix(m.base, light, k) * mix(1.0 - m.p[7], 1.0 + 0.4 * m.p[7], at);
  }
  s.base = clamp(c * h.col.rgb, vec3f(0.002), vec3f(0.9)); s.rough = clamp(m.p[2] * mix(0.9, 1.15, r) + 0.14 * many, 0.1, 0.8);
  var way = h.b;
  if (turn > 0u) { let a = f32(turn - 1u) * (6.2831853 / 254.0); way = normalize(h.t * cos(a) + h.b * sin(a)); }
  s.hair = normalize(way + h.ns * (r - 0.5) * tilt); s.n = h.ns; return s;
}
