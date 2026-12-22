// Cloth (part people): the outfit's own sheet with the threads over it as a tile. color: the dyed cloth with its wear (sRGB). detail: r,g normal,
// x along +u, y along +v (folds, seams, stitches), b roughness, a 1. textures[p[5]]: the weave, tiling: r,g its normal the same way, b brightness
// of the thread (0.5 = the sheet's colour). p: [0] tiles of the weave across the sheet (uv 0..1), [1] strength of the weave's normal, [2] how much
// the threads lighten and darken the colour, [4] fuzz: light that loose fibres catch at grazing angles, 0..1, [5] which of `textures`.
// Where a thread is smaller than a pixel the mipmaps average it away, and what is left is the sheet's own colour and folds.
fn surface_cloth(h: Hit, m: Material) -> Surface {
  var s = default_surface(h);
  let c = tex_color(m.color, h.uv, h.ddx, h.ddy).rgb * m.base * h.col.rgb;
  let d = tex_detail(m.detail, h.uv, h.ddx, h.ddy);
  let k = m.p[0];
  let w = tex_part_detail(m, u32(m.p[5] + 0.5), h.uv * k, h.ddx * k, h.ddy * k);
  let shade = mix(1.0, w.b * 2.0, m.p[2]);
  let fuzz = m.p[4] * pow(1.0 - clamp(dot(h.ns, h.v), 0.0, 1.0), 3.0);
  s.base = clamp(c * shade * (1.0 + fuzz), vec3f(0.01), vec3f(0.85));
  s.n = normal_from(h, (d.xy * 2.0 - 1.0) * m.bump + (w.xy * 2.0 - 1.0) * m.p[1], 1.0);
  s.rough = clamp(d.z * m.rough, 0.35, 1.0);
  s.f0 = 0.035;
  return s;
}
