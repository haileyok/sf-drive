// Cloth (parts people and walkers): the garment's own sheet with the threads over it as a tile. color: the dyed cloth with its wear (sRGB); its alpha:
// how much the threads of the tile show there (stitching, buttons, leather, rubber less or not at all; a picture without alpha has 1). detail: r,g normal,
// x along +u, y along +v (folds, seams, stitches), b roughness, a 1. textures[p[5]]: the weave, tiling: r,g its normal the same way, b brightness of
// the thread (0.5 = the sheet's colour), a share of pale weft on top (0.5 = as the sheet; more: paler and greyer, less: deeper, as denim's white weft
// shows between its blue warp). p: [0] tiles of the weave across the sheet (uv 0..1), [1] strength of the weave's normal, [2] how much the threads
// lighten and darken the colour, [3] the back of the cloth (the inside of a jacket, seen past its front): share of colour and light it loses, 0..1,
// [4] fuzz: light that loose fibres catch at grazing angles, 0..1, [5] which of `textures`, [6] how much the weft changes the colour (0: not at all).
// Where a thread is smaller than a pixel the mipmaps average it away (brightness and weft are 0.5 on the mean), and what is left is the sheet's own
// colour and folds.
fn surface_cloth(h: Hit, m: Material) -> Surface {
  var s = default_surface(h);
  let t = tex_color(m.color, h.uv, h.ddx, h.ddy);
  var c = t.rgb * m.base * h.col.rgb;
  let d = tex_detail(m.detail, h.uv, h.ddx, h.ddy);
  let k = m.p[0];
  let w = tex_part_detail(m, u32(m.p[5] + 0.5), h.uv * k, h.ddx * k, h.ddy * k);
  let on = t.a;
  let shade = mix(1.0, w.b * 2.0, m.p[2] * on);
  // denim's yarn is spun unevenly: thicker and thinner stretches of thread run down the cloth, paler and deeper, and wear leaves a grain a millimetre
  // wide. Seen from three metres that is what tells it from blue plastic
  if (m.p[6] > 0.5 && h.px < 0.004) { let q = h.uv * k; let near = 1.0 - smoothstep(0.0014, 0.004, h.px); c *= 1.0 + on * near * ((noise2(vec2f(q.x * 38.0, q.y * 1.3)) - 0.5) * 0.24 + (noise2(vec2f(q.x * 17.0, q.y * 0.7 + 31.0)) - 0.5) * 0.13 + (noise2(q * 41.0) - 0.5) * 0.3); }
  // the weft: where it lies on top the colour is paler and greyer, where the warp does deeper; the mean stays
  let y = lum(c); let weft = (w.a - 0.5) * 2.0 * m.p[6] * on;
  c = max(vec3f(y) + (c - vec3f(y)) * (1.0 - 0.8 * weft), vec3f(0.0));
  // the back of the cloth: the side that is not dyed through and has not faded, greyer and darker
  if (!h.front && m.p[3] > 0.0) { c = mix(c, vec3f(lum(c)), 0.55 * m.p[3]) * (1.0 - 0.45 * m.p[3]); }
  let fuzz = m.p[4] * pow(1.0 - clamp(dot(h.ns, h.v), 0.0, 1.0), 3.0);
  s.base = clamp(c * shade * (1.0 + fuzz), vec3f(0.01), vec3f(0.85));
  s.n = normal_from(h, (d.xy * 2.0 - 1.0) * m.bump + (w.xy * 2.0 - 1.0) * m.p[1] * on, 1.0);
  s.rough = clamp(d.z * m.rough, 0.35, 1.0);
  s.f0 = 0.035;
  return s;
}
