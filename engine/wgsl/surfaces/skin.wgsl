// Skin: a rough layer and an oily one, light that goes in and comes out redder beside. detail: normal, roughness, a = thickness of the tissue. p: depth of scattering in mm, oil 0..1
fn surface_skin(h: Hit, m: Material) -> Surface {
  var s = default_surface(h); let c = tex_color(m.color, h.uv, h.ddx, h.ddy).rgb * m.base * h.col.rgb; let d = tex_detail(m.detail, h.uv, h.ddx, h.ddy);
  s.base = clamp(c, vec3f(0.01), vec3f(0.85)); if (m.detail != NONE) { s.n = normal_from(h, d.xy * 2.0 - 1.0, m.bump); }
  s.rough = clamp(d.z * m.rough, 0.25, 0.9); s.f0 = 0.028; s.coat = 0.0; s.skin = clamp(m.p[0] * 0.6, 0.0, 1.0); return s;
}
