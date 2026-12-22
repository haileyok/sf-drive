// Walls, roofs and trim of the houses (part houses): one of the tiling layers of the facades, tinted per vertex.
// uv is in pictures (metres / m.p[0]), so the pictures tile as they come. The pictures are grey with a mean of 0.5 (brick and slats keep their own colour):
// m.p[1] is how much a white tint brightens them, so that tint times picture times gain is the reflectance. col.rgb: tint, col.a: wear 0..1.
// x: layer | seed << 8 | height above the ground in decimetres (or a sign's mark) << 16 | wear << 24, all of the triangle's first corner.
fn surface_wall(h: Hit, m: Material) -> Surface {
  let c = tex_color(m.color, h.uv, h.ddx, h.ddy);
  let d = tex_detail(m.detail, h.uv, h.ddx, h.ddy);
  var s = default_surface(h);
  s.base = clamp(c.rgb * m.p[1] * h.col.rgb * m.base, vec3f(0.02), vec3f(0.85));
  s.n = normal_from(h, d.xy * 2.0 - 1.0, m.bump);
  s.rough = clamp(d.b * m.rough, 0.04, 1.0);
  s.metal = 0.0;
  s.f0 = 0.04;
  return s;
}
