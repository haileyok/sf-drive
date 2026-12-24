// Leaves of the street trees (part trees, engine/export/trees_grow.py and trees_tex.py). Flags cutout | thin; one material per species.
//   color   the species' leaf sheet: linear rgb about 0.5 over a sound leaf, alpha the outline; cells 14 and 15 (yellowing, dry) carry their own
//           colour and their corners are grey 0.5
//   detail  r, g = normal x, y with green UP in the picture (v runs down the sheet); b = roughness around 0.5
//   col     the leaf's tint (tree, twig and leaf, new growth, the season's colours): base = 2 x picture x tint
//   front   the side the corners' normals point to is the upper side, turned to the light
// p: [0] share of light that comes through  [1] roughness of the upper side  [2] of the underside  [3] wax (coat) on the upper side
//    [4..6] the species' underside colour (linear)  [7] how much of it shows behind  [8] luminance of the species' upper side
// The underside takes the species' own colour, as light or dark as this leaf's tint, and only where the tint is green: red, yellow and grey
// leaves keep their colour behind.
fn surface_tree(h: Hit, m: Material) -> Surface {
  var s = default_surface(h);
  let c = tex_color(m.color, h.uv, h.ddx, h.ddy); if ((m.flags & SPRIG) != 0u && m.color < 0x80000000u) { tell(m.color, h.ddx * 0.25, h.ddy * 0.25); }      // its outline is looked at more finely (wgsl/draw.wgsl)
  let d = tex_detail(m.detail, h.uv, h.ddx, h.ddy);
  var tint = h.col.rgb;
  if (!h.front) {
    let k = clamp(dot(tint, vec3f(0.2126, 0.7152, 0.0722)) / max(m.p[8], 1e-4), 0.4, 2.0);
    let green = clamp((1.0 - tint.r / max(tint.g, 1e-4)) * 4.0, 0.0, 1.0);
    tint = mix(tint, vec3f(m.p[4], m.p[5], m.p[6]) * k, m.p[7] * green);
  }
  if ((m.flags & SPRIG) != 0u) { tint *= mix(1.0, 0.35 + 1.9 * (tufts(h.uv) - 0.2), 1.0 - smoothstep(0.012, 0.04, h.px)); }
  s.base = clamp(c.rgb * 2.0 * tint * m.base, vec3f(0.02), vec3f(0.85));
  s.rough = clamp(select(m.p[2], m.p[1], h.front) * (0.6 + 0.8 * d.z), 0.05, 1.0);
  s.metal = 0.0;
  s.coat = select(0.0, m.p[3], h.front);
  if (m.detail != NONE) { s.n = normal_from(h, vec2f(d.x * 2.0 - 1.0, 1.0 - d.y * 2.0), m.bump); }
  s.through = s.base * m.p[0] * vec3f(1.0, 1.08, 0.62);
  return s;
}
