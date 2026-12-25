// The city beyond the map (export/beyond.py): land and roofs with an aerial photograph on them, walls with rows of windows, crowns of trees. Nobody comes near, so all but the panes is matt; close to
// the map's edge, where a pixel of the photograph is wider than one of the picture, a little grain hides that. No lamp out there is asked one by one: col.a is the root of what the street lamps give
// each corner, as a share of what the brightest street gets.
fn surface_photo(h: Hit, m: Material) -> Surface {
  var s = default_surface(h);
  s.base = tex_color(m.color, h.uv, h.ddx, h.ddy).rgb * m.base * h.col.rgb; s.f0 = 0.008; s.rough = 1.0;
  if (m.emissive != NONE) { s.emit = m.emit * tex_color(m.emissive, h.uv, h.ddx, h.ddy).rgb; let d = tex_detail(m.detail, h.uv, h.ddx, h.ddy); let pane = 1.0 - smoothstep(0.3, 0.7, d.z); s.rough = mix(1.0, 0.18, pane); s.f0 = mix(0.008, 0.04, pane); }
  else {
    if (m.detail != NONE) { let d = tex_detail(m.detail, h.uv, h.ddx, h.ddy); s.n = normal_from(h, d.xy * 2.0 - 1.0, m.bump); }
    let near = 1.0 - smoothstep(0.08, 0.5, h.px);
    if (near > 0.0) { let q = h.p.xz + h.p.y * 0.7; s.base *= 1.0 + near * (0.34 * (noise2(q * 1.7) - 0.5) + 0.3 * (noise2(q * 7.3) - 0.5)); }
  }
  s.base = clamp(s.base, vec3f(0.012), vec3f(0.8));
  if (env.night > 0.35) { s.emit += s.base * vec3f(1.0, 0.7, 0.42) * (24.0 / PI * h.col.a * h.col.a * smoothstep(0.35, 0.6, env.night)); }
  return s;
}
