// A glow whose picture moves (Salesforce Tower's crown: the LED work behind its panels shows slow films). The emissive map is read twice, the two
// layers sliding round the surface in opposite directions at different speeds, so that its soft patches drift and change shape instead of turning
// like a drum. m.p[2], m.p[3]: the first layer's speed along u and v (map widths per second; the second goes back at 0.6 times the speed, shifted
// by m.p[4] in u); env.time is the clock (the seconds the movers have run). Everything else as surface_pbr.
fn surface_drift(h: Hit, m: Material) -> Surface {
  var s = surface_pbr(h, m);
  if (m.emissive == NONE) { return s; }
  let v = fract(vec2f(m.p[2], m.p[3]) * env.time);
  let a = tex_color(m.emissive, h.uv + v, h.ddx, h.ddy).rgb;
  let b = tex_color(m.emissive, h.uv - fract(vec2f(m.p[2], m.p[3]) * env.time * 0.6) + vec2f(m.p[4], 0.0), h.ddx, h.ddy).rgb;
  s.emit = m.emit * (0.65 * a + 0.55 * b);
  return s;
}
