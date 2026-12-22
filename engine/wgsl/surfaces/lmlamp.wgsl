// Lamps in the rooms of the landmarks (part landmarks): pbr, but the glow follows the hours of its lamp, the same as the `when` of the light that
// stands for it. x: the quarter hour it goes on | the quarter hour it goes off << 8 (0 and 96: always, 0 and 0: never; off before on: over midnight).
fn surface_lmlamp(h: Hit, m: Material) -> Surface {
  var s = surface_pbr(h, m);
  let on = f32(h.x & 255u) * 0.25;
  let off = f32((h.x >> 8u) & 255u) * 0.25;
  let t = env.hour;
  let burns = select((t >= on) || (t < off), (t >= on) && (t < off), on <= off);
  if (!burns) { s.emit = vec3f(0.0); }
  return s;
}
