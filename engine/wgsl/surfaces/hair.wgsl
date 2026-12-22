// Hair as ribbons: uv.y from root (0) to tip (1), uv.x across. x: number of the strand | lightness << 16.  p: melanin, redness, roughness along, roughness across
fn surface_hair(h: Hit, m: Material) -> Surface {
  var s = default_surface(h); let id = f32(h.x & 0xffffu); let own = f32((h.x >> 16u) & 0xffu) / 255.0; let r = hash1(vec3f(id, 3.0, 7.0));
  // one hair is lighter than the next, and its tip has seen more sun than its root
  s.base = clamp(m.base * h.col.rgb * mix(0.72, 1.35, select(r, own, own > 0.0)) * mix(0.82, 1.18, h.uv.y), vec3f(0.002), vec3f(0.9)); s.rough = clamp(m.p[2] * mix(0.9, 1.15, r), 0.1, 0.8);
  s.hair = normalize(h.b + h.ns * (r - 0.5) * 0.12); s.n = h.ns; return s;
}
