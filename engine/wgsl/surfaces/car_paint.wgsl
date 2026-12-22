// Car paint (part props): a clear coat over a base coat with metal flakes, dulled where dust lies.
// The colour is the instance's word, 0xRRGGBB in sRGB (parked cars get theirs from the map, as in the game); 0, or m.p[4] = 1 (a company's own colours),
// keeps the material's base. detail (car_film): its roughness channel is the dust and road film, rising towards the sills (0 polished .. 1 dull).
// m.p[1]: coat where clean (1); m.p[2]: share of cars with metallic paint (0..1), chosen per instance; m.p[3]: roughness of the base coat under the lacquer.
fn car_paint_rgb(w: u32) -> vec3f { return vec3f(f32((w >> 16u) & 255u), f32((w >> 8u) & 255u), f32(w & 255u)) / 255.0; }

fn surface_car_paint(h: Hit, m: Material) -> Surface {
  var s = surface_pbr(h, m);
  let own = m.p[4] > 0.5 || h.ix == 0u;
  if (!own) { s.base = clamp(to_linear(car_paint_rgb(h.ix)) * h.col.rgb, vec3f(0.02), vec3f(0.85)); }
  let dust = clamp(s.rough, 0.0, 1.0);
  // metallic or solid, the same for the whole car: from its colour word
  let metallic = f32(((h.ix * 2654435761u) >> 24u)) / 256.0 < m.p[2];
  if (metallic) {
    // flakes are a tenth of a millimetre: what shows is the glitter of the few that face the light, so each cell of 0.25 mm tilts the normal a little,
    // fading out where a pixel covers many cells
    let j = hash3(floor(h.p * 4000.0)) - vec3f(0.5);
    let fine = clamp(0.0005 / max(h.px, 1e-6), 0.0, 1.0);
    s.n = normalize(s.n + (j - s.n * dot(j, s.n)) * 0.5 * fine);
    s.metal = 0.55;
  } else {
    s.metal = 0.0;
  }
  s.rough = mix(m.p[3], 0.5, dust * 0.6);
  s.rough = clamp(s.rough, 0.35, 0.5);
  s.coat = clamp(m.p[1] * (1.15 - dust * 1.3), 0.2, 1.0);
  s.f0 = 0.04;
  return s;
}
