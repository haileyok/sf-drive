// Car paint (part props): a clear coat over a base coat with metal flakes, dulled where dust lies.
// The instance's word: 0xRRGGBB in sRGB (parked cars get theirs from the map, as in the game) | how dirty the car is (0..15) << 24 | lamps (car_lamp.wgsl) << 28. Paint 0, or
// m.p[4] = 1 (a company's own colours), keeps the material's base. detail (car_film): its roughness channel is the dust and road film (0 polished .. 1 dull).
// The paint's uv says how high a point is: v = 1 - (grade + height / 1.6 m) / 4 (blender/props/cars/tex.py paint_uv); road film rises from the sills.
// m.p[1]: coat where clean (1); m.p[2]: share of cars with metallic paint (0..1), chosen per instance; m.p[3]: roughness of the base coat under the lacquer.
fn car_paint_rgb(w: u32) -> vec3f { return vec3f(f32((w >> 16u) & 255u), f32((w >> 8u) & 255u), f32(w & 255u)) / 255.0; }

fn surface_car_paint(h: Hit, m: Material) -> Surface {
  var s = surface_pbr(h, m);
  let own = m.p[4] > 0.5 || (h.ix & 0xffffffu) == 0u;
  if (!own) { s.base = clamp(to_linear(car_paint_rgb(h.ix)) * h.col.rgb, vec3f(0.02), vec3f(0.85)); }
  var dust = clamp(s.rough, 0.0, 1.0);
  // road film: grey-brown, thick at the sills and behind the wheels, uneven and a little streaky, as much as this car has
  let dirt = f32((h.ix >> 24u) & 15u) / 15.0;     // bits 28-31 are the lamps (car_lamp.wgsl)
  let high = 1.6 * fract(4.0 * (1.0 - h.uv.y));
  let streak = fbm3(h.p * vec3f(7.0, 1.8, 7.0));
  let film = clamp((1.0 - smoothstep(0.1, 0.78, high)) * dirt * (0.45 + 1.1 * streak), 0.0, 1.0);
  s.base = mix(s.base, vec3f(0.15, 0.135, 0.115), film * 0.8);
  dust = max(dust, film);
  // metallic or solid, the same for the whole car: from its colour and dirt, not the lamp bits (else it would change as the car brakes or blinks)
  let metallic = f32((((h.ix & 0x0fffffffu) * 2654435761u) >> 24u)) / 256.0 < m.p[2];
  if (metallic) {
    // flakes are a tenth of a millimetre: what shows is the glitter of the few that face the light, so each cell of 0.25 mm tilts the normal a little,
    // fading out where a pixel covers many cells
    s.top = s.n; let j = hash3(floor(h.p * 4000.0)) - vec3f(0.5);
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
