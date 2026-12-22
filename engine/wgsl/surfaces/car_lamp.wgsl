// The lamps of a car that drives (part traffic). Which of them burn is in the instance word that the program sets in every frame:
// bits 0-23 paint, 24-27 dirt (car_paint.wgsl), 28 braking, 29 left blinker lit, 30 right blinker lit, 31 lamps on (night).
// p[0]: what the lamp is: 0 head, 1 tail, 2 brake, 3 left blinker, 4 right blinker, 5 reversing, 6 a cab's roof sign, 7 a bus's destination sign,
// 8 the instruments (dials, needles, a screen: they glow softly while the lamps are on).
// p[1] = 1: the coupe one drives (part coupe), whose paint is its material's own: bit 0 of the word lights its reversing lamps.
// emit: as bright as it is when it burns, times the material's emissive picture if it has one (a dial's figures glow, its face stays dark); a tail lamp
// glows brighter while the car brakes, as most share their lens with the brake lamp.
fn surface_car_lamp(h: Hit, m: Material) -> Surface {
  var s = surface_pbr(h, m);
  let w = h.ix; let role = u32(m.p[0] + 0.5);
  let brake = f32((w >> 28u) & 1u); let left = f32((w >> 29u) & 1u); let right = f32((w >> 30u) & 1u); let on = f32((w >> 31u) & 1u);
  var k = 0.0;
  switch role {
    case 0u: { k = on; }
    case 1u: { k = max(on, brake * 2.5); }
    case 2u: { k = brake; }
    case 3u: { k = left; }
    case 4u: { k = right; }
    case 5u: { k = select(0.0, f32(w & 1u), m.p[1] > 0.5); }
    case 6u: { k = 0.25 + 0.75 * on; }
    case 7u: { k = 1.0; }
    case 8u: { k = on; }
    default: { k = 0.0; }
  }
  s.emit = s.emit * k;
  return s;
}
