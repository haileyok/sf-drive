/** Where the sun stands over San Francisco. x east, y up, z north. */
export function sunAt(hour: number, day = 262): [number, number, number] {
  const lat = 37.8 * Math.PI / 180, dec = -23.44 * Math.PI / 180 * Math.cos((2 * Math.PI * (day + 10)) / 365);
  // the clock is summer time at 122.4 degrees west: noon by the sun is at about 13:09
  const w = ((hour - 13.15) / 24) * 2 * Math.PI, y = Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(w);
  const east = -Math.cos(dec) * Math.sin(w), north = Math.cos(lat) * Math.sin(dec) - Math.sin(lat) * Math.cos(dec) * Math.cos(w);
  const l = Math.hypot(east, y, north); return [east / l, y / l, north / l];
}

/** How old the moon is, days after new moon: a waxing gibbous moon, in the south-east at dusk. */
export const MOON_AGE = 10.5;
/** Where the moon stands, and the lux it gives outside the air. It is taken to keep to the sun's path, its age times 12.2 degrees east of the
 * sun; its brightness falls off with the phase angle as Allen's "Astrophysical quantities" gives it (Rougier's fit). */
export function moonAt(hour: number, day = 262): { dir: [number, number, number]; lux: number } {
  const E = (2 * Math.PI * MOON_AGE) / 29.53, a = 180 - (E * 180) / Math.PI;
  return { dir: sunAt(hour - (E / (2 * Math.PI)) * 24, day + (E / (2 * Math.PI)) * 365.25), lux: 0.32 * Math.pow(10, -0.4 * (0.026 * a + 4e-9 * a ** 4)) };
}

