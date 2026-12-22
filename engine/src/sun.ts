/** Where the sun stands over San Francisco. x east, y up, z north. */
export function sunAt(hour: number, day = 262): [number, number, number] {
  const lat = 37.8 * Math.PI / 180, dec = -23.44 * Math.PI / 180 * Math.cos((2 * Math.PI * (day + 10)) / 365);
  // the clock is summer time at 122.4 degrees west: noon by the sun is at about 13:09
  const w = ((hour - 13.15) / 24) * 2 * Math.PI, y = Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(w);
  const east = -Math.cos(dec) * Math.sin(w), north = Math.cos(lat) * Math.sin(dec) - Math.sin(lat) * Math.cos(dec) * Math.cos(w);
  const l = Math.hypot(east, y, north); return [east / l, y / l, north / l];
}
