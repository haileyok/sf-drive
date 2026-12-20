// Which paint a parked car gets: the one from the map, unless that would put two alike next to each other.
// San Francisco's cars are mostly white, black, grey and silver; three white ones in a row are what a real street avoids by chance and a random list doesn't.

/** Common paints, light to dark and back to colour, so that a step along the list is always a visible one. */
const PAINTS = [0xeceae5, 0x1d2f4d, 0x9ea2a5, 0x17181b, 0x6e1416, 0x4c5054, 0x2f5b8c, 0xc9c0ad, 0x35443a, 0x2a2d31, 0x71858f, 0xb3282a];
/** Kerb length of three parked cars, metres. */
const SPACES = 19;

const luma = (c: number) => (0.3 * (c >> 16) + 0.59 * ((c >> 8) & 255) + 0.11 * (c & 255)) / 255;
/** Two paints that look the same from across the street. */
function alike(a: number, b: number): boolean {
  const d = Math.abs((a >> 16) - (b >> 16)) + Math.abs(((a >> 8) & 255) - ((b >> 8) & 255)) + Math.abs((a & 255) - (b & 255));
  return d < 78 || (d < 130 && Math.abs(luma(a) - luma(b)) < 0.09);
}
/** "parked_car.v3.v1" -> "parked_car.v3" */
const body = (key: string) => key.replace(/^(\w+\.v\d+)\..*$/, "$1");

/** The paint for a car at x, z. Next to another one it never has the same colour, and within three spaces not the same body with the same colour. */
export function paintFor(key: string, tint: number, x: number, z: number, others: readonly { key: string; x: number; z: number; tint: number }[]): number {
  const near = others.filter((p) => Math.abs(p.x - x) < SPACES && Math.abs(p.z - z) < SPACES && p.key.startsWith("parked_car") && Math.hypot(p.x - x, p.z - z) < SPACES);
  if (!near.length) return tint;
  const own = body(key), clash = (c: number) => near.some((p) => alike(p.tint, c) && (body(p.key) === own || Math.hypot(p.x - x, p.z - z) < 7.6));
  if (!clash(tint)) return tint;
  let h = (Math.imul(Math.round(x * 10), 73856093) ^ Math.imul(Math.round(z * 10), 19349663)) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
  for (let i = 0; i < PAINTS.length; i++) {
    const c = PAINTS[(h + i * 5) % PAINTS.length];
    if (!clash(c)) return c;
  }
  return tint;
}
