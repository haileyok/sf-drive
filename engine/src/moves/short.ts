/**
 * The coupe before a street still on its way (where.ts loading(): a tile whose file hasn't come; the bay and the water are walls it meets as any other): it slows as a
 * driver who sees the end of the road coming. From as far as it goes slowing at EASE it takes no gas towards it and brakes (in reverse: the gas) as hard as stopping
 * SHORT of it needs, so that it never runs into the wall there nor stands on its nose; then it waits at the edge until the tile is there. The tiles are asked for that far
 * ahead (where.ts update()), so on a quick line this seldom happens. No imports but types, so that node tests it as the page runs it (tools/drive_test.ts loading).
 */
import type { Controls, Drive } from "../drive";

/** how hard it slows for a street still on its way, m/s²; what the brake pedal held down gives (drive.ts BRAKE over the wheels' radius and the mass; grip ends it near 10) */
export const EASE = 3, FULL = 14;
/** metres it stands short of the street on its way */
const SHORT = 3;

/** where the first tile still on its way begins from (x, z) along (ux, uz), within `most` metres; Infinity if none (where.ts loadingAhead()) */
export type Ahead = (x: number, z: number, ux: number, uz: number, most: number) => number;

/** The controls as they should be before a street still on its way, or null if there is none ahead. */
export function short(car: Drive, c: Controls, ahead: Ahead): Controls | null {
  const p = car.pose, L = car.layout, sy = Math.sin(p.yaw), cy = Math.cos(p.yaw), v = Math.hypot(car.vx, car.vz), back = car.reversing ? -1 : 1;
  const ux = v > 0.5 ? car.vx / v : sy * back, uz = v > 0.5 ? car.vz / v : cy * back, x = p.x + sy * L.centre, z = p.z + cy * L.centre, nose = L.size[2];
  const d = ahead(x, z, ux, uz, nose + SHORT + 2 + (v * v) / (2 * EASE) + v * 0.5);
  if (d === Infinity) return null;
  const room = Math.max(0.25, d - nose - SHORT), k = v > 0.3 ? Math.min(1, (v * v) / (2 * room) / FULL) : 0;
  return car.reversing ? { gas: Math.max(c.gas, k), brake: 0, steer: c.steer, hand: c.hand } : { gas: 0, brake: Math.max(c.brake, k), steer: c.steer, hand: c.hand };
}
