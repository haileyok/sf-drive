/**
 * The coupe one drives (part coupe, engine/export/coupe.mjs): a program for movers.ts round drive.ts. It waits where the old game parked it until somebody gets in.
 * The page: `coupe.ground = ground` once it has the scene's ground (the coupe stands on part ground's own surface where moves_coupe.json has it, on this beyond);
 * `coupe.driving = true` gives it the keys and the pad (input.ts); the camera is then `coupe.car.camera(coupe.hands.view, dt)`.
 * It tells the traffic where it is (road.ts) and runs into the traffic's cars.
 */
import { Drive, LAYOUT, SLOTS, type Grid, type Layout } from "../drive";
import { Input } from "../input";
import { road } from "../road";
import { Solid, grid, type Heights } from "../solid";

interface Put { (slot: number, mesh: string, m: ArrayLike<number>, x?: number, tint?: number): void }
interface Mover { slots: number; step(time: number, dt: number, eye: [number, number, number], put: Put): void; lights?(add: (l: { pos: number[]; dir: number[]; lumens: number; color: number[]; angle: [number, number] }) => void): void }
interface Data { layout?: Layout; start?: { x: number; z: number; yaw: number }; solid?: string | null; ground?: Heights | null; coarse?: Heights | null }

/** what the page holds of it */
export const coupe = { car: null as Drive | null, hands: null as Input | null, ground: null as ((x: number, z: number) => number) | null, driving: false };

/** hours with the head lamps on whether switched or not */
const DUSK = 19.6, DAWN = 6.6;

export default function start(raw: unknown, clock: () => number): Mover {
  const data = (raw ?? {}) as Data, solid = new Solid(data.solid ?? null), at = data.start ?? { x: 33.57, z: 59.25, yaw: -1.728 };
  // part ground's surface, every half metre round the block and every two metres further out; beyond them the page's ground, once it has given it
  const grids = [grid(data.ground), grid(data.coarse)].filter((g): g is Grid => g !== null), fine = grids.length > 0;
  const ground = { grids, beyond: (x: number, z: number): number => (coupe.ground ? coupe.ground(x, z) : 0) };
  const hands = typeof window === "undefined" ? null : new Input();
  coupe.hands = hands;
  let car: Drive | null = null;
  const me = road.me;
  return {
    slots: SLOTS,
    step(_time, dt, _eye, put) {
      if (!car) {
        if (!fine && !coupe.ground) return;                                    // nothing to stand on yet
        car = new Drive(ground, solid, data.layout ?? LAYOUT);
        car.place(at.x, at.z, at.yaw);
        coupe.car = car;
      }
      if (hands) { hands.on = coupe.driving; hands.read(dt); }
      const h = clock();
      car.lampsOn = (hands?.lamps ?? false) || h > DUSK || h < DAWN;
      car.blink = hands?.blink ?? 0;
      solid.carCount = Math.min(road.count, solid.cars.length / 8);
      solid.cars.set(road.cars.subarray(0, solid.carCount * 8));
      car.step(dt, hands ?? IDLE);
      const p = car.pose, L = car.layout, sy = Math.sin(p.yaw), cy = Math.cos(p.yaw);
      me.on = true; me.x = p.x + sy * L.centre; me.z = p.z + cy * L.centre; me.hx = sy; me.hz = cy; me.v = p.speed; me.vx = car.vx; me.vz = car.vz;
      me.hl = L.size[2]; me.hw = L.size[0]; me.horn = hands?.horn ?? false;
      car.put(put, 0, !(coupe.driving && hands?.view === "inside"));
    },
    lights(add) { car?.lights(add); },
  };
}

const IDLE = { gas: 0, brake: 0, steer: 0, hand: 0 };
