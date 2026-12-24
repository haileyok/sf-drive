/**
 * The coupe one drives (part coupe, engine/export/coupe.mjs): a program for movers.ts round drive.ts. It waits where the old game parked it until somebody gets in.
 * The page: `coupe.ground = ground` once it has the scene's ground (the coupe stands on part ground's own surface where its data has it, on this beyond);
 * `coupe.driving = true` gives it the keys and the pad (input.ts); the camera is then `coupe.car.camera(coupe.hands.view, dt)`.
 * It tells the traffic where it is (road.ts) and runs into the traffic's cars.
 * moves_coupe.json is small (layout, where it waits); the collision map and part ground's surface come in two files beside it (solid.ts unpack): the one
 * round where it waits right away, all of it after the first pictures. Until they are here it stands on the page's ground and bumps into nothing.
 * Over the whole city (where.ts on) it takes the tiles' ground and walls instead, waits until its own tile is there, and slows gently before a tile still on its way.
 * `coupe.wait(x, z, yaw)` (scene, radians clockwise from north) puts it somewhere else to wait (places.ts).
 */
import { Drive, LAYOUT, SLOTS, type Grid, type Layout } from "../drive";
import { Input } from "../input";
import { road } from "../road";
import { fetchPacked } from "../packed";
import { Solid, grid, unpack, type Heights, type Pack } from "../solid";
import { where } from "../where";
import { short } from "./short";

interface Put { (slot: number, mesh: string, m: ArrayLike<number>, x?: number, tint?: number): void }
interface Mover { slots: number; step(time: number, dt: number, eye: [number, number, number], put: Put): void; lights?(add: (l: { pos: number[]; dir: number[]; lumens: number; color: number[]; angle: [number, number] }) => void): void }
interface Data { layout?: Layout; start?: { x: number; z: number; yaw: number }; near?: Pack; far?: Pack; solid?: string | null; ground?: Heights | null; coarse?: Heights | null }

/** what the page holds of it */
export const coupe = { car: null as Drive | null, hands: null as Input | null, ground: null as ((x: number, z: number) => number) | null, driving: false, /** what one runs into and stands on, for others too (her.ts) */ solid: null as Solid | null, floor: null as { grids: Grid[]; beyond: (x: number, z: number) => number } | null,
  /** puts it to wait at (x, z) heading yaw (scene, radians clockwise from north), now or as soon as it is there */
  wait: (x: number, z: number, yaw: number): void => { coupe.spot = { x, z, yaw }; coupe.car?.place(x, z, yaw); }, spot: null as { x: number; z: number; yaw: number } | null,
  /** where it waits when nobody has put it elsewhere */ home: null as { x: number; z: number; yaw: number } | null,
  /** whether it slows, or stands, for a street ahead that is still on its way (the page says so) */ held: false };

/** hours with the head lamps on whether switched or not */
const DUSK = 19.6, DAWN = 6.6;

/** after how many frames the rest of the data is asked for (by then the first pictures are out) */
const LATER = 20;

/** `files`: where its data files lie, the name of moves_coupe.json without ".json" (movers.ts) */
export default function start(raw: unknown, clock: () => number, files = ""): Mover {
  const data = (raw ?? {}) as Data, tiles = where.on, solid = tiles ? where.solid : new Solid(data.solid ?? null);
  const home = (coupe.home = data.start ?? { x: 33.57, z: 59.25, yaw: -1.728 });
  // part ground's surface, every half metre round the block and every two metres further out; beyond them the page's ground, once it has given it. Over the whole city the tiles'
  const grids = tiles ? where.grids : [grid(data.ground), grid(data.coarse)].filter((g): g is Grid => g !== null), fine = grids.length > 0;
  // the data in files: near now, far later; each in place of what was there (drive.ts reads the same list of grids)
  let near = tiles || !data.near, frames = 0, far = tiles || !data.far;
  const take = async (p: Pack): Promise<boolean> => {
    try {
      const got = unpack(p, await (await fetchPacked(`${files}.${p.file}`)).arrayBuffer());
      solid.load(got.solid); grids.splice(0, grids.length, ...got.grids); return true;
    } catch (e) { console.warn(`the coupe's ${p.file} didn't come:`, e); return false; }
  };
  if (data.near && !tiles) void take(data.near).then(() => { near = true; });
  const ground = { grids, beyond: (x: number, z: number): number => (coupe.ground ? coupe.ground(x, z) : 0) };
  const hands = typeof window === "undefined" ? null : new Input();
  coupe.hands = hands; coupe.solid = solid; coupe.floor = ground;
  let car: Drive | null = null;
  const me = road.me;
  return {
    slots: SLOTS,
    step(_time, dt, _eye, put) {
      if (!far && near && ++frames > LATER) { far = true; void take(data.far!); }
      if (!car) {
        const at = coupe.spot ?? home;
        if (tiles ? !where.open(at.x, at.z) || Number.isNaN(where.height(at.x, at.z)) : !fine && !coupe.ground) return;      // nothing to stand on yet
        car = new Drive(ground, solid, data.layout ?? LAYOUT);
        car.place(at.x, at.z, at.yaw);
        coupe.car = car;
      }
      if (hands) { hands.on = coupe.driving; hands.read(dt); }
      const h = clock();
      car.lampsOn = (hands?.lamps ?? false) || h > DUSK || h < DAWN;
      car.blink = hands?.blink ?? 0;
      solid.carCount = Math.min(road.count, solid.cars.length / 8);
      solid.cars.set(road.cars.subarray(0, solid.carCount * 8)); solid.carY.set(road.carY.subarray(0, solid.carCount));
      const held = tiles && coupe.driving ? short(car, hands ?? IDLE, ahead) : null;                   // slower before a street still on its way (short.ts)
      coupe.held = held !== null;
      car.step(dt, held ?? hands ?? IDLE);
      const p = car.pose, L = car.layout, sy = Math.sin(p.yaw), cy = Math.cos(p.yaw);
      me.on = true; me.y = p.y; me.x = p.x + sy * L.centre; me.z = p.z + cy * L.centre; me.hx = sy; me.hz = cy; me.v = p.speed; me.vx = car.vx; me.vz = car.vz;
      me.hl = L.size[2]; me.hw = L.size[0]; me.horn = hands?.horn ?? false;
      car.put(put, 0, !(coupe.driving && hands?.view === "inside"));
    },
    lights(add) { car?.lights(add); },
  };
}

const IDLE = { gas: 0, brake: 0, steer: 0, hand: 0 };
const ahead = (x: number, z: number, ux: number, uz: number, most: number) => where.loadingAhead(x, z, ux, uz, most);
