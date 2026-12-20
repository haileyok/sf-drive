/** Little plays for the ear: the game's own sound code and the real car physics in an invented street, rendered as fast as the machine can. Run by render.mjs. */
import { CarPhysics, type Input } from "../../src/game/carPhysics";
import { Bank } from "../../src/sound/bank";
import { Cars, type Moving } from "../../src/sound/cars";
import { Desk } from "../../src/sound/desk";
import { PACKS } from "../../src/sound/packs";
import { busiest, city, crowd } from "./streets";
import { Mix, Sound, type Scenery } from "../../src/sound/sound";
import { at as at_ } from "../../src/world/traffic/network";

type World = Scenery & { step(t: number, dt: number): void; told?: () => string };
interface Play { secs: number; make(): World | Promise<World> }

const FPS = 60;
/** the same numbers in every run */
function dice(seed: number): () => number { let s = seed; return () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const at = (t: number, plan: [number, number][]): number => { let v = plan[0][1]; for (const [a, b] of plan) if (t >= a) v = b; return v; };

const NOBODY = { crowd: null, traffic: { sim: null, bodies: [] }, signals: { state: () => ({ light: "red", left: 0 }) } };
/** places on the map, metres */
const PLACES = { nowhere: [0, 0], towers: [1648, 1264], houses: [-300, -900], park: [-1600, -250], hill: [-2500, -2280], bars: [-496, -1534], crossing: [813, -2278], cable: [720, 720], quay: [2290, 1590], peaks: [-2690, -2560] } as const;
interface Hour { hours: number; wetness?: number; marine?: number }
const sky = (h: Hour) => ({ hours: h.hours, night: h.hours > 6.2 && h.hours < 19.3 ? 0 : 1, wetness: h.wetness ?? 0, marine: h.marine ?? 0.1 });

/** cars on two lanes that lead past somebody at the kerb: when, which body, how fast (m/s), when and for how long they stand */
interface Ride { at: number; body: number; v: number; stop?: [number, number]; near?: boolean }
const BODIES = [{ group: "car", length: 4.6 }, { group: "van", length: 5.3 }, { group: "bus", length: 12.5 }, { group: "van", length: 7.3 }];
function street(rides: Ride[], cx: number, cz: number) {
  const cars: (Moving & { ride: Ride; gone: boolean })[] = rides.map((r, i) => ({ id: i * 7 + 3, body: r.body, x: cx + (r.near === false ? 8.2 : 4.6), z: cz + (r.near === false ? 260 : -90), hx: 0, hz: r.near === false ? -1 : 1, v: r.v, a: 0, length: BODIES[r.body].length, ride: r, gone: false }));
  const there: typeof cars = [], sim = { cars: there, walkers: [] as { x: number; z: number; vx: number; vz: number }[] };
  return { traffic: { sim, bodies: BODIES }, step(t: number, dt: number) {
    for (const c of cars) {
      if (!c.gone && t >= c.ride.at && !there.includes(c)) there.push(c);
      if (!there.includes(c)) continue;
      const left = (cz - 5 - c.z) * c.hz, s = c.ride.stop, want = s && t < s[1] && t > s[0] ? 0 : c.ride.v;
      const a = want === 0 && left > 0 && c.v > 0 ? -Math.min(4, (c.v * c.v) / (2 * Math.max(0.5, left))) : c.v < want ? 1.6 : 0;
      c.v = Math.max(0, c.v + a * dt); if (want === 0 && left < 0.7) c.v = 0; c.a = a; c.z += c.v * c.hz * dt;
      if (Math.abs(c.z - cz) > 280) { c.gone = true; there.splice(there.indexOf(c), 1); }
    }
  } };
}

/** she stands or walks somewhere at some hour, and traffic goes past */
function outside(place: keyof typeof PLACES, hour: Hour, plan: [number, number][], rides: Ride[] = [], yaw = 0, surface = 2): World {
  const w = walk(plan, () => surface, hour.wetness ?? 0), [cx, cz] = PLACES[place], s = street(rides, cx, cz), step = w.step.bind(w), foot = (w.player as unknown as { walker: { x: number; z: number; feet: { x: number; z: number }[] } }).walker;
  foot.x = cx; foot.z = cz; w.camera.position.x = cx; w.camera.position.z = cz - 3; w.camera.yaw = yaw;
  return Object.assign(w, { env: sky(hour), traffic: s.traffic, signals: { state: () => ({ light: green ? "green" : "red", left: green ? 30 : 0 }) }, step(t: number, dt: number) { step(t, dt); foot.feet.forEach((f) => { f.x = cx; }); green = t % 24 > 12; s.step(t, dt); } });
}
let green = false;

/** somebody in the real city: its traffic, its lights, its walls. `way`: where she walks to, metres a second */
async function there(x: number, z: number, hour: Hour, want: number, way = { x: 0, z: 0 }, yaw = 0): Promise<World> {
  const c = await city(x, z, want), v = Math.hypot(way.x, way.z), w = walk([[0, 0], [4, v]], () => 2), step = w.step.bind(w), feet = (w.player as unknown as { walker: { x: number; z: number; feet: { state: number; x: number; y: number; z: number }[] } }).walker, me = { x, z, vx: 0, vz: 0 };
  c.traffic.sim.walkers.push(me);
  return Object.assign(w, { env: sky(hour), heights: c.heights, traffic: c.traffic, signals: c.signals, step(t: number, dt: number) {
    step(t, dt); c.step(dt, me);
    if (t > 4) { me.x += way.x * dt; me.z += way.z * dt; me.vx = way.x; me.vz = way.z; }
    const y = c.heights.walkAt(me.x, me.z), p = w.camera.position;
    p.x = me.x - 3 * Math.sin(yaw); p.z = me.z - 3 * Math.cos(yaw); p.y = y + 1.7; w.camera.yaw = yaw;
    for (const f of feet.feet) { f.x = me.x; f.z = me.z; f.y = y; }
  } });
}

/** people on foot around somebody who stands there, or walks */
async function among(x: number, z: number, hour: Hour, cars: number, way = { x: 0, z: 0 }, yaw = 0): Promise<World> {
  const spot = await busiest(x, z, hour.hours), w = await there(spot.x, spot.z, hour, cars, way, yaw), folk = await crowd(w.signals as never, w.traffic.sim as never), step = w.step.bind(w);
  return Object.assign(w, { crowd: folk.crowd, told: () => `${folk.people.people.length} people, ${folk.steps()} steps of theirs`, step(t: number, dt: number) { step(t, dt); const p = w.camera.position; folk.step(dt, hour.hours, p, yaw, { x: p.x + 3 * Math.sin(yaw), z: p.z + 3 * Math.cos(yaw), vx: way.x, vz: way.z }); } });
}

type There = "lane" | "line" | "parked";
/** The coupe left standing in the real traffic: in the middle of a lane between crossings, 4 m before a light's line, or beside the lane where one parks. The `nth` such lane from a place on. */
async function leave(x: number, z: number, where: There, nth = 0) {
  const c = await city(x, z, 130), sim = c.traffic.sim, p = { x: 0, z: 0, dx: 0, dz: 0 }, before = where === "line" ? 6.5 : 55;
  const side = (l: (typeof sim.net.lanes)[number]): number => {
    // offsets count to the right of the edge's own line; a lane against it has its right on the other side
    const { edge, dir } = l.lane!, sign = dir < 0 ? -1 : 1, drive = Math.max(...edge.lanes.filter((q) => q.dir === dir && q.kind !== "parking").map((q) => q.offset * sign)), park = edge.lanes.find((q) => q.dir === dir && q.kind === "parking" && q.offset * sign > drive);
    at_(l, l.len / 2, p); let near = 1e9, mine = 0;
    edge.points.slice(1).forEach((b, i) => { const [ax, az] = edge.points[i], ex = b[0] - ax, ez = b[1] - az, L = Math.hypot(ex, ez) || 1, u = Math.max(0, Math.min(1, ((p.x - ax) * ex + (p.z - az) * ez) / L / L)), d = Math.hypot(p.x - ax - ex * u, p.z - az - ez * u); if (d < near) { near = d; mine = (((p.x - ax) * ez - (p.z - az) * ex) / L) * sign; } });
    return park && Math.abs(mine - drive) < 0.6 ? park.offset * sign - mine : 0;
  };
  const far = (l: (typeof sim.net.lanes)[number]): number => { at_(l, l.lane!.stop - before, p); return Math.hypot(p.x - x, p.z - z); };
  const lanes = sim.net.lanes.filter((l) => l.len > before + 45 && l.lane!.busy > 1 && (where !== "line" || l.lane!.ctl === "signal") && far(l) < 400 && (where !== "parked" || side(l) > 1.9)).sort((a, b) => far(a) - far(b)), lane = lanes[nth % lanes.length];
  const aside = where === "parked" ? side(lane) : 0;
  at_(lane, lane.lane!.stop - before, p);
  const own = { id: -1 as const, path: null, x: p.x + p.dz * aside, z: p.z - p.dx * aside, heading: Math.atan2(p.dx, p.dz), length: 4.4, v: 0 }, eye = { x: own.x + 4 * p.dz, z: own.z - 4 * p.dx };
  sim.clear(own.x, own.z, 9); sim.player = own;
  const n = { red: 0, all: 0, behind: 0 };
  return { ...c, own, eye, aside, lane, n, red: () => !!lane.lane!.group && c.signals.state(lane.lane!.group).light !== "green", go(dt: number) {
    c.step(dt, own); n.all++; if (this.red()) n.red++;
    if (sim.cars.some((q) => q.v < 0.3 && Math.hypot(q.x - own.x, q.z - own.z) < 9 && (own.x - q.x) * q.hx + (own.z - q.z) * q.hz > 3)) n.behind++;
  } };
}
async function left_there(x: number, z: number, hour: Hour, where: There, nth = 0): Promise<World> {
  const c = await leave(x, z, where, nth), w = walk([[0, 0]], () => 2), step = w.step.bind(w);
  return Object.assign(w, { env: sky(hour), heights: c.heights, traffic: c.traffic, signals: c.signals, player: null, told: () => `red ${Math.round((100 * c.n.red) / c.n.all)}% of the time, somebody waits near it ${Math.round((100 * c.n.behind) / c.n.all)}%`, step(t: number, dt: number) {
    step(t, dt); c.go(dt); const q = w.camera.position; q.x = c.eye.x; q.z = c.eye.z; q.y = c.heights.walkAt(q.x, q.z) + 1.7;
  } });
}

/** At the pole where a bus is about to halt: somebody waits there, `off` metres to the right of the lane's middle and `back` metres behind the bus's nose. The `nth` bus that comes. */
async function at_stop(x: number, z: number, hour: Hour, want: number, nth = 0, off = 4.6, back = 3): Promise<World> {
  const c = await city(x, z, want), { sim } = c.traffic, p = { x: 0, z: 0, dx: 0, dz: 0 }, met = new Set<string>(), w = walk([[0, 0]], () => 2), step = w.step.bind(w);
  let bus: (typeof sim.cars)[number] | undefined, nose = 0;
  for (let i = 0; i < 60 * 600 && !bus; i++) {
    c.step(1 / 60, { x, z });
    if (i % 12 === 0) bus = sim.cars.find((q) => { const s = q.length > 9 && q.path.lane ? c.halts[q.path.lane.name]?.[q.halt] : undefined, key = `${q.id} ${q.path.lane?.name} ${q.halt}`; if (!s || q.wait || q.v < 4 || s - q.s - q.length / 2 > 60 || s - q.s - q.length / 2 < 35 || Math.hypot(q.x - x, q.z - z) > 260 || met.has(key)) return false; met.add(key); nose = s; return met.size > nth; });
  }
  if (!bus) throw new Error("no bus comes");
  const lane = bus.path, name = lane.lane!.edge.name; at_(lane, nose - back, p);
  const me = { x: p.x + p.dz * off, z: p.z - p.dx * off }, yaw = Math.atan2(-p.dz, p.dx);
  return Object.assign(w, { env: sky(hour), heights: c.heights, traffic: c.traffic, signals: c.signals, player: null, told: () => `at a stop in ${name}`, step(t: number, dt: number) { step(t, dt); c.step(dt, me); const q = w.camera.position; q.x = me.x; q.z = me.z; q.y = c.heights.walkAt(q.x, q.z) + 1.7; w.camera.yaw = yaw; } });
}

interface Script { gas: [number, number][]; brake?: [number, number][]; steer?: [number, number][]; hand?: [number, number][]; on?: [number, number][]; view?: number; wet?: number; surface?: (x: number, z: number) => number; kerb?: (x: number, z: number) => number; solid?: (x: number, z: number) => boolean; speed?: number; place?: keyof typeof PLACES; hour?: Hour }

function drive(s: Script): World {
  const surface = s.surface ?? (() => 1), car = new CarPhysics({ height: () => 0, kerb: s.kerb ?? (() => 0), solid: s.solid ?? (() => false), grip: (x, z) => (surface(x, z) === 4 ? 0.55 : 1) });
  const [cx, cz] = PLACES[s.place ?? "nowhere"];
  car.place(cx, cz, 0);
  if (s.speed) car.u = s.speed;
  const camera = { position: { x: 0, y: 1.9, z: -5.8 }, yaw: 0 }, d = { on: false, view: s.view ?? 0, car, pedals: { gas: 0, brake: 0, steer: 0, hand: true } as Input };
  return {
    camera, drive: d, player: null, ...NOBODY, env: sky({ hours: 14, wetness: s.wet, ...s.hour }), heights: { surfaceAt: surface, walkAt: () => 0 },
    step(t, dt) {
      d.on = at(t, s.on ?? [[0, 0], [0.3, 1]]) > 0;
      d.pedals = { gas: d.on ? at(t, s.gas) : 0, brake: d.on ? at(t, s.brake ?? [[0, 0]]) : 0, steer: d.on ? at(t, s.steer ?? [[0, 0]]) : 0, hand: !d.on || at(t, s.hand ?? [[0, 0]]) > 0 };
      car.step(dt, d.pedals);
      camera.yaw = car.yaw; camera.position.x = car.x - Math.sin(car.yaw) * 5.8; camera.position.z = car.z - Math.cos(car.yaw) * 5.8;
    },
  };
}

/** feet that come down as often as hers do; the real walker needs her body, which these plays don't have */
function walk(plan: [number, number][], surface: (x: number, z: number) => number, wet = 0, porch: [number, number] = [0, 0]): World {
  const feet = [{ state: 0, x: 0, y: 0, z: 0 }, { state: 0, x: 0, y: 0, z: 0 }], w = { feet, speed: 0, x: 0, z: 0 }, camera = { position: { x: 0, y: 1.6, z: -3 }, yaw: 0 };
  let phase = 0;
  return {
    camera, player: { on: true, walker: w as never }, drive: { on: false, view: 0, car: new CarPhysics({ height: () => 0, kerb: () => 0, solid: () => false, grip: () => 1 }), pedals: { gas: 0, brake: 0, steer: 0, hand: true } }, ...NOBODY, env: sky({ hours: 14, wetness: wet }), heights: { surfaceAt: surface, walkAt: () => 0 },
    step(t, dt) {
      w.speed += (at(t, plan) - w.speed) * Math.min(1, dt * 5);
      const v = w.speed; w.z += v * dt; camera.position.z = w.z - 3;
      if (v < 0.15) { feet[0].state = feet[1].state = 0; return; }
      phase = (phase + dt * (v < 2.3 ? 0.55 + 0.28 * v : 1.15 + 0.09 * v)) % 1;                // strides a second
      feet.forEach((f, k) => { const p = (phase + k * 0.5) % 1, was = f.state; f.state = p > 0.62 ? 1 : 0; if (was && !f.state) { f.x = k ? 0.09 : -0.09; f.z = w.z + 0.3; f.y = t > porch[0] && t < porch[1] ? 0.5 : 0; } });
    },
  };
}

const kerbs = (x: number, z: number) => (z > 60 && z < 66 ? 0.14 : 0) + 0 * x;
export const PLAYS: Record<string, Play> = {
  // idle, away through three gears, off the pedal, braking, standing, off
  drive: { secs: 34, make: () => drive({ gas: [[0, 0], [6, 1], [13.2, 0], [17, 0.6], [20, 0]], brake: [[0, 0], [22, 0.7], [27.2, 0]], on: [[0, 0], [0.3, 1], [30, 0]] }) },
  // through town: short presses as a player on a keyboard makes them
  // in, out and in again
  twice: { secs: 16, make: () => drive({ gas: [[0, 0], [4.4, 1], [5.2, 0], [12, 1], [12.6, 0]], brake: [[0, 0]], on: [[0, 0], [1.2, 1], [6, 0], [9.5, 1]] }) },
  town: { secs: 40, make: () => drive({ gas: [[0, 0], [4, 1], [5.4, 0], [6.6, 1], [7.3, 0], [9, 1], [9.5, 0], [11, 1], [11.6, 0], [18, 1], [19.2, 0], [21, 1], [21.4, 0], [30, 1], [32.5, 0]], brake: [[0, 0], [14, 1], [16.6, 0], [25, 1], [27.5, 0], [35, 1], [38, 0]], steer: [[0, 0], [12.5, 0.6], [13.6, 0], [22, -0.8], [23.4, 0]] }) },
  bonnet: { secs: 24, make: () => drive({ view: 2, gas: [[0, 0], [3.4, 1], [14, 0]], brake: [[0, 0], [17, 0.8], [22, 0]] }) },
  wet: { secs: 20, make: () => drive({ wet: 0.9, gas: [[0, 0], [3.4, 1], [8, 0], [9, 1], [12, 0]], brake: [[0, 0], [14, 0.8], [18, 0]] }) },
  // hand brake turn, bend at the limit, kerbs, grass, a wall
  wild: { secs: 30, make: () => drive({ gas: [[0, 0], [3.2, 1], [8.2, 0], [10.2, 1], [15, 1], [18, 0], [20, 1], [25, 0]], steer: [[0, 0], [8.2, 1], [9.6, 0], [12, 0.7], [14, -0.7], [15.2, 0]], hand: [[0, 0], [8.4, 1], [9.4, 0]], brake: [[0, 0], [26, 1]], kerb: kerbs, surface: (_x, z) => (z > 190 && z < 230 ? 4 : 1), solid: (x) => x > 300 || x < -300 }) },
  crash: { secs: 12, make: () => drive({ gas: [[0, 0], [2.6, 1], [5.6, 0], [8, 1], [8.6, 0]], solid: (_x, z) => z > 34, surface: () => 1 }) },
  walk: { secs: 36, make: () => walk([[0, 0], [1, 1.45], [9, 3.1], [15, 4.5], [20, 1.45], [35, 0]], (_x, z) => (z > 68 ? (z > 80 ? 5 : 4) : z > 58 ? 1 : 2), 0, [30, 34]) },
  // the city
  pass: { secs: 62, make: () => outside("houses", { hours: 14 }, [[0, 0]], [{ at: 0, body: 0, v: 13.5 }, { at: 9, body: 0, v: 12, near: false }, { at: 24, body: 2, v: 10, stop: [29, 38] }, { at: 44, body: 1, v: 15 }, { at: 46, body: 0, v: 9, near: false }], 1.57) },
  // somebody stands before a car and doesn't move on
  way: { secs: 40, make: () => { const w = outside("houses", { hours: 15 }, [[0, 0]], [{ at: 0, body: 0, v: 12, stop: [2, 34] }]), s = w.traffic.sim as unknown as { walkers: object[] }, [x, z] = PLACES.houses; s.walkers.push({ x: x + 4.7, z: z - 1.4, vx: 0, vz: 0 }); return w; } },
  pass_wet: { secs: 24, make: () => outside("houses", { hours: 21, wetness: 0.9 }, [[0, 0]], [{ at: 0, body: 0, v: 13.5 }, { at: 8, body: 3, v: 11 }], 1.57) },
  towers: { secs: 60, make: () => outside("towers", { hours: 16 }, [[0, 0], [4, 1.45], [40, 0]], Array.from({ length: 22 }, (_, i) => ({ at: i * 3.1 - 8, body: [0, 0, 1, 0, 2, 0, 0, 3][i % 8], v: 9 + (i % 5) * 1.3, near: i % 2 === 0, stop: i % 6 === 2 ? [20, 34] as [number, number] : undefined }))) },
  park: { secs: 60, make: () => outside("park", { hours: 8 }, [[0, 0], [10, 1.4], [36, 0]], [], 0, 4) },
  hill: { secs: 60, make: () => outside("hill", { hours: 21, marine: 0.75 }, [[0, 0]]) },
  bars: { secs: 40, make: () => outside("bars", { hours: 22 }, [[0, 0], [5, 1.4], [30, 0]], [{ at: 2, body: 0, v: 9 }, { at: 16, body: 0, v: 8, near: false }]) },
  crossing: { secs: 40, make: () => outside("crossing", { hours: 13 }, [[0, 0]], [{ at: 3, body: 0, v: 9 }]) },
  cable: { secs: 60, make: () => outside("cable", { hours: 12 }, [[0, 0]], [{ at: 5, body: 0, v: 8 }]) },
  quay: { secs: 50, make: () => outside("quay", { hours: 10 }, [[0, 0], [20, 1.4]]) },
  night: { secs: 60, make: () => outside("houses", { hours: 3 }, [[0, 0], [20, 1.4], [44, 0]]) },
  // the real traffic at real places: Van Ness and Market, a street of houses, Union Square in the evening
  corner: { secs: 60, make: () => there(-262, -338, { hours: 16 }, 150) },
  quiet_street: { secs: 60, make: () => there(-1440, -300, { hours: 10 }, 110, { x: 1.35, z: 0.2 }, 1.42) },
  square: { secs: 60, make: () => there(745, 1000, { hours: 20.5, marine: 0.6 }, 100, { x: 0, z: 1.35 }) },
  // the new west: the lookout on Twin Peaks and by night, the foot of Sutro Tower and the way up to it, the edge of Glen Canyon, mouths of tunnels
  twin_peaks: { secs: 60, make: () => there(-2690, -2560, { hours: 15, marine: 0.35 }, 60) },
  twin_night: { secs: 60, make: () => there(-2690, -2560, { hours: 22, marine: 0.7 }, 40) },
  sutro: { secs: 60, make: () => there(-3180, -2540, { hours: 16.5, marine: 0.4 }, 30) },
  glen: { secs: 60, make: () => there(-2330, -3300, { hours: 9 }, 60) },
  tunnel_cars: { secs: 40, make: () => there(-2790, 462, { hours: 13 }, 90) },
  tunnel_rails: { secs: 40, make: () => there(-1632, -1020, { hours: 13 }, 60) },
  // people going by: Powell and Market at five, a street of houses in the morning, she walks along with them, and the same on a wet evening
  people: { secs: 60, make: () => among(700, 690, { hours: 17.4 }, 90) },
  people_quiet: { secs: 60, make: () => among(-1440, -300, { hours: 18 }, 50, { x: 1.35, z: 0.2 }, 1.42) },
  people_walk: { secs: 60, make: () => among(720, 830, { hours: 12.6 }, 80, { x: 0.2, z: 1.35 }) },
  people_wet: { secs: 40, make: () => among(700, 690, { hours: 18.5, wetness: 0.9 }, 60) },
  // the coupe left in a lane between two crossings; at a line while the light goes red and green; where one parks
  left_lane: { secs: 90, make: () => left_there(-262, -338, { hours: 16 }, "lane", 1) },
  left_line: { secs: 90, make: () => left_there(-262, -338, { hours: 16 }, "line", 1) },
  left_parked: { secs: 90, make: () => left_there(-262, -338, { hours: 16 }, "parked", 1) },
  // a bus halts right in front of somebody who waits for it; one with wires over the street; one across a wide street
  bus: { secs: 48, make: () => at_stop(745, 1000, { hours: 16 }, 110, 0) },
  bus_wires: { secs: 40, make: () => at_stop(-262, -338, { hours: 11 }, 110, 1) },
  bus_far: { secs: 40, make: () => at_stop(-262, -338, { hours: 13 }, 110, 0, 19, 6) },
  // the same steps between towers, between houses, in a park: what the walls add
  room_towers: { secs: 14, make: () => outside("towers", { hours: 3 }, [[0, 0], [2, 1.45], [9, 0]]) },
  room_houses: { secs: 14, make: () => outside("houses", { hours: 3 }, [[0, 0], [2, 1.45], [9, 0]]) },
  room_park: { secs: 14, make: () => outside("park", { hours: 3 }, [[0, 0], [2, 1.45], [9, 0]]) },
  drive_towers: { secs: 34, make: () => drive({ place: "towers", hour: { hours: 17 }, gas: [[0, 0], [6, 1], [8.2, 0], [10, 0.6], [13, 0], [18, 1], [20.4, 0]], brake: [[0, 0], [14, 0.7], [17, 0], [24, 0.6], [28, 0]] }) },
  // everything at once: how much lies unpacked where most is heard, in the coupe, sliding, and after getting out
  drive_peaks: { secs: 50, make: () => drive({ place: "peaks", hour: { hours: 15, marine: 0.35 }, gas: [[0, 0], [3, 1], [9, 0], [12, 0.8], [18, 0], [24, 1], [28, 0]], brake: [[0, 0], [9.5, 0.8], [11, 0], [29, 0.7], [33, 0]], steer: [[0, 0], [13, 0.8], [17, 0], [25, -0.7], [28, 0]], hand: [[0, 0], [15, 1], [16.5, 0]], on: [[0, 0], [0.3, 1], [38, 0]] }) },
  walk_wet: { secs: 14, make: () => walk([[0, 0], [0.5, 1.45], [7, 4.5], [13, 0]], () => 2, 0.9) },
};

declare global { interface Window { hoots: (dir: string, where: There, many: number, secs: number) => Promise<string[]>; render: (name: string, dir: string) => Promise<{ secs: number; left: string; right: string; note: string }>; plays: string[]; live: (name: string) => Promise<Sound>; buses: (dir: string, secs: number) => Promise<string[]> } }

const text = (x: Float32Array): string => { const b = new Uint8Array(x.buffer, x.byteOffset, x.byteLength); let s = ""; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return btoa(s); };
window.plays = Object.keys(PLAYS);
window.render = async (name, dir) => {
  const play = PLAYS[name], ctx = new OfflineAudioContext(2, Math.round(play.secs * 48000), 48000), world = await play.make(), mix = new Mix(ctx, world, dice(7));
  await mix.load(dir);
  const n = Math.floor(play.secs * FPS), spent: number[] = [], log: string[] = [];
  const bank = (mix as unknown as { bank: Bank }).bank;
  let gear = 0, last = "", voices = 0, held = 0;
  for (let k = 0; k < n; k++) void ctx.suspend(k / FPS).then(() => {
    world.step(k / FPS, 1 / FPS);
    const a = performance.now();
    mix.frame(1 / FPS);
    spent.push(performance.now() - a);
    const g = mix.gear ?? 0, m = mix as unknown as { town: { last: string } | null; cars: { count: number } | null }, now = m.town?.last ?? "", hoot = (m.cars as { last?: string } | null)?.last;
    if (hoot) { log.push(`${(k / FPS).toFixed(1)}s ${hoot}`); (m.cars as { last?: string }).last = ""; }
    if (now && now !== last) { last = now; log.push(`${(k / FPS).toFixed(1)}s ${now}`); m.town!.last = ""; } else if (!now) last = "";
    voices = Math.max(voices, m.cars?.count ?? 0);
    held = Math.max(held, bank.unpacked);
    if (g !== gear) { log.push(`${(k / FPS).toFixed(2)}s ${gear}>${g} at ${(world.drive.car.speed * 3.6).toFixed(0)} km/h`); gear = g; }
    // here an hour of sound takes seconds: what wakes up has to be there in the next frame, as it is in the game
    void bank.quiet().then(() => { void ctx.resume(); });
  });
  const b = await ctx.startRendering();
  const most_at = spent.indexOf(Math.max(...spent)) / FPS, mean = spent.reduce((x, y) => x + y, 0) / spent.length, most = Math.max(...spent);
  return { secs: play.secs, left: text(b.getChannelData(0)), right: text(b.getChannelData(1)), note: `script ${mean.toFixed(4)} ms a frame, worst ${most.toFixed(2)} at ${most_at.toFixed(2)} s, cars heard at once ${voices}, ${held.toFixed(0)} MB unpacked at most; ${world.told ? world.told() + "; " : ""}${log.join(", ")}` };
};
/** only the rule for the horn, without sound: the coupe left at many places for some minutes; how often somebody hoots, when first, and whether the light was red then */
window.hoots = async (dir, where, many, secs) => {
  const ctx = new OfflineAudioContext(2, 48000, 48000), bank = new Bank(), out: string[] = [];
  await bank.load(ctx, dir + PACKS.cars);
  for (let k = 0; k < many; k++) {
    const c = await leave(...([[-262, -338], [745, 1000], [-1440, -300], [-496, -1534], [1200, 700]] as const)[k % 5], where, k), cars = new Cars(new Desk(ctx), bank, (x, z) => c.heights.surfaceAt(x, z), () => 0, c.signals, dice(k + 1)), ear = { x: c.eye.x, z: c.eye.z, yaw: 0, up: 0, vx: 0, vz: 0 }, told: string[] = [], dt = 1 / 18;
    for (let t = 0; t < secs; t += dt) { c.go(dt); cars.scan(c.traffic, ear, 0); cars.tick(dt, c.traffic, ear, 0, 1); if (cars.last) { if (cars.last.includes("coupe")) told.push(`${t.toFixed(0)} s${c.red() ? " RED" : ""}`); cars.last = ""; } }
    out.push(`${where} ${k} (${c.lane.lane!.edge.name}${c.aside ? `, ${c.aside.toFixed(1)} m aside` : ""}): waited for ${Math.round((100 * c.n.behind) / c.n.all)}%, red ${Math.round((100 * c.n.red) / c.n.all)}%; ${told.join(", ") || "nobody hooted"}`);
  }
  return out;
};
/** only the buses at their stops, without sound: what is heard of them at busy places in some minutes, and how many at a time */
window.buses = async (dir, secs) => {
  const ctx = new OfflineAudioContext(2, 48000, 48000), bank = new Bank(), out: string[] = [];
  await bank.load(ctx, dir + PACKS.cars);
  for (const [x0, z0] of [[700, 690], [-496, -1534]] as const) {
    // the stop near there with most stops around it
    const net = (await city(x0, z0, 1)), all = net.traffic.sim.net.lanes.filter((l) => net.halts[l.lane!.name] && l.lane!.busy > 1).flatMap((l) => net.halts[l.lane!.name].map((s) => { const p = { x: 0, z: 0, dx: 0, dz: 0 }; at_(l, s, p); return { name: l.lane!.edge.name, x: p.x + 4.5 * p.dz, z: p.z - 4.5 * p.dx }; })).filter((p) => Math.hypot(p.x - x0, p.z - z0) < 350);
    const many = (p: { x: number; z: number }) => all.filter((q) => Math.hypot(q.x - p.x, q.z - p.z) < 42).length, { x, z, name } = all.sort((a, b) => many(b) - many(a))[0], c = await city(x, z, 130), cars = new Cars(new Desk(ctx), bank, (x, z) => c.heights.surfaceAt(x, z), () => 0, c.signals as never, dice(7)), voices = (cars as unknown as { voices: { car: Moving | null; until: number; far: number }[]; clock: number }), ear = { x, z, yaw: 0, up: 0, vx: 0, vz: 0 }, n: Record<string, number> = {}, dt = 1 / 18;
    let most = 0, near = 0, stands = 0;
    for (let t = 0; t < secs; t += dt) {
      c.step(dt, ear); cars.scan(c.traffic, ear, 0); cars.tick(dt, c.traffic, ear, 0, 1);
      if (cars.last) { n[cars.last] = (n[cars.last] ?? 0) + 1; cars.last = ""; }
      most = Math.max(most, voices.voices.filter((v) => v.car && v.until > voices.clock).length); near = Math.max(near, c.traffic.sim.cars.filter((q) => q.wait && Math.hypot(q.x - x, q.z - z) < 42).length);
      if (c.traffic.sim.cars.some((q) => q.wait && Math.hypot(q.x - x, q.z - z) < 42)) stands += dt;
    }
    out.push(`${name}, ${x.toFixed(0)} ${z.toFixed(0)}, ${many({ x, z })} stops: ${Object.entries(n).map(([k, v]) => `${v} x ${k}`).join(", ") || "nothing"}; a bus stands within 42 m for ${stands.toFixed(0)} of ${secs} s, ${near} at a time, ${most} heard at a time`);
  }
  // four buses that halt at the same moment, and one that already stands there when she comes
  const four: Moving[] = [0, 1, 2, 3, 4].map((i) => ({ id: i, body: 2, x: 8 + i * 3, z: 4, hx: 0, hz: 1, v: 0, a: 0, length: 12.5, wait: i < 4 ? 0 : 20 })), cars = new Cars(new Desk(ctx), bank, () => 2, () => 0, null, dice(1)), ear = { x: 0, z: 0, yaw: 0, up: 0, vx: 0, vz: 0 }, told: string[] = [];
  for (let t = 0; t < 30; t += 1 / 18) { for (const c of four) { if (c.id < 4 && t >= 2 && t < 2 + 1 / 18) c.wait = 9; c.wait = Math.max(0, c.wait! - 1 / 18); } cars.scan({ sim: { cars: four, walkers: [] }, bodies: [] }, ear, 0); const v = (cars as unknown as { voices: { car: Moving | null; doors: number }[] }).voices, was = v.map((q) => q.doors); cars.tick(1 / 18, { sim: { cars: four, walkers: [] }, bodies: [] }, ear, 0, 1); v.forEach((q, i) => { if (q.doors !== was[i]) told.push(`${t.toFixed(1)} s bus ${q.car!.id} ${was[i]}>${q.doors}${(q as unknown as { until: number }).until > t + 0.7 ? " heard" : ""}`); }); }
  out.push(`five at once: ${told.join(", ")}`);
  return out;
};
/** a play in real time with everything the game has: first click, M, silence while hidden (live.mjs) */
window.live = async (name) => {
  const world = await PLAYS[name].make(), sound = new Sound(world);
  let t = 0, last = performance.now();
  const go = () => { const now = performance.now(), dt = Math.min(0.1, (now - last) / 1000); last = now; t += dt; world.step(t, dt); sound.frame(dt, t > 0.5 && !(window as { unseen?: boolean }).unseen); requestAnimationFrame(go); };
  requestAnimationFrame(go);
  return sound;
};
