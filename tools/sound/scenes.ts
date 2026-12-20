/** Little plays for the ear: the game's own sound code and the real car physics in an invented street, rendered as fast as the machine can. Run by render.mjs. */
import { CarPhysics, type Input } from "../../src/game/carPhysics";
import { Mix, type Scenery } from "../../src/sound/sound";

type World = Scenery & { step(t: number, dt: number): void };
interface Play { secs: number; make(): World }

const FPS = 60;
/** the same numbers in every run */
function dice(seed: number): () => number { let s = seed; return () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const at = (t: number, plan: [number, number][]): number => { let v = plan[0][1]; for (const [a, b] of plan) if (t >= a) v = b; return v; };

interface Script { gas: [number, number][]; brake?: [number, number][]; steer?: [number, number][]; hand?: [number, number][]; on?: [number, number][]; view?: number; wet?: number; surface?: (x: number, z: number) => number; kerb?: (x: number, z: number) => number; solid?: (x: number, z: number) => boolean; speed?: number }

function drive(s: Script): World {
  const surface = s.surface ?? (() => 1), car = new CarPhysics({ height: () => 0, kerb: s.kerb ?? (() => 0), solid: s.solid ?? (() => false), grip: (x, z) => (surface(x, z) === 4 ? 0.55 : 1) });
  car.place(0, 0, 0);
  if (s.speed) car.u = s.speed;
  const camera = { position: { x: 0, y: 1.9, z: -5.8 }, yaw: 0 }, d = { on: false, view: s.view ?? 0, car, pedals: { gas: 0, brake: 0, steer: 0, hand: true } as Input };
  return {
    camera, drive: d, player: null, env: { wetness: s.wet ?? 0 }, heights: { surfaceAt: surface, walkAt: () => 0 },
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
    camera, player: { on: true, walker: w as never }, drive: { on: false, view: 0, car: new CarPhysics({ height: () => 0, kerb: () => 0, solid: () => false, grip: () => 1 }), pedals: { gas: 0, brake: 0, steer: 0, hand: true } }, env: { wetness: wet }, heights: { surfaceAt: surface, walkAt: () => 0 },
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
  town: { secs: 40, make: () => drive({ gas: [[0, 0], [4, 1], [5.4, 0], [6.6, 1], [7.3, 0], [9, 1], [9.5, 0], [11, 1], [11.6, 0], [18, 1], [19.2, 0], [21, 1], [21.4, 0], [30, 1], [32.5, 0]], brake: [[0, 0], [14, 1], [16.6, 0], [25, 1], [27.5, 0], [35, 1], [38, 0]], steer: [[0, 0], [12.5, 0.6], [13.6, 0], [22, -0.8], [23.4, 0]] }) },
  bonnet: { secs: 24, make: () => drive({ view: 2, gas: [[0, 0], [3.4, 1], [14, 0]], brake: [[0, 0], [17, 0.8], [22, 0]] }) },
  wet: { secs: 20, make: () => drive({ wet: 0.9, gas: [[0, 0], [3.4, 1], [8, 0], [9, 1], [12, 0]], brake: [[0, 0], [14, 0.8], [18, 0]] }) },
  // hand brake turn, bend at the limit, kerbs, grass, a wall
  wild: { secs: 30, make: () => drive({ gas: [[0, 0], [3.2, 1], [8.2, 0], [10.2, 1], [15, 1], [18, 0], [20, 1], [25, 0]], steer: [[0, 0], [8.2, 1], [9.6, 0], [12, 0.7], [14, -0.7], [15.2, 0]], hand: [[0, 0], [8.4, 1], [9.4, 0]], brake: [[0, 0], [26, 1]], kerb: kerbs, surface: (_x, z) => (z > 190 && z < 230 ? 4 : 1), solid: (x) => x > 300 || x < -300 }) },
  crash: { secs: 12, make: () => drive({ gas: [[0, 0], [2.6, 1], [5.6, 0], [8, 1], [8.6, 0]], solid: (_x, z) => z > 34, surface: () => 1 }) },
  walk: { secs: 36, make: () => walk([[0, 0], [1, 1.45], [9, 3.1], [15, 4.5], [20, 1.45], [35, 0]], (_x, z) => (z > 68 ? (z > 80 ? 5 : 4) : z > 58 ? 1 : 2), 0, [30, 34]) },
  walk_wet: { secs: 14, make: () => walk([[0, 0], [0.5, 1.45], [7, 4.5], [13, 0]], () => 2, 0.9) },
};

declare global { interface Window { render: (name: string, dir: string) => Promise<{ secs: number; left: string; right: string; note: string }>; plays: string[] } }

const text = (x: Float32Array): string => { const b = new Uint8Array(x.buffer, x.byteOffset, x.byteLength); let s = ""; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return btoa(s); };
window.plays = Object.keys(PLAYS);
window.render = async (name, dir) => {
  const play = PLAYS[name], ctx = new OfflineAudioContext(2, Math.round(play.secs * 48000), 48000), world = play.make(), mix = new Mix(ctx, world, dice(7));
  await mix.load(dir);
  const n = Math.floor(play.secs * FPS), spent: number[] = [], log: string[] = [];
  let gear = 0;
  for (let k = 0; k < n; k++) void ctx.suspend(k / FPS).then(() => {
    world.step(k / FPS, 1 / FPS);
    const a = performance.now();
    mix.frame(1 / FPS);
    spent.push(performance.now() - a);
    const g = mix.gear ?? 0;
    if (g !== gear) { log.push(`${(k / FPS).toFixed(2)}s ${gear}>${g} at ${(world.drive.car.speed * 3.6).toFixed(0)} km/h`); gear = g; }
    void ctx.resume();
  });
  const b = await ctx.startRendering();
  const mean = spent.reduce((x, y) => x + y, 0) / spent.length, most = Math.max(...spent);
  return { secs: play.secs, left: text(b.getChannelData(0)), right: text(b.getChannelData(1)), note: `script ${mean.toFixed(4)} ms a frame, worst ${most.toFixed(2)}; gears ${log.join(", ")}` };
};
