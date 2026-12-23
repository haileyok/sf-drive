/**
 * The traffic's cyclists as moves/walkers.ts sets riders on them (Riders, road.riders), in node, before believing it:
 *   node --experimental-transform-types engine/tools/riders_test.ts [--part <dir>] [--riders 30] [--secs 60] [--fps 60]
 * Cyclists ride round the eye (some come and go), each on a bicycle of a size between 0.92 and 1.08; prints who rides how often, how tall they are
 * against the heights their look is shown at, whether a cyclist keeps its figure (and its rider) from frame to frame, whether any two share a figure,
 * how the pedals go round against the way ridden, numbers not finite, and the time a frame takes.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { homedir } from "node:os";
import { ridersOf, Riders, type Data, type Pose, type Put } from "../src/moves/walkers.ts";
import { road, MOST_RIDERS } from "../src/road.ts";

const args = process.argv.slice(2), opt = (k: string, d: string) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args[i + 1]; };
const dir = opt("part", join(homedir(), "scratch-ref/sf-drive/work/people/j3/parts/walkers")), N = Math.min(MOST_RIDERS, Number(opt("riders", "30"))), secs = Number(opt("secs", "60")), fps = Number(opt("fps", "60"));
const data = JSON.parse(readFileSync(join(dir, "moves.json"), "utf8")) as Data, looks = ridersOf(data), bike = data.bike;
console.log(`${looks.length} riders: ${looks.map((l) => `${l.name} (bicycle ${l.bike.toFixed(3)}, ${l.frames} frames${l.helmet ? ", helmet" : ""})`).join(", ")}`);
console.log(`bicycle: ${JSON.stringify(bike)}`);
if (!looks.length || !bike) { console.log("nobody rides"); process.exit(1); }
const riders = new Riders(looks, bike.metres), eye: [number, number, number] = [0, 1.7, 0], m = new Float64Array(12), pose: Pose = { clip: [0, 0, 0], at: [0, 0, 0], share: [1, 0, 0], lean: [0, 0], look: [0, 0], ground: [0, 0, 0, 0] };
// each cyclist: a circle round the eye (radius 6 .. 60 m), a speed (3 .. 7 m/s), a size; every 10 s a quarter of them go and others come (new ids)
const R = Array.from({ length: N }, (_, i) => ({ id: i + 1, r: 6 + (i * 37) % 55, a: i * 2.4, v: 3 + (i * 13) % 5, size: 0.92 + ((i * 7) % 17) / 100, ridden: 0 }));
let nextId = N + 1, nan = 0, puts = 0, shared = 0, moved = 0, changed = 0, outside = 0, phaseOff = 0, helmets = 0, frames = 0, slotMin = 1e9, slotMax = -1;
const slotOf = new Map<number, number>(), whoOf = new Map<number, string>(), byLook = new Map<string, number>(), seen = new Set<number>();
let cur = 0;
const put = Object.assign((() => {}) as unknown as Put, {
  figure(slot: number, person: string, a: ArrayLike<number>, tint: number, p: Pose, head?: string) {
    puts++; for (let i = 0; i < 12; i++) if (!Number.isFinite(a[i])) nan++;
    const r = road.riders.list[cur];                                                      // the order is the Riders' own: find by place
    let k = -1; for (let i = 0; i < road.riders.n; i++) { const q = road.riders.list[i]; if (Math.abs(q.x - a[3]) < 1e-9 && Math.abs(q.z - a[11]) < 1e-9) { k = i; break; } }
    if (k < 0) { nan++; return; }
    const q = road.riders.list[k]; void r;
    if (seen.has(slot)) shared++; seen.add(slot); slotMin = Math.min(slotMin, slot); slotMax = Math.max(slotMax, slot);
    const was = slotOf.get(q.id); if (was !== undefined && was !== slot) moved++; slotOf.set(q.id, slot);
    const w = whoOf.get(q.id); if (w !== undefined && w !== person) changed++; whoOf.set(q.id, person);
    byLook.set(person, (byLook.get(person) ?? 0) + 1); if (head) helmets++;
    const l = looks.find((x) => x.name === person)!, s = Math.hypot(a[0], a[4], a[8]), tall = s * l.height;
    if (tall < l.tall[0] - 0.02 || tall > l.tall[1] + 0.02) outside++;
    const want = ((q.ridden / (bike.metres * q.size)) % 1) * l.frames; if (Math.abs(p.at[0] - want) > 1e-6 && Math.abs(Math.abs(p.at[0] - want) - l.frames) > 1e-6) phaseOff++;
    if (Math.abs(s - q.size / l.bike) > 1e-9) nan++;
  },
}) as Put;
const times: number[] = [], dt = 1 / fps;
for (let f = 0; f < secs * fps; f++) {
  const t = f * dt;
  if (f && f % (10 * fps) === 0) for (let i = 0; i < N; i += 4) { R[i].id = nextId++; R[i].ridden = 0; }
  road.riders.n = N;
  R.forEach((c, i) => {
    c.a += (c.v / c.r) * dt; c.ridden += c.v * dt;
    const o = road.riders.list[i]; o.id = c.id; o.x = Math.sin(c.a) * c.r; o.z = Math.cos(c.a) * c.r; o.y = 0; o.hx = Math.cos(c.a); o.hz = -Math.sin(c.a); o.lean = Math.atan(c.v * c.v / (9.81 * c.r)); o.ridden = c.ridden; o.size = c.size;
  });
  seen.clear(); const t0 = performance.now(); riders.draw(put, eye, m, pose); times.push(performance.now() - t0); frames++; void t;
}
times.sort((a, b) => a - b);
console.log(`${frames} frames, ${puts} riders put (${(puts / frames).toFixed(1)} a frame of ${N}), figures ${slotMin}..${slotMax}, ${nan} numbers not finite or wrong`);
console.log(`two in one figure ${shared} times; a cyclist's figure changed ${moved} times, its rider ${changed} times; taller or shorter than their look is shown ${outside} times; pedals off the way ridden ${phaseOff} times`);
console.log(`in a helmet ${(100 * helmets / puts).toFixed(0)}%; by look: ${[...byLook].map(([k, v]) => `${k} ${(100 * v / puts).toFixed(0)}%`).join(", ")}`);
console.log(`a frame: median ${times[times.length >> 1].toFixed(4)} ms, 99% ${times[Math.floor(times.length * 0.99)].toFixed(4)} ms, most ${times[times.length - 1].toFixed(3)} ms`);
