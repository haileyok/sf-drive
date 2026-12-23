/**
 * The crowd in node, as the page runs it (moves/walkers.ts, crowd/sim.ts), before believing it:
 *   node --experimental-transform-types --expose-gc engine/tools/crowd_test.ts [--part <dir>] [--walks <walks.bin>] [--at x,z] [--hour 13] [--secs 120] [--fps 60] [--most 140]
 *        [--frame out.json --frame-at <secs>] [--track out.json] [--traffic <moves_traffic.json>]
 * Prints how many are out and wanted, what they did (crossings, on red, bumps, ways shut), how close any two come, whether anybody stands in the air or in the ground (against
 * the net's own heights), the time a frame takes (step and draw, with a put that only counts), and the heap before and after a stretch of frames (it should not grow).
 * --frame: the figures of one frame as put.figure gets them ({ eye, figures: [{ person, m, clip, at, share, lean, look, tint }] }) for tools/crowd_shot.mjs; --track: everybody's
 * place every half second, and the lines, for a plan from above. --traffic: the cars of part traffic (moves/traffic.ts) drive too, she stands at the eye (so that road.ts
 * has the cars near her, as when one plays), the crowd's people on the road go to the cars (onRoad); how often a car's outline comes over somebody on the road, and how fast.
 */
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join } from "node:path";
import { homedir } from "node:os";
import { Net, SIDEWALK } from "../src/crowd/net.ts";
import { Crowd } from "../src/crowd/sim.ts";
import { looksOf, draw, onRoad, Seen, type Data, type Pose, type Put } from "../src/moves/walkers.ts";
import { road } from "../src/road.ts";

const args = process.argv.slice(2), opt = (k: string, d: string) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args[i + 1]; };
const dir = opt("part", join(homedir(), "scratch-ref/sf-drive/work/walkers/parts/walkers")), walks = opt("walks", join(homedir(), "scratch-ref/sf-drive/work/walkers/stage/walks.bin"));
const [ax, az] = opt("at", "0,0").split(",").map(Number), hour = Number(opt("hour", "13")), secs = Number(opt("secs", "120")), fps = Number(opt("fps", "60")), most = Number(opt("most", "140"));
const frameOut = opt("frame", ""), frameAt = Number(opt("frame-at", "60")), trackOut = opt("track", ""), trafficFile = opt("traffic", "");

const data = JSON.parse(readFileSync(join(dir, "moves.json"), "utf8")) as Data, looks = looksOf(data);
const b = readFileSync(walks), net = new Net(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
console.log(`${looks.length} people (${looks.map((l) => `${l.name}:${l.sets}`).join(" ")}); net: ${net.count} edges, ${net.stops.length} stops, lights' clock from ${net.start}`);
const crowd = new Crowd(net, looks, most), seen = new Seen();
// the eye: on the pavement nearest to --at, 1.7 m up, looking along it
let best = 1e9, ex = ax, ez = az, ey = 0;
const o = { x: 0, y: 0, z: 0, dx: 0, dz: 0, lo: 0, hi: 0, tilt: 0 };
for (let e = 0; e < net.count; e++) if (net.kind[e] === SIDEWALK) { const s = net.nearest(e, ax, az, 0, 1e9); net.spot(e, s, o); const d = (o.x - ax) ** 2 + (o.z - az) ** 2; if (d < best) { best = d; ex = o.x; ez = o.z; ey = o.y + 1.7; road.view.dx = o.dx; road.view.dz = o.dz; } }
const eye: [number, number, number] = [ex, ey, ez];
console.log(`eye at ${ex.toFixed(1)}, ${ey.toFixed(1)}, ${ez.toFixed(1)} looking ${road.view.dx.toFixed(2)}, ${road.view.dz.toFixed(2)}`);

// part traffic over the whole map: its lanes come in files of their own by tile (moves_traffic.<i>_<j>.json beside it, maybe gzipped); those within 700 m of the eye
const tileOf = (key: string) => { const f = `${trafficFile.replace(/\.json$/, "")}.${key}.json`; return existsSync(f) ? JSON.parse(readFileSync(f, "utf8")) : existsSync(`${f}.gz`) ? JSON.parse(gunzipSync(readFileSync(`${f}.gz`)).toString()) : null; };
const trafficMod = trafficFile ? await import("../src/moves/traffic.ts") : null;
const traffic = trafficMod ? trafficMod.default(trafficMod.inlineNear(JSON.parse(readFileSync(trafficFile, "utf8")), tileOf, [[ex, ez]]), () => hour) : null;
if (traffic) { road.her.on = true; road.her.x = ex; road.her.z = ez; }
const noPut = Object.assign((() => {}) as unknown as Put, { figure() {} }) as Put;
let hits = 0, hitFast = 0, near = 0;
let puts = 0, nan = 0;
const figs: unknown[] = [];
let keep = false;
const put = Object.assign(((() => {}) as unknown as Put), {
  figure(slot: number, person: string, m: ArrayLike<number>, tint: number, p: Pose) {
    puts++; for (let i = 0; i < 12; i++) if (!Number.isFinite(m[i])) nan++;
    if (keep) figs.push({ slot, person, m: Array.from(m), clip: [...p.clip], at: [...p.at], share: [...p.share], lean: [...p.lean], look: [...p.look], tint });
  },
}) as Put;
const order = new Int32Array(140), m = new Float64Array(12), pose: Pose = { clip: [0, 0, 0], at: [0, 0, 0], share: [1, 0, 0], lean: [0, 0], look: [0, 0] };
const dt = 1 / fps, N = Math.round(secs * fps), times: number[] = [], track: number[][] = [];
let first = true, heap0 = 0, closest = 1e9, air = 0, under = 0, samples = 0, crossingRed = 0, tight = 0;
const counts: number[] = [];
for (let f = 0; f < N; f++) {
  const t = f * dt, w = seen.fill(net, t, hour, eye);
  if (f === Math.round(N / 2)) { (globalThis as { gc?: () => void }).gc?.(); heap0 = process.memoryUsage().heapUsed; }
  keep = !!frameOut && f === Math.round(frameAt * fps);
  const t0 = performance.now();
  crowd.step(dt, w, first); first = false;
  onRoad(crowd);
  draw(crowd, eye, put, order, m, pose);
  times.push(performance.now() - t0);
  if (traffic) {
    traffic.step(t, dt, eye, noPut);
    // a car's outline over somebody of the crowd on the road
    for (let i = 0; i < road.feet.n; i++) {
      const p = road.feet.list[i];
      for (let k = 0; k < road.count; k++) {
        const C = road.cars, q = k * 8, dx = p.x - C[q], dz = p.z - C[q + 1], al = dx * C[q + 5] + dz * C[q + 4], ac = dx * C[q + 4] - dz * C[q + 5];
        if (Math.abs(al) < C[q + 2] + 2 && Math.abs(ac) < C[q + 3] + 0.5) near++;
        if (Math.abs(al) < C[q + 2] && Math.abs(ac) < C[q + 3]) { hits++; if (Math.hypot(C[q + 6], C[q + 7]) > 1) hitFast++; }
      }
    }
  }
  if (keep) {
    // the lines' free width as ribbons (x, y, z of each triangle's corners) within 90 m, pavement and crossings apart, for a ground to see them on
    const ground: number[][] = [[], []], o2 = { ...o };
    for (let e = 0; e < net.count; e++) {
      const f = net.first[e], mid = f + (net.n[e] >> 1);
      if (Math.hypot(net.x[mid] - ex, net.z[mid] - ez) > 90 + net.len[e] / 2) continue;
      const g = ground[net.kind[e] === SIDEWALK ? 0 : 1], side = (i: number, lat: number) => { net.spot(e, net.at[i], o2); return [o2.x - o2.dz * lat, o2.y + o2.tilt * lat, o2.z + o2.dx * lat]; };
      for (let i = f; i < f + net.n[e] - 1; i++) {
        const lo = Math.max(0.6, net.lo[i]), hi = Math.max(0.6, net.hi[i]), lo1 = Math.max(0.6, net.lo[i + 1]), hi1 = Math.max(0.6, net.hi[i + 1]);
        const a = side(i, -lo), b2 = side(i, hi), c = side(i + 1, -lo1), d = side(i + 1, hi1);
        g.push(...a, ...b2, ...c, ...b2, ...d, ...c);
      }
    }
    writeFileSync(frameOut, JSON.stringify({ eye, view: [road.view.dx, road.view.dz], hour, figures: figs, ground: ground.map((g) => g.map((v) => +v.toFixed(2))) }));
  }
  if (f % Math.round(fps / 2) === 0) {
    counts.push(crowd.count);
    const P = crowd.pool, L = crowd.live, row: number[] = [t];
    for (let i = 0; i < crowd.count; i++) {
      const p = P[L[i]]; row.push(p.slot, +p.x.toFixed(2), +p.z.toFixed(2), p.does, p.v > 0.1 ? 1 : 0);
      // nobody within another; the feet on the ground of the line they walk by
      for (let j = i + 1; j < crowd.count; j++) { const q = P[L[j]]; if (q.friend === p || p.friend === q) continue; const d = Math.hypot(p.x - q.x, p.z - q.z); closest = Math.min(closest, d); if (d < 0.35) { tight++; if (tight < 12) console.log(`  close: ${d.toFixed(2)} m at t ${t.toFixed(1)}: ${p.slot} does ${p.does} v ${p.v.toFixed(2)} e ${p.e} kind ${net.kind[p.e]}; ${q.slot} does ${q.does} v ${q.v.toFixed(2)} e ${q.e} kind ${net.kind[q.e]}`); } }
      const s = net.nearest(p.e, p.x, p.z, p.s, 3); net.spot(p.e, Math.max(0, Math.min(net.len[p.e], s)), o);
      const lat = (p.x - o.x) * -o.dz + (p.z - o.z) * o.dx, g = o.y + o.tilt * Math.max(-o.lo - 0.5, Math.min(o.hi + 0.5, lat)); samples++;
      if (p.y > g + 0.12) air++; if (p.y < g - 0.12) under++;
      const done = p.dir > 0 ? p.s : net.len[p.e] - p.s, kerb = (p.dir > 0 ? net.shops[p.e] : net.desks[p.e]) / 10;
      if (net.kind[p.e] !== SIDEWALK && net.light[p.e] >= 0 && p.v > 0.3 && done > kerb + 0.5 && done < kerb + 2 && net.green(p.e, w.lights) === 0) crossingRed++;
    }
    if (trackOut && t >= secs - 60) track.push(row);
  }
}
(globalThis as { gc?: () => void }).gc?.();
const heap1 = process.memoryUsage().heapUsed, sorted = times.slice(Math.round(N / 4)).sort((a, b) => a - b), q = (k: number) => sorted[Math.floor(sorted.length * k)].toFixed(3);
console.log(`out: ${crowd.count} (wanted ${crowd.want.toFixed(0)} within ${crowd.reach.toFixed(0)} m), over the run ${Math.min(...counts)}..${Math.max(...counts)}; ${puts} figures put, ${nan} numbers not finite`);
console.log(`did: ${JSON.stringify(crowd.told)}; just off the kerb at red (half-second samples): ${crossingRed}`);
console.log(`closest two (not together): ${closest.toFixed(2)} m, ${tight} times two closer than 35 cm; feet more than 12 cm above the line's ground ${air} and below ${under} of ${samples}`);
console.log(`a frame (step and draw): median ${q(0.5)} ms, 99% ${q(0.99)} ms, most ${sorted[sorted.length - 1].toFixed(3)} ms; heap ${(heap0 / 1e6).toFixed(2)} -> ${(heap1 / 1e6).toFixed(2)} MB over the second half`);
if (traffic) console.log(`traffic: car outlines within 2 m of somebody on the road ${near} frame-pairs, centre inside them ${hits} (moving over 1 m/s: ${hitFast})`);
const P = crowd.pool, L = crowd.live, by = [0, 0, 0], far = [0, 0, 0, 0];
for (let i = 0; i < crowd.count; i++) { const p = P[L[i]]; by[p.does]++; const d = Math.hypot(p.x - ex, p.z - ez); far[d < 30 ? 0 : d < 70 ? 1 : d < 150 ? 2 : 3]++; }
console.log(`now: walking ${by[0]}, waiting at a kerb ${by[1]}, standing ${by[2]}; within 30 m ${far[0]}, 30-70 ${far[1]}, 70-150 ${far[2]}, beyond ${far[3]}`);
const used = new Map<string, number>(); for (let i = 0; i < crowd.count; i++) { const p = P[L[i]], k = `${looks[p.look].name}/${p.set}`; used.set(k, (used.get(k) ?? 0) + 1); }
console.log(`looks: ${used.size} of ${looks.reduce((s, l) => s + l.sets, 0)} person/set pairs out, the most worn ${Math.max(...used.values())} times`);
if (trackOut) {
  const lines: number[][] = [];
  for (let e = 0; e < net.count; e++) { const f = net.first[e], n = net.n[e], pts: number[] = [net.kind[e], net.light[e]]; for (let i = f; i < f + n; i++) pts.push(+net.x[i].toFixed(2), +net.z[i].toFixed(2)); lines.push(pts); }
  writeFileSync(trackOut, JSON.stringify({ eye, lines, track }));
}
