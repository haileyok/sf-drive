/**
 * The coupe's driving (src/drive.ts) without the card: node engine/tools/drive_test.ts [scene folder] [--only name]
 *   brake    50 to 0 km/h on flat ground, full pedal: about 11 m
 *   circle   steady cornering on a circle of 40 m, a little faster each lap: the most it holds, near 0.95 g
 *   pull     0 to 100 km/h, and how the gears go
 *   hill     standing on Broadway's slope without touching anything: no creeping, no trembling
 *   yield    the coupe standing in a lane of Columbus Avenue: the traffic queues behind it and never runs into it
 *   spread   the traffic over all it covers: the eye in the middle of each tile and going across; cars round it, none half a metre in another, a frame's step
 *   crash    into a house's wall at 40 km/h, square and at a slant: it stops at the wall, never goes through, and the slanting knock turns it
 *   loading  towards a street still on its way (moves/short.ts) at 60 to 230 km/h with the gas held down, seen from as far as it looks and seen late: it slows
 *            gently, stands a few metres short of it, never runs into the wall there (a tile that isn't there is one: where_tiles.ts merge())
 *   lap      round the block from where it waits (always the next turn right along the traffic's lanes), on the part's ground and its solid map, as fast as it
 *            goes without touching anything: lap time, the most g it pulls, how far it strays from the lanes
 *   time     how long a step takes (60 steps a second), and that it makes (next to) nothing new on the heap
 * The scene folder gives ground.bin, moves_traffic.json (part traffic over the whole map has its lanes by tile, in moves_traffic.<i>_<j>.json beside it: the tests take
 * those near where they drive) and moves_coupe.json (with moves_coupe.far.bin: solid map and the ground grids); --data <moves.json>
 * takes the coupe's data from elsewhere (a part not yet in the scene; its moves.far.bin beside it). To look closer: LAP_DEBUG=1 prints each touch on the lap and every moment over 1 g, LAP_DEBUG=3 where it strays over
 * 0.6 m, LAP_FREE=1 laps with nothing in the way, CRASH_DEBUG=1 prints each knock; TIME_GROUND=scene and TIME_SOLID=none time the step on the scene's ground or
 * without the solid map, TIME_PROFILE=1 lists where what a step makes new comes from, TIME_MARK=1 where each warm-up drive ends (all in one place, or the runs differ); SPREAD_DEBUG=1 prints where two cars of the traffic overlap.
 */
import { readFileSync, existsSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join } from "node:path";
import { homedir } from "node:os";
import v8 from "node:v8";
import vm from "node:vm";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { Drive, type Controls, type Ground } from "../src/drive.ts";
import { Solid, grid, unpack, type Heights, type Pack } from "../src/solid.ts";
import { road } from "../src/road.ts";
import { short, EASE } from "../src/moves/short.ts";
import { merge } from "../src/where_tiles.ts";

const args = process.argv.slice(2), opt = (k: string) => (args.includes(`--${k}`) ? args[args.indexOf(`--${k}`) + 1] : null), only = opt("only");
const dir = args.find((a, i) => !a.startsWith("--") && !args[i - 1]?.startsWith("--")) ?? join(homedir(), "scratch-ref/sf-drive/engine/scene/columbus12");
const ORIGIN = [830, 0, 2135];
const floorFile = join(dir, "ground.bin"), floor = existsSync(floorFile) ? new Float32Array(new Uint8Array(readFileSync(floorFile)).buffer) : null;
/** the scene's ground (as main.ts has it: 513 x 513 heights 2 m apart, the middle one at the origin), as a grid that drive.ts reads itself */
const scene: Ground = floor ? { grids: [{ x0: -512, z0: -512, step: 2, nx: 513, nz: 513, base: 0, scale: 1, h: floor }] } : () => 0;
/** the same as a function, for the test's own questions */
const heightOf = (x: number, z: number): number => new Drive(scene, null).height(x, z);
const flat = () => 0;
const dataFile = opt("data") ?? join(dir, "moves_coupe.json");
const data = existsSync(dataFile) ? JSON.parse(readFileSync(dataFile, "utf8")) as { solid?: string; ground?: Heights; coarse?: Heights; far?: Pack; start?: { x: number; z: number; yaw: number } } : null;
/** all of the data, as the page has it once moves_coupe.far.bin has come (older data carries it in the JSON) */
const far = data?.far ? (() => { const b = readFileSync(`${dataFile.replace(/\.json$/, "")}.${data.far.file}`); return unpack(data.far, b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); })() : null;
const solid = far?.solid ? new Solid(far.solid) : data?.solid ? new Solid(data.solid) : null;
/** the ground as the coupe has it in the page (moves/coupe.ts): the part's grids, then the scene's */
const grids = far ? far.grids : [grid(data?.ground ?? null), grid(data?.coarse ?? null)].filter((g): g is NonNullable<typeof g> => !!g);
const sceneAt = (x: number, z: number): number => {
  if (!floor) return 0;
  const a = Math.min(511.999, Math.max(0, (x + 512) / 2)), b = Math.min(511.999, Math.max(0, (z + 512) / 2)), i = Math.floor(a), k = Math.floor(b), u = a - i, w = b - k, o = k * 513 + i;
  return (floor[o] * (1 - u) + floor[o + 1] * u) * (1 - w) + (floor[o + 513] * (1 - u) + floor[o + 514] * u) * w;
};
const partGround: Ground = grids.length ? { grids, beyond: sceneAt } : scene;
/** part traffic's data with the lanes within `reach` metres of the places in it (moves/traffic.ts inlineNear(): tile files, maybe gzipped, beside moves_traffic.json) */
const trafficNear = async (file: string, places: number[][], reach = 700): Promise<unknown> => {
  const tileOf = (key: string) => { const f = `${file.replace(/\.json$/, "")}.${key}.json`; return existsSync(f) ? JSON.parse(readFileSync(f, "utf8")) : existsSync(`${f}.gz`) ? JSON.parse(gunzipSync(readFileSync(`${f}.gz`)).toString()) : null; };
  return (await import("../src/moves/traffic.ts")).inlineNear(JSON.parse(readFileSync(file, "utf8")), tileOf, places, reach);
};
const DT = 1 / 60, G = 9.81, D = 180 / Math.PI;
const input: Controls = { gas: 0, brake: 0, steer: 0, hand: 0 };
const say = (name: string, ok: boolean, what: string) => console.log(`${ok ? "ok  " : "FAIL"} ${name.padEnd(7)} ${what}`);
const want = (name: string) => !only || only === name;
const set = (gas: number, brake: number, steer: number, hand = 0) => { input.gas = gas; input.brake = brake; input.steer = steer; input.hand = hand; };

if (want("brake")) {
  const car = new Drive(flat, null);
  car.place(0, 0, 0);
  let t = 0;
  while (car.pose.kmh < 56 && t < 30) { set(0.6, 0, 0); car.step(DT, input); t += DT; }
  set(0, 0, 0);
  while (car.pose.kmh > 50) { car.step(DT / 4, input); }
  const z0 = car.pose.z;
  let peak = 0, k = 0;
  const v0 = car.pose.kmh;
  while (car.pose.speed > 0.05 && k < 600) { set(0, 1, 0); car.step(DT, input); k++; peak = Math.max(peak, -car.pose.pitch * D); }
  const d = car.pose.z - z0;
  say("brake", d > 9.5 && d < 12.5, `${v0.toFixed(1)} to 0 km/h in ${d.toFixed(2)} m, ${(k * DT).toFixed(2)} s (mean ${((v0 / 3.6) ** 2 / 2 / d / G).toFixed(2)} g), nose down ${peak.toFixed(2)} degrees`);
}

if (want("circle")) {
  // follow a circle of radius 40 m clockwise (right turn) round (40, 0); steer by the error of radius and heading, speed held and raised slowly
  const car = new Drive(flat, null), RAD = 40;
  car.place(0, 0, 0);
  let target = 13, best = 0, bestV = 0, held = 0, t = 0;
  const lat: number[] = [];
  let lastYaw = 0, lastT = 0, rollAt = 0;
  for (; t < 600; t += DT) {
    const p = car.pose, dx = p.x - RAD, dz = p.z, r = Math.hypot(dx, dz), err = r - RAD;
    // the way round: tangent clockwise seen from above is heading = atan2(-dz, dx) - pi/2 ... direction of travel
    const tang = Math.atan2(dx, dz) + Math.PI / 2;                       // clockwise seen from above: the bearing from the middle, a quarter turn on
    let he = tang - p.yaw; he -= Math.round(he / (2 * Math.PI)) * 2 * Math.PI;
    const v = Math.max(1, p.speed), most = Math.min(0.56, Math.atan((2.45 * 11) / (v * v)) + 0.07);       // the lock drive.ts allows at this speed
    const steer = Math.max(-1, Math.min(1, (Math.atan(2.45 / RAD) + he * 0.5 + err * 0.02) / most));
    const gas = Math.max(0, Math.min(1, (target - p.speed) * 0.5 + 0.12)), brake = p.speed > target + 1.5 ? 0.3 : 0;
    set(gas, brake, steer);
    car.step(DT, input);
    // lateral acceleration = v * yaw rate when on the line
    if (t - lastT > 0.5) {
      let dy = car.pose.yaw - lastYaw; dy -= Math.round(dy / (2 * Math.PI)) * 2 * Math.PI;
      const a = (Math.abs(car.pose.speed) * dy) / (t - lastT) / G;        // v times the turning rate: v^2 / r on the radius it really drives
      lastYaw = car.pose.yaw; lastT = t;
      if (Math.abs(err) < 4 && Math.abs(car.pose.speed - target) < 0.6) { held++; lat.push(a); if (held > 3 && a > best) { best = a; bestV = car.pose.speed; rollAt = car.pose.roll * D; } }
      else held = 0;
      if (held > 4) { target += 0.2; held = 0; }
    }
    if (Math.abs(err) > 8) break;
  }
  say("circle", best > 0.88 && best < 1.05, `holds ${best.toFixed(3)} g on ${RAD} m at ${(bestV * 3.6).toFixed(1)} km/h, body roll ${rollAt.toFixed(2)} degrees; ran wide at ${(target * 3.6).toFixed(0)} km/h after ${t.toFixed(0)} s`);
}

if (want("pull")) {
  const car = new Drive(flat, null);
  car.place(0, 0, 0);
  let t = 0, at100 = 0, gears = "";
  let gear = 1;
  for (; t < 30; t += DT) {
    set(1, 0, 0); car.step(DT, input);
    if (car.gear !== gear) { gears += ` ${gear}>${car.gear}@${car.pose.kmh.toFixed(0)}`; gear = car.gear; }
    if (!at100 && car.pose.kmh >= 100) at100 = t;
  }
  say("pull", at100 > 3.5 && at100 < 6, `0-100 km/h in ${at100.toFixed(2)} s, ${car.pose.kmh.toFixed(0)} km/h after 30 s; shifts${gears}`);
}

if (want("hill")) {
  // Broadway west of Columbus climbs towards Russian Hill: the steepest place within 300 m of the block along it
  let best = { x: 0, z: 0, slope: 0, yaw: 0 };
  for (let wx = 560; wx < 820; wx += 2) {
    const x = wx - ORIGIN[0], z = 2196 - ORIGIN[2], s = (heightOf(x + 2, z) - heightOf(x - 2, z)) / 4;
    if (Math.abs(s) > Math.abs(best.slope)) best = { x, z, slope: s, yaw: Math.PI / 2 };
  }
  const car = new Drive(partGround, solid);                              // the ground as the page has it, and what stands by the road
  car.place(best.x, best.z, best.yaw);
  set(0, 0, 0);
  for (let k = 0; k < 600; k++) car.step(DT, input);                    // ten seconds to settle
  const x0 = car.pose.x, y0 = car.pose.y, z0 = car.pose.z;
  let most = 0, jig = 0, lx = x0, ly = y0, lz = z0;
  for (let k = 0; k < 1200; k++) {
    car.step(DT, input);
    const p = car.pose;
    most = Math.max(most, Math.hypot(p.x - x0, p.y - y0, p.z - z0));
    jig = Math.max(jig, Math.hypot(p.x - lx, p.y - ly, p.z - lz));
    lx = p.x; ly = p.y; lz = p.z;
  }
  say("hill", most < 0.001 && jig < 0.0002, `on ${(Math.abs(best.slope) * 100).toFixed(1)} % at (${(best.x + ORIGIN[0]).toFixed(0)}, ${(best.z + ORIGIN[2]).toFixed(0)}): moved ${(most * 1000).toFixed(3)} mm in 20 s, at most ${(jig * 1000).toFixed(4)} mm from one frame to the next${floor ? "" : " (no ground.bin: flat)"}`);
}

if (want("yield")) {
  // the coupe standing in a lane of Columbus Avenue, the eye at it: the traffic must queue behind it and never run into it
  const file = join(dir, "moves_traffic.json");
  if (!existsSync(file)) say("yield", false, `no ${file}`);
  else {
    const data = await trafficNear(file, [[-204.7, 196.5]]) as { paths: { id: number; pts: number[]; lane?: { street: string } }[] };
    // the lane of Columbus Avenue that starts nearest to where lane 28 of ring A's traffic began (the ids change as the traffic grows)
    let lane = data.paths[0], best = 1e9;
    for (const p of data.paths) { const d = Math.hypot(p.pts[0] + 204.7, p.pts[1] - 196.5); if (p.lane?.street === "Columbus Avenue" && d < best) { best = d; lane = p; } }
    let u = 0, k = 0;                                                     // 50 m along it
    for (; k + 3 < lane.pts.length; k += 2) { const l = Math.hypot(lane.pts[k + 2] - lane.pts[k], lane.pts[k + 3] - lane.pts[k + 1]); if (u + l >= 50) break; u += l; }
    const ax = lane.pts[k], az = lane.pts[k + 1], bx = lane.pts[k + 2], bz = lane.pts[k + 3], l = Math.hypot(bx - ax, bz - az), t = (50 - u) / l;
    const me = road.me;
    me.on = true; me.hx = (bx - ax) / l; me.hz = (bz - az) / l; me.x = ax + (bx - ax) * t; me.z = az + (bz - az) * t; me.v = 0; me.vx = 0; me.vz = 0; me.hl = 2.26; me.hw = 0.95;
    const start = (await import("../src/moves/traffic.ts")).default, cars = start(data, () => 12);
    const nothing = () => undefined;
    let worst = 1e9, queued = 0, came = 0, T = 0;
    const seen = new Set<number>();
    for (let f = 0; f < 120 * 60; f++, T += DT) {
      cars.step(T, DT, [me.x, 20, me.z], nothing);
      for (let j = 0; j < road.count; j++) {
        const C = road.cars, o = j * 8, cx = C[o], cz = C[o + 1], hl = C[o + 2], hw = C[o + 3], fz = C[o + 4], fx = C[o + 5];
        // separation of the two boxes (SAT on the four axes): < 0 is overlap
        let sep = -1e9;
        for (const [nx, nz] of [[me.hx, me.hz], [me.hz, -me.hx], [fx, fz], [fz, -fx]]) {
          const d = Math.abs((cx - me.x) * nx + (cz - me.z) * nz);
          const ra = me.hl * Math.abs(me.hx * nx + me.hz * nz) + me.hw * Math.abs(me.hz * nx - me.hx * nz);
          const rb = hl * Math.abs(fx * nx + fz * nz) + hw * Math.abs(fz * nx - fx * nz);
          sep = Math.max(sep, d - ra - rb);
        }
        worst = Math.min(worst, sep);
        const behind = (me.x - cx) * me.hx + (me.z - cz) * me.hz, side = Math.abs((cx - me.x) * me.hz - (cz - me.z) * me.hx), v = Math.hypot(C[o + 6], C[o + 7]);
        if (behind > 0 && behind < 30 && side < 1.6 && fx * me.hx + fz * me.hz > 0.8) { const key = Math.round(cx * 2) * 100003 + Math.round(cz * 2); if (!seen.has(key)) { seen.add(key); came++; } if (v < 0.3) queued = Math.max(queued, 1); }
      }
    }
    me.on = false;
    say("yield", worst > 0 && queued > 0, `in 120 s: ${came} places of cars seen behind the coupe in its lane, ${queued ? "some stood behind it" : "none stood behind it"}; closest any car came to it ${worst.toFixed(2)} m (box to box)`);
  }
}


if (want("spread")) {
  // the traffic over all it covers: the eye standing in the middle of each tile of the city, then going across it at 15 m/s; how many cars live round it, how
  // near and far they are, whether any two run into each other, and how long a frame's step takes
  const file = join(dir, "moves_traffic.json");
  if (!existsSync(file)) say("spread", false, `no ${file}`);
  else {
    type Body = { body: string; whole?: string; length: number; width: number; front: number };
    const raw = JSON.parse(readFileSync(file, "utf8")) as { cars?: number; reach?: number; tiles?: string[]; bodies: Body[]; paths?: unknown[] };
    const dims = new Map<string, number[]>();
    for (const b of raw.bodies) for (const m of [b.body, b.whole]) if (m) dims.set(m, [b.length / 2, (b.width ?? 1.8) / 2, b.front - b.length / 2]);
    // the whole map's traffic keeps 90 cars (moves/traffic.ts), within 350 m of the eye; older data said how many and how far
    const start = (await import("../src/moves/traffic.ts")).default, whole = !raw.paths, N = Math.min(raw.cars ?? (whole ? 90 : 48), 90), R = raw.reach ?? (whole ? 350 : 384);
    const box = new Float64Array(N * 6), on = new Uint8Array(N);
    const put = (slot: number, mesh: string | null, M: ArrayLike<number>): void => {
      if (slot >= N * 4 || slot % 4 || !mesh) return;
      const d = dims.get(mesh); if (!d) return;
      const i = slot / 4, l = Math.hypot(M[2], M[10]) || 1, fx = M[2] / l, fz = M[10] / l, o = i * 6;
      box[o] = M[3] + fx * d[2]; box[o + 1] = M[11] + fz * d[2]; box[o + 2] = d[0]; box[o + 3] = d[1]; box[o + 4] = fx; box[o + 5] = fz; on[i] = 1;
    };
    const runs: { name: string; eye: (t: number) => [number, number, number] }[] = [];
    // the tiles whose middle the traffic reaches (ring A's alone reached 250 m: only the middle one and its four neighbours)
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) if (Math.max(Math.abs(i), Math.abs(j)) * 256 <= R) runs.push({ name: `${i},${j}`, eye: () => [i * 256, 20, j * 256] });
    runs.push({ name: "across", eye: (t) => { const L = 2 * R - 60, u = (t * 15) % (2 * L); return [-R + 30 + (u < L ? u : 2 * L - u), 20, -60]; } });          // there and back
    // over the whole map, a few more places: Union Square, the Financial District, Market and Octavia, the Mission, Noe Valley, Castro, Twin Peaks, the Inner Sunset
    if (whole) for (const [i, j] of [[1, -3], [-1, -5], [4, -1], [-5, -9], [-10, -15], [-11, -14], [-14, -19], [-9, -9]]) runs.push({ name: `${i},${j}`, eye: () => [i * 256, 20, j * 256] });
    let paths = 0;
    road.me.on = false;
    let ok = true, worstSep = 1e9, hits = 0, slowest = 0;
    const out: string[] = [], times: number[] = [];
    for (const r of runs) {
      const data = await trafficNear(file, Array.from({ length: 13 }, (_, k) => { const e = r.eye(k * 5); return [e[0], e[2]]; })) as { paths: unknown[] };
      paths = Math.max(paths, data.paths.length);
      const cars = start(data, () => 12);
      let T = 0, live = 0, frames = 0, nearest = 1e9, farthest = 0;
      for (let f = 0; f < 60 * 60; f++, T += DT) {
        on.fill(0);
        const eye = r.eye(T), t0 = performance.now();
        cars.step(T, DT, eye, put);
        const dt = performance.now() - t0;
        if (f < 20 * 60) continue;                                      // twenty seconds to settle round the eye
        times.push(dt); slowest = Math.max(slowest, dt);
        let n = 0;
        for (let a = 0; a < N; a++) {
          if (!on[a]) continue;
          n++;
          const A = a * 6, d = Math.hypot(box[A] - eye[0], box[A + 1] - eye[2]);
          nearest = Math.min(nearest, d); farthest = Math.max(farthest, d);
          for (let b = a + 1; b < N; b++) {
            if (!on[b]) continue;
            const B = b * 6, dx = box[B] - box[A], dz = box[B + 1] - box[A + 1];
            if (dx * dx + dz * dz > 100) continue;
            let sep = -1e9;
            for (const [nx, nz] of [[box[A + 4], box[A + 5]], [box[A + 5], -box[A + 4]], [box[B + 4], box[B + 5]], [box[B + 5], -box[B + 4]]]) {
              const ra = box[A + 2] * Math.abs(box[A + 4] * nx + box[A + 5] * nz) + box[A + 3] * Math.abs(box[A + 5] * nx - box[A + 4] * nz);
              const rb = box[B + 2] * Math.abs(box[B + 4] * nx + box[B + 5] * nz) + box[B + 3] * Math.abs(box[B + 5] * nx - box[B + 4] * nz);
              sep = Math.max(sep, Math.abs(dx * nx + dz * nz) - ra - rb);
            }
            worstSep = Math.min(worstSep, sep);
            if (sep < -0.3) { hits++; if (process.env.SPREAD_DEBUG) console.log(`  ${r.name} t ${T.toFixed(1)}: cars ${a} and ${b} ${(-sep).toFixed(2)} m into each other at (${(box[A] + ORIGIN[0]).toFixed(1)}, ${(box[A + 1] + ORIGIN[2]).toFixed(1)}) heading ${(Math.atan2(box[A + 4], box[A + 5]) * D).toFixed(0)} and (${(box[B] + ORIGIN[0]).toFixed(1)}, ${(box[B + 1] + ORIGIN[2]).toFixed(1)}) heading ${(Math.atan2(box[B + 4], box[B + 5]) * D).toFixed(0)}`); }
          }
        }
        live += n; frames++;
      }
      const mean = live / frames;
      ok &&= mean > N * 0.6;
      out.push(`${r.name} ${mean.toFixed(0)} cars ${nearest.toFixed(0)}-${farthest.toFixed(0)} m`);
    }
    times.sort((a, b) => a - b);
    const med = times[times.length >> 1] * 1000, p99 = times[Math.floor(times.length * 0.99)] * 1000;
    // the boxes go from mirror to mirror: on narrow lanes (Kearny's are 2.6 to 2.8 m apart) a bus and a car beside it touch by a few tens of centimetres at
    // heights where neither has anything; deeper than half a metre is a crash
    say("spread", ok && worstSep > -0.5, `${N} places, up to ${paths} paths; ${out.join("; ")}; pairs of cars more than 30 cm into each other (mirror to mirror) ${hits} times (deepest ${(-Math.min(0, worstSep)).toFixed(2)} m); a frame's step ${med.toFixed(0)} us (half of them), ${p99.toFixed(0)} us (99 %), ${(slowest * 1000).toFixed(0)} us at most`);
  }
}

/** a collision map of one house (a square of 20 m whose near wall runs along z = 30, x from -10 to 10) on flat ground, in solid.ts's format */
function oneHouse(): Solid {
  const cell = 8, x0 = -40, z0 = -40, nx = 10, nz = 10, corners = [-10, 30, 10, 30, 10, 50, -10, 50];
  const cells: number[][] = Array.from({ length: nx * nz }, (_, c) => { const i = c % nx, k = Math.floor(c / nx), cx = x0 + i * cell, cz = z0 + k * cell; return cx + cell > -10 && cx < 10 && cz + cell > 30 && cz < 50 ? [(0 << 2) | 2] : []; });
  const list = cells.flat(), words = 10 + 4 + corners.length + nx * nz + 1 + list.length, U = new Uint32Array(words), F = new Float32Array(U.buffer);
  U[0] = 0x314c4f53; U[1] = 0; U[2] = 0; U[3] = 1; U[4] = 4; F[5] = x0; F[6] = z0; F[7] = cell; U[8] = nx; U[9] = nz;
  U[10] = 0; U[11] = 4; F[12] = -1; F[13] = 30; F.set(corners, 14);
  let at = 14 + corners.length, off = 0;
  for (let c = 0; c < cells.length; c++) { U[at + c] = off; off += cells[c].length; }
  U[at + cells.length] = off; at += cells.length + 1; U.set(list, at);
  return new Solid(Buffer.from(U.buffer).toString("base64"));
}

if (want("crash")) {
  // into the wall at 40 km/h, square and at 30 degrees, on flat ground
  const house = oneHouse(), out: string[] = [];
  let ok = true;
  for (const slant of [0, 30]) {
    const car = new Drive(flat, house), yaw = (slant * Math.PI) / 180;
    car.place(-Math.sin(yaw) * 25, 30 - Math.cos(yaw) * 25 - 2.3, yaw);
    let t = 0, hitV = 0, knock = 0, through = 0, after = 0, yaw0 = 0, went = false;
    for (; t < 12; t += DT) {
      const v = car.pose.kmh;
      set(went ? 0 : v < 40 ? 1 : 0.2, 0, 0);
      if (!went && v >= 40) went = true;
      car.step(DT, input);
      // how far the car's nose went into the wall: the outline's corners past z = 30
      const p = car.pose, s = Math.sin(p.yaw), c = Math.cos(p.yaw);
      for (const [a, b] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) through = Math.max(through, p.z + c * (a * 2.254 - 0.021) - s * (b * 0.946) - 30);
      if (car.crash > 0 && !knock) { hitV = v; yaw0 = p.yaw; }
      knock = Math.max(knock, car.crash);
      if (knock) { after += DT; if (after > 3) break; }
    }
    let dy = car.pose.yaw - yaw0; dy -= Math.round(dy / (2 * Math.PI)) * 2 * Math.PI;
    const turned = dy * D;
    ok &&= knock > 5 && through < 0.15 && Math.abs(car.pose.speed) < 1.5 && (slant === 0 ? Math.abs(turned) < 2 : turned < -5);
    out.push(`${slant} degrees: met it at ${hitV.toFixed(0)} km/h (knock ${knock.toFixed(1)} m/s), at most ${(Math.max(0, through) * 100).toFixed(0)} cm into it, turned ${turned.toFixed(1)} degrees, ${car.pose.speed.toFixed(2)} m/s 3 s later`);
  }
  say("crash", ok, out.join("; "));
}

if (want("loading")) {
  // flat ground; tile (0, 3) still on its way: its south edge at z = 640, an outline as high as anything there as where.worker.ts makes it
  const wall = new Solid(null), EDGE = 640, out: string[] = [];
  wall.take(merge([], [[0, 3]], [0, 0, -1, 3]));
  let ok = true;
  for (const [kmh, seen] of [[60, 0], [120, 0], [180, 0], [230, 0], [100, 120], [100, 60]]) {
    const car = new Drive(flat, wall);
    car.place(0, EDGE - 4000, 0);
    // the street ahead is on its way from when it goes as fast as wanted (seen 0: from as far as the coupe looks; else from `seen` metres before the edge on)
    let armed = false, t = 0, worst = 0, knock = 0, stood = NaN, slowFrom = NaN, fromV = 0;
    const back: number[] = [];
    const ahead = (_x: number, z: number, _ux: number, uz: number, most: number) => { const d = uz > 1e-6 ? (EDGE - z) / uz : Infinity; return armed && (!seen || d <= seen) && d <= most ? d : Infinity; };
    for (; t < 300; t += DT) {
      // the one who drives holds the speed wanted with the gas, and keeps the gas down once the street ahead is on its way
      if (!armed && car.pose.kmh >= kmh && EDGE - car.pose.z < 3000) armed = true;
      set(car.pose.kmh < kmh ? 1 : 0, 0, 0);
      const c = short(car, input, ahead);
      if (c && Number.isNaN(slowFrom)) { slowFrom = EDGE - (car.pose.z + car.layout.centre); fromV = car.pose.kmh; }
      if (c) input.gas = 1;
      car.step(DT, c ? short(car, input, ahead) ?? input : input);
      knock = Math.max(knock, car.crash);
      // how fast it slows, over a quarter of a second
      back.push(car.pose.speed); if (back.length > 15) { const a = (back.shift()! - car.pose.speed) / (15 * DT); if (!Number.isNaN(slowFrom)) worst = Math.max(worst, a); }
      if (armed && car.pose.speed < 0.05) { stood = EDGE - (car.pose.z + car.layout.centre + car.layout.size[2]); break; }
    }
    const good = knock === 0 && stood > 0.5 && stood < 8 && (seen ? true : worst < EASE * 1.6);
    ok &&= good;
    out.push(`${kmh} km/h${seen ? ` seen ${seen} m before` : ""}: slows from ${slowFrom.toFixed(0)} m at ${fromV.toFixed(0)} km/h, at most ${(worst / G).toFixed(2)} g, stands ${stood.toFixed(1)} m short${knock ? `, KNOCK ${knock.toFixed(1)} m/s` : ""}`);
  }
  say("loading", ok, out.join("; "));
}

if (want("lap")) {
  const file = join(dir, "moves_traffic.json");
  if (!existsSync(file) || !data?.start) say("lap", false, `no ${existsSync(file) ? dataFile : file}`);
  else {
    // the way: from the lane nearest the start, always the turn that bends furthest right, till it comes back to that lane
    type Path = { id: number; pts: number[]; lane?: { street: string; turns?: number[] }; turn?: { from: number; to: number; way: string } };
    const st = data.start, T = await trafficNear(file, [[st.x, st.z]], 1100) as { paths: Path[] }, byId = new Map(T.paths.map((p) => [p.id, p]));
    const fwd = [Math.sin(st.yaw), Math.cos(st.yaw)];
    let first: Path | null = null, bestD = 1e9;
    for (const p of T.paths) {
      if (!p.lane) continue;
      for (let k = 0; k + 3 < p.pts.length; k += 2) {
        const ex = p.pts[k + 2] - p.pts[k], ez = p.pts[k + 3] - p.pts[k + 1], l = Math.hypot(ex, ez), u = Math.max(0, Math.min(1, ((st.x - p.pts[k]) * ex + (st.z - p.pts[k + 1]) * ez) / (l * l)));
        const d = Math.hypot(st.x - p.pts[k] - ex * u, st.z - p.pts[k + 1] - ez * u);
        if (d < bestD && (ex * fwd[0] + ez * fwd[1]) / l > 0.7) { bestD = d; first = p; }
      }
    }
    // the shortest way that leaves the end of that lane and comes back to its start (lanes and turns as the traffic links them): round the block, one-way streets kept
    const len = (q: Path) => { let l = 0; for (let k = 0; k + 3 < q.pts.length; k += 2) l += Math.hypot(q.pts[k + 2] - q.pts[k], q.pts[k + 3] - q.pts[k + 1]); return l; };
    const nexts = (q: Path) => (q.lane ? (q.lane.turns ?? []).map((id) => byId.get(id)!).filter((r) => r && r.turn?.way !== "uturn") : q.turn ? [byId.get(q.turn.to)!].filter(Boolean) : []);
    const dist = new Map<Path, number>([[first!, 0]]), from = new Map<Path, Path>(), done = new Set<Path>();
    let closed = false;
    for (;;) {
      let q: Path | null = null, dq = 1e18;
      for (const [r, d] of dist) if (!done.has(r) && d < dq) { q = r; dq = d; }
      if (!q || dq > 2000) break;
      done.add(q);
      for (const r of nexts(q)) {
        if (r === first) { if (!closed || dq + len(q) < (dist.get(first) || 1e18)) { from.set(first!, q); closed = true; } continue; }
        if (dq + len(q) < (dist.get(r) ?? 1e18)) { dist.set(r, dq + len(q)); from.set(r, q); }
      }
      if (closed) break;
    }
    const chain: Path[] = [];
    if (closed) { let q = from.get(first!)!; while (q !== first) { chain.unshift(q); q = from.get(q)!; } }
    chain.unshift(first!);
    const way: number[] = [], streets: string[] = [];
    for (const q of chain) {
      for (let k = 0; k < q.pts.length; k += 2) { const n = way.length; if (n && Math.hypot(way[n - 2] - q.pts[k], way[n - 1] - q.pts[k + 1]) < 0.3) continue; way.push(q.pts[k], q.pts[k + 1]); }
      if (q.lane && streets[streets.length - 1] !== q.lane.street) streets.push(q.lane.street);
    }
    if (closed && Math.hypot(way[way.length - 2] - way[0], way[way.length - 1] - way[1]) > 0.3) way.push(way[0], way[1]);
    // lengths along the way, and how sharply it bends
    const n = way.length / 2, at = new Float64Array(n);
    for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(way[k * 2] - way[k * 2 - 2], way[k * 2 + 1] - way[k * 2 - 1]);
    const L = at[n - 1];
    const pointAt = (u: number, o: number[]) => {
      u = ((u % L) + L) % L;
      let k = 1; while (k < n - 1 && at[k] < u) k++;
      const t = (u - at[k - 1]) / (at[k] - at[k - 1] || 1);
      o[0] = way[k * 2 - 2] + (way[k * 2] - way[k * 2 - 2]) * t; o[1] = way[k * 2 - 1] + (way[k * 2 + 1] - way[k * 2 - 1]) * t;
    };
    /** the nearest point of the way to (x, z) within 25 m back and 50 m on from `hint` (so that a corner's other side is never taken for it): distance, length along */
    const near = (x: number, z: number, hint = -1) => {
      let best = 1e9, bu = 0;
      for (let k = 1; k < n; k++) {
        if (hint >= 0) { const du = ((at[k - 1] - hint) % L + L * 1.5) % L - L / 2; if (du < -25 - (at[k] - at[k - 1]) || du > 50) continue; }
        const ax = way[k * 2 - 2], az = way[k * 2 - 1], ex = way[k * 2] - ax, ez = way[k * 2 + 1] - az, l2 = ex * ex + ez * ez || 1, t = Math.max(0, Math.min(1, ((x - ax) * ex + (z - az) * ez) / l2));
        const d = Math.hypot(x - ax - ex * t, z - az - ez * t);
        if (d < best) { best = d; bu = at[k - 1] + t * Math.sqrt(l2); }
      }
      return [best, bu];
    };
    // the speed each metre of the way allows: corners (from the bend over 6 m either side) at 0.7 g, and braking at 0.6 g into them (what is left of the tyres for steering)
    const M = Math.ceil(L), allow = new Float64Array(M + 1), A = [0, 0], B = [0, 0], C = [0, 0];
    for (let m = 0; m <= M; m++) {
      pointAt(m - 6, A); pointAt(m, B); pointAt(m + 6, C);
      const a = Math.hypot(B[0] - A[0], B[1] - A[1]), b = Math.hypot(C[0] - B[0], C[1] - B[1]), c = Math.hypot(C[0] - A[0], C[1] - A[1]);
      const area2 = Math.abs((B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0])), R = area2 > 1e-6 ? (a * b * c) / (2 * area2) : 1e9;
      allow[m] = Math.min(28, Math.sqrt(0.7 * G * R));
    }
    for (let pass = 0; pass < 2; pass++) for (let m = M; m >= 0; m--) allow[m] = Math.min(allow[m], Math.sqrt(allow[(m + 1) % (M + 1)] ** 2 + 2 * 0.6 * G));
    const car = new Drive(partGround, process.env.LAP_FREE ? null : solid);
    pointAt(0, A); pointAt(3, B);
    car.place(A[0], A[1], Math.atan2(B[0] - A[0], B[1] - A[1]));
    let t = 0, u = 0, laps = 0, lapT = 0, touches = 0, hardest = 0, stray = 0, peak = 0, top = 0, lastVx = 0, lastVz = 0, lastT = 0, started = -1;
    const times: number[] = [];
    for (; t < 240 && laps < 3; t += DT) {
      const ps = car.pose, [d, uu] = t > 0 ? near(ps.x, ps.z, u) : [0, 0];
      if (uu < u - L / 2) { laps++; times.push(t - lapT); lapT = t; }
      u = uu;
      // pure pursuit from the rear axle on a point of the way ahead, further with speed; the speed plan already holds the corners to 0.7 g
      const s = Math.sin(ps.yaw), c = Math.cos(ps.yaw), rx = ps.x - s * 1.225, rz = ps.z - c * 1.225, [, ur] = near(rx, rz, u);
      const look = 3.5 + Math.abs(ps.speed) * 0.25;
      pointAt(ur + look, A);
      const ax = A[0] - rx, az = A[1] - rz, side = ax * c - az * s, l2 = ax * ax + az * az;
      const v = Math.max(2, Math.abs(ps.speed)), most = Math.min(0.56, Math.atan((2.45 * 11) / (v * v)) + 0.07);
      const steer = Math.max(-1, Math.min(1, Math.atan((2 * 2.45 * side) / l2) / most));
      const want = allow[Math.floor(((u + 2) % L + L) % L)];
      const err = want - ps.speed;
      set(err > 0 ? Math.min(1, err * 0.6 + 0.1) : 0, err < -0.5 ? Math.min(1, -err * 0.35) : 0, steer);
      car.step(DT, input);
      if (car.crash > 0) { touches++; hardest = Math.max(hardest, car.crash); if (process.env.LAP_DEBUG) console.log(`touch at ${(car.pose.x + ORIGIN[0]).toFixed(1)}, ${(car.pose.z + ORIGIN[2]).toFixed(1)} u ${u.toFixed(0)} ${car.pose.kmh.toFixed(0)} km/h off ${d.toFixed(2)} lap ${laps} touch ${solid ? `${(solid.touches[0].px + ORIGIN[0]).toFixed(2)},${(solid.touches[0].pz + ORIGIN[2]).toFixed(2)} n ${solid.touches[0].nx.toFixed(2)},${solid.touches[0].nz.toFixed(2)} depth ${solid.touches[0].depth.toFixed(3)} count ${solid.count}` : ""}`); }
      if (laps >= 1) stray = Math.max(stray, d);
      if (process.env.LAP_DEBUG === "3" && d > 0.6 && Math.round(t * 60) % 6 === 0) console.log(`off ${d.toFixed(2)} at u ${u.toFixed(0)} ${(ps.x + ORIGIN[0]).toFixed(0)},${(ps.z + ORIGIN[2]).toFixed(0)} ${ps.kmh.toFixed(0)} km/h want ${(want * 3.6).toFixed(0)} steer ${steer.toFixed(2)} lap ${laps}`);
      top = Math.max(top, car.pose.kmh);
      if (t - lastT > 0.2 - 1e-9) {
        // sideways: the change of the velocity over the ground across the way it points, over a fifth of a second
        const sy = Math.sin(car.pose.yaw), cy = Math.cos(car.pose.yaw), g = Math.abs(((car.vx - lastVx) * cy - (car.vz - lastVz) * sy) / (t - lastT)) / G;
        if (laps >= 1) { if (process.env.LAP_DEBUG && g > 1) console.log(`${g.toFixed(2)} g at u ${u.toFixed(0)} ${car.pose.kmh.toFixed(0)} km/h roll ${(car.pose.roll * D).toFixed(1)} slide ${car.pose.slide.toFixed(2)}`); peak = Math.max(peak, g); }
        lastVx = car.vx; lastVz = car.vz; lastT = t;
      }
      if (started < 0 && car.pose.kmh > 1) started = t;
    }
    const lap = times.length > 1 ? times[1] : times[0] ?? 0;
    // brushing a parked car's mirror where a lane runs close to them is no fault of the driving; a knock is
    say("lap", closed && laps >= 2 && hardest < 3 && stray < 2, `${closed ? "closed" : "OPEN"} way of ${L.toFixed(0)} m (${streets.join(", ")}); ${laps} laps, the second in ${lap.toFixed(1)} s (${((L / lap) * 3.6).toFixed(1)} km/h on average, ${top.toFixed(0)} at most); most ${peak.toFixed(2)} g sideways; strayed ${stray.toFixed(2)} m from the lanes at most; ${touches} steps touching something${touches ? ` (hardest ${hardest.toFixed(1)} m/s)` : ""}`);
  }
}

if (!only) {
  // on its own, as the page has it: one car and its ground; after the other tests the compiler has seen cars on other grounds, which costs it numbers on the heap
  process.stdout.write(execFileSync(process.execPath, [fileURLToPath(import.meta.url), dir, "--only", "time", ...(opt("data") ? ["--data", opt("data")!] : [])]).toString());
} else if (only === "time") {
  // as the page has it: the part's ground and solid map, from where the coupe waits, weaving and braking so that it also scrapes what stands by the road
  const car = new Drive(process.env.TIME_GROUND === "scene" ? scene : partGround, process.env.TIME_SOLID === "none" ? null : solid), st = data?.start ?? { x: 0, z: 60, yaw: 0 };
  car.place(st.x, st.z, st.yaw);
  const N = 20000;
  for (let k = 0; k < 600; k++) { set(0.5, 0, Math.sin(k / 50) * 0.5); car.step(DT, input); }
  const t0 = performance.now();
  for (let k = 0; k < N; k++) {
    set(k % 900 < 600 ? 0.7 : 0, k % 900 < 600 ? 0 : 0.6, Math.sin(k / 70) * 0.6);
    car.step(DT, input);
    if (k % 900 === 899) car.place(st.x, st.z, st.yaw);
  }
  const ms = (performance.now() - t0) / N;
  // nothing allocated while it drives: no collection of the young heap in 20000 more steps, and the heap no bigger after them
  const gcs: string[] = [], seen = new PerformanceObserver((l) => { for (const e of l.getEntries()) gcs.push(e.name); });
  v8.setFlagsFromString("--expose-gc"); const gc = vm.runInNewContext("gc") as () => void;
  // the loop in a function of its own, so that it is compiled as the page's would be (at the top of a module it stays in the interpreter, which boxes its numbers)
  const drive = (n: number): void => { car.place(st.x, st.z, st.yaw); for (let k = 0; k < n; k++) { input.gas = k % 900 < 600 ? 0.7 : 0; input.brake = k % 900 < 600 ? 0 : 0.6; input.steer = Math.sin(k / 70) * 0.6; car.step(DT, input); } };
  for (let k = 0; k < 4; k++) { if (process.env.TIME_MARK) console.log(`---- warm-up drive ${k}`); drive(N); if (process.env.TIME_MARK) console.log(`     ended at ${car.pose.x}, ${car.pose.z}, ${car.pose.yaw}`); }                                  // till the compiler has seen every way through it and is done
  gc(); await new Promise((r) => setTimeout(r, 20)); seen.observe({ entryTypes: ["gc"] }); const young0 = v8.getHeapSpaceStatistics().find((x) => x.space_name === "new_space")!.space_used_size;
  // TIME_PROFILE=1: where what is made new comes from (V8's sampling heap profiler over the measured drive)
  const prof = process.env.TIME_PROFILE ? new (await import("node:inspector")).Session() : null;
  if (process.env.TIME_MARK) console.log("---- measured drive");
  if (prof) { prof.connect(); await new Promise((r) => prof.post("HeapProfiler.startSampling", { samplingInterval: 256, includeObjectsCollectedByMinorGC: true, includeObjectsCollectedByMajorGC: true }, r)); }
  drive(N);
  if (prof) {
    type Node = { callFrame: { functionName: string; url: string; lineNumber: number; columnNumber: number }; selfSize: number; children: Node[] };
    const { profile } = await new Promise<{ profile: { head: Node } }>((r) => prof.post("HeapProfiler.stopSampling", (_e, res) => r(res as never)));
    const sites = new Map<string, number>();
    const walk = (n: Node, path: string): void => { const f = n.callFrame, here = `${f.functionName || "(anonymous)"} ${f.url.replace(/^.*\//, "")}:${f.lineNumber + 1}:${f.columnNumber + 1}`; if (n.selfSize) sites.set(`${here}  <- ${path}`, (sites.get(`${here}  <- ${path}`) ?? 0) + n.selfSize); for (const c of n.children) walk(c, here); };
    walk(profile.head, "");
    for (const [k, v] of [...sites].sort((a, b) => b[1] - a[1]).slice(0, 12)) console.log(`  ${(v / N).toFixed(1).padStart(8)} B a step  ${k}`);
  }
  const grew = (v8.getHeapSpaceStatistics().find((x) => x.space_name === "new_space")!.space_used_size - young0) / N;   // what is made new lands there
  await new Promise((r) => setTimeout(r, 50)); seen.disconnect();
  const young = gcs.length;
  // (a few bytes a step remain: about one number in a step or two that V8 puts on the heap, and the loop's own; a young collection every few hours at 60 a second)
  say("time", ms < 0.1 && young <= 0 && grew < 32, `${(ms * 1000).toFixed(1)} microseconds a step of 1/60 s (${Math.ceil(DT / 0.0025)} sub-steps); while driving ${N} steps: ${Math.max(0, young)} collections, ${grew.toFixed(2)} bytes a step made new`);
}

export {};
