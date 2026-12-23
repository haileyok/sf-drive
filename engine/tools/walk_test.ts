/**
 * Her on foot (src/her.ts) against the coupe's collision map (moves_coupe: engine/export/coupe_solid.mjs, solid.ts), in node:
 *   walk     from where one starts (src/start.ts) to pavements all over the nine tiles, along ways that the map leaves open for her (engine/export/coupe_walk.mjs
 *            makes the cells: her radius from anything that stands between 0.1 and 1.6 m above the ground), steered as the keys would; how many she reaches,
 *            where she sticks, whether she is ever left inside something
 *   stop     she walks at the light things nearest the start (a café chair, a board, a crate) and stops at each
 *   through  the coupe on a flat street through a light thing (it slows by 5 to 10 % and knocks) and into a heavy one (it stops)
 *   cost     her query (Solid.ask with the light things, as her.ts push asks it) at every place she walked, without JIT (`node --jitless`, as some players have
 *            it): this test writes those places and runs that part itself, solid.ts made into JavaScript by tsc
 *   node engine/tools/walk_test.ts [<part folder with moves.json>] [--only walk|stop|through|cost] [--targets 30]
 */
import { readFileSync, writeFileSync, mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import { homedir, tmpdir } from "node:os";
import { execFileSync } from "node:child_process";
import { Solid, unpack, type Pack } from "../src/solid.ts";
import { Drive, type Ground } from "../src/drive.ts";
import { START } from "../src/start.ts";

// her.ts has a constructor's parameter properties, which node strips only with this flag: once more with it
if (!process.execArgv.includes("--experimental-transform-types")) {
  try { execFileSync(process.execPath, ["--experimental-transform-types", "--no-warnings", ...process.execArgv, ...process.argv.slice(1)], { stdio: "inherit" }); } catch { process.exitCode = 1; }
  process.exit();
}
const { Her } = await import("../src/her.ts");

const args = process.argv.slice(2), opt = (k: string) => (args.includes(`--${k}`) ? args[args.indexOf(`--${k}`) + 1] : null), only = opt("only");
const dir = args.find((a, i) => !a.startsWith("--") && !args[i - 1]?.startsWith("--")) ?? join(homedir(), "scratch-ref/sf-drive/engine/parts/coupe");
const want = (n: string) => !only || only === n;
const say = (name: string, ok: boolean, what: string) => console.log(`${ok ? "ok  " : "FAIL"} ${name.padEnd(7)} ${what}`);
const ORIGIN = [830, 0, 2135];
const walkPath = "../export/coupe_walk.mjs";
const W = (await import(walkPath)) as {
  readSolid(b: Uint8Array): { circles: number[][]; boxes: number[][]; polys: number[][]; corners: number[] };
  openCells(m: unknown): { G: { x0: number; z0: number; step: number; n: number; h: Float32Array; k: Uint8Array }; shut: Uint8Array; reach: Uint8Array; start: number };
};

const json = JSON.parse(readFileSync(join(dir, "moves.json"), "utf8")) as { far: Pack };
const farBytes = readFileSync(join(dir, `moves.${json.far.file}`)), far = unpack(json.far, farBytes.buffer.slice(farBytes.byteOffset, farBytes.byteOffset + farBytes.length));
const solid = new Solid(far.solid), ground: Ground = { grids: far.grids, beyond: () => 0 };
const walkers = join(dir, "..", "walkers", "moves.json"), moves = JSON.parse(readFileSync(walkers, "utf8"));
const DT = 1 / 60;
const places: number[] = [];
/** what of her the test reads and sets (the camera's heading stands for the mouse) */
interface HerT { x: number; z: number; y: number; camYaw: number; place(x: number, z: number, yaw: number): void; step(dt: number, s: { ahead: number; side: number; run: boolean; jog: boolean }): void }

// ------------------------------------------------------------------------------------------------ walk
if (want("walk") || want("cost")) {
  const map = W.readSolid(far.solid!), { G, shut, reach, start } = W.openCells(map), N = G.n * G.n, n = G.n;
  const cellX = (c: number) => G.x0 + ((c % n) + 0.5) * G.step - ORIGIN[0], cellZ = (c: number) => G.z0 + (Math.floor(c / n) + 0.5) * G.step - ORIGIN[2];
  // targets: pavement she reaches, 20 to 300 m from the start, picked at random (always the same)
  let seed = 99;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  const pave: number[] = [];
  for (let c = 0; c < N; c++) if (reach[c] && G.k[c] === 3) { const d = Math.hypot(cellX(c) - cellX(start), cellZ(c) - cellZ(start)); if (d > 20 && d < 300) pave.push(c); }
  const count = Number(opt("targets") ?? 30), targets = Array.from({ length: count }, () => pave[Math.floor(rnd() * pave.length)]);
  // ways: the fewest cells (8 ways, not past a shut corner), from where she is
  const from = new Int32Array(N), q = new Int32Array(N);
  const open = (c: number) => c >= 0 && c < N && G.k[c] !== 255 && G.h[c] === G.h[c] && !shut[c];
  // a way keeps a cell more from what stands where it can (a corner of a house is not cut: her.ts tests a point ahead of her), else takes what is open
  const wide = new Uint8Array(N);
  for (let c = n; c < N - n; c++) if (open(c) && open(c - 1) && open(c + 1) && open(c - n) && open(c + n) && open(c - n - 1) && open(c - n + 1) && open(c + n - 1) && open(c + n + 1)) wide[c] = 1;
  const way = (a: number, b: number): number[] | null => wayBy(a, b, (c) => wide[c] === 1 || Math.abs((c % n) - (a % n)) + Math.abs(Math.floor(c / n) - Math.floor(a / n)) < 3 || Math.abs((c % n) - (b % n)) + Math.abs(Math.floor(c / n) - Math.floor(b / n)) < 3) ?? wayBy(a, b, open);
  const wayBy = (a: number, b: number, open: (c: number) => boolean): number[] | null => {
    from.fill(-1); let h = 0, t = 0; q[t++] = a; from[a] = a;
    while (h < t) {
      const c = q[h++];
      if (c === b) break;
      const i = c % n;
      for (const [di, dk] of [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]]) {
        if ((di < 0 && i === 0) || (di > 0 && i === n - 1)) continue;
        const d = c + di + dk * n;
        if (d < 0 || d >= N || !open(d) || from[d] >= 0 || (di && dk && (!open(c + di) || !open(c + dk * n)))) continue;
        from[d] = c; q[t++] = d;
      }
    }
    if (from[b] < 0) return null;
    const p = [b]; while (p[p.length - 1] !== a) p.push(from[p[p.length - 1]]);
    return p.reverse();
  };
  const her = new Her(ground, solid, moves) as unknown as HerT;
  her.place(START.x - ORIGIN[0], START.z - ORIGIN[2], (START.yaw * Math.PI) / 180);
  let reached = 0, walked = 0, seconds = 0, inside = 0, deepest = 0;
  const stuck: string[] = [];
  for (const target of targets) {
    // the open cell nearest her (pushed against a thing, her own cell may be shut)
    const hi = Math.floor((her.x + ORIGIN[0] - G.x0) / G.step), hk = Math.floor((her.z + ORIGIN[2] - G.z0) / G.step);
    let here = -1, hd = Infinity;
    for (let dk = -6; dk <= 6; dk++) for (let di = -6; di <= 6; di++) { const c = (hk + dk) * n + hi + di; if (open(c) && reach[c] && di * di + dk * dk < hd) { hd = di * di + dk * dk; here = c; } }
    const p = here < 0 ? null : way(here, target);
    if (!p) { stuck.push(`no way to ${(cellX(target) + ORIGIN[0]).toFixed(1)}, ${(cellZ(target) + ORIGIN[2]).toFixed(1)}`); continue; }
    const length = (p.length * G.step) / 1.1, limit = length / 0.7 + 20;
    let at = 0, t = 0, best = 0, since = 0, ok = false;
    while (t < limit) {
      // the cell of the way nearest her (looking a little ahead of the last one), and a point 1.5 m on as where she heads
      for (let j = at; j < Math.min(p.length, at + 40); j++) if (Math.hypot(cellX(p[j]) - her.x, cellZ(p[j]) - her.z) < Math.hypot(cellX(p[at]) - her.x, cellZ(p[at]) - her.z)) at = j;
      const aim = p[Math.min(p.length - 1, at + 6)];
      her.camYaw = Math.atan2(cellX(aim) - her.x, cellZ(aim) - her.z);
      const wx = her.x, wz = her.z;
      her.step(DT, { ahead: 1, side: 0, run: false, jog: false });
      walked += Math.hypot(her.x - wx, her.z - wz); t += DT;
      places.push(her.x, her.z, her.y);
      // left inside something?
      const k = solid.query(her.x, her.z, 0, 1, 0.25, 0.25, her.y + 0.1, her.y + 1.6, 1);
      for (let j = 0; j < k; j++) if (solid.touches[j].depth > 0.03) { inside++; deepest = Math.max(deepest, solid.touches[j].depth); break; }
      if (Math.hypot(cellX(target) - her.x, cellZ(target) - her.z) < 0.6) { ok = true; break; }
      if (at > best) { best = at; since = 0; } else if ((since += DT) > 8) break;
    }
    seconds += t;
    if (ok) reached++; else stuck.push(`stuck at ${(her.x + ORIGIN[0]).toFixed(1)}, ${(her.z + ORIGIN[2]).toFixed(1)} on the way to ${(cellX(target) + ORIGIN[0]).toFixed(1)}, ${(cellZ(target) + ORIGIN[2]).toFixed(1)} (${(best * G.step).toFixed(0)} of ${(p.length * G.step).toFixed(0)} cells' m)`);
  }
  if (want("walk")) {
    say("walk", reached >= count - 1 && inside === 0, `reached ${reached} of ${count} pavements (20 to 300 m from the start, ${pave.length} cells of pavement she reaches), ${walked.toFixed(0)} m in ${seconds.toFixed(0)} s; left inside something more than 3 cm in ${inside} frames (deepest ${deepest.toFixed(2)} m)`);
    for (const s of stuck) console.log(`        ${s}`);
  }
}

// ------------------------------------------------------------------------------------------------ stop
if (want("stop")) {
  // the light things nearest the start, and she walks at each from 2 m off
  const C = solid.circles, B = solid.boxes, nc = C.length / 5, sx = START.x - ORIGIN[0], sz = START.z - ORIGIN[2], things: [number, number, number, number][] = [];
  for (let k = solid.heavyCircles; k < nc; k++) things.push([C[k * 5], C[k * 5 + 1], C[k * 5 + 2], k]);
  for (let k = solid.heavyBoxes; k < B.length / 8; k++) things.push([B[k * 8], B[k * 8 + 1], Math.min(B[k * 8 + 2], B[k * 8 + 3]), nc + k]);
  things.sort((a, b) => Math.hypot(a[0] - sx, a[1] - sz) - Math.hypot(b[0] - sx, b[1] - sz));
  let tried = 0, stopped = 0, closest = Infinity;
  const fails: string[] = [];
  for (const [x, z, r] of things.slice(0, 40)) {
    // from the side where she stands free
    const her = new Her(ground, solid, moves) as unknown as HerT;
    let placed = false;
    for (let a = 0; a < 8 && !placed; a++) {
      const yaw = (a / 8) * 2 * Math.PI, px = x - Math.sin(yaw) * (r + 2), pz = z - Math.cos(yaw) * (r + 2);
      her.place(px, pz, yaw);
      const k = solid.query(px, pz, 0, 1, 0.6, 0.6, her.y + 0.1, her.y + 1.6, 1), line = solid.query((px + x) / 2, (pz + z) / 2, Math.sin(yaw), Math.cos(yaw), 0.6, 0.05, her.y + 0.1, her.y + 1.6, 1);
      if (!k && line <= 1 && !solid.inside(px, pz, her.y + 0.4)) placed = true;
    }
    if (!placed) continue;
    tried++;
    let near = Infinity;
    for (let t = 0; t < 4; t += DT) { her.camYaw = Math.atan2(x - her.x, z - her.z); her.step(DT, { ahead: 1, side: 0, run: false, jog: false }); near = Math.min(near, Math.hypot(her.x - x, her.z - z) - r); }
    closest = Math.min(closest, near);
    if (near > -0.05) stopped++; else fails.push(`at ${(x + ORIGIN[0]).toFixed(1)}, ${(z + ORIGIN[2]).toFixed(1)}: her middle came ${(-near).toFixed(2)} m into it`);
    if (tried >= 12) break;
  }
  say("stop", tried >= 8 && stopped === tried, `walked at ${tried} light things near the start: stopped at ${stopped}; her middle came at most ${Math.max(0, -closest).toFixed(2)} m inside one's outline (her radius keeps it out)`);
  for (const f of fails) console.log(`        ${f}`);
}

// ------------------------------------------------------------------------------------------------ through
if (want("through")) {
  // a flat street, a light thing (a café table, r 0.35) at 20 m and a heavy one (a bollard, r 0.15) at 40 m; SOL2 of two circles
  const head = new Uint32Array(13), f = new Float32Array(head.buffer);
  head.set([0x324c4f53, 2, 0, 0, 0]); f[5] = -50; f[6] = -50; f[7] = 200; head[8] = 1; head[9] = 1; head[10] = 1; head[11] = 0; f[12] = 0.02;
  const i16 = (a: number[]) => { const v = new Int16Array(a.length + (a.length & 1)); v.set(a); return new Uint8Array(v.buffer); };
  // circles: x, z, r, lo, hi as fields; the heavy one (0) first, then the light one (1); one cell holding both
  const bytes = Buffer.concat([new Uint8Array(head.buffer), i16([0, 0]), i16([2000, 1000]), new Uint8Array(new Uint16Array([150, 350]).buffer), i16([0, 0]), i16([120, 75]), i16([2]), new Uint8Array(new Uint16Array([0, 0, 0, 0]).buffer)]);
  // the list: shape << 2 | kind, rising, each its difference from the one before: 0 (circle 0), then 4 (circle 1)
  bytes.writeUInt16LE(0, bytes.length - 8); bytes.writeUInt16LE(4, bytes.length - 6);
  const S = new Solid(new Uint8Array(bytes)), car = new Drive(() => 0, S);
  car.place(0, -10, 0);
  const input = { gas: 0, brake: 0, steer: 0, hand: 0 };
  let before = 0, after = 0, knocks = 0, knock = 0, furthest = -Infinity, crash = 0;
  for (let t = 0; t < 20; t += DT) {
    const z = car.pose.z;
    input.gas = z < 5 ? 0.6 : 0;                                         // up to speed, then rolling
    car.step(DT, input);
    if (car.pose.z > 13 && car.pose.z < 14 && !before) before = car.pose.kmh;
    if (car.knock > 0) { knocks++; knock = car.knock; }
    if (car.pose.z > 23 && car.pose.z < 24 && !after) after = car.pose.kmh;
    crash = Math.max(crash, car.crash);
    furthest = Math.max(furthest, car.pose.z);
  }
  const lost = 1 - after / before;
  // rolling 10 m loses a little by itself: the same run with no light thing in the way
  const S0 = new Solid(null), c0 = new Drive(() => 0, S0); c0.place(0, -10, 0);
  let b0 = 0, a0 = 0;
  for (let t = 0; t < 8; t += DT) { input.gas = c0.pose.z < 5 ? 0.6 : 0; c0.step(DT, input); if (c0.pose.z > 13 && c0.pose.z < 14 && !b0) b0 = c0.pose.kmh; if (c0.pose.z > 23 && c0.pose.z < 24 && !a0) a0 = c0.pose.kmh; }
  const own = lost - (1 - a0 / b0);
  say("through", own > 0.04 && own < 0.11 && knocks === 1 && knock > 1.5 && crash > 1.5 && furthest < 40, `through a café table at ${before.toFixed(0)} km/h: ${(own * 100).toFixed(1)} % of the speed lost to it (rolling alone ${((1 - a0 / b0) * 100).toFixed(1)} %), ${knocks} knock of ${knock.toFixed(1)}; the bollard at 40 m after it stopped the car at ${furthest.toFixed(1)} m (its middle), knock ${crash.toFixed(1)} m/s`);
}

// ------------------------------------------------------------------------------------------------ cost
if (want("cost") && places.length) {
  const tmp = mkdtempSync(join(tmpdir(), "walk-cost-")), engine = join(import.meta.dirname, "..");
  try {
    writeFileSync(join(tmp, "places.bin"), new Float32Array(places));
    if (process.env.WALK_PLACES) writeFileSync(process.env.WALK_PLACES, new Float32Array(places));
    execFileSync(join(engine, "../node_modules/.bin/tsc"), ["--outDir", join(tmp, "js"), "--module", "esnext", "--target", "es2022", "--moduleResolution", "bundler", "--skipLibCheck", "--noCheck", "--rootDir", join(engine, "src"), join(engine, "src/solid.ts")], { stdio: "inherit", cwd: tmp });   // in a folder with no tsconfig.json, which tsc would not take with files named
    writeFileSync(join(tmp, "cost.mjs"), `
import { readFileSync } from "node:fs";
import { Solid, unpack } from "./js/solid.js";
const j = JSON.parse(readFileSync(${JSON.stringify(join(dir, "moves.json"))}, "utf8")), b = readFileSync(${JSON.stringify(join(dir, `moves.${json.far.file}`))});
const S = new Solid(unpack(j.far, b.buffer.slice(b.byteOffset, b.byteOffset + b.length)).solid);
const P = new Float32Array(readFileSync(${JSON.stringify(join(tmp, "places.bin"))}).buffer.slice(0));
const ask = (k) => { S.qx = P[k]; S.qz = P[k + 1]; S.qs = 0; S.qc = 1; S.qhl = 0.25; S.qhw = 0.25; S.qlo = P[k + 2] + 0.1; S.qhi = P[k + 2] + 1.6; S.qlight = 1; return S.ask(); };
for (let k = 0; k < P.length; k += 3) ask(k);
// each place three times five queries, the quickest five counting (what the query costs there, not the machine's other work); the slowest 500 places
// then once more with twenty-five tries each, as a pause of the machine's (another program, a collection) in all three tries of one place is no cost of the query
const best = (k, rounds) => { let b = Infinity; for (let round = 0; round < rounds; round++) { const a = performance.now(); for (let r = 0; r < 5; r++) ask(k); b = Math.min(b, (performance.now() - a) / 5); } return b; };
const t = [];
for (let k = 0; k < P.length; k += 3) t.push(best(k, 3));
const slow = t.map((v, i) => i).sort((a, b) => t[b] - t[a]).slice(0, 500);
for (const i of slow) t[i] = Math.min(t[i], best(i * 3, 25));
t.sort((a, b) => a - b);
const at = (p) => (t[Math.min(t.length - 1, Math.floor(t.length * p))] * 1000).toFixed(1);
console.log(JSON.stringify({ n: t.length, mean: (t.reduce((s, v) => s + v, 0) / t.length * 1000).toFixed(1), p50: at(0.5), p99: at(0.99), p999: at(0.999), max: at(1) }));
`);
    const r = JSON.parse(execFileSync(process.execPath, ["--jitless", join(tmp, "cost.mjs")], { encoding: "utf8" }).trim().split("\n").pop()!);
    say("cost", Number(r.max) < 50, `her query without JIT at ${r.n} places she walked: ${r.mean} us on average, ${r.p50} us (half), ${r.p99} us (99 %), ${r.p999} us (99.9 %), ${r.max} us at most (each place's quickest of three tries, the slowest 500 of twenty-five)`);
  } finally { rmSync(tmp, { recursive: true, force: true }); }
}
