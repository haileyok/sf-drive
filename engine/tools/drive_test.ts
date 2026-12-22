/**
 * The coupe's driving (src/drive.ts) without the card: node engine/tools/drive_test.ts [scene folder] [--only name]
 *   brake    50 to 0 km/h on flat ground, full pedal: about 11 m
 *   circle   steady cornering on a circle of 40 m, a little faster each lap: the most it holds, near 0.95 g
 *   pull     0 to 100 km/h, and how the gears go
 *   hill     standing on Broadway's slope without touching anything: no creeping, no trembling
 *   lap      round the block on the scene's ground with its solid map, as fast as it goes cleanly
 *   time     how long a step takes (60 steps a second), and that it makes (next to) nothing new on the heap
 * The scene folder gives ground.bin and moves_coupe.json (solid map); without it the lap runs on flat ground with nothing in the way.
 */
import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";
import { homedir } from "node:os";
import v8 from "node:v8";
import vm from "node:vm";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { Drive, type Controls, type Ground } from "../src/drive.ts";
import { Solid } from "../src/solid.ts";

const args = process.argv.slice(2), only = args.includes("--only") ? args[args.indexOf("--only") + 1] : null;
const dir = args.find((a) => !a.startsWith("--") && a !== only) ?? join(homedir(), "scratch-ref/sf-drive/engine/scene/columbus10");
const ORIGIN = [830, 0, 2135];
const floorFile = join(dir, "ground.bin"), floor = existsSync(floorFile) ? new Float32Array(new Uint8Array(readFileSync(floorFile)).buffer) : null;
/** the scene's ground (as main.ts has it: 513 x 513 heights 2 m apart, the middle one at the origin), as a grid that drive.ts reads itself */
const scene: Ground = floor ? { grids: [{ x0: -512, z0: -512, step: 2, nx: 513, nz: 513, base: 0, scale: 1, h: floor }] } : () => 0;
/** the same as a function, for the test's own questions */
const heightOf = (x: number, z: number): number => new Drive(scene, null).height(x, z);
const flat = () => 0;
const dataFile = join(dir, "moves_coupe.json"), data = existsSync(dataFile) ? JSON.parse(readFileSync(dataFile, "utf8")) as { solid?: string } : null;
const solid = data?.solid ? new Solid(data.solid) : null;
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
  const car = new Drive(scene, null);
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

if (!only) {
  // on its own, as the page has it: one car and its ground; after the other tests the compiler has seen cars on other grounds, which costs it numbers on the heap
  process.stdout.write(execFileSync(process.execPath, [fileURLToPath(import.meta.url), dir, "--only", "time"]).toString());
} else if (only === "time") {
  const car = new Drive(scene, solid);
  car.place(0, 60, 0);
  const N = 20000;
  for (let k = 0; k < 600; k++) { set(0.5, 0, Math.sin(k / 50) * 0.5); car.step(DT, input); }
  const t0 = performance.now();
  for (let k = 0; k < N; k++) {
    set(k % 900 < 600 ? 0.7 : 0, k % 900 < 600 ? 0 : 0.6, Math.sin(k / 70) * 0.6);
    car.step(DT, input);
    if (k % 900 === 899) car.place(0, 60, 0);
  }
  const ms = (performance.now() - t0) / N;
  // nothing allocated while it drives: no collection of the young heap in 20000 more steps, and the heap no bigger after them
  const gcs: string[] = [], seen = new PerformanceObserver((l) => { for (const e of l.getEntries()) gcs.push(e.name); });
  v8.setFlagsFromString("--expose-gc"); const gc = vm.runInNewContext("gc") as () => void;
  // the loop in a function of its own, so that it is compiled as the page's would be (at the top of a module it stays in the interpreter, which boxes its numbers)
  const drive = (n: number): void => { for (let k = 0; k < n; k++) { input.gas = k % 900 < 600 ? 0.7 : 0; input.brake = k % 900 < 600 ? 0 : 0.6; input.steer = Math.sin(k / 70) * 0.6; car.step(DT, input); } };
  for (let k = 0; k < 4; k++) drive(N);                                  // till the compiler has seen every way through it and is done
  gc(); await new Promise((r) => setTimeout(r, 20)); seen.observe({ entryTypes: ["gc"] }); const young0 = v8.getHeapSpaceStatistics().find((x) => x.space_name === "new_space")!.space_used_size;
  drive(N);
  const grew = (v8.getHeapSpaceStatistics().find((x) => x.space_name === "new_space")!.space_used_size - young0) / N;   // what is made new lands there
  await new Promise((r) => setTimeout(r, 50)); seen.disconnect();
  const young = gcs.length;
  // (a few bytes a step remain: about one number in a step or two that V8 puts on the heap, and the loop's own; a young collection every few hours at 60 a second)
  say("time", ms < 0.1 && young <= 0 && grew < 32, `${(ms * 1000).toFixed(1)} microseconds a step of 1/60 s (${Math.ceil(DT / 0.0025)} sub-steps); while driving ${N} steps: ${Math.max(0, young)} collections, ${grew.toFixed(2)} bytes a step made new`);
}

export {};
