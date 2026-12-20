// halts.mjs <data folder>: where buses stop on each lane, data/halts.json {lane: [metres from its start to the bus's nose, ...]}, from the stops people wait at (data/walks.bin).
// Run after turns.py and walks.py.
import { readFileSync, writeFileSync } from "node:fs";
const [data] = process.argv.slice(2);
const { Network, at } = await import("../src/world/traffic/network.ts");
const read = (f) => JSON.parse(readFileSync(`${data}/${f}.json`)), n = new Network(read("roadgraph"), read("signals").intersections.flatMap((i) => i.approaches ?? []));
const b = readFileSync(`${data}/walks.bin`), l = b.readUInt32LE(0), head = JSON.parse(b.subarray(4, 4 + l)), s0 = 4 + l + head.edges * 32;
const CELL = 64, grid = new Map(), key = (x, z) => `${Math.floor(x / CELL)}_${Math.floor(z / CELL)}`, p = { x: 0, z: 0, dx: 0, dz: 0 };
for (const w of n.lanes) for (let s = 0; s <= w.len; s += 1) { at(w, s, p); const k = key(p.x, p.z); (grid.get(k) ?? grid.set(k, []).get(k)).push([w, s, p.x, p.z, p.dx, p.dz]); }
const out = {}; let far = 0, both = 0, kept = 0;
for (let i = 0; i < head.stops; i++) {
  const o = s0 + i * 20, x = b.readFloatLE(o), z = b.readFloatLE(o + 8); let best = 9, hit = null;
  for (let a = -1; a <= 1; a++) for (let c = -1; c <= 1; c++) for (const q of grid.get(key(x + a * CELL, z + c * CELL)) ?? []) {
    const ex = x - q[2], ez = z - q[3], d = Math.hypot(ex, ez), right = ex * q[5] - ez * q[4];                         // the kerb is on the right
    if (right > 0.8 && d < best && q[0].len > 16) { best = d; hit = q; }
  }
  if (!hit) { far++; continue; }
  const [w, s] = hit, nose = Math.min(w.lane.stop, Math.max(15, s + 1.5)), have = (out[w.lane.name] ??= []);
  if (have.some((h) => Math.abs(h - nose) < 30)) { both++; continue; }
  have.push(+nose.toFixed(1)); have.sort((u, v) => u - v); kept++;
}
writeFileSync(`${data}/halts.json`, JSON.stringify(out)); console.log(`${head.stops} poles and shelters: ${kept} stops on ${Object.keys(out).length} lanes, ${both} were the same stop, ${far} without a lane beside them`);
