/**
 * Where the crowd walks: stage/walks.bin, which walkers.mjs puts beside part walkers (moves_walkers.walks.bin; engine/src/crowd/net.ts reads it).
 *   node engine/export/walkers_net.mjs [stage folder]
 * round7's data/walks.bin (pipeline/walks.py: lines along the kerbs and over the crossings, joined at nodes) cut to the nine tiles of the block (an edge stays when all of it lies
 * within), in scene coordinates, its heights taken again from the city's ground as drawn (props_ground.mjs; where that has nothing, the round's own); the bus stops within; the
 * lights of the crossings as windows of green on the clock of part traffic (its `start` and `clear`, copied, so that both see the same green), each with the signal group it
 * belongs to; and what stands beside the lines (data/walks/{tile}.bin, pipeline/walk_things.py) on the edges kept. Run after parts ground and traffic.
 *
 * The file: u32 length of the head, the head (JSON, padded to 4 bytes): { edges, points, stops, nodes, things, lights: [[cycle, offset, [[from, seconds], ...]]], groups, start,
 * clear }; then per edge 32 bytes as walks.bin has them (nodes a, b: u32; first point: u32; points: u16; kind, shops: u8; light: i16; desks: u8; one byte free; x, z, y of the
 * first point: f32); per stop 20 bytes (x, y, z, heading, roof: f32); per point 10 bytes (x, z, y from the edge's first in cm: i16; free width left and right in dm, the
 * ground's tilt across in 1/500: i8; one byte free); per thing 16 bytes (edge: u32; from, to along it: f32; from, to across it in cm: i16), by edge and then by where it begins.
 */
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { ORIGIN, PARTS } from './part.mjs';
import { groundAt } from './props_ground.mjs';

const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const STAGE = process.argv[2] ?? join(homedir(), 'scratch-ref/sf-drive/work/walkers/stage');
/** The nine tiles round the block (traffic.mjs CENTRE, HALF), world metres. */
const CENTRE = [830, 2135], HALF = 384, BOX = [CENTRE[0] - HALF, CENTRE[1] - HALF, CENTRE[0] + HALF, CENTRE[1] + HALF];
const inside = (x, z) => x >= BOX[0] && x < BOX[2] && z >= BOX[1] && z < BOX[3];

// ---- the round's lines
const file = readFileSync(join(R7, 'data/walks.bin')), v = new DataView(file.buffer, file.byteOffset, file.byteLength), L = v.getUint32(0, true);
const head = JSON.parse(file.subarray(4, 4 + L).toString('utf8')), E = head.edges, P = head.points, e0 = 4 + L, s0 = e0 + E * 32, p0 = s0 + head.stops * 20;
const point = (i) => { const o = p0 + i * 10; return o; };
const keep = [], newEdge = new Int32Array(E).fill(-1), newNode = new Map(), newLight = new Map();
for (let e = 0; e < E; e++) {
  const o = e0 + e * 32, x = v.getFloat32(o + 20, true), z = v.getFloat32(o + 24, true), f = v.getUint32(o + 8, true), n = v.getUint16(o + 12, true);
  let all = true;
  for (let i = f; i < f + n && all; i++) { const q = point(i); all = inside(x + v.getInt16(q, true) / 100, z + v.getInt16(q + 2, true) / 100); }
  if (!all) continue;
  newEdge[e] = keep.length; keep.push(e);
  for (const k of [v.getUint32(o, true), v.getUint32(o + 4, true)]) if (!newNode.has(k)) newNode.set(k, newNode.size);
  const g = v.getInt16(o + 16, true); if (g >= 0 && !newLight.has(g)) newLight.set(g, newLight.size);
}

// ---- heights from the ground as drawn
const ground = groundAt([BOX[0] - 8, BOX[1] - 8, BOX[2] + 8, BOX[3] + 8]);
let drawn = 0, own = 0, moved = 0, most = 0;
const yAt = (x, z, y) => { const g = ground(x, z, y); if (g === null || Math.abs(g - y) > 3) { own++; return y; } drawn++; moved += Math.abs(g - y); most = Math.max(most, Math.abs(g - y)); return g; };

// ---- edges and points
const points = keep.reduce((s, e) => s + v.getUint16(e0 + e * 32 + 12, true), 0);
const edges = new DataView(new ArrayBuffer(keep.length * 32)), pts = new DataView(new ArrayBuffer(points * 10));
let at = 0;
keep.forEach((e, k) => {
  const o = e0 + e * 32, d = k * 32, x = v.getFloat32(o + 20, true), z = v.getFloat32(o + 24, true), y = v.getFloat32(o + 28, true), f = v.getUint32(o + 8, true), n = v.getUint16(o + 12, true);
  for (let b = 0; b < 32; b++) edges.setUint8(d + b, v.getUint8(o + b));
  edges.setUint32(d, newNode.get(v.getUint32(o, true)), true); edges.setUint32(d + 4, newNode.get(v.getUint32(o + 4, true)), true); edges.setUint32(d + 8, at, true);
  const g = v.getInt16(o + 16, true); edges.setInt16(d + 16, g < 0 ? -1 : newLight.get(g), true);
  let y0 = 0;
  for (let i = 0; i < n; i++) {
    const q = point(f + i), w = (at + i) * 10, px = x + v.getInt16(q, true) / 100, pz = z + v.getInt16(q + 2, true) / 100, py = yAt(px, pz, y + v.getInt16(q + 4, true) / 100);
    if (!i) { y0 = py; edges.setFloat32(d + 20, px - ORIGIN[0], true); edges.setFloat32(d + 24, pz - ORIGIN[2], true); edges.setFloat32(d + 28, py, true); }
    const bx = edges.getFloat32(d + 20, true) + ORIGIN[0], bz = edges.getFloat32(d + 24, true) + ORIGIN[2];
    pts.setInt16(w, Math.round((px - bx) * 100), true); pts.setInt16(w + 2, Math.round((pz - bz) * 100), true); pts.setInt16(w + 4, Math.round((py - y0) * 100), true);
    for (let b = 6; b < 10; b++) pts.setUint8(w + b, v.getUint8(q + b));
  }
  at += n;
});

// ---- bus stops
const stops = [];
for (let i = 0; i < head.stops; i++) {
  const o = s0 + i * 20, x = v.getFloat32(o, true), z = v.getFloat32(o + 8, true);
  if (inside(x, z)) stops.push([x - ORIGIN[0], yAt(x, z, v.getFloat32(o + 4, true)), z - ORIGIN[2], v.getFloat32(o + 12, true), v.getFloat32(o + 16, true)]);
}

// ---- lights: walks.bin's windows, and the group each is (the people's approaches of signals.json with the same windows); the clock of part traffic
const sig = JSON.parse(readFileSync(join(R7, 'data/signals.json'), 'utf8')), byWindows = new Map();
for (const p of sig.intersections) {
  const plan = new Map(); let t = 0;
  for (const q of p.phases) { for (const k of q.approaches) (plan.get(String(k)) ?? plan.set(String(k), []).get(String(k))).push([Math.round(t * 10) / 10, q.green]); t += q.green + q.yellow + q.allred; }
  for (const [k, w] of plan) { const key = JSON.stringify([p.cycle, p.offset, w]); if (!byWindows.has(key)) byWindows.set(key, k); }
}
const lights = [...newLight.keys()].map((g) => head.lights[g]), groups = lights.map((l) => byWindows.get(JSON.stringify(l)) ?? null);
const tj = join(PARTS, 'traffic', 'moves.json'), traffic = existsSync(tj) ? JSON.parse(readFileSync(tj, 'utf8')) : null;
if (!traffic) console.log(`no ${tj}: the lights keep the clock at 0`);

// ---- what stands beside the lines
const things = [];
for (let j = Math.floor(BOX[1] / 256); j <= Math.floor((BOX[3] - 1) / 256); j++) for (let i = Math.floor(BOX[0] / 256); i <= Math.floor((BOX[2] - 1) / 256); i++) {
  const f = join(R7, `data/walks/${i}_${j}.bin`); if (!existsSync(f)) continue;
  const b = readFileSync(f), w = new DataView(b.buffer, b.byteOffset, b.byteLength);
  if (b.length < 8 || w.getUint32(0, true) !== P) { console.log(`${f}: of other lines, left out`); continue; }
  for (let k = 0, o = 8; k < w.getUint32(4, true); k++, o += 16) { const e = newEdge[w.getUint32(o, true)]; if (e >= 0) things.push([e, w.getFloat32(o + 4, true), w.getFloat32(o + 8, true), w.getInt16(o + 12, true), w.getInt16(o + 14, true)]); }
}
things.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
const tv = new DataView(new ArrayBuffer(things.length * 16));
things.forEach((t, k) => { const o = k * 16; tv.setUint32(o, t[0], true); tv.setFloat32(o + 4, t[1], true); tv.setFloat32(o + 8, t[2], true); tv.setInt16(o + 12, t[3], true); tv.setInt16(o + 14, t[4], true); });

// ---- the file
const sv = new DataView(new ArrayBuffer(stops.length * 20));
stops.forEach((s, k) => s.forEach((x, i) => sv.setFloat32(k * 20 + i * 4, x, true)));
let json = Buffer.from(JSON.stringify({ edges: keep.length, points, stops: stops.length, nodes: newNode.size, things: things.length, lights, groups, start: traffic?.start ?? 0, clear: traffic?.clear ?? 11 }));
json = Buffer.concat([json, Buffer.alloc(-json.length & 3, 32)]);
const len = Buffer.alloc(4); len.writeUInt32LE(json.length);
const pad = Buffer.alloc(-(points * 10) & 3);
const out = Buffer.concat([len, json, Buffer.from(edges.buffer), Buffer.from(sv.buffer), Buffer.from(pts.buffer), pad, Buffer.from(tv.buffer)]);
writeFileSync(join(STAGE, 'walks.bin'), out);
const kinds = [0, 0, 0]; keep.forEach((e) => kinds[v.getUint8(e0 + e * 32 + 14)]++);
console.log(`walks.bin: ${keep.length} of ${E} edges (pavement ${kinds[0]}, crossings ${kinds[1]}, unpainted ${kinds[2]}), ${points} points, ${newNode.size} nodes, ${stops.length} stops, ${lights.length} lights (${groups.filter(Boolean).length} with their group), ${things.length} things; heights from the ground as drawn at ${drawn} points (moved ${(moved / Math.max(1, drawn) * 100).toFixed(1)} cm on average, ${(most * 100).toFixed(0)} cm at most), the round's own at ${own}; ${(out.length / 1e6).toFixed(2)} MB`);
