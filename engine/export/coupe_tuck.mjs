#!/usr/bin/env node
/**
 * Part `coupe`: tucks the corners of its flat floor in under the bumpers. At its two ends the floor was as wide as amidships, while the bumpers draw in, so four dark points stuck out from under the car.
 * Run it after coupe_trim.mjs; a second time changes nothing.   node engine/export/coupe_tuck.mjs [<parts>/coupe]
 */
import { readFileSync, writeFileSync, renameSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';

const at = process.argv[2] ?? join(homedir(), 'scratch-ref/sf-drive/engine/parts/coupe'), j = JSON.parse(readFileSync(join(at, 'part.json'), 'utf8')), file = join(at, j.bin), bin = readFileSync(file), m = j.meshes.find((x) => x.name === 'coupe body');
const f = (T, off, n) => new T(bin.buffer, bin.byteOffset + off, n), pos = f(Float32Array, m.pos, m.verts * 3), idx = f(Uint32Array, m.idx, m.tris * 3), mats = f(Uint16Array, m.mats, m.tris), floor = j.materials.findIndex((x) => x.name === 'car_parts');
/** z from, z to, half the width the floor may have there (the bumper's lower edge, less two centimetres) */
const ENDS = [[-2.3, -1.95, 0.64], [-1.95, -1.78, 0.77], [1.9, 2.3, 0.665]]; let n = 0;
for (let t = 0; t < m.tris; t++) {
  if (mats[t] !== floor) continue; const v = [0, 1, 2].map((k) => idx[t * 3 + k] * 3); if (Math.max(...v.map((i) => pos[i + 1])) - Math.min(...v.map((i) => pos[i + 1])) > 0.03 || v.some((i) => pos[i + 1] > 0.26)) continue;
  const w = Math.max(...v.map((i) => pos[i])) - Math.min(...v.map((i) => pos[i])); if (w < 0.3) continue;      // the floor's own large pieces, not what hangs on it
  for (const i of v) for (const [a, b, most] of ENDS) if (pos[i + 2] >= a && pos[i + 2] < b && Math.abs(pos[i]) > most + 1e-5) { pos[i] = Math.sign(pos[i]) * most; n++; }
}
writeFileSync(`${file}.new`, bin); renameSync(`${file}.new`, file); console.log(`${n} corners tucked in`);
