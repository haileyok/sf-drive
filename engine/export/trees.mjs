/** Part `trees@i_j`, second half: writes what engine/export/trees.py made ready (stage.json, stage.bin, rows.json, pictures) as a part of the scene.
 *    node engine/export/trees.mjs <stage folder of the tile>        SF_PARTS=<folder> writes elsewhere
 * Each tree stands on GROUND's surface at its foot (its bed in ring A) and is turned so that the look's +x, where it is pruned high over the road,
 * points over the kerb: the direction in which the ground steps down by more than 7 cm within 3.5 m of the trunk. In a tile whose ground GROUND
 * has made, trees.py has done both from the tile's ground.bin (rows with ground: 'tile', y and kerb). */
import { readFileSync, linkSync, copyFileSync } from 'node:fs';
import { join, basename } from 'node:path';
import { homedir } from 'node:os';
import { Part, ORIGIN } from './part.mjs';
import { groundAt } from './props_ground.mjs';

const dir = process.argv[2] ?? join(homedir(), 'scratch-ref/sf-drive/work/items/trees/stage');
const S = JSON.parse(readFileSync(join(dir, 'stage.json'), 'utf8'));
const rows = JSON.parse(readFileSync(join(dir, 'rows.json'), 'utf8'));
let bin = readFileSync(join(dir, S.bin));
if (bin.byteOffset % 16) bin = Buffer.from(bin);
const view = (T, off, n) => new T(bin.buffer, bin.byteOffset + off, n);

const part = new Part(S.part ?? 'trees');
// the library's pictures (bark sets, leaf sheets) are the same file in every tile: linked, not copied (the city keeps pictures by content)
part.picture = function (file, as = basename(file)) {
  const key = `${file}>${as}`;
  if (!this.known.has(key)) {
    const to = join(this.dir, 'tex', as);
    try { linkSync(file, to); } catch { copyFileSync(file, to); }
    this.known.set(key, `tex/${as}`);
  }
  return this.known.get(key);
};
const pic = (file) => part.picture(file, `trees_${basename(file)}`);
for (const m of S.materials) {
  for (const k of ['color', 'height']) if (typeof m[k] === 'string') m[k] = pic(m[k]);
  if (typeof m.detail === 'string') m.detail = pic(m.detail);
  else if (m.detail) m.detail = { ...m.detail, normal: pic(m.detail.normal), rough: [pic(m.detail.rough[0]), m.detail.rough[1]] };
  part.material(m);
}
for (const m of S.meshes) {
  part.mesh({
    name: m.name,
    pos: view(Float32Array, m.pos, m.verts * 3), nrm: view(Float32Array, m.nrm, m.verts * 3), uv: view(Float32Array, m.uv, m.verts * 2),
    col: view(Uint8Array, m.col, m.verts * 4), x: view(Uint32Array, m.x, m.verts), idx: view(Uint32Array, m.idx, m.tris * 3), mats: view(Uint16Array, m.mats, m.tris),
  });
}

const xs = rows.map((r) => r.x), zs = rows.map((r) => r.z);
// GROUND's surface (its tiles' heights where it has them), only when a row has no height of its own (trees_city.py gives every row one)
let ground = rows.every((r) => r.ground === 'tile') ? null : groundAt([Math.min(...xs) - 10, Math.min(...zs) - 10, Math.max(...xs) + 10, Math.max(...zs) + 10]);
/** the way to the kerb: [dx, dz] or null */
function kerb(x, z, y0) {
  const drops = [];
  for (let k = 0; k < 24; k++) {
    const a = (k / 24) * 2 * Math.PI, dx = Math.cos(a), dz = Math.sin(a);
    let prev = ground(x + dx * 0.6, z + dz * 0.6, y0), most = 0;
    for (let r = 0.85; r <= 3.5; r += 0.25) {
      const h = ground(x + dx * r, z + dz * r, y0);
      if (h !== null && prev !== null) most = Math.max(most, prev - h);
      prev = h;
    }
    drops.push([most, dx, dz]);
  }
  const top = Math.max(...drops.map((d) => d[0]));
  if (top < 0.07) return null;
  let sx = 0, sz = 0;
  for (const [d, dx, dz] of drops) if (d > top * 0.7) { sx += dx * d; sz += dz * d; }
  const l = Math.hypot(sx, sz);
  return l > 1e-6 ? [sx / l, sz / l] : null;
}
const tally = { kerb: 0, 'no kerb found': 0, park: 0, "on the tile's ground": 0, 'on the ground part': 0, 'off it': 0 };
let drawn = 0;
for (const r of rows) {
  // trees.py stood a tree of a tile on GROUND's ground.bin (in its well on the soil) and found the way to the road there: r.ground = 'tile'
  const own = r.ground === 'tile';
  const g = own ? r.y : r.y === null ? ground(r.x, r.z) : ground(r.x, r.z, r.y);
  const on = own || (g !== null && (r.y === null || Math.abs(g - r.y) < 0.6));   // a park tree has no height of its own: it takes the ground's
  const y = on ? g : r.y ?? 0;
  tally[own ? "on the tile's ground" : on ? 'on the ground part' : 'off it']++;
  let k = r.park ? null : own ? r.kerb : kerb(r.x, r.z, y);
  tally[k ? 'kerb' : r.park ? 'park' : 'no kerb found']++;
  if (!k) k = [Math.cos(r.heading), -Math.sin(r.heading)];
  const s = r.scale, [kx, kz] = k;
  // the look's x to the kerb, y up, z = x turned a quarter to the left (the frame is left-handed): rows of a 3x4 matrix
  const m = [kx * s, 0, -kz * s, r.x - ORIGIN[0], 0, s, 0, y - 0.0 - ORIGIN[1], kz * s, 0, kx * s, r.z - ORIGIN[2]];
  part.instance(r.mesh, m);
  drawn += S.meshes[r.mesh].tris;
}
part.json.info = { ...S.info, placing: tally, 'drawn triangles': drawn };
part.done();
console.log(`trees: ${S.meshes.length} looks, ${rows.length} trees, ${(S.meshes.reduce((a, m) => a + m.tris, 0) / 1e6).toFixed(2)} M unique triangles, ${(drawn / 1e6).toFixed(1)} M drawn`, JSON.stringify(tally));
