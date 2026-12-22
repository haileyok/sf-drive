/** Part `landmarks`, step 2 of 2: what landmarks_prep.py put together, written with part.mjs.
 *    python engine/export/landmarks_prep.py [dump] [prep]  &&  node engine/export/landmarks.mjs [prep]
 * The landmarks of blender/landmarks at their finest (one mesh each, scene coordinates, identity instance), the far land with the bay, the bridge,
 * the lights of the heroes. */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Part } from './part.mjs';

const PREP = process.argv[2] ?? join(homedir(), 'scratch-ref/sf-drive/work/landmarks/eng/prep');
const j = JSON.parse(readFileSync(join(PREP, 'prep.json'), 'utf8'));
const bin = readFileSync(join(PREP, 'prep.bin'));
const view = (T, at, n) => new T(bin.buffer.slice(bin.byteOffset + at, bin.byteOffset + at + n * T.BYTES_PER_ELEMENT));

/** One part: the meshes given, with only the materials they use (renumbered), and the lights given. */
function write(name, meshes, lights) {
  const part = new Part(name), pic = (ref) => (ref.startsWith('src:') ? part.picture(ref.slice(4), ref.slice(4).split('/').pop()) : part.picture(join(PREP, ref)));
  const used = new Map(), own = (k) => { if (!used.has(k)) { const m = j.materials[k], out = { ...m }; if (m.color) out.color = pic(m.color); if (m.detail) out.detail = pic(m.detail); used.set(k, part.material(out)); } return used.get(k); };
  let tris = 0;
  for (const m of meshes) {
    const a = { name: m.name, pos: view(Float32Array, m.pos, m.verts * 3), nrm: view(Float32Array, m.nrm, m.verts * 3), idx: view(Uint32Array, m.idx, m.tris * 3) };
    if (m.uv !== undefined) a.uv = view(Float32Array, m.uv, m.verts * 2);
    if (m.col !== undefined) a.col = view(Uint8Array, m.col, m.verts * 4);
    if (m.x !== undefined) a.x = view(Uint32Array, m.x, m.verts);
    if (m.mats !== undefined) a.mats = view(Uint16Array, m.mats, m.tris).map(own); else a.mat = own(m.mat);
    part.instance(part.mesh(a)); tris += m.tris;
  }
  for (const l of lights) part.light(l);
  part.done(); console.log(`${name}: ${meshes.length} meshes, ${(tris / 1e6).toFixed(2)} M triangles, ${used.size} materials, ${lights.length} lights`);
}

// the whole as one part (as before), and by the city's tiles (CONTRACT.md "Tiles of the city"): a landmark in the tile of its origin when that
// is one of the 3 x 3 round the middle, else and all the rest (far land, bay, bridge, far lights) in landmarks@far; a light in the tile it stands in
const tile = (x, z) => { const i = Math.round(x / 256), k = Math.round(z / 256); return Math.abs(i) <= 1 && Math.abs(k) <= 1 ? `landmarks@${i}_${k}` : 'landmarks@far'; };
if (!process.argv.includes('--tiles-only')) write('landmarks', j.meshes, j.lights ?? []);
const groups = new Map(), lightsOf = new Map(), put = (g, m, to) => { if (!to.has(g)) to.set(g, []); to.get(g).push(m); };
for (const m of j.meshes) put(m.at ? tile(m.at[0], m.at[1]) : 'landmarks@far', m, groups);
for (const l of j.lights ?? []) put(groups.has(tile(l.pos[0], l.pos[2])) ? tile(l.pos[0], l.pos[2]) : 'landmarks@far', l, lightsOf);
for (const [g, ms] of groups) write(g, ms, lightsOf.get(g) ?? []);
