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

const part = new Part('landmarks');
const pic = (ref) => (ref.startsWith('src:') ? part.picture(ref.slice(4), ref.slice(4).split('/').pop()) : part.picture(join(PREP, ref)));
for (const m of j.materials) {
  const out = { ...m };
  if (m.color) out.color = pic(m.color);
  if (m.detail) out.detail = pic(m.detail);
  part.material(out);
}
for (const m of j.meshes) {
  const a = { name: m.name, pos: view(Float32Array, m.pos, m.verts * 3), nrm: view(Float32Array, m.nrm, m.verts * 3), idx: view(Uint32Array, m.idx, m.tris * 3) };
  if (m.uv !== undefined) a.uv = view(Float32Array, m.uv, m.verts * 2);
  if (m.col !== undefined) a.col = view(Uint8Array, m.col, m.verts * 4);
  if (m.x !== undefined) a.x = view(Uint32Array, m.x, m.verts);
  if (m.mats !== undefined) a.mats = view(Uint16Array, m.mats, m.tris); else a.mat = m.mat;
  part.instance(part.mesh(a));
}
for (const l of j.lights ?? []) part.light(l);
part.done();
