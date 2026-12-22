/** Part `items`, second half: writes what engine/export/items.py made ready (stage.json, stage.bin, labels) as a part of the scene.
 *    node engine/export/items.mjs [stage folder]        SF_PARTS=<folder> writes elsewhere */
import { readFileSync } from 'node:fs';
import { join, basename } from 'node:path';
import { homedir } from 'node:os';
import { Part } from './part.mjs';

const dir = process.argv[2] ?? join(homedir(), 'scratch-ref/sf-drive/work/items/engine/stage');
const S = JSON.parse(readFileSync(join(dir, 'stage.json'), 'utf8'));
let bin = readFileSync(join(dir, S.bin));
if (bin.byteOffset % 16) bin = Buffer.from(bin);            // typed arrays want their start aligned
const view = (T, off, n) => new T(bin.buffer, bin.byteOffset + off, n);

const part = new Part(S.part ?? 'items');
// pictures: the surfaces by their layer number, the labels by their own names
const as = (file) => (file.includes('/tex/lab/') ? `lab_${basename(file)}` : `items_${basename(file)}`);
for (const m of S.materials) {
  for (const k of ['color', 'detail', 'height', 'emissive']) if (m[k]) m[k] = part.picture(m[k], as(m[k]));
  part.material(m);
}
for (const t of S.textures) part.texture(part.picture(t.file, as(t.file)), t.use);
for (const m of S.meshes) {
  part.mesh({
    name: m.name,
    pos: view(Float32Array, m.pos, m.verts * 3), nrm: view(Float32Array, m.nrm, m.verts * 3), uv: view(Float32Array, m.uv, m.verts * 2),
    col: view(Uint8Array, m.col, m.verts * 4), x: view(Uint32Array, m.x, m.verts), idx: view(Uint32Array, m.idx, m.tris * 3), mats: view(Uint16Array, m.mats, m.tris),
  });
}
for (const i of S.instances) part.instance(i.mesh, i.m, { x: i.x });
for (const l of S.lights) part.light(l);
part.json.info = S.info;
part.done();
