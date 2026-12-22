#!/usr/bin/env node
/**
 * Part `coupe` without what nobody ever sees: the triangles that engine/export/coupe_seen.py found shut inside (behind the panels, under the bonnet,
 * inside the seats and the dash, the backs of parts that touch), and the corners that only they used. Everything else stays as it was: materials,
 * pictures, moving meshes, moves.json. Run it after coupe.mjs and coupe_seen.py:
 *   python engine/export/coupe_seen.py <parts>/coupe hidden.json 4
 *   node engine/export/coupe_trim.mjs --hidden hidden.json [--from <parts>/coupe] [--part coupe]
 * It writes <parts>/<part>.new and renames it into place (part.mjs). It trims only the part the list was made from: coupe_seen.py records that
 * part's part.bin size and checksum, and the trim refuses another.
 */
import { readFileSync, copyFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join, basename } from 'node:path';
import { Part, PARTS } from './part.mjs';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const NAME = arg('part', 'coupe'), FROM = arg('from', join(PARTS, NAME)), HIDDEN = arg('hidden');
if (!HIDDEN) throw new Error('--hidden <coupe_seen.py output> is needed');

const j = JSON.parse(readFileSync(join(FROM, 'part.json'), 'utf8')), bin = readFileSync(join(FROM, j.bin));
const hidden = JSON.parse(readFileSync(HIDDEN, 'utf8'));
const md5 = createHash('md5').update(bin).digest('hex');
if (hidden.bin.size !== bin.length || hidden.bin.md5 !== md5) throw new Error(`${HIDDEN} was made from another part.bin (${hidden.bin.size} ${hidden.bin.md5}; here ${bin.length} ${md5})`);

const view = (T, off, n) => new T(bin.buffer.slice(bin.byteOffset + off, bin.byteOffset + off + n * T.BYTES_PER_ELEMENT));
const part = new Part(NAME);
// the pictures, under the same names; the materials as they were
for (const m of j.materials) for (const k of ['color', 'detail', 'emissive', 'normal', 'orm']) if (typeof m[k] === 'string' && m[k].startsWith('tex/')) part.picture(join(FROM, m[k]), basename(m[k]));
for (const t of j.textures) if (typeof t.file === 'string' && t.file.startsWith('tex/')) part.picture(join(FROM, t.file), basename(t.file));
part.json.materials = j.materials; part.json.textures = j.textures; part.json.lights = j.lights;

let before = 0, after = 0;
const said = [];
for (const m of j.meshes) {
  const pos = view(Float32Array, m.pos, m.verts * 3), nrm = view(Float32Array, m.nrm, m.verts * 3), idx = view(Uint32Array, m.idx, m.tris * 3);
  const uv = m.uv !== undefined ? view(Float32Array, m.uv, m.verts * 2) : null, col = m.col !== undefined ? view(Uint8Array, m.col, m.verts * 4) : null;
  const x = m.x !== undefined ? view(Uint32Array, m.x, m.verts) : null, mats = m.mats !== undefined ? view(Uint16Array, m.mats, m.tris) : null;
  const gone = new Uint8Array(m.tris);
  for (const t of hidden.meshes[m.name] ?? []) gone[t] = 1;
  // the triangles that stay, and their corners renumbered in the order they come
  const keep = [], map = new Int32Array(m.verts).fill(-1), order = [];
  for (let t = 0; t < m.tris; t++) {
    if (gone[t]) continue;
    keep.push(t);
    for (let k = 0; k < 3; k++) { const v = idx[t * 3 + k]; if (map[v] < 0) { map[v] = order.length; order.push(v); } }
  }
  const n = order.length, P = new Float32Array(n * 3), N = new Float32Array(n * 3), U = uv && new Float32Array(n * 2), C = col && new Uint8Array(n * 4), X = x && new Uint32Array(n);
  order.forEach((v, i) => {
    for (let k = 0; k < 3; k++) { P[i * 3 + k] = pos[v * 3 + k]; N[i * 3 + k] = nrm[v * 3 + k]; }
    if (U) { U[i * 2] = uv[v * 2]; U[i * 2 + 1] = uv[v * 2 + 1]; }
    if (C) for (let k = 0; k < 4; k++) C[i * 4 + k] = col[v * 4 + k];
    if (X) X[i] = x[v];
  });
  const I = new Uint32Array(keep.length * 3), M = mats && new Uint16Array(keep.length);
  keep.forEach((t, i) => { for (let k = 0; k < 3; k++) I[i * 3 + k] = map[idx[t * 3 + k]]; if (M) M[i] = mats[t]; });
  part.mesh({ name: m.name, pos: P, nrm: N, uv: U ?? undefined, col: C ?? undefined, x: X ?? undefined, idx: I, ...(M ? { mats: M } : { mat: m.mat }) });
  before += m.tris; after += keep.length;
  said.push(`${m.name} ${m.tris} -> ${keep.length}`);
}
for (const i of j.instances) part.json.instances.push(i);
for (const k of Object.keys(j)) if (!(k in part.json)) part.json[k] = j[k];
part.json.trimmed = { hidden: before - after, by: 'engine/export/coupe_trim.mjs', from: md5 };
for (const f of [j.data, ...(j.files ?? [])]) if (f && existsSync(join(FROM, f))) copyFileSync(join(FROM, f), join(part.dir, f));
part.done();
console.log(`${NAME}: ${before} -> ${after} triangles (${said.join(', ')})`);
