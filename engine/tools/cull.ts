/** Leaves out of a packed scene what tools/mark.mjs never saw.   node engine/tools/cull.ts <scene> <new scene> */
import { readFileSync, writeFileSync, mkdirSync, rmSync, renameSync, existsSync, linkSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { homedir } from 'node:os';
const BASE = process.env.SF_ENGINE ?? join(homedir(), 'scratch-ref/sf-drive/engine'), [a, b] = process.argv.slice(2), from = join(BASE, 'scene', a), to = join(BASE, 'scene', b), tmp = `${to}.new`;
const load = (f: string) => { const x = readFileSync(join(from, f)); return new Uint32Array(x.buffer, x.byteOffset, x.byteLength >> 2); }, save = (f: string, x: Uint32Array) => writeFileSync(join(tmp, f), new Uint8Array(x.buffer, x.byteOffset, x.byteLength));
const T = load('tris.bin'), V = load('verts.bin'), M = load('meshes.bin'), P = load('place.bin'), K = load('marks.bin'), nt = T.length / 4, bits = Math.ceil(nt / 16 / 32) * 32, seen = (i: number) => (K[i >> 5] >>> (i & 31)) & 1;
rmSync(tmp, { recursive: true, force: true }); mkdirSync(tmp, { recursive: true });
const number = new Int32Array(V.length / 8).fill(-1), t2 = new Uint32Array(T.length), order = new Uint32Array(V.length / 8), m2: number[] = [], p2: number[] = [], mesh = new Int32Array(M.length / 2).fill(-1); let n = 0, nv = 0;
for (let m = 0; m < M.length / 2; m++) {
  const first = n; for (let i = M[m * 2]; i < M[m * 2] + M[m * 2 + 1]; i++) if (seen(i >> 4)) { for (let c = 0; c < 3; c++) { const v = T[i * 4 + c]; if (number[v] < 0) { number[v] = nv; order[nv++] = v; } t2[n * 4 + c] = number[v]; } t2[n * 4 + 3] = T[i * 4 + 3]; n++; }
  if (n > first) { mesh[m] = m2.length / 2; m2.push(first, n - first); }
}
let gone = 0; for (let i = 0; i < P.length / 16; i++) { const m = mesh[P[i * 16 + 12]]; if (m < 0 || !seen(bits + i)) { gone++; continue; } const o = P.subarray(i * 16, i * 16 + 16); p2.push(...o.subarray(0, 12), m, o[13], o[14], o[15]); }
const v2 = new Uint32Array(nv * 8); for (let i = 0; i < nv; i++) v2.set(V.subarray(order[i] * 8, order[i] * 8 + 8), i * 8);
save('tris.bin', t2.subarray(0, n * 4)); save('verts.bin', v2); save('meshes.bin', Uint32Array.from(m2)); save('place.bin', Uint32Array.from(p2));
const json = JSON.parse(readFileSync(join(from, 'scene.json'), 'utf8')); for (const f of ['mats.bin', 'recs.bin', 'texrefs.bin', 'ground.bin', ...json.classes.map((c: number) => `tex_${c}.bin`)]) linkSync(join(from, f), join(tmp, f));
writeFileSync(join(tmp, 'scene.json'), JSON.stringify({ ...json, scene: b, tris: n, verts: nv, instances: p2.length / 16 }));
console.log(`${(n / 1e6).toFixed(2)} of ${(nt / 1e6).toFixed(2)} M triangles, ${(nv / 1e6).toFixed(2)} of ${(V.length / 8e6).toFixed(2)} M corners, ${p2.length / 16} things, ${gone} gone`);
execFileSync(join(BASE, 'bin/bvh'), [tmp], { stdio: 'inherit' }); if (existsSync(to)) { rmSync(`${to}.old`, { recursive: true, force: true }); renameSync(to, `${to}.old`); } renameSync(tmp, to);
