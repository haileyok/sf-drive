/**
 * Makes a packed scene small enough for the line: corners in 24 bytes, triangles in 8, in the order of the search tree, everything through brotli, pictures as AVIF. The page
 * unpacks it on the graphics card (wgsl/unpack.wgsl, wgsl/pictures.wgsl).   node engine/tools/ship.ts <scene> [--quality 72]
 */
import { readFileSync, writeFileSync, mkdirSync, rmSync, renameSync, existsSync, copyFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { brotliCompress, constants } from 'node:zlib';
import { promisify } from 'node:util';

const BASE = process.env.SF_ENGINE ?? join(homedir(), 'scratch-ref/sf-drive/engine'), PARTS = process.env.SF_PARTS ?? join(BASE, 'parts');
const name = process.argv[2], qa = process.argv.indexOf('--quality'), quality = qa < 0 ? '72' : process.argv[qa + 1], from = join(BASE, 'scene', name), to = join(BASE, 'ship', name), tmp = `${to}.new`;
const t0 = performance.now(), say = (s: string) => console.log(`${((performance.now() - t0) / 1000).toFixed(1).padStart(6)} s  ${s}`);
const load = (f: string) => { const b = readFileSync(join(from, f)); return new Uint32Array(b.buffer, b.byteOffset, b.byteLength >> 2); };
rmSync(tmp, { recursive: true, force: true }); mkdirSync(join(tmp, 'pic'), { recursive: true });
const squeeze = promisify(brotliCompress), sizes: Record<string, [number, number]> = {}, jobs: Promise<void>[] = [];
/** Words go in four planes, lowest bytes first: what is alike lies together. */
const put = (f: string, a: Uint32Array, planes = true) => {
  const n = a.length, b = new Uint8Array(n * 4); if (planes) for (let i = 0; i < n; i++) { const v = a[i]; b[i] = v; b[n + i] = v >>> 8; b[n * 2 + i] = v >>> 16; b[n * 3 + i] = v >>> 24; } else b.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
  jobs.push(squeeze(b, { params: { [constants.BROTLI_PARAM_QUALITY]: 7, [constants.BROTLI_PARAM_LGWIN]: 24, [constants.BROTLI_PARAM_SIZE_HINT]: b.length } }).then((z) => { writeFileSync(join(tmp, `${f}.bin.br`), z); writeFileSync(join(tmp, `${f}.bin`), ''); sizes[f] = [b.length, z.length]; }));
};
const json = JSON.parse(readFileSync(join(from, 'scene.json'), 'utf8')), V = load('verts.bin'), Vf = new Float32Array(V.buffer, V.byteOffset, V.length), T = load('tris.bin'), B = load('btris.bin');

// triangles in the order in which the trees name them, corners in the order in which the triangles do
// corners that are the same in everything are one
const same = new Uint32Array(V.length / 8), table = new Int32Array(1 << 26).fill(-1); let twins = 0;
for (let i = 0; i < same.length; i++) {
  const o = i * 8; let h = 0; for (let k = 0; k < 8; k++) { h = Math.imul(h ^ V[o + k], 0x9e3779b1); h ^= h >>> 15; } h &= table.length - 1;
  for (;;) { const j = table[h]; if (j < 0) { table[h] = i; same[i] = i; break; } const q = j * 8; let k = 0; while (k < 8 && V[q + k] === V[o + k]) k++; if (k === 8) { same[i] = j; twins++; break; } h = (h + 1) & (table.length - 1); }
}
say(`${(twins / 1e6).toFixed(2)} M corners were there twice`);
const nt = B.length / 12, number = new Int32Array(V.length / 8).fill(-1), order: Uint32Array = new Uint32Array(V.length / 8); let nv = 0; const tri = new Uint32Array(nt * 4);
for (let i = 0; i < nt; i++) { const o = B[i * 12 + 11] * 4; for (let c = 0; c < 3; c++) { const v = same[T[o + c]]; if (number[v] < 0) { number[v] = nv; order[nv++] = v; } tri[i * 4 + c] = number[v]; } tri[i * 4 + 3] = T[o + 3]; }
// a triangle that lies in two leaves is written twice; its corners aren't. If a block reaches too far back, the corner is written anew
const extra: number[] = [], base = new Uint32Array(Math.ceil(nt / 256 / 4) * 4);
for (let k = 0; k * 256 < nt; k++) {
  const a = k * 256, b = Math.min(nt, a + 256); let hi = 0; for (let i = a * 4; i < b * 4; i++) if ((i & 3) < 3 && tri[i] > hi) hi = tri[i];
  const lo = Math.max(0, hi - 65535); base[k] = lo; let again = false; for (let i = a * 4; i < b * 4; i++) if ((i & 3) < 3 && tri[i] < lo) again = true;
  if (!again) { let m = hi; for (let i = a * 4; i < b * 4; i++) if ((i & 3) < 3 && tri[i] < m) m = tri[i]; base[k] = m; continue; }
  const mine = new Map<number, number>(); base[k] = nv + extra.length; for (let i = a * 4; i < b * 4; i++) if ((i & 3) < 3) { let q = mine.get(tri[i]); if (q === undefined) { q = nv + extra.length; extra.push(tri[i]); mine.set(tri[i], q); } tri[i] = q; }
}
const all = nv + extra.length, src = (i: number) => (i < nv ? order[i] : order[extra[i - nv]]);
say(`${(nt / 1e6).toFixed(2)} M triangles, ${(all / 1e6).toFixed(2)} M corners (${(extra.length / 1e6).toFixed(2)} M written again)`);
const t2 = new Uint32Array(nt * 2); for (let i = 0; i < nt; i++) { const k = base[i >> 8]; t2[i] = ((tri[i * 4] - k) | ((tri[i * 4 + 1] - k) << 16)) >>> 0; t2[nt + i] = ((tri[i * 4 + 2] - k) | (tri[i * 4 + 3] << 16)) >>> 0; }

const c6 = new Uint32Array(all * 6), cb = new Uint32Array(Math.ceil(all / 256) * 8), cf = new Float32Array(cb.buffer), ci = new Int32Array(cb.buffer);
for (let k = 0; k * 256 < all; k++) {
  const a = k * 256, b = Math.min(all, a + 256), lo = [Infinity, Infinity, Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity, -Infinity, -Infinity];
  for (let i = a; i < b; i++) { const o = src(i) * 8; for (let c = 0; c < 5; c++) { const v = Vf[o + (c < 3 ? c : c + 1)]; if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v; } }
  const wide = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]); let s = 0; while (wide / (2 ** s / 4096) > 2097000) s++; const g = 4096 / 2 ** s, base3 = [0, 1, 2].map((c) => Math.floor(lo[c] * g)), us = (hi[3] - lo[3]) / 65535 || 1, vs = (hi[4] - lo[4]) / 65535 || 1;
  ci.set(base3, k * 8); cb[k * 8 + 3] = s; cf.set([lo[3], lo[4], us, vs], k * 8 + 4);
  for (let i = a; i < b; i++) {
    const o = src(i) * 8, x = Math.round(Vf[o] * g) - base3[0], y = Math.round(Vf[o + 1] * g) - base3[1], z = Math.round(Vf[o + 2] * g) - base3[2];
    c6[i] = (x | (y << 21)) >>> 0; c6[all + i] = ((y >>> 11) | (z << 10)) >>> 0; c6[all * 2 + i] = (Math.round((Vf[o + 4] - lo[3]) / us) | (Math.round((Vf[o + 5] - lo[4]) / vs) << 16)) >>> 0;
    const n = V[o + 3], q = (w: number) => { const e = Math.max(-32767, Math.min(32767, Math.round(((w << 16) >> 16) / 8) * 8)); return e & 0xffff; }; c6[all * 3 + i] = (q(n) | (q(n >>> 16) << 16)) >>> 0; c6[all * 4 + i] = V[o + 6]; c6[all * 5 + i] = V[o + 7];
  }
}
// what follows each other is alike: differences to the one before, block by block, would save more; brotli finds most of it
for (let k = 0; k < 6; k++) put(`corners${k}`, c6.slice(all * k, all * (k + 1))); put('cornerblocks', cb); put('triangles', t2); put('triangleblocks', base);
const N = load('nodes.bin'), nn = N.length / 20, turned = new Uint32Array(N.length); for (let i = 0; i < nn; i++) for (let w = 0; w < 20; w++) turned[w * nn + i] = N[i * 20 + w]; for (let k = 0; k < 4; k++) put(`nodes${k}`, turned.slice(nn * 5 * k, nn * 5 * (k + 1)));
for (const f of ['inst', 'mats', 'recs', 'texrefs', 'tlas']) put(f, load(`${f}.bin`).slice()); copyFileSync(join(from, 'ground.bin'), join(tmp, 'ground.bin'));
await Promise.all(jobs); say(Object.entries(sizes).map(([k, [a, b]]) => `${k} ${(a / 1e6).toFixed(1)} -> ${(b / 1e6).toFixed(1)} MB`).join(', '));
execFileSync(join(homedir(), 'scratch-ref/sf-drive/venv/bin/python'), ['-I', join(import.meta.dirname, 'ship_pictures.py'), from, PARTS, BASE, tmp, quality], { stdio: 'inherit' });
const pics = JSON.parse(readFileSync(join(tmp, 'pictures.json'), 'utf8')); rmSync(join(tmp, 'pictures.json'));
writeFileSync(join(tmp, 'scene.json'), JSON.stringify({ ...json, pictures: undefined, small: { corners: all, triangles: nt, nodes: nn, files: Object.fromEntries(Object.entries(sizes).map(([k, [a]]) => [k, a])), sent: Object.fromEntries(Object.entries(sizes).map(([k, [, b]]) => [k, b])) }, pics }));
if (existsSync(to)) { rmSync(`${to}.old`, { recursive: true, force: true }); renameSync(to, `${to}.old`); } renameSync(tmp, to);
say(`${to}: shapes ${(Object.values(sizes).reduce((s, [, b]) => s + b, 0) / 1e6).toFixed(0)} MB, pictures ${(pics.reduce((s: number, p: { bytes: number }) => s + p.bytes, 0) / 1e6).toFixed(0)} MB`);
