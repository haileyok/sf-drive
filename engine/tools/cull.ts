/** Leaves out of a packed scene what tools/mark.mjs never saw.   node engine/tools/cull.ts <scene> <new scene> [triangles that may be written more than once] [meshes up to so
 * many triangles get the better, slower tree] */
import { readFileSync, writeFileSync, mkdirSync, rmSync, renameSync, existsSync, linkSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { withPlaces } from './places.ts';
const BASE = process.env.SF_ENGINE ?? join(homedir(), 'scratch-ref/sf-drive/engine'), [a, b] = process.argv.slice(2), from = join(BASE, 'scene', a), to = join(BASE, 'scene', b), tmp = `${to}.new`;
const load = (f: string) => { const x = readFileSync(join(from, f)); return new Uint32Array(x.buffer, x.byteOffset, x.byteLength >> 2); }, save = (f: string, x: Uint32Array) => writeFileSync(join(tmp, f), new Uint8Array(x.buffer, x.byteOffset, x.byteLength));
const T = load('tris.bin'), V = load('verts.bin'), M = load('meshes.bin'), P = load('place.bin'), K = load('marks.bin'), nt = T.length / 4, bits = Math.ceil(nt / 16 / 32) * 32, seen = (i: number) => (K[i >> 5] >>> (i & 31)) & 1;
rmSync(tmp, { recursive: true, force: true }); mkdirSync(tmp, { recursive: true });
const goes = (JSON.parse(readFileSync(join(from, 'scene.json'), 'utf8')) as { moving?: { name: string; mesh: number }[] }).moving ?? [], stays = new Set(goes.map((g) => g.mesh)), after = new Map<number, number>();
// a triangle beside one that was seen is seen as well: rays miss the smallest, and holes would show. People stay whole
const beside = new Uint8Array(V.length / 8), names = (JSON.parse(readFileSync(join(from, 'scene.json'), 'utf8')) as { meshes: string[] }).meshes, whole = (m: number) => stays.has(m) || (names[m] ?? '').startsWith('people/');
for (let i = 0; i < nt; i++) if (seen(i >> 4)) for (let c = 0; c < 3; c++) beside[T[i * 4 + c]] = 1; const near = (i: number) => seen(i >> 4) || beside[T[i * 4]] || beside[T[i * 4 + 1]] || beside[T[i * 4 + 2]];
const number = new Int32Array(V.length / 8).fill(-1), t2 = new Uint32Array(T.length), order = new Uint32Array(V.length / 8), m2: number[] = [], p2: number[] = [], mesh = new Int32Array(M.length / 2).fill(-1); let n = 0, nv = 0;
for (let m = 0; m < M.length / 2; m++) {
  const first = n; for (let i = M[m * 2]; i < M[m * 2] + M[m * 2 + 1]; i++) if (whole(m) || near(i)) { for (let c = 0; c < 3; c++) { const v = T[i * 4 + c]; if (number[v] < 0) { number[v] = nv; order[nv++] = v; } t2[n * 4 + c] = number[v]; } t2[n * 4 + 3] = T[i * 4 + 3]; n++; }
  if (n > first) { if (stays.has(m)) after.set(m2.length / 2, m); mesh[m] = m2.length / 2; m2.push(first, n - first); }
}
let gone = 0; for (let i = 0; i < P.length / 16; i++) { const m = mesh[P[i * 16 + 12]]; if (m < 0 || !seen(bits + i)) { gone++; continue; } const o = P.subarray(i * 16, i * 16 + 16); p2.push(...o.subarray(0, 12), m, o[13], o[14], o[15]); }
// things that stand there once or a few times become part of what stands still: one tree for all of them is quicker to search than thousands side by side
const V2 = (i: number) => order[i] * 8, many = new Map<number, number[]>(); for (let i = 0; i < p2.length / 16; i++) { const m = p2[i * 16 + 12]; (many.get(m) ?? many.set(m, []).get(m)!).push(i); }
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer), F = (w: number) => { u32[0] = w; return f32[0]; }, still = m2.length && p2[12] === 0 && p2.slice(0, 12).every((w, i) => F(w) === (i % 5 === 0 ? 1 : 0)) ? 0 : -1;
// the instance's word only matters to surface programs that read it
const fams = (JSON.parse(readFileSync(join(from, 'scene.json'), 'utf8')) as { families: string[] }).families.map((f) => { const p = join(import.meta.dirname, `../wgsl/surfaces/${f}.wgsl`); return existsSync(p) && /\bh\.ix\b/.test(readFileSync(p, 'utf8')); }), Q = load('mats.bin');
const reads = (m: number) => { for (let i = m2[m * 2]; i < m2[m * 2] + m2[m * 2 + 1]; i++) if (fams[Q[t2[i * 4 + 3] * 32]]) return true; return false; };
let room = Number(process.argv[4] ?? 2.5e6); const bake = new Set<number>(), cost = [...many].filter(([m, l]) => m !== still && (l.every((i) => p2[i * 16 + 13] === 0) || !reads(m))).map(([m, l]) => ({ m, l, more: (l.length - 1) * m2[m * 2 + 1] })).sort((x, y) => x.more / x.l.length - y.more / y.l.length);
for (const c of cost) if (c.more <= room) { room -= c.more; bake.add(c.m); }
const lin = Float32Array.from({ length: 256 }, (_, i) => { const v = i / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }), s8 = (v: number) => Math.round(Math.min(1, v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055) * 255);
let bt = 0, bv = 0; for (const m of bake) { const l = many.get(m)!; bt += l.length * m2[m * 2 + 1]; const s = new Set<number>(); for (let i = m2[m * 2] * 4; i < (m2[m * 2] + m2[m * 2 + 1]) * 4; i++) if ((i & 3) < 3) s.add(t2[i]); bv += l.length * s.size; }
const keptT = n, T3 = new Uint32Array((keptT + bt) * 4), V3 = new Uint32Array((nv + bv) * 8), Vf = new Float32Array(V.buffer, V.byteOffset, V.length), V3f = new Float32Array(V3.buffer); let tn = 0, vn = 0; const m3: number[] = [], p3: number[] = [], number3 = new Int32Array(nv).fill(-1);
const oct = (w: number) => { let x = ((w << 16) >> 16) / 32767, y = (w >> 16) / 32767; const z = 1 - Math.abs(x) - Math.abs(y); if (z < 0) { const c = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1); y = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1); x = c; } return [x, y, z]; }, unoct = (x: number, y: number, z: number) => { const l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1; let a = x / l, b = y / l; if (z < 0) { const c = (1 - Math.abs(b)) * (a >= 0 ? 1 : -1); b = (1 - Math.abs(a)) * (b >= 0 ? 1 : -1); a = c; } return ((Math.round(a * 32767) & 0xffff) | ((Math.round(b * 32767) & 0xffff) << 16)) >>> 0; };
const take = (m: number, at: number[] | null, tint: number) => {
  const mine = at ? new Map<number, number>() : null, flip = at ? at[0] * (at[5] * at[10] - at[6] * at[9]) - at[1] * (at[4] * at[10] - at[6] * at[8]) + at[2] * (at[4] * at[9] - at[5] * at[8]) < 0 : false; let N: number[] = [];
  if (at) { const [p, q, r, , s, t, u, , v, w, x] = at; N = [t * x - u * w, u * v - s * x, s * w - t * v, r * w - q * x, p * x - r * v, q * v - p * w, q * u - r * t, r * s - p * u, p * t - q * s]; if (flip) N = N.map((k) => -k); }   // the cofactors turn normals
  for (let i = m2[m * 2]; i < m2[m * 2] + m2[m * 2 + 1]; i++) {
    for (let c = 0; c < 3; c++) {
      const v = t2[i * 4 + c]; let k = mine ? mine.get(v) : number3[v] < 0 ? undefined : number3[v];
      if (k === undefined) {
        k = vn++; if (mine) mine.set(v, k); else number3[v] = k; const o = V2(v), d = k * 8; V3.set(V.subarray(o, o + 8), d);
        if (at) {
          const x = Vf[o], y = Vf[o + 1], z = Vf[o + 2]; for (let g = 0; g < 3; g++) V3f[d + g] = at[g * 4] * x + at[g * 4 + 1] * y + at[g * 4 + 2] * z + at[g * 4 + 3]; const e = oct(V[o + 3] | 0); V3[d + 3] = unoct(N[0] * e[0] + N[1] * e[1] + N[2] * e[2], N[3] * e[0] + N[4] * e[1] + N[5] * e[2], N[6] * e[0] + N[7] * e[1] + N[8] * e[2]);
          if (tint !== 0xffffffff) { const w = V[o + 6]; V3[d + 6] = (s8(lin[w & 255] * lin[tint & 255]) | (s8(lin[(w >>> 8) & 255] * lin[(tint >>> 8) & 255]) << 8) | (s8(lin[(w >>> 16) & 255] * lin[(tint >>> 16) & 255]) << 16) | (w & 0xff000000)) >>> 0; }
        }
      }
      T3[tn * 4 + (flip && c ? 3 - c : c)] = k;
    }
    T3[tn * 4 + 3] = t2[i * 4 + 3]; tn++;
  }
};
const id = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]; if (still === 0) take(0, null, 0xffffffff);
for (const m of bake) for (const i of many.get(m)!) take(m, p2.slice(i * 16, i * 16 + 12).map(F), p2[i * 16 + 15 - 1]);
m3.push(0, tn); p3.push(...id.map((v) => { f32[0] = v; return u32[0]; }), 0, 0, 0xffffffff, 0);
for (const [m, l] of many) { if (m === still || bake.has(m)) continue; const first = tn; take(m, null, 0xffffffff); const k = m3.length / 2; m3.push(first, tn - first); for (const i of l) p3.push(...p2.slice(i * 16, i * 16 + 12), k, p2[i * 16 + 13], p2[i * 16 + 14], p2[i * 16 + 15]); }
for (const [m, was] of after) { if (many.has(m)) continue; const first = tn; take(m, null, 0xffffffff); for (const g of goes) if (g.mesh === was) (g as { to?: number }).to = m3.length / 2; m3.push(first, tn - first); }      // what moves
console.log(`${bake.size} kinds of things built in, ${(bt / 1e6).toFixed(2)} M triangles; ${p3.length / 16} things of ${m3.length / 2} kinds stay by themselves`);
save('tris.bin', T3.subarray(0, tn * 4)); save('verts.bin', V3.subarray(0, vn * 8)); save('meshes.bin', Uint32Array.from(m3)); save('place.bin', Uint32Array.from(p3)); n = tn; nv = vn; p2.length = 0; for (const w of p3) p2.push(w);
execFileSync('cp', ['-al', join(from, 'src'), join(tmp, 'src')]);
const json = JSON.parse(readFileSync(join(from, 'scene.json'), 'utf8')); for (const f of ['mats.bin', 'recs.bin', 'texrefs.bin', 'ground.bin', 'sight.bin', ...json.classes.map((c: number) => `tex_${c}.bin`)]) linkSync(join(from, f), join(tmp, f));
const described = { ...json, scene: b, tris: n, verts: nv, instances: p2.length / 16, moving: goes.map((g) => ({ name: g.name, mesh: (g as { to?: number }).to ?? 0 })) };
for (const m of json.movers ?? []) if (existsSync(join(from, `moves_${m}.json`))) linkSync(join(from, `moves_${m}.json`), join(tmp, `moves_${m}.json`));
console.log(`${(n / 1e6).toFixed(2)} of ${(nt / 1e6).toFixed(2)} M triangles, ${(nv / 1e6).toFixed(2)} of ${(V.length / 8e6).toFixed(2)} M corners, ${p2.length / 16} things, ${gone} gone`);
execFileSync(join(BASE, 'bin/bvh'), [tmp, process.argv[5] ?? '3000000'], { stdio: 'inherit' }); writeFileSync(join(tmp, 'scene.json'), JSON.stringify(withPlaces(described, join(tmp, 'meshat.bin')))); if (existsSync(to)) { rmSync(`${to}.old`, { recursive: true, force: true }); renameSync(to, `${to}.old`); } renameSync(tmp, to);
