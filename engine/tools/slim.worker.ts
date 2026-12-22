/** Fewer triangles for one mesh, none of them further off than `tol` metres; a helper of pack.ts. What has been worked out once is kept. */
import { parentPort } from 'node:worker_threads';
import { openSync, readSync, closeSync, existsSync, readFileSync, writeFileSync, renameSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { MeshoptSimplifier as Simplify } from 'meshoptimizer/simplifier';

export interface Job { id: number; bin: string; cache: string; tol: number; verts: number; tris: number; pos: number; nrm: number; oct: boolean; uv?: number; x?: number; idx: number; mats?: number; border: boolean; keep: number[] }
await Simplify.ready;
parentPort!.on('message', (j: Job) => {
  const fd = openSync(j.bin, 'r'), read = (at: number, n: number) => { const b = new Uint8Array(n); let d = 0; while (d < n) d += readSync(fd, b, d, Math.min(n - d, 1 << 28), at + d); return b; };
  const pos = read(j.pos, j.verts * 12), nrm = read(j.nrm, j.verts * (j.oct ? 4 : 12)), uv = j.uv === undefined ? null : read(j.uv, j.verts * 8), x = j.x === undefined ? null : read(j.x, j.verts * 4), idx = read(j.idx, j.tris * 12), mm = j.mats === undefined ? null : read(j.mats, j.tris * 2); closeSync(fd);
  const h = createHash('sha1').update(`6 ${j.border} ${j.keep.join()} ${j.tol.toPrecision(3)}`); for (const a of [pos, nrm, uv, x, idx, mm]) if (a) h.update(a); const file = `${j.cache}/${h.digest('hex')}.slim`;
  let out: Uint32Array;
  if (existsSync(file)) { const b = readFileSync(file); out = new Uint32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); }
  else {
    const P = new Float32Array(pos.buffer), N = j.oct ? new Uint32Array(nrm.buffer) : new Float32Array(nrm.buffer), U = uv && new Float32Array(uv.buffer), X = x && new Uint32Array(x.buffer), I = new Uint32Array(idx.buffer), M = mm && new Uint16Array(mm.buffer), at = new Float32Array(j.verts * 5);
    for (let i = 0; i < j.verts; i++) {
      if (j.oct) { const w = N[i] | 0; let a = ((w << 16) >> 16) / 32767, b = (w >> 16) / 32767; const z = 1 - Math.abs(a) - Math.abs(b); if (z < 0) { const c = (1 - Math.abs(b)) * (a >= 0 ? 1 : -1); b = (1 - Math.abs(a)) * (b >= 0 ? 1 : -1); a = c; } const l = Math.hypot(a, b, z); at[i * 5] = a / l; at[i * 5 + 1] = b / l; at[i * 5 + 2] = z / l; }
      else { at[i * 5] = N[i * 3]; at[i * 5 + 1] = N[i * 3 + 1]; at[i * 5 + 2] = N[i * 3 + 2]; }
      if (U) { at[i * 5 + 3] = U[i * 2]; at[i * 5 + 4] = U[i * 2 + 1]; }
    }
    // a step in the picture counts as much as one in space: how many metres one unit of uv is, for each group
    const metres = (a: Uint32Array) => { let w = 0, q = 0; if (!U) return 0; for (let i = 0; i < a.length; i += 3) { const [p, r, t] = [a[i], a[i + 1], a[i + 2]], x = P[r * 3] - P[p * 3], y = P[r * 3 + 1] - P[p * 3 + 1], z = P[r * 3 + 2] - P[p * 3 + 2], X = P[t * 3] - P[p * 3], Y = P[t * 3 + 1] - P[p * 3 + 1], Z = P[t * 3 + 2] - P[p * 3 + 2]; w += Math.hypot(y * Z - z * Y, z * X - x * Z, x * Y - y * X); q += Math.abs((U[r * 2] - U[p * 2]) * (U[t * 2 + 1] - U[p * 2 + 1]) - (U[r * 2 + 1] - U[p * 2 + 1]) * (U[t * 2] - U[p * 2])); } return q > 0 ? Math.sqrt(w / q) : 0; };
    // one material and one kind of word at a time, in pieces that lie together
    const groups = new Map<number, number[]>(); for (let t = 0; t < I.length / 3; t++) { const k = (M ? M[t] : 0) * 65536 + (X ? X[I[t * 3]] & 0xffff : 0); let g = groups.get(k); if (!g) groups.set(k, (g = [])); g.push(I[t * 3], I[t * 3 + 1], I[t * 3 + 2]); }
    const parts: number[] = [];
    for (const [k, g] of groups) {
      const a = Uint32Array.from(g), uw = metres(a) * 0.7, flags: ('ErrorAbsolute' | 'Prune' | 'Permissive' | 'Sparse' | 'LockBorder')[] = ['ErrorAbsolute', j.border ? 'LockBorder' : 'Prune']; if (!j.border) flags.push('Permissive'); if (a.length < j.verts) flags.push('Sparse');
      const r = a.length < 24 || j.keep.includes(Math.floor(k / 65536)) ? a : Simplify.simplifyWithAttributes(a, P, 3, at, 5, [j.tol * 4, j.tol * 4, j.tol * 4, uw, uw], null, 0, j.tol, flags)[0], m = Math.floor(k / 65536);
      for (let i = 0; i < r.length; i += 3) parts.push(r[i], r[i + 1], r[i + 2], m);
    }
    out = Uint32Array.from(parts); const tmp = `${file}.${process.pid}.${j.id}`; writeFileSync(tmp, out); renameSync(tmp, file);
  }
  const n = out.length / 4, o = new Uint32Array(n * 3), om = mm ? new Uint16Array(n) : null; for (let i = 0; i < n; i++) { o[i * 3] = out[i * 4]; o[i * 3 + 1] = out[i * 4 + 1]; o[i * 3 + 2] = out[i * 4 + 2]; if (om) om[i] = out[i * 4 + 3]; }
  parentPort!.postMessage({ id: j.id, idx: o, mm: om }, [o.buffer, ...(om ? [om.buffer] : [])] as ArrayBuffer[]);
});
