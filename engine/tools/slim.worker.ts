/** Fewer triangles for one mesh, none of them further off than `tol` metres; a helper of pack.ts. What has been worked out once is kept. */
import { parentPort } from 'node:worker_threads';
import { openSync, readSync, closeSync, existsSync, readFileSync, writeFileSync, renameSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { simplified } from './slim.ts';

export interface Job { id: number; bin: string; cache: string; tol: number; verts: number; tris: number; pos: number; nrm: number; oct: boolean; uv?: number; x?: number; idx: number; mats?: number; border: boolean; keep: number[] }
parentPort!.on('message', (j: Job) => {
  const fd = openSync(j.bin, 'r'), read = (at: number, n: number) => { const b = new Uint8Array(n); let d = 0; while (d < n) d += readSync(fd, b, d, Math.min(n - d, 1 << 28), at + d); return b; };
  const pos = read(j.pos, j.verts * 12), nrm = read(j.nrm, j.verts * (j.oct ? 4 : 12)), uv = j.uv === undefined ? null : read(j.uv, j.verts * 8), x = j.x === undefined ? null : read(j.x, j.verts * 4), idx = read(j.idx, j.tris * 12), mm = j.mats === undefined ? null : read(j.mats, j.tris * 2); closeSync(fd);
  const h = createHash('sha1').update(`7 ${j.border} ${j.keep.join()} ${j.tol.toPrecision(3)}`); for (const a of [pos, nrm, uv, x, idx, mm]) if (a) h.update(a); const file = `${j.cache}/${h.digest('hex')}.slim`;
  let out: Uint32Array;
  if (existsSync(file)) { const b = readFileSync(file); out = new Uint32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); }
  else {
    out = simplified(new Float32Array(pos.buffer), j.oct ? new Uint32Array(nrm.buffer) : new Float32Array(nrm.buffer), uv && new Float32Array(uv.buffer), x && new Uint32Array(x.buffer), new Uint32Array(idx.buffer), mm && new Uint16Array(mm.buffer), j.oct, j.tol, j.border, j.keep).out;
    const tmp = `${file}.${process.pid}.${j.id}`; writeFileSync(tmp, out); renameSync(tmp, file);
  }
  const n = out.length / 4, o = new Uint32Array(n * 3), om = mm ? new Uint16Array(n) : null; for (let i = 0; i < n; i++) { o[i * 3] = out[i * 4]; o[i * 3 + 1] = out[i * 4 + 1]; o[i * 3 + 2] = out[i * 4 + 2]; if (om) om[i] = out[i * 4 + 3]; }
  parentPort!.postMessage({ id: j.id, idx: o, mm: om }, [o.buffer, ...(om ? [om.buffer] : [])] as ArrayBuffer[]);
});
