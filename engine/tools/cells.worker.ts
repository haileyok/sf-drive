/** Makes a lump of geometry coarser, a helper of cells.ts. Corners are 8 words as in verts.bin. */
import { parentPort } from 'node:worker_threads';
import { MeshoptSimplifier as Simplify } from 'meshoptimizer/simplifier';
export interface Lump { v: Uint32Array<ArrayBuffer>; idx: Uint32Array<ArrayBuffer>; mats: Uint32Array<ArrayBuffer> }
/** kinds: for every material 0 plain, 1 ground (its borders stay), 2 leaves, 3 stays as it is, 4 strands of hair (ribbons, two corners to a step) */
export interface Task { id: number; lump: Lump; tol: number; /** how big a leaf should be at least, metres; 0: leaves stay */ leaf: number; /** so many times the ground under a crown its leaves may cover; more can't be seen from outside */ cover: number; /** of so many hairs one stays, so many times as wide, with every `skip`th step of it */ hairs: number; skip: number; /** how much a bent normal counts, in tolerances */ bend: number; /** how much a slip of the picture counts beside one of the shape */ slide: number; kinds: Uint8Array; /** corners on lines this many metres apart (the cell's borders) stay where they are, so that neighbours meet; 0: none */ lock: number; /** materials whose corners' words mustn't mix; null: none may */ apart: Uint8Array | null }
await Simplify.ready;
const word = new Uint32Array(1), asFloat = new Float32Array(word.buffer);
function normal(w0: number, o: Float32Array, at: number) { const w = w0 | 0; let x = ((w << 16) >> 16) / 32767, y = (w >> 16) / 32767; const z = 1 - Math.abs(x) - Math.abs(y); if (z < 0) { const c = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1); y = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1); x = c; } const l = Math.hypot(x, y, z) || 1; o[at] = x / l; o[at + 1] = y / l; o[at + 2] = z / l; }
const chance = (n: number) => { let x = Math.imul(n ^ (n >>> 16), 0x7feb352d); x ^= x >>> 15; x = Math.imul(x, 0x846ca68b); return ((x ^ (x >>> 16)) >>> 0) / 4294967296; };
parentPort!.on('message', (t: Task) => {
  const { v, idx, mats } = t.lump, f = new Float32Array(v.buffer, v.byteOffset, v.length), n = v.length / 8, P = new Float32Array(n * 3), at = new Float32Array(n * 5);
  for (let i = 0; i < n; i++) { const o = i * 8; P[i * 3] = f[o]; P[i * 3 + 1] = f[o + 1]; P[i * 3 + 2] = f[o + 2]; normal(v[o + 3], at, i * 5); at[i * 5 + 3] = f[o + 4]; at[i * 5 + 4] = f[o + 5]; }
  let held: Uint8Array | null = null; if (t.lock) { held = new Uint8Array(n); const on = (q: number) => Math.abs(q - Math.round(q / t.lock) * t.lock) < 2e-3; for (let i = 0; i < n; i++) if (on(P[i * 3]) || on(P[i * 3 + 2])) held[i] = 1; }
  const groups = new Map<string, number[]>(); for (let k = 0; k < mats.length; k++) { const key = `${mats[k]} ${!t.apart || t.apart[mats[k]] ? v[idx[k * 3] * 8 + 7] : 0}`; let g = groups.get(key); if (!g) groups.set(key, (g = [])); g.push(idx[k * 3], idx[k * 3 + 1], idx[k * 3 + 2]); }
  // how many metres one unit of uv is in a group: a step in the picture counts as much as one in space
  const metres = (a: Uint32Array) => { let w = 0, q = 0; for (let i = 0; i < a.length; i += 3) { const [p, r, s] = [a[i], a[i + 1], a[i + 2]], x = P[r * 3] - P[p * 3], y = P[r * 3 + 1] - P[p * 3 + 1], z = P[r * 3 + 2] - P[p * 3 + 2], X = P[s * 3] - P[p * 3], Y = P[s * 3 + 1] - P[p * 3 + 1], Z = P[s * 3 + 2] - P[p * 3 + 2]; w += Math.hypot(y * Z - z * Y, z * X - x * Z, x * Y - y * X); q += Math.abs((at[r * 5 + 3] - at[p * 5 + 3]) * (at[s * 5 + 4] - at[p * 5 + 4]) - (at[r * 5 + 4] - at[p * 5 + 4]) * (at[s * 5 + 3] - at[p * 5 + 3])); } return q > 1e-12 ? Math.sqrt(w / q) : 0; };
  const out: number[] = [], om: number[] = [], more: number[] = []; let nv = n; type Flag = 'ErrorAbsolute' | 'Prune' | 'Permissive' | 'Sparse' | 'LockBorder';
  for (const [key, g] of groups) {
    const m = Number(key.split(' ')[0]), kind = t.kinds[m]; let a: Uint32Array = Uint32Array.from(g);
    if (kind === 3 || t.tol <= 0) { for (let i = 0; i < a.length; i++) out.push(a[i]); for (let i = 0; i < a.length; i += 3) om.push(m); continue; }
    if (kind === 4 && t.hairs > 1) {
      const up = new Map<number, number>(), root = (i: number) => { let r = i; while (up.get(r) !== r) r = up.get(r)!; while (up.get(i) !== r) { const k = up.get(i)!; up.set(i, r); i = k; } return r; }; for (const i of a) if (!up.has(i)) up.set(i, i); for (let i = 0; i < a.length; i += 3) { const r = root(a[i]); up.set(root(a[i + 1]), r); up.set(root(a[i + 2]), r); }
      const hairs = new Map<number, number[]>(); for (const i of up.keys()) { const r = root(i); (hairs.get(r) ?? hairs.set(r, []).get(r)!).push(i); } let number = 0;
      for (const h of hairs.values()) {
        if (chance(number++ * 13 + hairs.size) * t.hairs > 1) continue; h.sort((x, y) => x - y); const steps: number[] = [], n2 = h.length >> 1; for (let k = 0; k < n2 - 1; k += t.skip) steps.push(k); steps.push(n2 - 1); let last = -1;
        for (const k of steps) { const p = h[k * 2], q = h[k * 2 + 1], here = nv; for (const [i, o] of [[p, q], [q, p]]) { nv++; for (let c = 0; c < 8; c++) { if (c < 3) { const mid = (P[i * 3 + c] + P[o * 3 + c]) / 2; asFloat[0] = mid + (P[i * 3 + c] - mid) * t.hairs; more.push(word[0]); } else more.push(v[i * 8 + c]); } } if (last >= 0) { out.push(last, last + 1, here, last + 1, here + 1, here); om.push(m, m); } last = here; }
      }
      continue;
    }
    const uw = t.slide ? metres(a) * t.slide : 0, k = t.tol * t.bend, w = [k, k, k, uw, uw];
    if (kind !== 2) {
      const flags: Flag[] = kind === 1 ? ['ErrorAbsolute', 'LockBorder'] : ['ErrorAbsolute', 'Prune', 'Permissive']; if (a.length < n) flags.push('Sparse'); a = Simplify.simplifyWithAttributes(a, P, 3, at, 5, w, held, 0, t.tol, flags)[0];
      for (let i = 0; i < a.length; i++) out.push(a[i]); for (let i = 0; i < a.length; i += 3) om.push(m); continue;
    }
    // leaves: each hangs together by its corners. Further off some go, and those that stay grow, so that the crown keeps its cover
    const up = new Map<number, number>(), root = (i: number) => { let r = i; while (up.get(r) !== r) r = up.get(r)!; while (up.get(i) !== r) { const k = up.get(i)!; up.set(i, r); i = k; } return r; };
    for (const i of a) if (!up.has(i)) up.set(i, i); for (let i = 0; i < a.length; i += 3) { const r = root(a[i]); up.set(root(a[i + 1]), r); up.set(root(a[i + 2]), r); }
    const leaves = new Map<number, number[]>(); for (let i = 0; i < a.length; i += 3) { const r = root(a[i]); let l = leaves.get(r); if (!l) leaves.set(r, (l = [])); l.push(a[i], a[i + 1], a[i + 2]); }
    const size = (l: number[]) => { const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (const i of l) for (let c = 0; c < 3; c++) { const q = P[i * 3 + c]; if (q < lo[c]) lo[c] = q; if (q > hi[c]) hi[c] = q; } return { d: Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), c: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2] }; };
    let mean = 0; for (const l of leaves.values()) mean += size(l).d / leaves.size; let area = 0; const lo = [1e9, 1e9], hi = [-1e9, -1e9]; for (let i = 0; i < a.length; i += 3) { const [p, r, s] = [a[i] * 3, a[i + 1] * 3, a[i + 2] * 3], x = P[r] - P[p], y = P[r + 1] - P[p + 1], z = P[r + 2] - P[p + 2], X = P[s] - P[p], Y = P[s + 1] - P[p + 1], Z = P[s + 2] - P[p + 2]; area += Math.hypot(y * Z - z * Y, z * X - x * Z, x * Y - y * X) / 2; lo[0] = Math.min(lo[0], P[p]); hi[0] = Math.max(hi[0], P[p]); lo[1] = Math.min(lo[1], P[p + 2]); hi[1] = Math.max(hi[1], P[p + 2]); }
    const grow = Math.max(1, t.leaf / Math.max(mean, 1e-3)), keep = Math.min(1, (t.cover * Math.max(0.05, (hi[0] - lo[0]) * (hi[1] - lo[1]) * 0.78)) / Math.max(area, 1e-6)) / (grow * grow), kept: number[] = [];
    let number = 0; for (const l of leaves.values()) {
      if (keep < 0.98 && chance(number++ * 7 + leaves.size) > keep) continue; if (grow < 1.02) { kept.push(...l); continue; }
      const { c } = size(l), mine = new Map<number, number>(); for (const i of l) { let k = mine.get(i); if (k === undefined) { k = nv++; mine.set(i, k); for (let q = 0; q < 8; q++) { if (q < 3) { asFloat[0] = c[q] + (P[i * 3 + q] - c[q]) * grow; more.push(word[0]); } else more.push(v[i * 8 + q]); } } kept.push(k); }
    }
    for (const i of kept) out.push(i); for (let i = 0; i < kept.length; i += 3) om.push(m);
  }
  // only the corners that are still in use
  const map = new Int32Array(nv).fill(-1); let used = 0; const o2 = new Uint32Array(out.length); for (let i = 0; i < out.length; i++) { const k = out[i]; if (map[k] < 0) map[k] = used++; o2[i] = map[k]; }
  const v2 = new Uint32Array(used * 8); for (let i = 0; i < nv; i++) if (map[i] >= 0) for (let q = 0; q < 8; q++) v2[map[i] * 8 + q] = i < n ? v[i * 8 + q] : more[(i - n) * 8 + q];
  const m2 = Uint32Array.from(om); parentPort!.postMessage({ id: t.id, lump: { v: v2, idx: o2, mats: m2 } }, [v2.buffer, o2.buffer, m2.buffer]);
});
