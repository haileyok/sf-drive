/** Forms that only throw a shadow, from plain arrays: made in the worker that unpacks a model (glb.ts), so nothing here may need Babylon. */
type Numbers = ArrayLike<number>;
export interface Form { position: Float32Array; uv?: Float32Array; index: Uint32Array }

/**
 * The parts of a model joined into one mesh without colours: one draw per map instead of one per material, and each corner counted once.
 * `at`: a part is moved there (a wheel at its hub), and turned around when it sits on the left. `shrink`: metres taken off each side, so that a
 * coarse form stays inside the fine one it stands for and doesn't shade it.
 */
export function joinedForm(data: { p: Numbers; i: Numbers; at?: number[] }[], shrink = 0): Form {
  let nv = 0, ni = 0;
  for (const { p, i } of data) { nv += p.length / 3; ni += i.length; }
  let size = 1; while (size < nv * 2) size <<= 1;
  const table = new Int32Array(size).fill(-1), P = new Float32Array(nv * 3), I = new Uint32Array(ni), key = new Int32Array(nv * 3);
  let n = 0, k = 0;
  for (const { p, i, at } of data) {
    const f = at && at[0] < 0 ? -1 : 1, map = new Uint32Array(p.length / 3);
    for (let v = 0; v < map.length; v++) {
      const x = p[v * 3] * f + (at?.[0] ?? 0), y = p[v * 3 + 1] + (at?.[1] ?? 0), z = p[v * 3 + 2] * f + (at?.[2] ?? 0);
      const a = Math.round(x * 2048), b = Math.round(y * 2048), c = Math.round(z * 2048);
      let h = (Math.imul(a, 73856093) ^ Math.imul(b, 19349663) ^ Math.imul(c, 83492791)) & (size - 1);
      while (table[h] >= 0 && (key[table[h] * 3] !== a || key[table[h] * 3 + 1] !== b || key[table[h] * 3 + 2] !== c)) h = (h + 1) & (size - 1);
      if (table[h] < 0) {
        table[h] = n;
        key[n * 3] = a; key[n * 3 + 1] = b; key[n * 3 + 2] = c;
        P[n * 3] = x; P[n * 3 + 1] = y; P[n * 3 + 2] = z;
        n++;
      }
      map[v] = table[h];
    }
    for (let q = 0; q < i.length; q += 3) {
      const a = map[i[q]], b = map[i[q + 1]], c = map[i[q + 2]];
      if (a !== b && b !== c && a !== c) { I[k++] = a; I[k++] = b; I[k++] = c; }
    }
  }
  if (shrink) {
    let x = 0, y = 0, z = 0;
    for (let v = 0; v < n * 3; v += 3) { x = Math.max(x, Math.abs(P[v])); y = Math.max(y, P[v + 1]); z = Math.max(z, Math.abs(P[v + 2])); }
    for (let v = 0; v < n * 3; v += 3) { P[v] *= 1 - shrink / x; P[v + 1] *= 1 - shrink / y; P[v + 2] *= 1 - shrink / z; }
  }
  return { position: P.slice(0, n * 3), index: I.slice(0, k) };
}

/** Triangles of the light shadow form: leaf cards (at most) and wood. */
export const SHADE = { leaves: 1400, wood: 420 };
/**
 * The form of a tree that only throws its shadow: made from the one mesh of LOD1, one draw per look and shadow map. Of the leaf cards every k-th stays, larger by
 * the root of k and as much further in, so the shaded ground keeps its size; of the wood what is thick stays, a little thinner than it is, or trunks would lie
 * in their own shade. Position and uv only. It has to be kept out of the picture.
 */
export function treeForm(P: Numbers, N: Numbers, U: Numbers, C: Numbers, I: Numbers): Form {
  const n = P.length / 3;
  // what hangs together: a card, or a limb
  const up = new Uint32Array(n).map((_, i) => i);
  const root = (i: number) => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; };
  for (let t = 0; t < I.length; t += 3) { const a = root(I[t]); up[root(I[t + 1])] = a; up[root(I[t + 2])] = a; }
  const parts = new Map<number, { v: number[]; t: number[]; area: number }>();
  for (let t = 0; t < I.length; t += 3) {
    const r = root(I[t]), q = parts.get(r) ?? parts.set(r, { v: [], t: [], area: 0 }).get(r)!, [a, b, c] = [I[t] * 3, I[t + 1] * 3, I[t + 2] * 3];
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    q.t.push(t); q.area += 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
  }
  for (let i = 0; i < n; i++) parts.get(root(i))?.v.push(i);
  const all = [...parts.values()], cards = all.filter((q) => C[q.v[0] * 4 + 1] >= 0.02), wood = all.filter((q) => C[q.v[0] * 4 + 1] < 0.02).sort((a, b) => b.area - a.area);
  const total = cards.reduce((s, q) => s + q.t.length, 0), k = cards.every((q) => q.v.length <= 4) ? Math.max(1, Math.round(total / SHADE.leaves)) : 1; // the fronds of a palm are no cards
  const pos: number[] = [], uv: number[] = [], idx: number[] = [];
  const put = (q: { v: number[]; t: number[] }, place: (i: number) => [number, number, number]) => {
    const at = new Map(q.v.map((i, j) => [i, pos.length / 3 + j]));
    for (const i of q.v) { pos.push(...place(i)); uv.push(U[i * 2], U[i * 2 + 1]); }
    for (const t of q.t) idx.push(at.get(I[t])!, at.get(I[t + 1])!, at.get(I[t + 2])!);
  };
  let thick = 0;
  for (const q of wood) {
    if (thick && thick + q.t.length > SHADE.wood) continue;
    thick += q.t.length;
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (const i of q.v) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], P[i * 3 + a]); hi[a] = Math.max(hi[a], P[i * 3 + a]); }
    const r = q.area / (6.28 * Math.max(0.1, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))), thin = Math.min(0.045, 0.18 * r);
    put(q, (i) => [P[i * 3] - N[i * 3] * thin, P[i * 3 + 1] - N[i * 3 + 1] * thin, P[i * 3 + 2] - N[i * 3 + 2] * thin]);
  }
  const mid = (v: number[]) => [0, 1, 2].map((a) => v.reduce((s, i) => s + P[i * 3 + a], 0) / v.length);
  const kept = cards.filter((_, i) => i % k === (k >> 1)), centres = kept.map((q) => mid(q.v)), heart = [0, 1, 2].map((a) => centres.reduce((s, c) => s + c[a], 0) / Math.max(1, centres.length));
  const big = Math.sqrt(cards.length / Math.max(1, kept.length));
  kept.forEach((q, j) => {
    const c = centres[j], d = [c[0] - heart[0], c[1] - heart[1], c[2] - heart[2]], far = Math.max(0.3, Math.hypot(...d));
    let half = 0; for (const i of q.v) half = Math.max(half, Math.hypot(P[i * 3] - c[0], P[i * 3 + 1] - c[1], P[i * 3 + 2] - c[2]));
    const pull = Math.min(0.4, (half * 0.7 * (big - 1)) / far); // by as much as the card has grown
    put(q, (i) => [0, 1, 2].map((a) => c[a] - d[a] * pull + (P[i * 3 + a] - c[a]) * big) as [number, number, number]);
  });
  return { position: new Float32Array(pos), uv: new Float32Array(uv), index: new Uint32Array(idx) };
}
