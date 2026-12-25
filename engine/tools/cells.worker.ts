/** Makes a lump of geometry coarser, a helper of cells.ts. Corners are 8 words as in verts.bin. */
import { parentPort } from 'node:worker_threads';
import { MeshoptSimplifier as Simplify } from 'meshoptimizer/simplifier';
export interface Lump { v: Uint32Array<ArrayBuffer>; idx: Uint32Array<ArrayBuffer>; mats: Uint32Array<ArrayBuffer> }
/** kinds: for every material 0 plain, 1 ground (its borders stay), 2 leaves, 3 stays as it is, 4 strands of hair (ribbons, two corners to a step), 5 twigs, 6 ground far off (its borders may give, its slabs grow together), 7 letters: read long after nobody sees
 *  how thick a frame is, so they give a third as much */
export interface Task { id: number; lump: Lump; tol: number; /** ground far off: joints up to so many metres wide are closed; 0: none */ shut: number; /** and its colours run together over so many metres; 0: every slab keeps its own */ even: number; /** how big a leaf should be at least, metres; 0: leaves stay */ leaf: number; /** corners a leaf may keep: a bent card with ten becomes a flat one with so many; 0: all */ corners: number; /** how much each leaf grows whatever its size: as many fewer stay */ swell?: number; /** of so many twigs one stays, and how many times as thick */ twigs: number; stout: number; /** so many times the ground under a crown its leaves may cover; more can't be seen from outside */ cover: number; /** of so many hairs one stays, so many times as wide, with every `skip`th step of it */ hairs: number; skip: number; /** how much a bent normal counts, in tolerances */ bend: number; /** how much a slip of the picture counts beside one of the shape */ slide: number; kinds: Uint8Array; /** materials that are left out here; null: none */ gone: Uint8Array | null; /** corners on lines this many metres apart (the cell's borders) stay where they are, so that neighbours meet; 0: none */ lock: number; /** where the first of these lines lies, in x and z */ off?: [number, number]; /** materials whose corners' words mustn't mix; null: none may */ apart: Uint8Array | null; /** far off, painted in one material: the corners' colours count, so much a step from black to white, in tolerances; 0: they don't */ paint?: number; /** if nothing else makes it small enough: no more than this share of its triangles, by moving corners together wherever they are; 0: not so */ share?: number }
await Simplify.ready;
const word = new Uint32Array(1), asFloat = new Float32Array(word.buffer);
function normal(w0: number, o: Float32Array, at: number) { const w = w0 | 0; let x = ((w << 16) >> 16) / 32767, y = (w >> 16) / 32767; const z = 1 - Math.abs(x) - Math.abs(y); if (z < 0) { const c = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1); y = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1); x = c; } const l = Math.hypot(x, y, z) || 1; o[at] = x / l; o[at + 1] = y / l; o[at + 2] = z / l; }
/** A direction in 32 bits, in steps of a few degrees, so that corners of one plane stay one. */
const octed = (x: number, y: number, z: number) => { const l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1; let a = x / l, b = y / l; if (z < 0) { const c = (1 - Math.abs(b)) * (a >= 0 ? 1 : -1); b = (1 - Math.abs(a)) * (b >= 0 ? 1 : -1); a = c; } const q = (w: number) => (Math.round(Math.round(w * 64) / 64 * 32767) & 0xffff); return (q(a) | (q(b) << 16)) >>> 0; };
const chance = (n: number) => { let x = Math.imul(n ^ (n >>> 16), 0x7feb352d); x ^= x >>> 15; x = Math.imul(x, 0x846ca68b); return ((x ^ (x >>> 16)) >>> 0) / 4294967296; };
parentPort!.on('message', (t: Task) => {
  const { v, idx, mats } = t.lump, f = new Float32Array(v.buffer, v.byteOffset, v.length), n = v.length / 8, P = new Float32Array(n * 3), at = new Float32Array(n * 5);
  for (let i = 0; i < n; i++) { const o = i * 8; P[i * 3] = f[o]; P[i * 3 + 1] = f[o + 1]; P[i * 3 + 2] = f[o + 2]; normal(v[o + 3], at, i * 5); at[i * 5 + 3] = f[o + 4]; at[i * 5 + 4] = f[o + 5]; }
  let held: Uint8Array | null = null; if (t.lock) { held = new Uint8Array(n); const [ox, oz] = t.off ?? [0, 0], on = (q: number, off: number) => Math.abs(q - off - Math.round((q - off) / t.lock) * t.lock) < 2e-3; for (let i = 0; i < n; i++) if (on(P[i * 3], ox) || on(P[i * 3 + 2], oz)) held[i] = 1; }
  const groups = new Map<string, number[]>(); for (let k = 0; k < mats.length; k++) { const key = `${mats[k]} ${!t.apart || t.apart[mats[k]] ? v[idx[k * 3] * 8 + 7] : 0}`; let g = groups.get(key); if (!g) groups.set(key, (g = [])); g.push(idx[k * 3], idx[k * 3 + 1], idx[k * 3 + 2]); }
  // how many metres one unit of uv is in a group: a step in the picture counts as much as one in space
  const metres = (a: Uint32Array) => { let w = 0, q = 0; for (let i = 0; i < a.length; i += 3) { const [p, r, s] = [a[i], a[i + 1], a[i + 2]], x = P[r * 3] - P[p * 3], y = P[r * 3 + 1] - P[p * 3 + 1], z = P[r * 3 + 2] - P[p * 3 + 2], X = P[s * 3] - P[p * 3], Y = P[s * 3 + 1] - P[p * 3 + 1], Z = P[s * 3 + 2] - P[p * 3 + 2]; w += Math.hypot(y * Z - z * Y, z * X - x * Z, x * Y - y * X); q += Math.abs((at[r * 5 + 3] - at[p * 5 + 3]) * (at[s * 5 + 4] - at[p * 5 + 4]) - (at[r * 5 + 4] - at[p * 5 + 4]) * (at[s * 5 + 3] - at[p * 5 + 3])); } return q > 1e-12 ? Math.sqrt(w / q) : 0; };
  const at3 = (i: number, c: number) => { if (i < n) return P[i * 3 + c]; word[0] = more[(i - n) * 8 + c]; return asFloat[0]; };
  /** A corner like `i`, elsewhere. */
  const moved = (i: number, p: number[]) => { for (let c = 0; c < 8; c++) { if (c < 3) { asFloat[0] = p[c]; more.push(word[0]); } else more.push(i < n ? v[i * 8 + c] : more[(i - n) * 8 + c]); } return nv++; };
  /** A leaf or twig of few triangles as one flat piece with at most `most` of its own corners; a leaf keeps its area. Null: it isn't flat enough for that, or simple already. */
  const flat = (l: number[], most: number, twig: boolean): number[] | null => {
    const own = [...new Set(l)]; if (l.length <= (most - 2) * 3 || l.length > 48) return null; const c = [0, 0, 0], N = [0, 0, 0]; let area = 0; for (const i of own) for (let k = 0; k < 3; k++) c[k] += P[i * 3 + k] / own.length;
    let u = [0, 0, 0], far = 0; for (const i of own) { const d = [0, 1, 2].map((k) => P[i * 3 + k] - c[k]), q = Math.hypot(d[0], d[1], d[2]); if (q > far) { far = q; u = d.map((x) => x / q); } } if (!(far > 1e-5)) return null;
    for (let k = 0; k < l.length; k += 3) { const [p, r, s] = [l[k] * 3, l[k + 1] * 3, l[k + 2] * 3], x = P[r] - P[p], y = P[r + 1] - P[p + 1], z = P[r + 2] - P[p + 2], X = P[s] - P[p], Y = P[s + 1] - P[p + 1], Z = P[s + 2] - P[p + 2], q = [y * Z - z * Y, z * X - x * Z, x * Y - y * X], a = Math.hypot(q[0], q[1], q[2]); area += a / 2; const g = N[0] * q[0] + N[1] * q[1] + N[2] * q[2] < 0 ? -1 : 1; for (let e = 0; e < 3; e++) N[e] += q[e] * g; }
    // across it: for a leaf in its plane, for a twig any way beside its length
    let w = twig ? (Math.abs(u[1]) < 0.9 ? [u[2], 0, -u[0]] : [0, -u[2], u[1]]) : [N[1] * u[2] - N[2] * u[1], N[2] * u[0] - N[0] * u[2], N[0] * u[1] - N[1] * u[0]]; const wl = Math.hypot(w[0], w[1], w[2]); if (!(wl > 1e-9)) return null; w = w.map((x) => x / wl); const h = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    const q = own.map((i) => { const d = [0, 1, 2].map((k) => P[i * 3 + k] - c[k]), on = (a: number[]) => d[0] * a[0] + d[1] * a[1] + d[2] * a[2]; return { i, x: on(u), y: on(w), z: on(h) }; }), thick = Math.max(...q.map((p) => Math.abs(p.z))), wide = Math.max(...q.map((p) => Math.abs(p.y))); if (!twig && thick > 0.45 * far) return null; if (twig && Math.max(thick, wide) > 0.5 * far) return null;
    q.sort((a, b) => a.x - b.x || a.y - b.y); const turn = (a: typeof q[0], b: typeof q[0], d: typeof q[0]) => (b.x - a.x) * (d.y - a.y) - (b.y - a.y) * (d.x - a.x), half = (z: typeof q) => { const r: typeof q = []; for (const p of z) { while (r.length > 1 && turn(r[r.length - 2], r[r.length - 1], p) <= 0) r.pop(); r.push(p); } r.pop(); return r; }, hull = [...half(q), ...half([...q].reverse())]; if (hull.length < 3) return null;
    while (hull.length > most) { let least = Infinity, which = 0; for (let k = 0; k < hull.length; k++) { const a = Math.abs(turn(hull[(k + hull.length - 1) % hull.length], hull[k], hull[(k + 1) % hull.length])); if (a < least) { least = a; which = k; } } hull.splice(which, 1); }
    let mine = 0; for (let k = 1; k + 1 < hull.length; k++) mine += turn(hull[0], hull[k], hull[k + 1]) / 2; if (!(mine > 1e-9)) return null; const grow = twig ? 1 : Math.min(1.5, Math.sqrt(area / mine)), ids = hull.map((p) => moved(p.i, [0, 1, 2].map((k) => c[k] + (u[k] * p.x + w[k] * p.y) * grow))), r: number[] = [];
    for (let k = 1; k + 1 < ids.length; k++) r.push(ids[0], ids[k], ids[k + 1]); return r;
  };
  /** A twig so many times as thick. */
  const thicker = (l: number[], by: number): number[] => {
    const own = [...new Set(l)], c = [0, 1, 2].map((k) => own.reduce((a, i) => a + at3(i, k), 0) / own.length); let u = [0, 0, 0], far = 0; for (const i of own) { const d = [0, 1, 2].map((k) => at3(i, k) - c[k]), q = Math.hypot(d[0], d[1], d[2]); if (q > far) { far = q; u = d.map((x) => x / q); } } if (!(far > 1e-6)) return l;
    const to = new Map(own.map((i) => { const d = [0, 1, 2].map((k) => at3(i, k) - c[k]), a = d[0] * u[0] + d[1] * u[1] + d[2] * u[2]; return [i, moved(i, [0, 1, 2].map((k) => c[k] + u[k] * a + (d[k] - u[k] * a) * by))]; })); return l.map((i) => to.get(i)!);
  };
  /** Slabs with a joint of up to `gap` metres between them grow together: corners on the rims of different pieces go to the place in the middle. */
  const shut = (a: Uint32Array, gap: number) => {
    const key = (x: number, y: number, z: number) => `${x} ${y} ${z}`, grid = new Map<string, number[]>(), mine = [...new Set(a)], up = new Map<number, number>(), root = (i: number) => { let r = i; while (up.get(r) !== r) r = up.get(r)!; while (up.get(i) !== r) { const k = up.get(i)!; up.set(i, r); i = k; } return r; };
    for (const i of mine) { up.set(i, i); const k = key(Math.floor(P[i * 3] / gap), Math.floor(P[i * 3 + 1] / gap), Math.floor(P[i * 3 + 2] / gap)); const g = grid.get(k); if (g) g.push(i); else grid.set(k, [i]); }
    for (const i of mine) { const X = Math.floor(P[i * 3] / gap), Y = Math.floor(P[i * 3 + 1] / gap), Z = Math.floor(P[i * 3 + 2] / gap); for (let x = -1; x < 2; x++) for (let y = -1; y < 2; y++) for (let z = -1; z < 2; z++) for (const j of grid.get(key(X + x, Y + y, Z + z)) ?? []) if (j > i && Math.hypot(P[i * 3] - P[j * 3], P[i * 3 + 1] - P[j * 3 + 1], P[i * 3 + 2] - P[j * 3 + 2]) < gap) { const p = root(i), q = root(j); if (p !== q) up.set(p, q); } }
    const sets = new Map<number, number[]>(); for (const i of mine) { const r = root(i); (sets.get(r) ?? sets.set(r, []).get(r)!).push(i); }
    for (const l of sets.values()) { if (l.length < 2) continue; const fix = l.find((i) => held?.[i]), c = [0, 1, 2].map((k) => (fix !== undefined ? P[fix * 3 + k] : l.reduce((s, i) => s + P[i * 3 + k], 0) / l.length)); let far = 0; for (const i of l) far = Math.max(far, Math.hypot(P[i * 3] - c[0], P[i * 3 + 2] - c[2])); if (far > gap * 3) continue; for (const i of l) { if (held?.[i]) continue; for (let k = 0; k < 3; k++) { P[i * 3 + k] = c[k]; f[i * 8 + k] = c[k]; } } }
  };
  /** One colour for all corners of a square, so that slabs of many tints are one surface and can lose their edges; corners that then are the same become one. */
  const evened = (a: Uint32Array, size: number): Uint32Array => {
    const sum = new Map<string, number[]>(), of = (i: number) => `${Math.round(P[i * 3] / size)} ${Math.round(P[i * 3 + 2] / size)}`, mine = [...new Set(a)], first = new Map<string, number>(), to = new Map<number, number>();
    for (const i of mine) { const k = of(i), c = v[i * 8 + 6]; let s = sum.get(k); if (!s) sum.set(k, (s = [0, 0, 0, 0, 0])); for (let q = 0; q < 4; q++) s[q] += (c >>> (q * 8)) & 255; s[4]++; }
    for (const i of mine) { const s = sum.get(of(i))!; let c = 0; for (let q = 0; q < 4; q++) c |= Math.round(s[q] / s[4]) << (q * 8); v[i * 8 + 6] = c >>> 0; }
    for (const i of mine) { const o = i * 8, k = `${v[o]} ${v[o + 1]} ${v[o + 2]} ${v[o + 6]} ${v[o + 7]} ${Math.round(f[o + 4] * 50)} ${Math.round(f[o + 5] * 50)} ${Math.round(at[i * 5] * 4)} ${Math.round(at[i * 5 + 1] * 4)} ${Math.round(at[i * 5 + 2] * 4)}`; const h = first.get(k); if (h === undefined) { first.set(k, i); to.set(i, i); } else to.set(i, h); }
    const r: number[] = []; for (let k = 0; k < a.length; k += 3) { const x = to.get(a[k])!, y = to.get(a[k + 1])!, z = to.get(a[k + 2])!; if (x !== y && y !== z && x !== z) r.push(x, y, z); } return Uint32Array.from(r);
  };
  /**
   * The simplifier weighs what it spoils by area: a face as thin as the underside of a board counts for next to nothing, and may be drawn out into a triangle one sees, lit as if it
   * faced the ground. Corners whose normal lies more than 70 degrees off their triangle's plane take another normal of that place, or the plane's own.
   */
  let places: Map<string, number[]> | null = null; const righted = new Map<string, number>();
  const right = (a: Uint32Array): Uint32Array => {
    const small = t.tol * t.tol * 0.5, spot = (i: number) => `${v[i * 8]} ${v[i * 8 + 1]} ${v[i * 8 + 2]}`; let r = a;
    for (let k = 0; k < a.length; k += 3) {
      const [p, q, s] = [a[k] * 3, a[k + 1] * 3, a[k + 2] * 3], x = P[q] - P[p], y = P[q + 1] - P[p + 1], z = P[q + 2] - P[p + 2], X = P[s] - P[p], Y = P[s + 1] - P[p + 1], Z = P[s + 2] - P[p + 2], g = [y * Z - z * Y, z * X - x * Z, x * Y - y * X], l = Math.hypot(g[0], g[1], g[2]); if (l < small || l < 1e-9) continue;
      for (let c = 0; c < 3; c++) {
        const i = a[k + c], on = (j: number) => (at[j * 5] * g[0] + at[j * 5 + 1] * g[1] + at[j * 5 + 2] * g[2]) / l; if (on(i) > 0.35) continue;
        if (!places) { places = new Map(); for (let j = 0; j < n; j++) { const w = spot(j), e = places.get(w); if (e) e.push(j); else places.set(w, [j]); } }
        let best = -1, how = 0.8; for (const j of places.get(spot(i)) ?? [i]) { const d = on(j); if (d > how && v[j * 8 + 7] === v[i * 8 + 7] && Math.hypot(at[j * 5 + 3] - at[i * 5 + 3], at[j * 5 + 4] - at[i * 5 + 4]) < 1e-3) { how = d; best = j; } }
        if (best < 0) { const w = octed(g[0], g[1], g[2]), key = `${i} ${w}`; best = righted.get(key) ?? -1; if (best < 0) { best = nv++; for (let e = 0; e < 8; e++) more.push(e === 3 ? w : v[i * 8 + e]); righted.set(key, best); } }
        if (r === a) r = Uint32Array.from(a); r[k + c] = best;
      }
    }
    return r;
  };
  const out: number[] = [], om: number[] = [], more: number[] = []; let nv = n; type Flag = 'ErrorAbsolute' | 'Prune' | 'Permissive' | 'Sparse' | 'LockBorder';
  for (const [key, g] of groups) {
    const m = Number(key.split(' ')[0]), kind = t.kinds[m]; if (t.gone?.[m]) continue; let a: Uint32Array = Uint32Array.from(g);
    if (kind === 3 || t.tol <= 0) { for (let i = 0; i < a.length; i++) out.push(a[i]); for (let i = 0; i < a.length; i += 3) om.push(m); continue; }
    if (kind === 4 && t.hairs > 1) {
      const up = new Map<number, number>(), root = (i: number) => { let r = i; while (up.get(r) !== r) r = up.get(r)!; while (up.get(i) !== r) { const k = up.get(i)!; up.set(i, r); i = k; } return r; }; for (const i of a) if (!up.has(i)) up.set(i, i); for (let i = 0; i < a.length; i += 3) { const r = root(a[i]); up.set(root(a[i + 1]), r); up.set(root(a[i + 2]), r); }
      const hairs = new Map<number, number[]>(); for (const i of up.keys()) { const r = root(i); (hairs.get(r) ?? hairs.set(r, []).get(r)!).push(i); } let number = 0;
      // what is no ribbon (a triangle by itself, as in the layer under strands that hides the scalp) stays as it is
      for (let i = 0; i < a.length; i += 3) if (hairs.get(root(a[i]))!.length < 4) { out.push(a[i], a[i + 1], a[i + 2]); om.push(m); }
      for (const h of hairs.values()) {
        if (chance(number++ * 13 + hairs.size) * t.hairs > 1 || h.length < 4) continue; h.sort((x, y) => x - y); const steps: number[] = [], n2 = h.length >> 1; for (let k = 0; k < n2 - 1; k += t.skip) steps.push(k); steps.push(n2 - 1); let last = -1;
        for (const k of steps) { const p = h[k * 2], q = h[k * 2 + 1], here = nv; for (const [i, o] of [[p, q], [q, p]]) { nv++; for (let c = 0; c < 8; c++) { if (c < 3) { const mid = (P[i * 3 + c] + P[o * 3 + c]) / 2; asFloat[0] = mid + (P[i * 3 + c] - mid) * t.hairs; more.push(word[0]); } else more.push(v[i * 8 + c]); } } if (last >= 0) { out.push(last, last + 1, here, last + 1, here + 1, here); om.push(m, m); } last = here; }
      }
      continue;
    }
    if (t.share && a.length > 36) { const want = Math.max(12, Math.floor((a.length * t.share) / 3) * 3), r = Simplify.simplifySloppy(a, P, 3, held, want, 1)[0]; if (r.length >= 12 && r.length < a.length) { for (let i = 0; i < r.length; i++) out.push(r[i]); for (let i = 0; i < r.length; i += 3) om.push(m); continue; } }
    const tol = kind === 7 ? t.tol * 0.35 : t.tol, uw = t.slide ? metres(a) * t.slide : 0, k = tol * t.bend, w = [k, k, k, uw, uw];
    if (kind === 6) {
      // slabs lie side by side with colours of their own: with 'Permissive' whole pavements collapsed (a tenth of the ground at level 4)
      if (t.shut) shut(a, t.shut); if (t.even) a = evened(a, t.even); const flags: Flag[] = ['ErrorAbsolute']; if (a.length < n) flags.push('Sparse'); a = Simplify.simplifyWithAttributes(a, P, 3, at, 5, w, held, 0, t.tol, flags)[0];
      for (let i = 0; i < a.length; i++) out.push(a[i]); for (let i = 0; i < a.length; i += 3) om.push(m); continue;
    }
    if (t.paint) {
      const A = new Float32Array(n * 6), c = t.tol * t.paint; for (let i = 0; i < n; i++) { for (let q = 0; q < 3; q++) { A[i * 6 + q] = at[i * 5 + q]; A[i * 6 + 3 + q] = ((v[i * 8 + 6] >>> (q * 8)) & 255) / 255; } } const flags: Flag[] = ['ErrorAbsolute', 'Prune', 'Permissive']; if (a.length < n) flags.push('Sparse'); a = Simplify.simplifyWithAttributes(a, P, 3, A, 6, [k, k, k, c, c, c], held, 0, t.tol, flags)[0]; a = right(a);
      for (let i = 0; i < a.length; i++) out.push(a[i]); for (let i = 0; i < a.length; i += 3) om.push(m); continue;
    }
    if (kind !== 2 && kind !== 5) {
      const flags: Flag[] = kind === 1 ? ['ErrorAbsolute', 'LockBorder'] : ['ErrorAbsolute', 'Prune', 'Permissive']; if (a.length < n) flags.push('Sparse'); a = Simplify.simplifyWithAttributes(a, P, 3, at, 5, w, held, 0, tol, flags)[0]; a = right(a);
      for (let i = 0; i < a.length; i++) out.push(a[i]); for (let i = 0; i < a.length; i += 3) om.push(m); continue;
    }
    // leaves: each hangs together by its corners. Further off some go, and those that stay grow, so that the crown keeps its cover
    const up = new Map<number, number>(), root = (i: number) => { let r = i; while (up.get(r) !== r) r = up.get(r)!; while (up.get(i) !== r) { const k = up.get(i)!; up.set(i, r); i = k; } return r; };
    for (const i of a) if (!up.has(i)) up.set(i, i); for (let i = 0; i < a.length; i += 3) { const r = root(a[i]); up.set(root(a[i + 1]), r); up.set(root(a[i + 2]), r); }
    const leaves = new Map<number, number[]>(); for (let i = 0; i < a.length; i += 3) { const r = root(a[i]); let l = leaves.get(r); if (!l) leaves.set(r, (l = [])); l.push(a[i], a[i + 1], a[i + 2]); }
    const size = (l: number[]) => { const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (const i of l) for (let c = 0; c < 3; c++) { const q = at3(i, c); if (q < lo[c]) lo[c] = q; if (q > hi[c]) hi[c] = q; } return { d: Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]), c: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2] }; };
    if (t.corners) for (const [r, l] of leaves) { const f = flat(l, t.corners, kind === 5); if (f) leaves.set(r, f); }
    if (kind === 5) {
      let number = 0; for (const l of leaves.values()) { if (t.twigs > 1 && chance(number++ * 11 + leaves.size) * t.twigs > 1) continue; const w = t.stout > 1 ? thicker(l, t.stout) : l; for (const i of w) out.push(i); for (let i = 0; i < w.length; i += 3) om.push(m); }
      continue;
    }
    let mean = 0; for (const l of leaves.values()) mean += size(l).d / leaves.size; let area = 0; const lo = [1e9, 1e9], hi = [-1e9, -1e9]; for (const l of leaves.values()) for (let i = 0; i < l.length; i += 3) { const [p, r, s] = [l[i], l[i + 1], l[i + 2]], x = at3(r, 0) - at3(p, 0), y = at3(r, 1) - at3(p, 1), z = at3(r, 2) - at3(p, 2), X = at3(s, 0) - at3(p, 0), Y = at3(s, 1) - at3(p, 1), Z = at3(s, 2) - at3(p, 2); area += Math.hypot(y * Z - z * Y, z * X - x * Z, x * Y - y * X) / 2; lo[0] = Math.min(lo[0], at3(p, 0)); hi[0] = Math.max(hi[0], at3(p, 0)); lo[1] = Math.min(lo[1], at3(p, 2)); hi[1] = Math.max(hi[1], at3(p, 2)); }
    const grow = Math.max(t.swell ?? 1, t.leaf / Math.max(mean, 1e-3)), keep = Math.min(1, (t.cover * Math.max(0.05, (hi[0] - lo[0]) * (hi[1] - lo[1]) * 0.78)) / Math.max(area, 1e-6)) / (grow * grow), kept: number[] = [];
    let number = 0; for (const l of leaves.values()) {
      if (keep < 0.98 && chance(number++ * 7 + leaves.size) > keep) continue; if (grow < 1.02) { kept.push(...l); continue; }
      const { c } = size(l), mine = new Map<number, number>(); for (const i of l) { let k = mine.get(i); if (k === undefined) { k = moved(i, [0, 1, 2].map((q) => c[q] + (at3(i, q) - c[q]) * grow)); mine.set(i, k); } kept.push(k); }
    }
    for (const i of kept) out.push(i); for (let i = 0; i < kept.length; i += 3) om.push(m);
  }
  // only the corners that are still in use
  const map = new Int32Array(nv).fill(-1); let used = 0; const o2 = new Uint32Array(out.length); for (let i = 0; i < out.length; i++) { const k = out[i]; if (map[k] < 0) map[k] = used++; o2[i] = map[k]; }
  const v2 = new Uint32Array(used * 8); for (let i = 0; i < nv; i++) if (map[i] >= 0) for (let q = 0; q < 8; q++) v2[map[i] * 8 + q] = i < n ? v[i * 8 + q] : more[(i - n) * 8 + q];
  const m2 = Uint32Array.from(om); parentPort!.postMessage({ id: t.id, lump: { v: v2, idx: o2, mats: m2 } }, [v2.buffer, o2.buffer, m2.buffer]);
});
