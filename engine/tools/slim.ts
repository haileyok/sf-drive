/**
 * Fewer triangles for one mesh, none of them further off than `tol` metres.
 *
 * The simplifier weighs what it spoils by area, so a face as thin as the underside of a board in a clapboard wall counts for next to nothing, and now and then it is drawn out into
 * a triangle one sees: lit as if it faced the ground, its picture one smear. Such triangles are looked for afterwards (the plane far from the normals of the corners, the picture
 * far more stretched than on the rest of the group); the corners they came from are held fast and the group is done again.
 */
import { MeshoptSimplifier as Simplify } from 'meshoptimizer/simplifier';
await Simplify.ready;

type Nums = Float32Array | Uint32Array;
export function simplified(P: Float32Array, N: Nums, U: Float32Array | null, X: Uint32Array | null, I: Uint32Array, M: Uint16Array | null, oct: boolean, tol: number, border: boolean, keep: number[], rounds = 4) {
  const n = P.length / 3, at = new Float32Array(n * 5), by = new Map<number, number>(); let bad = 0;
  for (let i = 0; i < n; i++) {
    if (oct) { const w = N[i] | 0; let a = ((w << 16) >> 16) / 32767, b = (w >> 16) / 32767; const z = 1 - Math.abs(a) - Math.abs(b); if (z < 0) { const c = (1 - Math.abs(b)) * (a >= 0 ? 1 : -1); b = (1 - Math.abs(a)) * (b >= 0 ? 1 : -1); a = c; } const l = Math.hypot(a, b, z); at[i * 5] = a / l; at[i * 5 + 1] = b / l; at[i * 5 + 2] = z / l; }
    else { at[i * 5] = N[i * 3]; at[i * 5 + 1] = N[i * 3 + 1]; at[i * 5 + 2] = N[i * 3 + 2]; }
    if (U) { at[i * 5 + 3] = U[i * 2]; at[i * 5 + 4] = U[i * 2 + 1]; }
  }
  /** Twice the area, how far the plane lies from the corners' normals (1: the same way or the opposite), how many units of uv squared a square metre has. */
  const look = (p: number, r: number, t: number) => {
    const x = P[r * 3] - P[p * 3], y = P[r * 3 + 1] - P[p * 3 + 1], z = P[r * 3 + 2] - P[p * 3 + 2], u = P[t * 3] - P[p * 3], v = P[t * 3 + 1] - P[p * 3 + 1], w = P[t * 3 + 2] - P[p * 3 + 2], gx = y * w - z * v, gy = z * u - x * w, gz = x * v - y * u, area = Math.hypot(gx, gy, gz);
    let turn = 1; if (area > 0) for (const c of [p, r, t]) turn = Math.min(turn, Math.abs(gx * at[c * 5] + gy * at[c * 5 + 1] + gz * at[c * 5 + 2]) / area);
    return { area, turn, uv: U && area > 0 ? Math.abs((U[r * 2] - U[p * 2]) * (U[t * 2 + 1] - U[p * 2 + 1]) - (U[r * 2 + 1] - U[p * 2 + 1]) * (U[t * 2] - U[p * 2])) / area : 0 };
  };
  // a step in the picture counts as much as one in space: how many metres one unit of uv is, for each group
  const metres = (a: Uint32Array) => { let w = 0, q = 0; if (!U) return 0; for (let i = 0; i < a.length; i += 3) { const l = look(a[i], a[i + 1], a[i + 2]); w += l.area; q += l.uv * l.area; } return q > 0 ? Math.sqrt(w / q) : 0; };
  // one material and one kind of word at a time, in pieces that lie together
  const groups = new Map<number, number[]>(); for (let t = 0; t < I.length / 3; t++) { const k = (M ? M[t] : 0) * 65536 + (X ? X[I[t * 3]] & 0xffff : 0); let g = groups.get(k); if (!g) groups.set(k, (g = [])); g.push(I[t * 3], I[t * 3 + 1], I[t * 3 + 2]); }
  // corners in one place, whatever their normals
  const place = Simplify.generatePositionRemap(P, 3), parts: number[] = [];
  for (const [k, g] of groups) {
    const a = Uint32Array.from(g), m = Math.floor(k / 65536), flags: ('ErrorAbsolute' | 'Prune' | 'Permissive' | 'Sparse' | 'LockBorder')[] = ['ErrorAbsolute', border ? 'LockBorder' : 'Prune']; if (!border) flags.push('Permissive'); if (a.length < n) flags.push('Sparse');
    let r: Uint32Array = a;
    if (a.length >= 24 && !keep.includes(m)) {
      const mu = metres(a), uw = mu * 0.7, dense = mu > 0 ? 1 / (mu * mu) : 0, old = new Set<string>(), name = (p: number, q: number, s: number) => { const v = [p, q, s].sort((e, f) => e - f); return `${v[0]},${v[1]},${v[2]}`; };
      for (let i = 0; i < a.length; i += 3) old.add(name(a[i], a[i + 1], a[i + 2]));
      let lock: Uint8Array | null = null, held: Set<number> | null = null;
      for (let q = 0; ; q++) {
        r = Simplify.simplifyWithAttributes(a, P, 3, at, 5, [tol * 4, tol * 4, tol * 4, uw, uw], lock, 0, tol, flags)[0];
        const wrong: number[] = [];
        for (let i = 0; i < r.length; i += 3) {
          const l = look(r[i], r[i + 1], r[i + 2]); if (l.area < tol * tol * 12 || (l.turn > 0.5 && (l.uv > dense * 0.12 || !dense)) || old.has(name(r[i], r[i + 1], r[i + 2]))) continue; wrong.push(r[i], r[i + 1], r[i + 2]);
        }
        if (q === rounds || !wrong.length) { if (wrong.length) { bad += wrong.length / 3; by.set(m, (by.get(m) ?? 0) + wrong.length / 3); } break; }
        // hold every corner of the triangles that met in those places
        held ??= new Set<number>(); const now = new Set(wrong.map((v) => place[v])); for (let i = 0; i < a.length; i += 3) if (now.has(place[a[i]]) || now.has(place[a[i + 1]]) || now.has(place[a[i + 2]])) for (let c = 0; c < 3; c++) held.add(place[a[i + c]]);
        lock ??= new Uint8Array(n); for (const v of a) if (held.has(place[v])) lock[v] = 1;
      }
    }
    for (let i = 0; i < r.length; i += 3) parts.push(r[i], r[i + 1], r[i + 2], m);
  }
  return { out: Uint32Array.from(parts), bad, by };
}
