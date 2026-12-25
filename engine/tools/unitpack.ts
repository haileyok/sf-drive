/**
 * One unit of the city (a cell or a thing at one level of detail) made small for the line: some 12 bytes a triangle after gzip, with its corners and its search tree. wgsl/unit.wgsl undoes it on the
 * card, `opened` here (without the tree). What the card can work out by itself isn't sent: the boxes of the tree come from its triangles, from the lowest tier up; only leaves that hold a
 * part of a triangle (its tree was built with triangles cut in two) carry how much smaller their box is.
 *
 * Words: a head of 48 (clips, tiers, first node of each of up to 40 tiers, how many uvs, normals, colours, words of their own are sent, by how many bits normals and uvs are blunted), then 12 for each
 * 256 corners (low corner, grid, uv: low and how many bits it lost, first of the four lists of its own), one for each 256 triangles (newest corner so far), three for each 64 nodes (first branch, triangle, clip).
 * Bytes, those of a kind together: places as steps from the corner before (3 x 4 planes) | for uv, normal, colour and word: 0 it has its own, or it is as that of so many corners before | the four lists of
 * their own (4 planes each) | for each triangle three corners counted back from the newest (0: a new one) and its material (4 x 4 planes) | for each node eight branches (0 none, 1 to 3
 * triangles, 4 a node) | step from the first triangle of the node before (4 planes) | which leaves are clipped | the clips: six 255ths of the triangles' box each, off its low and its high sides.
 */
/** corners (8 words each), triangles (3 corners, material), nodes and tested triangles as bin/bvh writes them, and where each unit's begin (meshat.bin) */
export interface Lists { V: Uint32Array; T: Uint32Array; N: Uint32Array; B: Uint32Array; at: Uint32Array; units: number }
export interface Small { b: Uint8Array; nc: number; nt: number; nn: number; /** first node of each tier of the tree */ tiers: number[] }
export const HEAD = 48, TIERS = 40;
const zig = (d: number) => ((d << 1) ^ (d >> 31)) >>> 0, popcount = (v: number) => { let n = 0; for (; v; v &= v - 1) n++; return n; };
/** the grid of positions by level, as a power of two of a quarter of a millimetre; and how many of their lowest bits normals and pictures' places may lose */
const GRID = [1, 2, 4, 5, 6, 8, 9], BLUNT = [5, 5, 7, 8, 8, 9, 9], /** how many metres a picture's place may slip, by level: half a pixel of a wide picture where the level begins, near by a third of a millimetre */ SLIP = [0.0004, 0.0025, 0.006, 0.013, 0.026, 0.065, 0.2], /** in head[47]: uv as below, not in the older form */ FIXED = 255, /** a corner that looks like one so many before it says only that */ BACK = 8;
const numbers = new WeakMap<Lists, Int32Array>();
export function small(L: Lists, i: number, level: number): Small {
  const { V: bigV, T: bigT, N, B, at } = L; let number = numbers.get(L); if (!number) numbers.set(L, (number = new Int32Array(bigV.length / 8).fill(-1)));
  const n0 = at[i * 8], t1 = at[i * 8 + 1], nn = (i + 1 < L.units ? at[(i + 1) * 8] : N.length / 20) - n0, nt = (i + 1 < L.units ? at[(i + 1) * 8 + 1] : B.length / 12) - t1, F = new Float32Array(bigV.buffer, bigV.byteOffset, bigV.length), NF = new Float32Array(N.buffer, N.byteOffset, N.length), NB = new Uint8Array(N.buffer, N.byteOffset, N.byteLength);
  // the tree tier by tier, a node's branches side by side; its triangles in the order of its branches
  const nodes = [0], tiers = [0], kinds = new Uint8Array(nn * 8), bases = new Uint32Array(nn), was = new Uint32Array(nt), blocks = new Uint32Array(Math.ceil(nn / 64) * 3), from: number[] = []; let end = 1, last = 0;
  for (let k = 0; k < nodes.length; k++) {
    if (k === end) { tiers.push(k); end = nodes.length; } if (!(k & 63)) { blocks[(k >> 6) * 3] = nodes.length; blocks[(k >> 6) * 3 + 1] = last; }
    const o = (n0 + nodes[k]) * 20, inner = N[o + 3] >>> 24; let below = N[o + 4], put = N[o + 5]; const first = put; let any = false;
    for (let s = 0; s < 8; s++) { const m = NB[o * 4 + 24 + s]; if (!m) continue; if ((inner >> s) & 1) { kinds[k * 8 + s] = 4; nodes.push(below++); continue; } const c = popcount(m >> 5); kinds[k * 8 + s] = c; any = true; for (let t = 0; t < c; t++) was[put++] = first + (m & 31) + t; }
    from.push(first); if (any) { bases[k] = zig(first - last); last = first; }
  }
  if (nodes.length !== nn || tiers.length > TIERS) throw new Error(`a tree of ${nn} nodes, ${nodes.length} in ${tiers.length} tiers`);
  // corners as they are first used, triangles counted back from the newest
  const order: number[] = [], tri = new Uint32Array(nt * 3), t4 = new Uint32Array(nt * 4), high = new Uint32Array(Math.ceil(nt / 256));
  for (let k = 0; k < nt; k++) { if (!(k & 255)) high[k >> 8] = order.length; const o = B[(t1 + was[k]) * 12 + 11] * 4; for (let c = 0; c < 3; c++) { const v = bigT[o + c]; if (number[v] < 0) { number[v] = order.length; order.push(v); } else t4[nt * c + k] = order.length - number[v]; tri[k * 3 + c] = number[v]; } t4[nt * 3 + k] = bigT[o + 3]; } for (const v of order) number[v] = -1;
  const nc = order.length, kb = Math.ceil(nc / 256), cb = new Uint32Array(kb * 12), ci = new Int32Array(cb.buffer), p3 = new Uint32Array(nc * 3), like = new Uint8Array(nc * 4), own: number[][] = [[], [], [], []], P = new Float64Array(nc * 3), bn = 1 << BLUNT[level], uvs: number[][] = [[], []], tint = level < 2 ? 0xffffffff : 0xfff8f8f8; let coarse = 0;
  // uv in 65536ths of a picture, each as the step from the one before, without as many of the lowest bits as one can't see on the surface the corner is part of. (They once shared one low place and one step of
  // a 65535th of the range for each 256 corners: the ground counts its pictures from the city's middle, up to 5000, and whatever shared a block with it kept no more than tenths of a picture.)
  const slip = new Float32Array(nc).fill(1); for (let t = 0; t < nt; t++) {
    const [i, j, k] = [tri[t * 3], tri[t * 3 + 1], tri[t * 3 + 2]], [p, q, e] = [order[i] * 8, order[j] * 8, order[k] * 8], x = F[q] - F[p], y = F[q + 1] - F[p + 1], z = F[q + 2] - F[p + 2], X = F[e] - F[p], Y = F[e + 1] - F[p + 1], Z = F[e + 2] - F[p + 2];
    const area = Math.hypot(y * Z - z * Y, z * X - x * Z, x * Y - y * X), uv = Math.abs((F[q + 4] - F[p + 4]) * (F[e + 5] - F[p + 5]) - (F[q + 5] - F[p + 5]) * (F[e + 4] - F[p + 4])); if (!(area > 1e-12) || !(uv > 1e-14)) continue; const may = SLIP[level] / Math.sqrt(area / uv); for (const v of [i, j, k]) if (may < slip[v]) slip[v] = may;
  }
  for (let k = 0; k < kb; k++) {
    const a = k * 256, b = Math.min(nc, a + 256), lo = [Infinity, Infinity, Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity, -Infinity, -Infinity];
    for (let j = a; j < b; j++) { const o = order[j] * 8; for (let c = 0; c < 5; c++) { const v = F[o + (c < 3 ? c : c + 1)]; if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v; } }
    const wide = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]); let s = GRID[level]; while (wide / (2 ** s / 4096) > 2097000) s++; const g = 4096 / 2 ** s, b3 = [0, 1, 2].map((c) => Math.floor(lo[c] * g)), least = Math.min(...slip.subarray(a, b)), sm = Math.max(0, Math.min(13, Math.floor(Math.log2(65536 * 2 * least)))), fine = 65536 / 2 ** sm, u0 = [Math.floor(lo[3] * fine), Math.floor(lo[4] * fine)], wu = [0, 0]; coarse = Math.max(coarse, 1 / g); ci.set(b3, k * 12); cb[k * 12 + 3] = s; ci.set([u0[0], u0[1], sm, 0], k * 12 + 4); cb[k * 12 + 8] = uvs[0].length; for (let w = 1; w < 4; w++) cb[k * 12 + 8 + w] = own[w].length; const w3 = [0, 0, 0], seen: number[][] = [[], [], [], []];
    for (let j = a; j < b; j++) {
      const o = order[j] * 8, n = bigV[o + 3], q = (w: number) => Math.max(-32767 / bn, Math.min(32767 / bn, Math.round(((w << 16) >> 16) / bn))) & 0xffff;
      for (let c = 0; c < 3; c++) { const p = Math.round(F[o + c] * g) - b3[c]; p3[nc * c + j] = zig(p - w3[c]); w3[c] = p; P[j * 3 + c] = (b3[c] + p) / g; }
      const at = [Math.round(F[o + 4] * fine) - u0[0], Math.round(F[o + 5] * fine) - u0[1]]; { const l = seen[0]; let d = 0; for (let e = 1; e <= BACK && e * 2 <= l.length && !d; e++) if (l[l.length - e * 2] === at[0] && l[l.length - e * 2 + 1] === at[1]) d = e; l.push(at[0], at[1]); like[j] = d; if (!d) for (let c = 0; c < 2; c++) { uvs[c].push(zig(at[c] - wu[c])); wu[c] = at[c]; } }
      [0, (q(n) | (q(n >>> 16) << 16)) >>> 0, (bigV[o + 6] & tint) >>> 0, bigV[o + 7]].forEach((v, w) => { if (!w) return; const l = seen[w]; let d = 0; for (let e = 1; e <= BACK && e <= l.length && !d; e++) if (l[l.length - e] === v) d = e; l.push(v); like[nc * w + j] = d; if (!d) own[w].push(v); });
    }
  }
  // which leaves hold only a part of their triangles? Their boxes are smaller than those of the whole ones
  const masks = new Uint8Array(nn), clips: number[] = [];
  for (let k = 0; k < nn; k++) {
    if (!(k & 63)) blocks[(k >> 6) * 3 + 2] = clips.length / 6; const o = (n0 + nodes[k]) * 20; let t = from[k];
    for (let s = 0; s < 8; s++) {
      const c = kinds[k * 8 + s]; if (!c || c > 3) continue; const lo = [1e30, 1e30, 1e30], hi = [-1e30, -1e30, -1e30]; for (let e = 0; e < c * 3; e++) { const v = tri[t * 3 + e] * 3; for (let a = 0; a < 3; a++) { const x = P[v + a]; if (x < lo[a]) lo[a] = x; if (x > hi[a]) hi[a] = x; } } t += c;
      const l = [0, 0, 0], h = [0, 0, 0]; for (let a = 0; a < 3; a++) { const e = 2 ** (((N[o + 3] >>> (a * 8)) & 255) - 127); l[a] = Math.max(lo[a], NF[o + a] + NB[o * 4 + 32 + a * 8 + s] * e - coarse); h[a] = Math.min(hi[a], NF[o + a] + NB[o * 4 + 56 + a * 8 + s] * e + coarse); if (h[a] < l[a]) { l[a] = lo[a]; h[a] = hi[a]; } }
      const face = (p: number[], r: number[]) => { const x = r[0] - p[0], y = r[1] - p[1], z = r[2] - p[2]; return x * y + y * z + z * x; }; if (face(l, h) > face(lo, hi) * 0.85) continue; masks[k] |= 1 << s;
      for (let a = 0; a < 3; a++) { const w = Math.max(1e-9, hi[a] - lo[a]); clips.push(Math.max(0, Math.min(255, Math.floor(((l[a] - lo[a]) / w) * 255)))); } for (let a = 0; a < 3; a++) { const w = Math.max(1e-9, hi[a] - lo[a]); clips.push(Math.max(0, Math.min(255, Math.floor(((hi[a] - h[a]) / w) * 255)))); }
    }
  }
  own[0] = [...uvs[0], ...uvs[1]]; const nq = clips.length / 6, head = new Uint32Array(HEAD); head[0] = nq; head[1] = tiers.length; head.set(tiers, 2); own.forEach((l, w) => { head[42 + w] = l.length; }); head[46] = BLUNT[level]; head[47] = FIXED;
  const bytes = (HEAD + cb.length + high.length + blocks.length) * 4 + nc * 16 + own.reduce((a, l) => a + l.length * 4, 0) + nt * 16 + nn * 13 + clips.length, b = new Uint8Array(Math.ceil(bytes / 4) * 4); let p = 0; for (const a of [head, cb, high, blocks]) { b.set(new Uint8Array(a.buffer), p); p += a.byteLength; }
  const planes = (a: ArrayLike<number>, n: number) => { for (let w = 0; w < a.length / (n || 1); w++) { for (let j = 0; j < n; j++) { const v = a[w * n + j]; b[p + j] = v; b[p + n + j] = v >>> 8; b[p + n * 2 + j] = v >>> 16; b[p + n * 3 + j] = v >>> 24; } p += n * 4; } }, turned = (a: ArrayLike<number>, n: number, k: number) => { for (let j = 0; j < n; j++) for (let w = 0; w < k; w++) b[p + w * n + j] = a[j * k + w]; p += n * k; };
  planes(p3, nc); b.set(like, p); p += like.length; for (const l of own) planes(l, l.length); planes(t4, nt); turned(kinds, nn, 8); planes(bases, nn); b.set(masks, p); p += nn; turned(clips, nq, 6); if (p !== bytes) throw new Error('a unit of the wrong length'); return { b, nc, nt, nn, tiers };
}

/** Back from the line's form: corners and triangles (numbers within the unit) in the order in which they went out. */
export function opened(b: Uint8Array, nc: number, nt: number): { V: Uint32Array; T: Uint32Array } {
  const u = new Uint32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)), f = new Float32Array(u.buffer), s = new Int32Array(u.buffer), kb = Math.ceil(nc / 256), nn = 0, word = (o: number, n: number, i: number) => (b[o + i] | (b[o + n + i] << 8) | (b[o + n * 2 + i] << 16) | (b[o + n * 3 + i] << 24)) >>> 0, zag = (v: number) => (v >>> 1) ^ -(v & 1); void nn;
  const V = new Uint32Array(nc * 8), F = new Float32Array(V.buffer), T = new Uint32Array(nt * 4), q = [0, 0, 0], next = [0, 0, 0, 0], bn = 1 << u[46], fixed = u[47] === FIXED, bu = fixed ? 1 : 1 << u[47], qu = [0, 0]; let low = Infinity;
  // the nodes' count isn't known here; their blocks lie before the bytes, and what lies behind the triangles tells how many there are
  const lists = u[42] + u[43] + u[44] + u[45], fix = (HEAD + kb * 12 + Math.ceil(nt / 256)) * 4 + nc * 16 + lists * 4 + nt * 16 + u[0] * 6; for (let n = Math.max(1, Math.floor((b.byteLength - fix) / 13.2) - 8); ; n++) { const w = fix + Math.ceil(n / 64) * 12 + n * 13; if (Math.ceil(w / 4) * 4 === b.byteLength) { low = n; break; } if (w > b.byteLength + 64) throw new Error('a unit that doesn\'t fit its length'); }
  const o0 = (HEAD + kb * 12 + Math.ceil(nt / 256) + Math.ceil(low / 64) * 3) * 4, o1 = o0 + nc * 12, o2 = [0, 1, 2, 3].map((w) => o1 + nc * 4 + [42, 43, 44, 45].slice(0, w).reduce((a, k) => a + u[k] * 4, 0)), o3 = o1 + nc * 4 + lists * 4, sign = (v: number) => (v << 16) >> 16;
  for (let i = 0; i < nc; i++) {
    const k = HEAD + (i >> 8) * 12, o = i * 8; if (!(i & 255)) { q.fill(0); qu.fill(0); for (let w = 0; w < 4; w++) next[w] = u[k + 8 + w]; } const step = 2 ** u[k + 3] / 4096; for (let c = 0; c < 3; c++) { q[c] += zag(word(o0 + nc * 4 * c, nc, i)); F[o + c] = (s[k + c] + q[c]) * step; }
    const m = [0, 1, 2, 3].map((w) => b[o1 + nc * w + i]), get = (w: number) => word(o2[w], u[42 + w], next[w]++);
    if (m[0]) { V[o + 4] = V[o - m[0] * 8 + 4]; V[o + 5] = V[o - m[0] * 8 + 5]; } else if (fixed) { const e = next[0]++, fine = 65536 / 2 ** u[k + 6]; for (let c = 0; c < 2; c++) { qu[c] += zag(word(o2[0], u[42], e + c * (u[42] >> 1))); F[o + 4 + c] = (s[k + 4 + c] + qu[c]) / fine; } } else { const p = get(0); F[o + 4] = f[k + 4] + (p & 65535) * bu * f[k + 6]; F[o + 5] = f[k + 5] + (p >>> 16) * bu * f[k + 7]; }
    if (m[1]) V[o + 3] = V[o - m[1] * 8 + 3]; else { const p = get(1), c = (v: number) => Math.max(-32767, Math.min(32767, sign(v) * bn)) & 0xffff; V[o + 3] = (c(p) | (c(p >>> 16) << 16)) >>> 0; } V[o + 6] = m[2] ? V[o - m[2] * 8 + 6] : get(2); V[o + 7] = m[3] ? V[o - m[3] * 8 + 7] : get(3);
  }
  let high = 0; for (let i = 0; i < nt; i++) { for (let c = 0; c < 3; c++) { const d = word(o3 + nt * 4 * c, nt, i); T[i * 4 + c] = d ? high - d : high++; } T[i * 4 + 3] = word(o3 + nt * 12, nt, i); } return { V, T };
}
