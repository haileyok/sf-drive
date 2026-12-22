/**
 * One unit of the city (a cell or a thing at one level of detail) made small for the line: corners in 28 bytes (places as steps from the one before), triangles in 16 in the order of its
 * search tree, nodes turned, bytes of a kind together. wgsl/unit.wgsl undoes it on the card, `opened` here.
 */
/** corners (8 words each), triangles (3 corners, material), nodes and tested triangles as bin/bvh writes them, and where each unit's begin (meshat.bin) */
export interface Lists { V: Uint32Array; T: Uint32Array; N: Uint32Array; B: Uint32Array; at: Uint32Array; units: number }
export interface Small { b: Uint8Array; nc: number; nt: number; nn: number }
const zig = (d: number) => ((d << 1) ^ (d >> 31)) >>> 0;
/** the grid of positions by level, as a power of two of a quarter of a millimetre; and how many of their lowest bits normals and pictures' places may lose */
const GRID = [0, 1, 3, 4, 5, 7, 8], BLUNT = [3, 3, 5, 6, 6, 7, 7], SMEAR = [0, 0, 2, 3, 3, 4, 4];
const numbers = new WeakMap<Lists, Int32Array>();
export function small(L: Lists, i: number, level: number): Small {
  const { V: bigV, T: bigT, N, B, at } = L; let number = numbers.get(L); if (!number) numbers.set(L, (number = new Int32Array(bigV.length / 8).fill(-1)));
  const bn = 1 << BLUNT[level], bu = 1 << SMEAR[level], n0 = at[i * 8], t1 = at[i * 8 + 1], nn = (i + 1 < L.units ? at[(i + 1) * 8] : N.length / 20) - n0, count = (i + 1 < L.units ? at[(i + 1) * 8 + 1] : B.length / 12) - t1, order: number[] = [], tri = new Uint32Array(count * 4);
  for (let k = 0; k < count; k++) { const o = B[(t1 + k) * 12 + 11] * 4; for (let c = 0; c < 3; c++) { const v = bigT[o + c]; if (number[v] < 0) { number[v] = order.length; order.push(v); } tri[k * 4 + c] = number[v]; } tri[k * 4 + 3] = bigT[o + 3]; } for (const v of order) number[v] = -1;
  const nc = order.length, kb = Math.ceil(nc / 256), tb = Math.ceil(count / 256), c6 = new Uint32Array(nc * 7), cb = new Uint32Array(kb * 8), cf = new Float32Array(cb.buffer), ci = new Int32Array(cb.buffer), t4 = new Uint32Array(count * 4), base = new Uint32Array(tb), F = new Float32Array(bigV.buffer, bigV.byteOffset, bigV.length);
  for (let k = 0; k < kb; k++) {
    const a = k * 256, b = Math.min(nc, a + 256), lo = [Infinity, Infinity, Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity, -Infinity, -Infinity];
    for (let j = a; j < b; j++) { const o = order[j] * 8; for (let c = 0; c < 5; c++) { const v = F[o + (c < 3 ? c : c + 1)]; if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v; } }
    const wide = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]); let s = GRID[level]; while (wide / (2 ** s / 4096) > 2097000) s++; const g = 4096 / 2 ** s, b3 = [0, 1, 2].map((c) => Math.floor(lo[c] * g)), us = (hi[3] - lo[3]) / 65535 || 1, vs = (hi[4] - lo[4]) / 65535 || 1; ci.set(b3, k * 8); cb[k * 8 + 3] = s; cf.set([lo[3], lo[4], us, vs], k * 8 + 4); const was = [0, 0, 0];
    for (let j = a; j < b; j++) { const o = order[j] * 8, x = Math.round(F[o] * g) - b3[0], y = Math.round(F[o + 1] * g) - b3[1], z = Math.round(F[o + 2] * g) - b3[2], n = bigV[o + 3], q = (w: number) => Math.max(-32767, Math.min(32767, Math.round(((w << 16) >> 16) / bn) * bn)) & 0xffff, r = (w: number) => Math.min(65535, Math.round(w / bu) * bu); [x, y, z].forEach((p, c) => { c6[nc * c + j] = zig(p - was[c]); was[c] = p; }); c6[nc * 3 + j] = (r((F[o + 4] - lo[3]) / us) | (r((F[o + 5] - lo[4]) / vs) << 16)) >>> 0; c6[nc * 4 + j] = (q(n) | (q(n >>> 16) << 16)) >>> 0; c6[nc * 5 + j] = bigV[o + 6]; c6[nc * 6 + j] = bigV[o + 7]; }
  }
  for (let k = 0; k < tb; k++) { const a = k * 256, b = Math.min(count, a + 256); let lo = 0xffffffff; for (let j = a; j < b; j++) lo = Math.min(lo, tri[j * 4]); base[k] = lo; for (let j = a; j < b; j++) { const o = j * 4; t4[j] = tri[o] - lo; t4[count + j] = zig(tri[o + 1] - tri[o]); t4[count * 2 + j] = zig(tri[o + 2] - tri[o]); t4[count * 3 + j] = tri[o + 3]; } }
  const turned = new Uint32Array(nn * 20); for (let j = 0; j < nn; j++) for (let w = 0; w < 20; w++) turned[w * nn + j] = N[(n0 + j) * 20 + w];
  // the parts one after the other: blocks of corners, of triangles (whole words), then corners, triangles, nodes, each word in four planes of bytes
  const b = new Uint8Array((cb.length + base.length + c6.length + t4.length + turned.length) * 4); let p = 0; for (const a of [cb, base]) { b.set(new Uint8Array(a.buffer), p); p += a.byteLength; }
  const planes = (a: Uint32Array, n: number) => { for (let w = 0; w < a.length / n; w++) { for (let j = 0; j < n; j++) { const v = a[w * n + j]; b[p + j] = v; b[p + n + j] = v >>> 8; b[p + n * 2 + j] = v >>> 16; b[p + n * 3 + j] = v >>> 24; } p += n * 4; } }; planes(c6, nc); planes(t4, count); planes(turned, nn); return { b, nc, nt: count, nn };
}

/** Back from the line's form: corners and triangles (numbers within the unit) in the order in which they went out. */
export function opened(b: Uint8Array, nc: number, nt: number): { V: Uint32Array; T: Uint32Array } {
  const u = new Uint32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)), f = new Float32Array(u.buffer), s = new Int32Array(u.buffer), kb = Math.ceil(nc / 256) * 8, tb = Math.ceil(nt / 256), o0 = (kb + tb) * 4, word = (o: number, n: number, w: number, i: number) => { const a = o + w * n * 4 + i; return (b[a] | (b[a + n] << 8) | (b[a + n * 2] << 16) | (b[a + n * 3] << 24)) >>> 0; }, zag = (v: number) => (v >>> 1) ^ -(v & 1);
  const V = new Uint32Array(nc * 8), F = new Float32Array(V.buffer), T = new Uint32Array(nt * 4), q = [0, 0, 0], o1 = o0 + nc * 28;
  for (let i = 0; i < nc; i++) { const k = (i >> 8) * 8; if (!(i & 255)) q.fill(0); const step = 2 ** u[k + 3] / 4096; for (let c = 0; c < 3; c++) { q[c] += zag(word(o0, nc, c, i)); F[i * 8 + c] = (s[k + c] + q[c]) * step; } const p = word(o0, nc, 3, i); V[i * 8 + 3] = word(o0, nc, 4, i); F[i * 8 + 4] = f[k + 4] + (p & 65535) * f[k + 6]; F[i * 8 + 5] = f[k + 5] + (p >>> 16) * f[k + 7]; V[i * 8 + 6] = word(o0, nc, 5, i); V[i * 8 + 7] = word(o0, nc, 6, i); }
  for (let i = 0; i < nt; i++) { const a = word(o1, nt, 0, i) + u[kb + (i >> 8)]; T[i * 4] = a; T[i * 4 + 1] = a + zag(word(o1, nt, 1, i)); T[i * 4 + 2] = a + zag(word(o1, nt, 2, i)); T[i * 4 + 3] = word(o1, nt, 3, i); } return { V, T };
}
