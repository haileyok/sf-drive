/** What takes a while and needs no card, away from the page's own thread: which things are drawn where, with the tree over them (src/stream.ts), and which lamps burn round here (src/renderer.ts). */
import { burning } from "./burning";
import { PLACE, wideTree } from "./tree";

/** `things`: 16 numbers each (place and turn in 12, kind, colours) | `boxes`: 6 a unit | `list`: thing or -1, unit, first node, first triangle of everything that is drawn | `lamps`: all there are | `tops`: the uppermost nodes of a unit (src/tree.ts) */
export type Job = { things: Float32Array<ArrayBuffer>; boxes: Float32Array<ArrayBuffer> } | { unit: number; tops: Float32Array<ArrayBuffer> } | { list: Int32Array<ArrayBuffer>; most: number; eye: [number, number, number]; near: number } | { lamps: Float32Array<ArrayBuffer> } | { hour: number; night: number; eye: [number, number] };
export interface Laid { inst: Uint32Array<ArrayBuffer>; nodes: Uint32Array<ArrayBuffer>; table: Uint32Array<ArrayBuffer> }
let T = new Float32Array(0), U = new Uint32Array(0), B = new Float32Array(0), back = new Float32Array(0), lamps = new Float32Array(0); const upper = new Map<number, Float32Array>();
const say = (m: unknown, t: Transferable[]) => (postMessage as (m: unknown, t: Transferable[]) => void)(m, t);

/** the way back into each thing's own space */
function backs() {
  const n = T.length / 16; back = new Float32Array(n * 12);
  for (let i = 0; i < n; i++) {
    const o = i * 16, w = i * 12, a = T[o], b = T[o + 1], c = T[o + 2], x = T[o + 3], d = T[o + 4], e = T[o + 5], f = T[o + 6], y = T[o + 7], g = T[o + 8], h = T[o + 9], k = T[o + 10], z = T[o + 11], A = e * k - f * h, D = f * g - d * k, C = d * h - e * g, q = 1 / (a * A + b * D + c * C);
    back[w] = A * q; back[w + 1] = (c * h - b * k) * q; back[w + 2] = (b * f - c * e) * q; back[w + 4] = D * q; back[w + 5] = (a * k - c * g) * q; back[w + 6] = (c * d - a * f) * q; back[w + 8] = C * q; back[w + 9] = (b * g - a * h) * q; back[w + 10] = (a * e - b * d) * q;
    for (let l = w; l < w + 12; l += 4) back[l + 3] = -(back[l] * x + back[l + 1] * y + back[l + 2] * z);
  }
}
/** The boxes of cells and things overlap much, and a ray that enters one often finds nothing in there. So the tree over them doesn't name each as a whole: the largest are taken apart into the
 *  uppermost branches of their own trees (Benthin and others 2017, "Improved Two-Level BVHs using Partial Re-Braiding"), until there are `most` pieces. */
function apart(n: number, box: Float32Array, inst: Float32Array, list: Int32Array, most: number, eye: number[], near: number): { box: Float32Array; ids: Uint32Array } {
  const out = new Float32Array(most * 6), ids = new Uint32Array(most), from = new Int32Array(most), area = new Float32Array(most), heap = new Int32Array(most); let count = 0, size = 0;
  const up = (e: number) => { let i = size++; while (i > 0) { const p = (i - 1) >> 1; if (area[heap[p]] >= area[e]) break; heap[i] = heap[p]; i = p; } heap[i] = e; }, pop = () => { const top = heap[0], e = heap[--size]; let i = 0; for (;;) { let c = i * 2 + 1; if (c >= size) break; if (c + 1 < size && area[heap[c + 1]] > area[heap[c]]) c++; if (area[heap[c]] <= area[e]) break; heap[i] = heap[c]; i = c; } heap[i] = e; return top; };
  const enter = (e: number, i: number, k: number) => { const o = e * 6, x = out[o + 3] - out[o], y = out[o + 4] - out[o + 1], z = out[o + 5] - out[o + 2]; const a = Math.max(0, out[o] - eye[0], eye[0] - out[o + 3]), b = Math.max(0, out[o + 1] - eye[1], eye[1] - out[o + 4]), c = Math.max(0, out[o + 2] - eye[2], eye[2] - out[o + 5]); area[e] = (x * y + y * z + z * x) / (1 + (a * a + b * b + c * c) / (near * near)); from[e] = k; const t = upper.get(list[i * 4 + 1]); if (t && t[k * 10 + 7] > 0) up(e); };
  for (let i = 0; i < n; i++) { const e = count++; for (let c = 0; c < 6; c++) out[e * 6 + c] = box[i * 6 + c]; ids[e] = i; enter(e, i, 0); }
  while (size && count + 7 <= most) {
    const e = pop(), i = ids[e] & 0x1ffff, t = upper.get(list[i * PLACE + 1])!, k = from[e], first = t[k * 10 + 7], many = t[k * 10 + 8], m = i * 32 + 12; if (t[(first + many - 1) * 10] > 32767) continue;
    for (let q = 0; q < many; q++) {
      const at = q ? count++ : e, s = (first + q) * 10; ids[at] = (i | (t[s] << 17)) >>> 0;
      for (let g = 0; g < 3; g++) { const x = inst[m + g * 4], y = inst[m + g * 4 + 1], z = inst[m + g * 4 + 2], c = inst[m + g * 4 + 3] + (x * (t[s + 1] + t[s + 4]) + y * (t[s + 2] + t[s + 5]) + z * (t[s + 3] + t[s + 6])) / 2, h = (Math.abs(x) * (t[s + 4] - t[s + 1]) + Math.abs(y) * (t[s + 5] - t[s + 2]) + Math.abs(z) * (t[s + 6] - t[s + 3])) / 2 + 0.002; out[at * 6 + g] = c - h; out[at * 6 + 3 + g] = c + h; }
      enter(at, i, first + q);
    }
  }
  return { box: out.subarray(0, count * 6), ids: ids.subarray(0, count) };
}
function lay(list: Int32Array, most: number, eye: number[], near: number): Laid {
  const n = list.length / PLACE, box = new Float32Array(n * 6), inst = new Float32Array(n * 32), iu = new Uint32Array(inst.buffer);
  for (let i = 0; i < n; i++) {
    const o6 = i * PLACE, k = list[o6], b = list[o6 + 1] * 6, r = i * 32, w = i * 6; iu[r + 24] = list[o6 + 2]; iu[r + 25] = list[o6 + 3];
    if (k < 0) { inst[r] = inst[r + 5] = inst[r + 10] = inst[r + 12] = inst[r + 17] = inst[r + 22] = 1; iu[r + 27] = 0xffffffff; if (k < -1) { iu[r + 29] = list[o6 + 4]; iu[r + 30] = list[o6 + 5]; iu[r + 31] = -1 - k; } for (let g = 0; g < 6; g++) box[w + g] = B[b + g]; continue; }
    const o = k * 16; for (let g = 0; g < 12; g++) { inst[r + g] = back[k * 12 + g]; inst[r + 12 + g] = T[o + g]; } iu[r + 26] = U[o + 13]; iu[r + 27] = U[o + 14];
    for (let g = 0; g < 3; g++) { const x = T[o + g * 4], y = T[o + g * 4 + 1], z = T[o + g * 4 + 2], m = T[o + g * 4 + 3] + (x * (B[b] + B[b + 3]) + y * (B[b + 1] + B[b + 4]) + z * (B[b + 2] + B[b + 5])) / 2, h = (Math.abs(x) * (B[b + 3] - B[b]) + Math.abs(y) * (B[b + 4] - B[b + 1]) + Math.abs(z) * (B[b + 5] - B[b + 2])) / 2 + 0.002; box[w + g] = m - h; box[w + 3 + g] = m + h; }
  }
  const a = apart(n, box, inst, list, Math.max(n, most), eye, near); return { inst: iu, ...wideTree(a.box, a.ids) };
}
onmessage = (e: MessageEvent<Job>) => {
  const m = e.data;
  if ("things" in m) { T = m.things; U = new Uint32Array(T.buffer); B = m.boxes; backs(); }
  else if ("list" in m) { const t = lay(m.list, m.most, m.eye, m.near); say(t, [t.inst.buffer, t.nodes.buffer, t.table.buffer]); }
  else if ("tops" in m) upper.set(m.unit, m.tops);
  else if ("lamps" in m) lamps = m.lamps;
  else { const b = burning(lamps, m.hour, m.night, m.eye); say(b, [b.lamps.buffer, b.tree.buffer, b.open.buffer]); }
};
