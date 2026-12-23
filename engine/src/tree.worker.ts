/** What takes a while and needs no card, away from the page's own thread: which things are drawn where, with the tree over them (src/stream.ts), and which lamps burn round here (src/renderer.ts). */
import { burning, nearby, type Lamps } from "./burning";
import { PLACE, wideTree } from "./tree";

/** `things`: 16 numbers each (place and turn in 12, kind, colours) | `boxes`: 6 a unit | `list`: thing or -1, unit, first node, first triangle of everything that is drawn | `lamps`: all there are */
export type Job = { things: Float32Array<ArrayBuffer>; boxes: Float32Array<ArrayBuffer>; /** numbers of the first of these units and things */ units: number; first: number } | { list: Int32Array<ArrayBuffer> } | { lamps: Float32Array<ArrayBuffer>; /** the middle of the tile they stand in; without it they count everywhere, and take the place of those before */ at?: [number, number] } | { hour: number; night: number; eye: [number, number] };
export interface Laid { inst: Uint32Array<ArrayBuffer>; nodes: Uint32Array<ArrayBuffer>; table: Uint32Array<ArrayBuffer> }
let T = new Float32Array(0), U = new Uint32Array(0), B = new Float32Array(0), back = new Float32Array(0); const lamps: Lamps[] = [];
const say = (m: unknown, t: Transferable[]) => (postMessage as (m: unknown, t: Transferable[]) => void)(m, t);

/** the way back into each thing's own space */
function backs(from: number, n: number) {
  for (let i = from; i < n; i++) {
    const o = i * 16, w = i * 12, a = T[o], b = T[o + 1], c = T[o + 2], x = T[o + 3], d = T[o + 4], e = T[o + 5], f = T[o + 6], y = T[o + 7], g = T[o + 8], h = T[o + 9], k = T[o + 10], z = T[o + 11], A = e * k - f * h, D = f * g - d * k, C = d * h - e * g, q = 1 / (a * A + b * D + c * C);
    back[w] = A * q; back[w + 1] = (c * h - b * k) * q; back[w + 2] = (b * f - c * e) * q; back[w + 4] = D * q; back[w + 5] = (a * k - c * g) * q; back[w + 6] = (c * d - a * f) * q; back[w + 8] = C * q; back[w + 9] = (b * g - a * h) * q; back[w + 10] = (a * e - b * d) * q;
    for (let l = w; l < w + 12; l += 4) back[l + 3] = -(back[l] * x + back[l + 1] * y + back[l + 2] * z);
  }
}
function lay(list: Int32Array): Laid {
  const n = list.length / PLACE, box = new Float32Array(n * 6), inst = new Float32Array(n * 32), iu = new Uint32Array(inst.buffer);
  for (let i = 0; i < n; i++) {
    const o6 = i * PLACE, k = list[o6], b = list[o6 + 1] * 6, r = i * 32, w = i * 6; iu[r + 24] = list[o6 + 2]; iu[r + 25] = list[o6 + 3];
    if (k < 0) { inst[r] = inst[r + 5] = inst[r + 10] = inst[r + 12] = inst[r + 17] = inst[r + 22] = 1; iu[r + 27] = 0xffffffff; if (k < -1) { iu[r + 29] = list[o6 + 4]; iu[r + 30] = list[o6 + 5]; iu[r + 31] = -1 - k; } for (let g = 0; g < 6; g++) box[w + g] = B[b + g]; continue; }
    const o = k * 16; for (let g = 0; g < 12; g++) { inst[r + g] = back[k * 12 + g]; inst[r + 12 + g] = T[o + g]; } iu[r + 26] = U[o + 13]; iu[r + 27] = U[o + 14];
    for (let g = 0; g < 3; g++) { const x = T[o + g * 4], y = T[o + g * 4 + 1], z = T[o + g * 4 + 2], m = T[o + g * 4 + 3] + (x * (B[b] + B[b + 3]) + y * (B[b + 1] + B[b + 4]) + z * (B[b + 2] + B[b + 5])) / 2, h = (Math.abs(x) * (B[b + 3] - B[b]) + Math.abs(y) * (B[b + 4] - B[b + 1]) + Math.abs(z) * (B[b + 5] - B[b + 2])) / 2 + 0.002; box[w + g] = m - h; box[w + 3 + g] = m + h; }
  }
  return { inst: iu, ...wideTree(box) };
}
onmessage = (e: MessageEvent<Job>) => {
  const m = e.data;
  if ("things" in m) {
    const n = m.first + m.things.length / 16, grown = (a: Float32Array<ArrayBuffer>, size: number) => { if (a.length >= size) return a; const b = new Float32Array(size * 2); b.set(a); return b; };
    T = grown(T, n * 16); U = new Uint32Array(T.buffer); back = grown(back, n * 12); B = grown(B, m.units * 6 + m.boxes.length); T.set(m.things, m.first * 16); B.set(m.boxes, m.units * 6); backs(m.first, n);
  }
  else if ("list" in m) { const t = lay(m.list); say(t, [t.inst.buffer, t.nodes.buffer, t.table.buffer]); }
  else if ("lamps" in m) { if (!m.at) { const k = lamps.findIndex((l) => !l.at); if (k >= 0) lamps.splice(k, 1); } lamps.push(m); }
  else { const b = burning(nearby(lamps, m.eye), m.hour, m.night, m.eye); say(b, [b.lamps.buffer, b.tree.buffer, b.open.buffer]); }
};
