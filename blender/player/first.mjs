// first.mjs <person.bin>: what the first picture needs and what may come after it, beside it:
//   <person>_a.bin  bones, the two coarser forms (3 m and further) with only the corners they use, whole what has none, the body for the shadow maps
//   <person>_b.bin  the other corners and the triangles of the full form; the whole is a's corners and then these
// Head as in person.bin. Places and shifts are whole numbers of `step` metres here (int16), each number of a corner in a column of its own as the difference to the corner before, low bytes first:
// half of what floats need.
import { readFileSync, writeFileSync } from "node:fs";
const file = process.argv[2], raw = readFileSync(file), n = raw.readUInt32LE(0), head = JSON.parse(raw.subarray(4, 4 + n).toString()), body = raw.subarray(4 + n);
const KINDS = { p: [Float32Array, 3], n: [Int16Array, 4], t: [Int16Array, 4], uv: [Uint16Array, 2], k: [Uint8Array, 4], b: [Uint8Array, 4], w: [Uint8Array, 4], blink: [Float32Array, 3], smile: [Float32Array, 3] };
const STEP = { p: 6e-5, blink: 1e-5, smile: 1e-5 };
const read = (T, from, count) => new T(new Uint8Array(body.subarray(from, from + count * T.BYTES_PER_ELEMENT)).buffer);
const rows = (a, w, l) => { const o = new a.constructor(l.length * w); l.forEach((j, i) => { for (let q = 0; q < w; q++) o[i * w + q] = a[j * w + q]; }); return o; };
let worst = 0;
/** int16 differences by columns, all low bytes of a column, then all high ones */
const columns = (a, w, step) => {
  const c = a.length / w, o = Buffer.alloc(a.length * 2);
  for (let q = 0; q < w; q++) for (let i = 0, was = 0; i < c; i++) {
    const v = Math.round(a[i * w + q] / step); if (Math.abs(v) > 32767) throw new Error(`${v}: too far for ${step}`); worst = Math.max(worst, Math.abs(v * step - a[i * w + q]));
    const d = (v - was) & 65535; was = v; o[2 * q * c + i] = d & 255; o[(2 * q + 1) * c + i] = d >> 8;
  }
  return o;
};
const file_ = () => { const blobs = []; let at = 0; return { put: (a) => { const b = Buffer.isBuffer(a) ? a : Buffer.from(a.buffer, a.byteOffset, a.byteLength), pad = Buffer.alloc(-b.length & 3), o = at; blobs.push(b, pad); at += b.length + pad.length; return o; },
  write: (h, to) => { let j = Buffer.from(JSON.stringify(h)); j = Buffer.concat([j, Buffer.alloc(-j.length & 3, 32)]); const l = Buffer.alloc(4); l.writeUInt32LE(j.length); writeFileSync(to, Buffer.concat([l, j, ...blobs])); console.log(to, ((4 + j.length + at) / 1e6).toFixed(2), "MB"); } }; };
const A = file_(), B = file_(), a = { ...head, step: STEP, meshes: {}, end: undefined }, b = { meshes: {} };
for (const [key, m] of Object.entries(head.meshes)) {
  const wide = m.corners > 65535 ? Uint32Array : Uint16Array, full = read(wide, m.i, m.triangles * 3), coarse = (m.coarse ?? []).map((c) => (c.triangles ? read(wide, c.i, c.triangles * 3) : new wide(0)));
  // a part without coarser forms comes whole at once (the water at her lids: small, and its program has to be made with the others)
  const only = coarse.every((c) => !c.length), first = new Set(only ? full : []); for (const c of coarse) for (const j of c) first.add(j);
  const l1 = [...first].sort((x, y) => x - y), l2 = Array.from({ length: m.corners }, (_, i) => i).filter((i) => !first.has(i)), to = new Uint32Array(m.corners);
  [...l1, ...l2].forEach((j, i) => { to[j] = i; });
  const some = (f, l, extra) => { const o = { corners: l.length, ...extra }; if (l.length) for (const [k, [T, w]] of Object.entries(KINDS)) if (m[k] !== undefined) { const r = rows(read(T, m[k], m.corners * w), w, l); o[k] = f.put(STEP[k] ? columns(r, w, STEP[k]) : r); } return o; };
  a.meshes[key] = some(A, l1, { all: m.corners, triangles: m.triangles, low: m.low, high: m.high, ...(only ? { i: A.put(Uint16Array.from(full, (j) => to[j])) } : {}), coarse: coarse.map((c) => ({ triangles: c.length / 3, i: c.length ? A.put(Uint16Array.from(c, (j) => to[j])) : 0 })) });
  if (!only) b.meshes[key] = some(B, l2, { triangles: m.triangles, i: B.put(wide.from(full, (j) => to[j])) });
  console.log(key, l1.length, "+", l2.length, "corners");
}
const s = head.shade; a.shade = { ...s, p: A.put(columns(read(Float32Array, s.p, s.corners * 3), 3, STEP.p)), b: A.put(read(Uint8Array, s.b, s.corners * 4)), w: A.put(read(Uint8Array, s.w, s.corners * 4)), i: A.put(read(Uint16Array, s.i, s.triangles * 3)) };
A.write(a, file.replace(/\.bin$/, "_a.bin")); B.write(b, file.replace(/\.bin$/, "_b.bin")); console.log("furthest from its place", (worst * 1e3).toFixed(3), "mm");
