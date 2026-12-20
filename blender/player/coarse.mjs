// coarse.mjs <repo> <person.bin>: adds coarser forms to a person: the same corners, fewer triangles (40,000 and 10,000), and one body of its own of 5,000 for the shadow maps
import { createRequire } from "node:module"; import { readFileSync, writeFileSync } from "node:fs"; import { pathToFileURL } from "node:url";
const [repo, file] = process.argv.slice(2), { MeshoptSimplifier: M } = await import(pathToFileURL(createRequire(repo + "/package.json").resolve("meshoptimizer"))); await M.ready;
const raw = readFileSync(file), n = raw.readUInt32LE(0), head = JSON.parse(raw.subarray(4, 4 + n).toString()), body = raw.subarray(4 + n), blobs = [];
const whole = Buffer.from(body.subarray(0, head.end ?? body.length)); let at = (head.end = whole.length); blobs.push(whole);
const put = (a) => { const b = Buffer.from(a.buffer, a.byteOffset, a.byteLength), o = at, pad = Buffer.alloc(-b.length & 3); blobs.push(b, pad); at += b.length + pad.length; return o; };
const read = (T, from, count) => new T(new Uint8Array(body.subarray(from, from + count * T.BYTES_PER_ELEMENT)).buffer);
const WANT = { skin: [11000, 2000], eyes: [900, 0], tear: [0, 0], hair: [10500, 2600], cloth: [17500, 5400] }, SHADE = { skin: 700, hair: 900, cloth: 3400 }, shade = { p: [], b: [], w: [], i: [] };
for (const [key, m] of Object.entries(head.meshes)) {
  const c = m.corners, p = read(Float32Array, m.p, c * 3), nn = read(Int16Array, m.n, c * 4), uv = read(Uint16Array, m.uv, c * 2), k = read(Uint8Array, m.k, c * 4), b = read(Uint8Array, m.b, c * 4), w = read(Uint8Array, m.w, c * 4), idx = Uint32Array.from(read(c > 65535 ? Uint32Array : Uint16Array, m.i, m.triangles * 3));
  const A = new Float32Array(c * 7); for (let i = 0; i < c; i++) { for (let j = 0; j < 3; j++) A[i * 7 + j] = nn[i * 4 + j] / 32767; A[i * 7 + 3] = uv[i * 2] / 65535; A[i * 7 + 4] = uv[i * 2 + 1] / 65535; A[i * 7 + 5] = k[i * 4] / 255; A[i * 7 + 6] = k[i * 4 + 3] / 255; }
  // coarse skin would come through the collar: the neck ends higher there
  const bare = key !== "skin" ? idx : idx.filter((_, i) => { const t = i - (i % 3), y = (q) => p[idx[t + q] * 3 + 1], z = (q) => p[idx[t + q] * 3 + 2], mid = (y(0) + y(1) + y(2)) / 3; return mid < 1.2 || mid > ((z(0) + z(1) + z(2)) / 3 < -0.01 ? 1.455 : 1.385); });
  const fewer = (want, weights, flags = []) => (want ? M.simplifyWithAttributes(want < 5000 ? bare : idx, p, 3, A, 7, weights, null, want * 3, 1, flags) : [new Uint32Array(0), 0]);
  // the hairs are many small bands: of some of them nothing is left, the others stay as they are
  const hair = key === "hair", bands = hair ? parts(idx, c) : null, some = (want) => {
    const keep = bands.map((t, i) => ({ t, i, r: ((i * 2654435761) >>> 0) / 4294967296 })), out = []; let left = want;
    const share = want / (idx.length / 3); for (const e of keep) if (e.r < share * 1.9) out.push(...e.t);
    return M.simplifyWithAttributes(Uint32Array.from(out), p, 3, A, 7, [0.05, 0.05, 0.05, 0.4, 0.4, 0, 0], null, want * 3, 1, []);
  };
  m.coarse = WANT[key].map((want) => { const [i, e] = hair ? some(want) : fewer(want, [0.35, 0.35, 0.35, 1, 1, 0.1, 0.1]); console.log(key, want, "->", i.length / 3, "error", e.toFixed(4)); return { triangles: i.length / 3, i: put(c > 65535 ? i : Uint16Array.from(i)) }; });
  if (SHADE[key]) {
    const [i] = hair ? some(SHADE[key]) : fewer(SHADE[key], [0.1, 0.1, 0.1, 0, 0, 0, 0]), used = new Map(), from = shade.p.length / 3;
    for (const j of i) { if (!used.has(j)) { used.set(j, from + used.size); for (let q = 0; q < 3; q++) shade.p.push(p[j * 3 + q] - (nn[j * 4 + q] / 32767) * (key === "skin" ? 0.006 : hair ? 0.004 : 0.007)); for (let q = 0; q < 4; q++) { shade.b.push(b[j * 4 + q]); shade.w.push(w[j * 4 + q]); } } shade.i.push(used.get(j)); }
  }
}
head.shade = { corners: shade.p.length / 3, triangles: shade.i.length / 3, p: put(Float32Array.from(shade.p)), b: put(Uint8Array.from(shade.b)), w: put(Uint8Array.from(shade.w)), i: put(Uint16Array.from(shade.i)) };
let h = Buffer.from(JSON.stringify(head)); h = Buffer.concat([h, Buffer.alloc(-h.length & 3, 32)]); const l = Buffer.alloc(4); l.writeUInt32LE(h.length); writeFileSync(file, Buffer.concat([l, h, ...blobs])); console.log("shade", head.shade.triangles, "MB", ((4 + h.length + at) / 1e6).toFixed(2));

/** the triangles of each connected piece */
function parts(idx, c) {
  const up = new Int32Array(c).map((_, i) => i), top = (i) => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; };
  for (let i = 0; i < idx.length; i += 3) { const a = top(idx[i]); up[top(idx[i + 1])] = a; up[top(idx[i + 2])] = a; }
  const by = new Map(); for (let i = 0; i < idx.length; i += 3) { const r = top(idx[i]); let l = by.get(r); if (!l) by.set(r, (l = [])); l.push(idx[i], idx[i + 1], idx[i + 2]); }
  return [...by.values()];
}
