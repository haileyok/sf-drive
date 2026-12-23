/** One frame of the crowd on the CPU, bent the way the card bends it, to render in Blender (tools/crowd_look.py) before believing it:
 *    node engine/tools/crowd_shot.mjs <frame.json> <out.bin> [--part <dir>] [--reach 60] [--most 80]
 * frame.json as tools/crowd_test.ts writes it: { eye, view, figures: [{ person, m, clip, at, share, lean, look, tint }] } (what put.figure got), or a lineup made by hand.
 * The nearest `most` figures within `reach` metres of the eye: body and head (and ponytail) posed as walkers_check.mjs does (the clips' turns mixed by their shares, down the
 * chain from the hips; leaning and the head's look left out), set where m says, in scene coordinates; a garment's corners in the figure's colour set (wgsl/figure.wgsl skin()).
 * out.bin = u32 length of a JSON head ({ eye, view, dir, materials (part.json's), pieces: [{ name, figure, verts, tris }] }), then per piece: corners (f32 x 3), uv (f32 x 2),
 * colour (u8 x 4, sRGB as the card unpacks it), triangles (u32 x 3), material of each (u16, then padding to 4 bytes). */
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';

const args = process.argv.slice(2), opt = (k, d) => { const i = args.indexOf(`--${k}`); if (i < 0) return d; const v = args[i + 1]; args.splice(i, 2); return v; };
const dir = opt('part', join(homedir(), 'scratch-ref/sf-drive/work/walkers/parts/walkers')), reach = Number(opt('reach', 60)), most = Number(opt('most', 80));
const [frameFile, outFile] = args;
const frame = JSON.parse(readFileSync(frameFile, 'utf8'));
const part = JSON.parse(readFileSync(join(dir, 'part.json'), 'utf8')), bin = readFileSync(join(dir, 'part.bin'));
const moves = JSON.parse(readFileSync(join(dir, 'moves.json'), 'utf8')), mb = readFileSync(join(dir, 'moves.bin'));
const I16 = new Int16Array(mb.buffer, mb.byteOffset, mb.byteLength / 2), B = moves.bones.length, PER = 4 + 4 * B;
const at = (T, o, n) => new T(bin.buffer.slice(bin.byteOffset + o, bin.byteOffset + o + n * T.BYTES_PER_ELEMENT));
const meshes = new Map();
const mesh = (name) => {
  if (meshes.has(name)) return meshes.get(name);
  const m = part.meshes.find((q) => q.name === name); if (!m) { meshes.set(name, null); return null; }
  const r = { m, pos: at(Float32Array, m.pos, m.verts * 3), idx: at(Uint32Array, m.idx, m.tris * 3), uv: at(Float32Array, m.uv, m.verts * 2), x: m.x !== undefined ? at(Uint32Array, m.x, m.verts) : null,
    col: m.col !== undefined ? at(Uint8Array, m.col, m.verts * 4) : null, mats: m.mats !== undefined ? at(Uint16Array, m.mats, m.tris) : new Uint16Array(m.tris).fill(m.mat ?? 0) };
  meshes.set(name, r); return r;
};

function frameQuat(c, f, b, out) {
  const C = moves.clips[c], i0 = Math.floor(f) % C.frames, u = f - Math.floor(f), i1 = C.loop ? (i0 + 1) % C.frames : Math.min(i0 + 1, C.frames - 1);
  const a = (C.first + i0) * PER + 4 + b * 4, d = (C.first + i1) * PER + 4 + b * 4;
  let dot = 0; for (let k = 0; k < 4; k++) dot += I16[a + k] * I16[d + k];
  const sg = dot < 0 ? -1 : 1; let n = 0;
  for (let k = 0; k < 4; k++) { out[k] = (I16[a + k] * (1 - u) + sg * I16[d + k] * u) / 32767; n += out[k] * out[k]; }
  n = Math.sqrt(n); for (let k = 0; k < 4; k++) out[k] /= n;
}
function frameHips(c, f, out) {
  const C = moves.clips[c], i0 = Math.floor(f) % C.frames, u = f - Math.floor(f), i1 = C.loop ? (i0 + 1) % C.frames : Math.min(i0 + 1, C.frames - 1);
  for (let k = 0; k < 3; k++) out[k] = (I16[(C.first + i0) * PER + k] * (1 - u) + I16[(C.first + i1) * PER + k] * u) / 8192;
}
const qmul = (a, b, o) => { const [ax, ay, az, aw] = a, [bx, by, bz, bw] = b; o[0] = aw * bx + ax * bw + ay * bz - az * by; o[1] = aw * by - ax * bz + ay * bw + az * bx; o[2] = aw * bz + ax * by - ay * bx + az * bw; o[3] = aw * bw - ax * bx - ay * by - az * bz; return o; };
const qrot = (q, v, o) => { const [x, y, z, w] = q, tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]); o[0] = v[0] + w * tx + y * tz - z * ty; o[1] = v[1] + w * ty + z * tx - x * tz; o[2] = v[2] + w * tz + x * ty - y * tx; return o; };

/** bone matrices (B x 12, rows of 3x4) of a person for a pose { clip, at, share } */
function pose(person, P, M) {
  const rest = new Float64Array(B * 3);
  for (let b = 0; b < B; b++) { const p = moves.bones[b].parent; for (let k = 0; k < 3; k++) rest[b * 3 + k] = (p >= 0 ? rest[p * 3 + k] : 0) + person.offsets[b * 3 + k]; }
  const G = new Float64Array(B * 4), Pl = new Float64Array(B * 3), q = [0, 0, 0, 0], s = [0, 0, 0, 0], h = [0, 0, 0], hs = [0, 0, 0];
  for (let b = 0; b < B; b++) {
    s.fill(0); let first = null;
    for (let k = 0; k < P.clip.length; k++) {
      if (!P.share[k]) continue; frameQuat(P.clip[k], P.at[k], b, q);
      if (!first) first = q.slice(); const sg = q[0] * first[0] + q[1] * first[1] + q[2] * first[2] + q[3] * first[3] < 0 ? -1 : 1;
      for (let j = 0; j < 4; j++) s[j] += sg * q[j] * P.share[k];
    }
    const n = Math.hypot(...s); for (let j = 0; j < 4; j++) s[j] /= n;
    const p = moves.bones[b].parent;
    if (p < 0) {
      hs.fill(0); for (let k = 0; k < P.clip.length; k++) { if (!P.share[k]) continue; frameHips(P.clip[k], P.at[k], h); for (let j = 0; j < 3; j++) hs[j] += h[j] * P.share[k] * person.hip; }
      G.set(s, 0); Pl.set(hs, 0);
    } else {
      G.set(qmul(Array.from(G.subarray(p * 4, p * 4 + 4)), s, [0, 0, 0, 0]), b * 4);
      const o = qrot(Array.from(G.subarray(p * 4, p * 4 + 4)), [person.offsets[b * 3], person.offsets[b * 3 + 1], person.offsets[b * 3 + 2]], [0, 0, 0]);
      for (let j = 0; j < 3; j++) Pl[b * 3 + j] = Pl[p * 3 + j] + o[j];
    }
  }
  for (let b = 0; b < B; b++) {
    const [x, y, z, w] = G.subarray(b * 4, b * 4 + 4);
    const R = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
    for (let r = 0; r < 3; r++) {
      M[b * 12 + r * 4] = R[r * 3]; M[b * 12 + r * 4 + 1] = R[r * 3 + 1]; M[b * 12 + r * 4 + 2] = R[r * 3 + 2];
      M[b * 12 + r * 4 + 3] = Pl[b * 3 + r] - (R[r * 3] * rest[b * 3] + R[r * 3 + 1] * rest[b * 3 + 1] + R[r * 3 + 2] * rest[b * 3 + 2]);
    }
  }
  return M;
}

const eye = frame.eye ?? [0, 0, 0];
const figs = frame.figures.map((f) => ({ ...f, d: Math.hypot(f.m[3] - eye[0], f.m[11] - eye[2]) })).filter((f) => f.d <= reach).sort((a, b) => a.d - b.d).slice(0, most);
const pieces = [], blobs = [], M = new Float64Array(B * 12);
figs.forEach((f, fi) => {
  const person = moves.people.find((p) => p.name === f.person); if (!person) return;
  pose(person, f, M);
  const sets = person.sets ?? [];
  for (const kind of ['body', 'head', 'tail']) {
    const g = mesh(`${f.person} ${kind}`); if (!g) continue;
    const V = g.m.verts, pos = new Float32Array(V * 3), col = new Uint8Array(V * 4).fill(255), m = f.m;
    for (let v = 0; v < V; v++) {
      let bs, ws;
      if (kind === 'body') { const x = g.x[v], wa = ((x >>> 18) & 127) / 127, wb = ((x >>> 25) & 127) / 127; bs = [x & 63, (x >>> 6) & 63, (x >>> 12) & 63]; ws = [wa, wb, 1 - wa - wb]; }
      else if (kind === 'head') { bs = [moves.head]; ws = [1]; }
      else { const d = g.x[v] >>> 24, T = moves.tail, s = d <= 128 ? d / 128 : (d - 128) / 127; bs = d <= 128 ? [T[0], T[1]] : [T[1], T[2]]; ws = [1 - s, s]; }
      const px = g.pos[v * 3], py = g.pos[v * 3 + 1], pz = g.pos[v * 3 + 2], o = [0, 0, 0];
      for (let r = 0; r < 3; r++) { let a = 0; for (let k = 0; k < bs.length; k++) { const q = bs[k] * 12 + r * 4; a += ws[k] * (M[q] * px + M[q + 1] * py + M[q + 2] * pz + M[q + 3]); } o[r] = a; }
      pos[v * 3] = m[0] * o[0] + m[1] * o[1] + m[2] * o[2] + m[3]; pos[v * 3 + 1] = m[4] * o[0] + m[5] * o[1] + m[6] * o[2] + m[7]; pos[v * 3 + 2] = m[8] * o[0] + m[9] * o[1] + m[10] * o[2] + m[11];
      if (g.col) {
        for (let k = 0; k < 4; k++) col[v * 4 + k] = g.col[v * 4 + k];
        const garment = g.col[v * 4 + 3], r = f.tint * 4 + garment - 1;          // figure.wgsl skin(): the set's colour for this garment
        if (garment >= 1 && garment <= 4 && f.tint < 16 && B + r < 64 && r * 3 + 2 < sets.length) { for (let k = 0; k < 3; k++) col[v * 4 + k] = Math.round(g.col[v * 4 + k] * sets[r * 3 + k]); col[v * 4 + 3] = 255; }
      }
    }
    pieces.push({ name: `${f.person} ${kind}`, figure: fi, verts: V, tris: g.m.tris });
    const mats = new Uint8Array(((g.m.tris * 2 + 3) & ~3)); new Uint16Array(mats.buffer, 0, g.m.tris).set(g.mats);
    blobs.push(Buffer.from(pos.buffer), Buffer.from(g.uv.buffer), Buffer.from(col.buffer), Buffer.from(g.idx.buffer), Buffer.from(mats.buffer));
  }
});
const hd = Buffer.from(JSON.stringify({ eye, view: frame.view ?? [0, 1], dir, materials: part.materials, pieces, camera: frame.camera ?? null, ground: frame.ground ?? null }));
const len = Buffer.alloc(4); len.writeUInt32LE(hd.length);
writeFileSync(outFile, Buffer.concat([len, hd, ...blobs]));
console.log(`${figs.length} figures (${pieces.length} pieces, ${pieces.reduce((s, p) => s + p.tris, 0)} triangles) within ${reach} m -> ${outFile}`);
