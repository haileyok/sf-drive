/** The walkers on the CPU, the way the card bends them, to look at before believing them:
 *    node engine/tools/walkers_check.mjs <person> <clip> [frames] [out.bin] [--part <dir>]
 * Reads the part walkers (part.json, part.bin, moves.json, moves.bin) and writes the posed body and head for each frame:
 * out.bin = u32 length of a JSON head, the head ({ body: { verts, tris }, head: {...}, frames }), then the triangles of body and head (u32),
 * then per frame the body's corners and the head's (f32 x 3), in the figure's own frame (soles on y = 0 at rest, looking to +z).
 *
 * The pose, as the card has it: per bone the clips' turns, each between its two frames, mixed by their shares as a normalised sum (signs turned
 * to match the first), then down the chain from the hips: placed = parent * offset * turn; a bone's matrix = placed * inverse(rest), rest being
 * only the place of the joint. The hips' place = mix of the clips' (each times the person's hip height). The head rides on the head bone. */
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';

const args = process.argv.slice(2), opt = (k, d) => { const i = args.indexOf(`--${k}`); if (i < 0) return d; const v = args[i + 1]; args.splice(i, 2); return v; };
const dir = opt('part', join(homedir(), 'scratch-ref/sf-drive/engine/parts/walkers'));
const [who, clipName, nArg, outArg] = args;
const part = JSON.parse(readFileSync(join(dir, 'part.json'), 'utf8')), bin = readFileSync(join(dir, 'part.bin'));
const moves = JSON.parse(readFileSync(join(dir, 'moves.json'), 'utf8')), mb = readFileSync(join(dir, 'moves.bin'));
const I16 = new Int16Array(mb.buffer, mb.byteOffset, mb.byteLength / 2);
const B = moves.bones.length, PER = 4 + 4 * B;
const at = (T, o, n) => new T(bin.buffer.slice(bin.byteOffset + o, bin.byteOffset + o + n * T.BYTES_PER_ELEMENT));
const mesh = (name) => { const m = part.meshes.find((q) => q.name === name); if (!m) throw new Error(`no mesh "${name}"`); return { m, pos: at(Float32Array, m.pos, m.verts * 3), idx: at(Uint32Array, m.idx, m.tris * 3), x: m.x !== undefined ? at(Uint32Array, m.x, m.verts) : null }; };
const person = moves.people.find((p) => p.name === who), clip = moves.clips.findIndex((c) => c.name === clipName);
if (!person || clip < 0) throw new Error(`person ${who} or clip ${clipName} unknown: ${moves.people.map((p) => p.name)} / ${moves.clips.map((c) => c.name)}`);
const body = mesh(`${who} body`), head = mesh(`${who} head`);

// rest: the joints, from the offsets down the chain
const rest = new Float64Array(B * 3);
for (let b = 0; b < B; b++) { const p = moves.bones[b].parent; for (let k = 0; k < 3; k++) rest[b * 3 + k] = (p >= 0 ? rest[p * 3 + k] : 0) + person.offsets[b * 3 + k]; }

function frameQuat(c, f, b, out) {                        // a clip's turn of bone b at frame f (with fraction), between its two frames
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

/** bone matrices (B x 12, rows of 3x4) for a pose { clip, at, share } */
function pose(P, M) {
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
      const g = qmul(Array.from(G.subarray(p * 4, p * 4 + 4)), s, [0, 0, 0, 0]); G.set(g, b * 4);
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

const C = moves.clips[clip], N = Number(nArg ?? C.frames), out = outArg ?? `walkers_${who}_${clipName}.bin`;
const M = new Float64Array(B * 12), nb = body.m.verts, nh = head.m.verts, frames = new Float32Array(N * (nb + nh) * 3);
for (let f = 0; f < N; f++) {
  pose({ clip: [clip], at: [(f * C.frames) / N], share: [1] }, M);
  const o = f * (nb + nh) * 3;
  for (let v = 0; v < nb; v++) {
    const x = body.x[v], bs = [x & 63, (x >>> 6) & 63, (x >>> 12) & 63], wa = ((x >>> 18) & 127) / 127, wb = ((x >>> 25) & 127) / 127, ws = [wa, wb, 1 - wa - wb];
    const px = body.pos[v * 3], py = body.pos[v * 3 + 1], pz = body.pos[v * 3 + 2];
    for (let r = 0; r < 3; r++) { let a = 0; for (let k = 0; k < 3; k++) { const m = bs[k] * 12 + r * 4; a += ws[k] * (M[m] * px + M[m + 1] * py + M[m + 2] * pz + M[m + 3]); } frames[o + v * 3 + r] = a; }
  }
  const hb = moves.head * 12;
  for (let v = 0; v < nh; v++) {
    const px = head.pos[v * 3], py = head.pos[v * 3 + 1], pz = head.pos[v * 3 + 2];
    for (let r = 0; r < 3; r++) frames[o + (nb + v) * 3 + r] = M[hb + r * 4] * px + M[hb + r * 4 + 1] * py + M[hb + r * 4 + 2] * pz + M[hb + r * 4 + 3];
  }
}
const hd = Buffer.from(JSON.stringify({ body: { verts: nb, tris: body.m.tris }, head: { verts: nh, tris: head.m.tris }, frames: N, clip: clipName, person: who, seconds: (C.seconds * N) / C.frames, metres: C.metres * person.hip }));
const len = Buffer.alloc(4); len.writeUInt32LE(hd.length);
writeFileSync(out, Buffer.concat([len, hd, Buffer.from(body.idx.buffer), Buffer.from(head.idx.buffer), Buffer.from(frames.buffer)]));
console.log(`${who} ${clipName}: ${N} frames of ${nb} + ${nh} corners -> ${out}`);
