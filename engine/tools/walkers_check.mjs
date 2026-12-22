/** The walkers on the CPU, the way the card bends them, to look at before believing them:
 *    node engine/tools/walkers_check.mjs <person> <clip> [frames] [out.bin] [--part <dir>]
 *    node engine/tools/walkers_check.mjs <person> - "" [out.bin] --poses <plan.json> [--every k] [--part <dir>]
 * Reads the part walkers (part.json, part.bin, moves.json, moves.bin) and writes the posed body, head and ponytail (if any) for each frame:
 * out.bin = u32 length of a JSON head, the head ({ pieces: [{ name, verts, tris }], frames, ... }), then the triangles of each piece (u32),
 * then per frame the corners of each piece in turn (f32 x 3), in the figure's own frame (soles on y = 0 at rest, looking to +z); a clip that goes
 * somewhere (its `root`: across, ahead, turn per frame) where it has gone from that frame at its start. With --poses, the frames of a plan
 * ({ frames: [{ t, m, clip, at, share }] }, clip numbers of moves.json, m the figure's 3 x 4 matrix as put.figure has it), every k-th of them,
 * each mixed as the card mixes them and set where m says (less the first frame's place).
 *
 * The pose, as the card has it: per bone the clips' turns, each between its two frames, mixed by their shares as a normalised sum (signs turned
 * to match the first), then down the chain from the hips: placed = parent * offset * turn; a bone's matrix = placed * inverse(rest), rest being
 * only the place of the joint. The hips' place = mix of the clips' (each times the person's hip height). The head rides on the head bone; a
 * ponytail's corner says in bits 24 to 31 how far down it is: 0 the first bone of moves.tail, 128 the second, 255 the third, shares between. */
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';

const args = process.argv.slice(2), opt = (k, d) => { const i = args.indexOf(`--${k}`); if (i < 0) return d; const v = args[i + 1]; args.splice(i, 2); return v; };
const dir = opt('part', join(homedir(), 'scratch-ref/sf-drive/engine/parts/walkers'));
const planFile = opt('poses', null), every = Number(opt('every', 1));
const [who, clipName, nArg, outArg] = args;
const part = JSON.parse(readFileSync(join(dir, 'part.json'), 'utf8')), bin = readFileSync(join(dir, 'part.bin'));
const moves = JSON.parse(readFileSync(join(dir, 'moves.json'), 'utf8')), mb = readFileSync(join(dir, 'moves.bin'));
const I16 = new Int16Array(mb.buffer, mb.byteOffset, mb.byteLength / 2);
const B = moves.bones.length, PER = 4 + 4 * B;
const at = (T, o, n) => new T(bin.buffer.slice(bin.byteOffset + o, bin.byteOffset + o + n * T.BYTES_PER_ELEMENT));
const mesh = (name) => { const m = part.meshes.find((q) => q.name === name); if (!m) throw new Error(`no mesh "${name}"`); return { m, pos: at(Float32Array, m.pos, m.verts * 3), idx: at(Uint32Array, m.idx, m.tris * 3), x: m.x !== undefined ? at(Uint32Array, m.x, m.verts) : null }; };
const plan = planFile ? JSON.parse(readFileSync(planFile, 'utf8')).frames.filter((_, i) => i % every === 0) : null;
const person = moves.people.find((p) => p.name === who), clip = plan ? 0 : moves.clips.findIndex((c) => c.name === clipName);
if (!person || clip < 0) throw new Error(`person ${who} or clip ${clipName} unknown: ${moves.people.map((p) => p.name)} / ${moves.clips.map((c) => c.name)}`);
const body = mesh(`${who} body`), head = mesh(`${who} head`), tail = part.meshes.some((q) => q.name === `${who} tail`) ? mesh(`${who} tail`) : null;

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

const C = plan ? { frames: plan.length, seconds: plan.length ? plan[plan.length - 1].t - plan[0].t : 0, metres: 0, root: null } : moves.clips[clip];
const N = plan ? plan.length : Number(nArg || C.frames), out = outArg ?? `walkers_${who}_${clipName}.bin`;
const pieces = [body, head, ...(tail ? [tail] : [])], total = pieces.reduce((a, p) => a + p.m.verts, 0);
const M = new Float64Array(B * 12), frames = new Float32Array(N * total * 3);
const put = (o, v, bs, ws, px, py, pz) => { for (let r = 0; r < 3; r++) { let a = 0; for (let k = 0; k < bs.length; k++) { const m = bs[k] * 12 + r * 4; a += ws[k] * (M[m] * px + M[m + 1] * py + M[m + 2] * pz + M[m + 3]); } frames[o + v * 3 + r] = a; } };
for (let f = 0; f < N; f++) {
  pose(plan ? plan[f] : { clip: [clip], at: [(f * C.frames) / N], share: [1] }, M);
  let o = f * total * 3;
  for (let v = 0; v < body.m.verts; v++) {
    const x = body.x[v], wa = ((x >>> 18) & 127) / 127, wb = ((x >>> 25) & 127) / 127;
    put(o, v, [x & 63, (x >>> 6) & 63, (x >>> 12) & 63], [wa, wb, 1 - wa - wb], body.pos[v * 3], body.pos[v * 3 + 1], body.pos[v * 3 + 2]);
  }
  o += body.m.verts * 3;
  for (let v = 0; v < head.m.verts; v++) put(o, v, [moves.head], [1], head.pos[v * 3], head.pos[v * 3 + 1], head.pos[v * 3 + 2]);
  o += head.m.verts * 3;
  if (tail) for (let v = 0; v < tail.m.verts; v++) {
    const d = tail.x[v] >>> 24, T = moves.tail, bs = d <= 128 ? [T[0], T[1]] : [T[1], T[2]], s = d <= 128 ? d / 128 : (d - 128) / 127;
    put(o, v, bs, [1 - s, s], tail.pos[v * 3], tail.pos[v * 3 + 1], tail.pos[v * 3 + 2]);
  }
  if (plan) {                                    // where the plan's matrix sets the figure, less where it was at the first frame
    const m = plan[f].m, m0 = plan[0].m;
    for (let q = f * total * 3, e = q + total * 3; q < e; q += 3) {
      const x = frames[q], y = frames[q + 1], z = frames[q + 2];
      frames[q] = m[0] * x + m[1] * y + m[2] * z + m[3] - m0[3]; frames[q + 1] = m[4] * x + m[5] * y + m[6] * z + m[7] - m0[7]; frames[q + 2] = m[8] * x + m[9] * y + m[10] * z + m[11] - m0[11];
    }
  } else if (C.root) {                           // a clip that goes somewhere: where the figure has gone and turned by this frame (across, ahead by the hips' height, turn)
    const g = Math.min(C.frames - 1, Math.round((f * C.frames) / N)), r = C.root, ax = r[g * 3] * person.hip, az = r[g * 3 + 1] * person.hip, cs = Math.cos(r[g * 3 + 2]), sn = Math.sin(r[g * 3 + 2]);
    for (let q = f * total * 3, e = q + total * 3; q < e; q += 3) { const x = frames[q], z = frames[q + 2]; frames[q] = cs * x + sn * z + ax; frames[q + 2] = -sn * x + cs * z + az; }
  }
}
const hd = Buffer.from(JSON.stringify({ pieces: pieces.map((p) => ({ name: p.m.name, verts: p.m.verts, tris: p.m.tris })), frames: N, clip: clipName, person: who, seconds: (C.seconds * N) / C.frames, metres: C.metres * person.hip, goes: !!(plan || C.root) }));
const len = Buffer.alloc(4); len.writeUInt32LE(hd.length);
writeFileSync(out, Buffer.concat([len, hd, ...pieces.map((p) => Buffer.from(p.idx.buffer)), Buffer.from(frames.buffer)]));
console.log(`${who} ${clipName}: ${N} frames of ${pieces.map((p) => p.m.verts).join(' + ')} corners -> ${out}`);
