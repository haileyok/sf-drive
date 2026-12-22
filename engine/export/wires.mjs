#!/usr/bin/env node
/**
 * Part `wires`: what hangs over the streets round the block, as round7's data/wires has it (pipeline/wires.py): the trolleybus's two contact wires per
 * direction with the bars between them and the span wires that hold them, power lines on their crossarms, the neutral below, telephone and cable bundles,
 * and the drops to the houses. There each wire is a ribbon that the game's shader turns to the eye; here it is what it is, a tube a few millimetres thick,
 * with its clamps and insulators thicker at the ends.
 *   node engine/export/wires.mjs [--part wires]
 * Ring A 8 sides, B 6, C 4; nothing beyond C (400 m from the block), where a wire is a tenth of a pixel.
 */
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { Part, ORIGIN } from './part.mjs';

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const R7 = process.env.SF_ROUND ?? join(homedir(), 'scratch-ref/sf-drive/round7');
const NAME = arg('part', 'wires');
const TILE = 256, BLOCK = [700, 2010, 960, 2260], REACH = [25, 120, 400], SIDES = [8, 6, 4];
const away = (x, z) => Math.hypot(Math.max(BLOCK[0] - x, 0, x - BLOCK[2]), Math.max(BLOCK[1] - z, 0, z - BLOCK[3]));
const ringOf = (x, z) => { const d = away(x, z); return d <= REACH[0] ? 0 : d <= REACH[1] ? 1 : d <= REACH[2] ? 2 : 3; };

/** SFM1 (pipeline/sfm.py): [{name, material, verts, attrs: {name: {data, size}}, index}] */
function readSfm(file) {
  const raw = readFileSync(file);
  if (raw.toString('latin1', 0, 4) !== 'SFM1') throw new Error(`${file}: not SFM1`);
  const n = raw.readUInt32LE(4), js = JSON.parse(raw.toString('utf8', 8, 8 + n)), base = 8 + n, ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength), out = [];
  for (const m of js.meshes) {
    if (m.blocks || m.index?.type !== 'u32') continue;
    const attrs = {};
    for (const [k, a] of Object.entries(m.attributes)) attrs[k] = { data: new ({ f32: Float32Array, i8n: Int8Array, u8n: Uint8Array }[a.type])(ab, base + a.offset, m.vertices * a.size), size: a.size };
    out.push({ name: m.name, material: m.material, verts: m.vertices, attrs, index: new Uint32Array(ab, base + m.index.offset, m.indices) });
  }
  return out;
}

// ---------------------------------------------------------------- what each wire is, from how thick wires.py made it

const part = new Part(NAME);
const M = {
  // hard-drawn copper, dark brown above; underneath the trolley poles' shoes keep a strip of it bright (vertex tint)
  contact: part.material({ name: 'contact wire', base: [0.85, 0.57, 0.45], rough: 0.4, metal: 1 }),
  span: part.material({ name: 'span wire', base: [0.34, 0.34, 0.33], rough: 0.6, metal: 1 }),
  power: part.material({ name: 'power conductor', base: [0.52, 0.53, 0.54], rough: 0.62, metal: 1 }),
  jacket: part.material({ name: 'cable jacket', base: [0.035, 0.035, 0.034], rough: 0.5, metal: 0 }),
  bar: part.material({ name: 'spreader bar', base: [0.09, 0.09, 0.09], rough: 0.5, metal: 0 }),
  porcelain: part.material({ name: 'insulator', base: [0.56, 0.55, 0.52], rough: 0.3, metal: 0 }),
  strain: part.material({ name: 'strain insulator', base: [0.11, 0.08, 0.06], rough: 0.4, metal: 0 }),
};
/** By the thinnest place of a wire (wires.py): its material, the material of its thick ends, and its name. */
function classOf(r, len) {
  if (Math.abs(r - 0.0075) < 4e-4) return ['contact wire', M.contact, M.strain];
  if (Math.abs(r - 0.006) < 2e-4) return ['span wire', M.span, M.strain];
  if (Math.abs(r - 0.0065) < 2e-4) return ['power conductor', M.power, M.porcelain];
  if (Math.abs(r - 0.018) < 5e-4 && len < 1.2) return ['spreader bar', M.bar, M.bar];
  if (Math.abs(r - 0.016) < 5e-4) return ['neutral', M.power, M.porcelain];
  if (Math.abs(r - 0.009) < 5e-4) return ['service drop', M.jacket, M.jacket];
  return ['telephone and cable', M.jacket, M.strain];
}

// ---------------------------------------------------------------- the wires of the tiles round the block, as lines with a radius at each point

const T = [Math.floor((BLOCK[0] - REACH[2]) / TILE), Math.floor((BLOCK[1] - REACH[2]) / TILE), Math.floor((BLOCK[2] + REACH[2]) / TILE), Math.floor((BLOCK[3] + REACH[2]) / TILE)];
const km = new Map(), tris = [0, 0, 0];
const bump = (k, v) => km.set(k, (km.get(k) ?? 0) + v);
let meshes = 0, kept = 0, far = 0;
for (let j = T[1]; j <= T[3]; j++) for (let i = T[0]; i <= T[2]; i++) {
  const f = join(R7, 'data/wires', `${i}_${j}.sfm`);
  if (!existsSync(f)) continue;
  const pos = [], nrm = [], col = [], idx = [], mats = [];
  for (const m of readSfm(f)) {
    if (m.material !== 'wire') continue;
    const P = m.attrs.position.data, UV = m.attrs.uv.data, I = m.index, pairs = m.verts / 2;
    // wires.py: every point twice (sides -1 and 1); triangles (a, a+1, a+3), (a, a+3, a+2) join point a/2 to the next
    const next = new Int32Array(pairs).fill(-1), prev = new Int32Array(pairs).fill(-1);
    for (let t = 0; t < I.length; t += 3) { const a = I[t]; if (!(a & 1) && I[t + 1] === a + 1 && I[t + 2] === a + 3) { next[a >> 1] = (a >> 1) + 1; prev[(a >> 1) + 1] = a >> 1; } }
    for (let s = 0; s < pairs; s++) {
      if (prev[s] >= 0 || next[s] < 0) continue;
      const pts = [], rad = [];
      for (let k = s; k >= 0; k = next[k]) { pts.push([P[k * 6] + i * TILE, P[k * 6 + 1], P[k * 6 + 2] + j * TILE]); rad.push(UV[k * 4 + 1]); }
      let len = 0;
      for (let k = 1; k < pts.length; k++) len += Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2]);
      const mid = pts[pts.length >> 1], ring = ringOf(mid[0], mid[2]);
      if (ring > 2) { far++; continue; }
      const thin = Math.min(...rad), [what, mat, ends] = classOf(thin, len);
      bump(`${what} ${'ABC'[ring]}`, len / 1000);
      tris[ring] += tube(pts, rad, SIDES[ring], thin, what === 'contact wire', mat, ends, { pos, nrm, col, idx, mats });
      kept++;
    }
  }
  if (!idx.length) continue;
  const mesh = part.mesh({ name: `wires ${i}_${j}`, pos: Float32Array.from(pos), nrm: Float32Array.from(nrm), col: Uint8Array.from(col), idx: Uint32Array.from(idx), mats: Uint16Array.from(mats) });
  part.instance(mesh);
  meshes++;
}

/**
 * A tube along the points, `sides` corners round, its frame carried along so that it does not twist. Where a point is much thicker than the wire (a clamp,
 * an insulator) its pieces take the material of the ends. A contact wire is bright underneath, where the shoes run. Returns the triangles added.
 */
function tube(pts, rad, sides, thin, worn, mat, ends, o) {
  const n = pts.length, v0 = o.pos.length / 3;
  let N = null;
  for (let k = 0; k < n; k++) {
    const a = pts[Math.max(0, k - 1)], b = pts[Math.min(n - 1, k + 1)];
    let tx = b[0] - a[0], ty = b[1] - a[1], tz = b[2] - a[2];
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl; ty /= tl; tz /= tl;
    if (!N) { N = Math.abs(ty) < 0.9 ? [tz, 0, -tx] : [0, -tz, ty]; }          // across, level where it can be
    const d = N[0] * tx + N[1] * ty + N[2] * tz;
    N = [N[0] - tx * d, N[1] - ty * d, N[2] - tz * d];
    const nl = Math.hypot(...N) || 1;
    N = [N[0] / nl, N[1] / nl, N[2] / nl];
    const B = [ty * N[2] - tz * N[1], tz * N[0] - tx * N[2], tx * N[1] - ty * N[0]], r = rad[k], p = pts[k];
    for (let s = 0; s < sides; s++) {
      const th = ((s + 0.5) / sides) * 2 * Math.PI, c = Math.cos(th), sn = Math.sin(th);
      const nx = N[0] * c + B[0] * sn, ny = N[1] * c + B[1] * sn, nz = N[2] * c + B[2] * sn;
      o.pos.push(p[0] + nx * r - ORIGIN[0], p[1] + ny * r, p[2] + nz * r - ORIGIN[2]);
      o.nrm.push(nx, ny, nz);
      const t = worn ? (ny < -0.55 ? 255 : 72) : 255;
      o.col.push(t, t, t, 255);
    }
  }
  let added = 0;
  for (let k = 0; k + 1 < n; k++) {
    const m = rad[k] > thin * 2.5 || rad[k + 1] > thin * 2.5 ? ends : mat;
    for (let s = 0; s < sides; s++) {
      const a = v0 + k * sides + s, b = v0 + k * sides + ((s + 1) % sides), c = a + sides, d = b + sides;
      o.idx.push(a, c, b, b, c, d);
      o.mats.push(m, m);
      added += 2;
    }
  }
  return added;
}

part.done();
console.log(`wires: ${kept} kept in ${meshes} tiles (${far} beyond ring C left out); triangles A ${tris[0]}, B ${tris[1]}, C ${tris[2]}`);
console.log([...km].sort().map(([k, v]) => `${k} ${v.toFixed(2)} km`).join(', '));
