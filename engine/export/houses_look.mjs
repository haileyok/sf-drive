/**
 * Checks part `houses` and draws a rough picture of it on the CPU (z-buffer, flat colours, one sun), to see shapes before the engine does.
 *   node engine/export/houses_look.mjs [x,z] [yaw] [eye height above ground] [out.png] [width]
 * Colours: tint times base, glass left out so that the rooms show. Not a judge of looks: of where things are.
 * Env: SF_PARTS (as part.mjs), HOUSES_PART (the part's name, houses or houses@i_j), EYE_Y (eye's ground level), PITCH (degrees up), FOV (degrees across, 62), DEBUG=1 (rooms red, sash blue, dark walls magenta), PICK=x,y (what is at that pixel).
 */
import { readFileSync, openSync, readSync, closeSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { deflateSync } from 'node:zlib';

const DIR = join(process.env.SF_PARTS ?? join(homedir(), 'scratch-ref/sf-drive/engine/parts'), process.env.HOUSES_PART ?? 'houses'), ORIGIN = [830, 0, 2135];
const [xz = '797,2193', yawS = '135', hS = '1.7', OUT = join(DIR, 'look.png'), WS = '1280'] = process.argv.slice(2);
const j = JSON.parse(readFileSync(join(DIR, 'part.json'), 'utf8')), fd = openSync(join(DIR, 'part.bin'), 'r');
const read = (off, n, T) => { const b = Buffer.alloc(n * T.BYTES_PER_ELEMENT); readSync(fd, b, 0, b.length, off); return new T(b.buffer, b.byteOffset, n); };

// ---- check
let bad = 0, tris = 0, verts = 0;
const box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
const meshes = j.meshes.map((m) => {
  const pos = read(m.pos, m.verts * 3, Float32Array), nrm = read(m.nrm, m.verts * 3, Float32Array), idx = read(m.idx, m.tris * 3, Uint32Array);
  const col = m.col !== undefined ? read(m.col, m.verts * 4, Uint8Array) : null, mats = m.mats !== undefined ? read(m.mats, m.tris, Uint16Array) : null;
  for (let i = 0; i < pos.length; i++) if (!Number.isFinite(pos[i]) || !Number.isFinite(nrm[i])) { bad++; break; }
  for (let v = 0; v < m.verts; v++) { const l = Math.hypot(nrm[v * 3], nrm[v * 3 + 1], nrm[v * 3 + 2]); if (Math.abs(l - 1) > 0.01) { bad++; break; } for (let k = 0; k < 3; k++) { box[k] = Math.min(box[k], pos[v * 3 + k]); box[k + 3] = Math.max(box[k + 3], pos[v * 3 + k]); } }
  for (let i = 0; i < idx.length; i++) if (idx[i] >= m.verts) { bad++; break; }
  if (mats) for (let i = 0; i < mats.length; i++) if (mats[i] >= j.materials.length) { bad++; break; }
  tris += m.tris; verts += m.verts;
  return { m, pos, nrm, idx, col, mats };
});
// what is placed (ornament as things, houses.ts lift): each place its own copy, turned, moved and tinted
const ID = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], placed = [];
const lin = (c) => (c / 255) ** 2.2, srgb = (l) => Math.round(255 * Math.min(1, l) ** (1 / 2.2));
for (const ins of j.instances) {
  const g = meshes[ins.mesh];
  if (ins.m.every((v, i) => v === ID[i]) && !ins.tint) { placed.push(g); continue; }
  const M = ins.m, n = g.m.verts, pos = new Float32Array(n * 3), nrm = new Float32Array(n * 3), col = new Uint8Array(n * 4), t = ins.tint ?? [1, 1, 1];
  for (let v = 0; v < n; v++) {
    for (let r = 0; r < 3; r++) {
      pos[v * 3 + r] = M[r * 4] * g.pos[v * 3] + M[r * 4 + 1] * g.pos[v * 3 + 1] + M[r * 4 + 2] * g.pos[v * 3 + 2] + M[r * 4 + 3];
      nrm[v * 3 + r] = M[r * 4] * g.nrm[v * 3] + M[r * 4 + 1] * g.nrm[v * 3 + 1] + M[r * 4 + 2] * g.nrm[v * 3 + 2];
    }
    for (let k = 0; k < 3; k++) col[v * 4 + k] = srgb(lin(g.col ? g.col[v * 4 + k] : 255) * t[k]);
    col[v * 4 + 3] = g.col ? g.col[v * 4 + 3] : 255;
  }
  placed.push({ ...g, pos, nrm, col });
}
console.log(`${placed.filter((g) => !meshes.includes(g)).length} placed copies;`, `${j.meshes.length} meshes, ${verts} vertices, ${tris} triangles, ${j.materials.length} materials; problems: ${bad}; box`, box.map((v) => v.toFixed(0)).join(' '));
// (a wall's base multiplies its picture, and the surface program keeps the product in range; glass may be clearer than 0.85)
for (const m of j.materials) if (m.family !== 'wall' && !m.flags?.includes('glass') && m.base.some((v) => v > 0.85 || v < 0.02)) console.log('base out of range:', m.name, m.base);

// ---- picture
const W = +WS, H = Math.round(W * 9 / 16), fov = +(process.env.FOV ?? 62) * Math.PI / 180, f = (W / 2) / Math.tan(fov / 2), pitch = +(process.env.PITCH ?? 0) * Math.PI / 180;
const [ex, ez] = xz.split(',').map(Number), yaw = +yawS * Math.PI / 180;
// eye height: the lowest vertex of the houses near the eye, plus the height asked for
let gy = Infinity;
for (const { m, pos } of meshes) if (/^house/.test(m.name)) for (let v = 0; v < m.verts; v++) { const dx = pos[v * 3] + ORIGIN[0] - ex, dz = pos[v * 3 + 2] + ORIGIN[2] - ez; if (dx * dx + dz * dz < 900) gy = Math.min(gy, pos[v * 3 + 1]); }
const E = [ex - ORIGIN[0], (process.env.EYE_Y ? +process.env.EYE_Y : (Number.isFinite(gy) ? gy : 0)) + +hS, ez - ORIGIN[2]], fw = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)], rt = [Math.cos(yaw), 0, -Math.sin(yaw)], up = [-Math.sin(yaw) * Math.sin(pitch), Math.cos(pitch), -Math.cos(yaw) * Math.sin(pitch)];
const zb = new Float32Array(W * H).fill(Infinity), img = new Uint8Array(W * H * 3), pick = process.env.PICK ? process.env.PICK.split(',').map(Number) : null;
let picked = null;
for (let i = 0; i < W * H; i++) { const v = i / W / H; img[i * 3] = 150 + 60 * v; img[i * 3 + 1] = 180 + 40 * v; img[i * 3 + 2] = 220; }
const sun = (() => { const a = 135 * Math.PI / 180, e = 40 * Math.PI / 180; return [Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)]; })();
const glass = new Set(j.materials.flatMap((m, i) => (m.flags?.includes('glass') ? [i] : [])));
const proj = (p) => { const d = [p[0] - E[0], p[1] - E[1], p[2] - E[2]], z = d[0] * fw[0] + d[1] * fw[1] + d[2] * fw[2], x = d[0] * rt[0] + d[2] * rt[2], y = d[0] * up[0] + d[1] * up[1] + d[2] * up[2]; return [W / 2 + (x / z) * f, H / 2 - (y / z) * f, z]; };
for (const { m, pos, nrm, idx, col, mats } of placed) {
  for (let t = 0; t < m.tris; t++) {
    const mi = mats ? mats[t] : m.mat;
    if (glass.has(mi)) continue;
    const a = idx[t * 3], b = idx[t * 3 + 1], c = idx[t * 3 + 2], P = [a, b, c].map((v) => proj([pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]]));
    if (P.some((p) => p[2] < 0.3)) continue;
    const minx = Math.max(0, Math.floor(Math.min(P[0][0], P[1][0], P[2][0]))), maxx = Math.min(W - 1, Math.ceil(Math.max(P[0][0], P[1][0], P[2][0])));
    const miny = Math.max(0, Math.floor(Math.min(P[0][1], P[1][1], P[2][1]))), maxy = Math.min(H - 1, Math.ceil(Math.max(P[0][1], P[1][1], P[2][1])));
    if (minx > maxx || miny > maxy) continue;
    const area = (P[1][0] - P[0][0]) * (P[2][1] - P[0][1]) - (P[2][0] - P[0][0]) * (P[1][1] - P[0][1]);
    if (Math.abs(area) < 1e-9) continue;
    // facing: the normal decides, as in the contract
    const n = [nrm[a * 3], nrm[a * 3 + 1], nrm[a * 3 + 2]], toEye = [E[0] - pos[a * 3], E[1] - pos[a * 3 + 1], E[2] - pos[a * 3 + 2]];
    if (n[0] * toEye[0] + n[1] * toEye[1] + n[2] * toEye[2] < 0) continue;
    const mat = j.materials[mi], base = mat.base, tint = col ? [col[a * 4], col[a * 4 + 1], col[a * 4 + 2]].map((v) => (v / 255) ** 2.2) : [1, 1, 1];
    const gain = mat.family === 'wall' ? mat.p[1] * 0.5 : 1, lit = 0.35 + 0.9 * Math.max(0, n[0] * sun[0] + n[1] * sun[1] + n[2] * sun[2]);
    let rgb = [0, 1, 2].map((k) => Math.round(255 * Math.min(1, base[k] * tint[k] * gain * lit) ** (1 / 2.2)));
    if (process.env.DEBUG && /^room/.test(mat.name)) rgb = [Math.round(255 * lit / 1.25), 40, 40];
    if (process.env.DEBUG && mat.name === 'sash paint') rgb = [40, 40, Math.round(255 * lit / 1.25)];
    if (process.env.DEBUG && mat.name === 'behind') rgb = [200, 0, 200];
    for (let y = miny; y <= maxy; y++) for (let x = minx; x <= maxx; x++) {
      const px = x + 0.5, py = y + 0.5;
      const w0 = ((P[1][0] - px) * (P[2][1] - py) - (P[2][0] - px) * (P[1][1] - py)) / area, w1 = ((P[2][0] - px) * (P[0][1] - py) - (P[0][0] - px) * (P[2][1] - py)) / area, w2 = 1 - w0 - w1;
      if (w0 < 0 || w1 < 0 || w2 < 0) continue;
      const z = 1 / (w0 / P[0][2] + w1 / P[1][2] + w2 / P[2][2]), i = y * W + x;
      if (z < zb[i]) {
        zb[i] = z; img[i * 3] = rgb[0]; img[i * 3 + 1] = rgb[1]; img[i * 3 + 2] = rgb[2];
        if (pick && x === pick[0] && y === pick[1]) picked = { mesh: m.name, mat: mat.name, z: +z.toFixed(2), at: [0, 1, 2].map((k) => +(w0 * pos[a * 3 + k] + w1 * pos[b * 3 + k] + w2 * pos[c * 3 + k] + ORIGIN[k]).toFixed(2)), n: n.map((v) => +v.toFixed(2)) };
      }
    }
  }
}
closeSync(fd);
// PNG
const crcT = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
const crc = (b) => { let c = ~0; for (const x of b) c = crcT[(c ^ x) & 255] ^ (c >>> 8); return ~c >>> 0; };
const chunk = (t, d) => { const l = Buffer.alloc(4); l.writeUInt32BE(d.length); const td = Buffer.concat([Buffer.from(t), d]); const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([l, td, c]); };
const raw = Buffer.alloc((W * 3 + 1) * H); for (let y = 0; y < H; y++) { raw[y * (W * 3 + 1)] = 0; Buffer.from(img.buffer, y * W * 3, W * 3).copy(raw, y * (W * 3 + 1) + 1); }
const hd = Buffer.alloc(13); hd.writeUInt32BE(W, 0); hd.writeUInt32BE(H, 4); hd[8] = 8; hd[9] = 2;
writeFileSync(OUT, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', hd), chunk('IDAT', deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]));
console.log('eye', E.map((v) => v.toFixed(1)).join(','), 'picture', OUT);
if (pick) console.log('at', pick.join(','), JSON.stringify(picked));
