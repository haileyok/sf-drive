/**
 * Sends rays from the street through the ground floor panes of houses parts and counts those that go on behind the pane, downwards, out of the house without meeting anything
 * (a floor that does not reach the front: one looks into nothing). The count has to be 0.
 *   node engine/export/houses_panes.mjs [i_j ...]        (default: the nine tiles)
 * Eyes stand 1.7 m over the pavement (GROUND's ground@i_j), 1, 2 and 3.5 m out from each pane and 2 m to either side; rays go to points spread over the pane. A ray is let
 * through when it meets the house (any face but glass) before it is under the house's lowest point (it has left the house downwards), when it comes out into the street again
 * and meets the ground, or when it goes out through another pane of the house (across a bay, from side to side or over its corner). An eye under a house's rooms (open on
 * the ground map where its outline of a building is narrower than the house) is left out.
 * Env: SF_PARTS (as part.mjs; the ground comes from the real parts, fine before plain, or SF_GROUND_PARTS), SHOW=n (the first n misses, with where they go down), FLOOR=1 (also count rays that go up and meet nothing: holes in ceilings), DUMP=file (every
 * miss as a line of JSON), WHY=1 (with the dump: the nearest floor where the ray is at the pane's foot), BLOCKED=1 (what stops rays before they reach the pane, by house and
 * material), LOW=m (stricter: a hit has to come within m under the pane's foot or the pavement).
 */
import { readFileSync, openSync, readSync, closeSync, existsSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { homedir } from 'node:os';

const PARTS = process.env.SF_PARTS ?? join(homedir(), 'scratch-ref/sf-drive/engine/parts'), ORIGIN = [830, 0, 2135];
const NINE = ['-1_-1', '0_-1', '1_-1', '-1_0', '0_0', '1_0', '-1_1', '0_1', '1_1'];
const tiles = process.argv.slice(2).length ? process.argv.slice(2) : NINE, SHOW = Number(process.env.SHOW ?? 0);

// ---- the ground: heights and kinds of every tile there is, by world x, z
// of the tiles asked for and their neighbours, GROUND's fine tile where there is one, else the plain one (ground.pak: engine/src/groundpak.ts has the layout)
const grounds = [], ENGINE = join(homedir(), 'scratch-ref/sf-drive/engine'), GROUND_DIRS = process.env.SF_GROUND_PARTS ? [process.env.SF_GROUND_PARTS] : [join(ENGINE, 'parts'), join(ENGINE, 'parts_plain')];
const near = new Set(tiles.flatMap((t) => { const [i, j] = t.split('_').map(Number); return [-1, 0, 1].flatMap((a) => [-1, 0, 1].map((b) => `${i + a}_${j + b}`)); }));
for (const t of near) {
  const d = GROUND_DIRS.map((r) => join(r, `ground@${t}`)).find((q) => existsSync(join(q, 'part.json')));
  if (!d) continue;
  const g = JSON.parse(readFileSync(join(d, 'part.json'), 'utf8')).ground, buf = readFileSync(join(d, g.file ?? 'ground.bin'));
  if (!(g.file ?? '').endsWith('.pak')) { grounds.push({ ...g, h: new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + g.n * g.n * 4)), k: buf.subarray(g.n * g.n * 4, g.n * g.n * 5) }); continue; }
  const raw = gunzipSync(buf), n = raw.readUInt32LE(4), cell = raw.readFloatLE(8), base = raw.readFloatLE(20), step = raw.readFloatLE(24), N = n * n;
  const k = raw.subarray(32, 32 + N), lo = raw.subarray(32 + N, 32 + 2 * N), hi = raw.subarray(32 + 2 * N, 32 + 3 * N), q = new Uint16Array(N), h = new Float32Array(N);
  for (let y = 0, i = 0; y < n; y++) for (let x = 0; x < n; x++, i++) {
    const p = y === 0 ? (x === 0 ? 0 : q[i - 1]) : x === 0 ? q[i - n] : q[i - 1] + q[i - n] - q[i - n - 1], z = lo[i] | (hi[i] << 8);
    q[i] = (p + (z & 1 ? -((z + 1) >> 1) : z >> 1)) & 0xffff;
    h[i] = k[i] === 255 ? NaN : base + step * q[i];
  }
  grounds.push({ x0: g.x0, z0: g.z0, step: cell, n, h, k });
}
/** [height, kind] of the ground at world x, z; kind 255 (height NaN) where a building stands, -1 off every map. */
const groundAt = (x, z) => {
  for (const g of grounds) {
    const c = Math.floor((x - g.x0) / g.step), r = Math.floor((z - g.z0) / g.step);
    if (c >= 0 && r >= 0 && c < g.n && r < g.n) return [g.h[r * g.n + c], g.k[r * g.n + c]];
  }
  return [NaN, -1];
};
const open = (x, z) => { const [h, k] = groundAt(x, z); return k !== 255 && k !== -1 && Number.isFinite(h); };

let allRays = 0, allMiss = 0, allUp = 0;
const dump = process.env.DUMP ? [] : null;
for (const tile of tiles) {
  const dir = join(PARTS, `houses@${tile}`), j = JSON.parse(readFileSync(join(dir, 'part.json'), 'utf8')), fd = openSync(join(dir, 'part.bin'), 'r');
  const read = (off, n, T) => { const b = Buffer.alloc(n * T.BYTES_PER_ELEMENT); readSync(fd, b, 0, b.length, off); return new T(b.buffer, b.byteOffset, n); };
  const glassMat = j.materials.map((m) => !!m.flags?.includes('glass'));
  const inner = j.materials.map((m) => /^(room (floor|wall|ceiling)|ceiling panel|in_)/.test(m.name));
  // ornament placed as things (houses.ts lift): each place is a copy of its mesh, moved by the instance's matrix (rows of 3x4), and counts as the house it stands at
  const orn = (m) => m.name.startsWith('ornament');
  const places = j.meshes.map(() => []);
  for (const ins of j.instances) {
    const id = !ins.m.some((v, i) => v !== [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0][i]);
    if (!id && !orn(j.meshes[ins.mesh])) throw new Error(`instance of mesh ${ins.mesh} is not where its mesh is`);
    places[ins.mesh].push(id ? null : ins.m);
  }
  let nt = 0;
  j.meshes.forEach((m, k) => { nt += m.tris * (orn(m) ? places[k].length : 1); });
  // every triangle: its corners (world), glass or not, whose
  const T = new Float32Array(nt * 9), glass = new Uint8Array(nt), owner = new Uint16Array(nt), N = new Float32Array(nt * 3), mats = new Uint16Array(nt);
  let at = 0;
  j.meshes.forEach((m, mi) => {
    const pos = read(m.pos, m.verts * 3, Float32Array), nrm = read(m.nrm, m.verts * 3, Float32Array), idx = read(m.idx, m.tris * 3, Uint32Array);
    const mt = m.mats !== undefined ? read(m.mats, m.tris, Uint16Array) : null;
    for (const M of orn(m) ? places[mi] : [null]) {
      const P = (v) => (M ? [0, 1, 2].map((r) => M[r * 4] * pos[v * 3] + M[r * 4 + 1] * pos[v * 3 + 1] + M[r * 4 + 2] * pos[v * 3 + 2] + M[r * 4 + 3]) : [pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]]);
      for (let t = 0; t < m.tris; t++, at++) {
        for (let c = 0; c < 3; c++) { const q = P(idx[t * 3 + c]); T[at * 9 + c * 3] = q[0] + ORIGIN[0]; T[at * 9 + c * 3 + 1] = q[1]; T[at * 9 + c * 3 + 2] = q[2] + ORIGIN[2]; }
        const v = idx[t * 3], n = [nrm[v * 3], nrm[v * 3 + 1], nrm[v * 3 + 2]];
        const r = M ? [0, 1, 2].map((k) => M[k * 4] * n[0] + M[k * 4 + 1] * n[1] + M[k * 4 + 2] * n[2]) : n;
        N[at * 3] = r[0]; N[at * 3 + 1] = r[1]; N[at * 3 + 2] = r[2];
        glass[at] = glassMat[mt ? mt[t] : m.mat] ? 1 : 0; owner[at] = mi; mats[at] = mt ? mt[t] : m.mat;
      }
    }
  });
  closeSync(fd);
  // each house's lowest point
  const bottom = new Float32Array(j.meshes.length).fill(Infinity);
  for (let t = 0; t < nt; t++) bottom[owner[t]] = Math.min(bottom[owner[t]], T[t * 9 + 1], T[t * 9 + 4], T[t * 9 + 7]);
  // ---- a grid over x, z of half a metre: which triangles reach into each cell
  let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < nt * 3; i++) { const x = T[i * 3], z = T[i * 3 + 2]; if (x < x0) x0 = x; if (x > x1) x1 = x; if (z < z0) z0 = z; if (z > z1) z1 = z; }
  const S = 0.5, gx = Math.ceil((x1 - x0) / S) + 1, gz = Math.ceil((z1 - z0) / S) + 1, cnt = new Uint32Array(gx * gz + 1);
  const span = (t, f) => {
    const a = Math.min(T[t * 9], T[t * 9 + 3], T[t * 9 + 6]), b = Math.max(T[t * 9], T[t * 9 + 3], T[t * 9 + 6]), c = Math.min(T[t * 9 + 2], T[t * 9 + 5], T[t * 9 + 8]), d = Math.max(T[t * 9 + 2], T[t * 9 + 5], T[t * 9 + 8]);
    for (let r = Math.floor((c - z0) / S); r <= Math.floor((d - z0) / S); r++) for (let q = Math.floor((a - x0) / S); q <= Math.floor((b - x0) / S); q++) f(r * gx + q);
  };
  for (let t = 0; t < nt; t++) span(t, (c) => cnt[c + 1]++);
  for (let c = 0; c < gx * gz; c++) cnt[c + 1] += cnt[c];
  const list = new Uint32Array(cnt[gx * gz]), fill = cnt.slice(0, gx * gz);
  for (let t = 0; t < nt; t++) span(t, (c) => { list[fill[c]++] = t; });
  const stamp = new Uint32Array(nt);
  let ray = 0;
  /** The nearest triangle (not glass, or only glass with onlyGlass) the ray o + t d meets for t in (ta, tb): [t, triangle] or null. */
  const cast = (ox, oy, oz, dx, dy, dz, ta, tb, onlyGlass = false) => {
    ray++;
    let best = tb, hit = -1;
    const test = (c) => {
      for (let i = cnt[c]; i < cnt[c + 1]; i++) {
        const t = list[i];
        if (stamp[t] === ray) continue;
        stamp[t] = ray;
        if (!glass[t] !== !onlyGlass) continue;
        const ax = T[t * 9], ay = T[t * 9 + 1], az = T[t * 9 + 2], e1x = T[t * 9 + 3] - ax, e1y = T[t * 9 + 4] - ay, e1z = T[t * 9 + 5] - az, e2x = T[t * 9 + 6] - ax, e2y = T[t * 9 + 7] - ay, e2z = T[t * 9 + 8] - az;
        const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x, det = e1x * px + e1y * py + e1z * pz;
        if (Math.abs(det) < 1e-12) continue;
        const inv = 1 / det, sx = ox - ax, sy = oy - ay, sz = oz - az, u = (sx * px + sy * py + sz * pz) * inv;
        if (u < -1e-6 || u > 1 + 1e-6) continue;
        const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x, v = (dx * qx + dy * qy + dz * qz) * inv;
        if (v < -1e-6 || u + v > 1 + 1e-6) continue;
        const tt = (e2x * qx + e2y * qy + e2z * qz) * inv;
        if (tt > ta && tt < best) { best = tt; hit = t; }
      }
    };
    // walk the cells the ray crosses in x, z, in order, until the nearest hit lies before the next cell
    let t = ta, cx = Math.floor((ox + dx * t - x0) / S), cz = Math.floor((oz + dz * t - z0) / S);
    const sx = dx > 0 ? 1 : -1, sz = dz > 0 ? 1 : -1;
    const nextX = (c) => (Math.abs(dx) < 1e-12 ? Infinity : ((x0 + (c + (dx > 0 ? 1 : 0)) * S) - ox) / dx), nextZ = (c) => (Math.abs(dz) < 1e-12 ? Infinity : ((z0 + (c + (dz > 0 ? 1 : 0)) * S) - oz) / dz);
    let tx = nextX(cx), tz = nextZ(cz);
    for (let guard = 0; guard < 100000; guard++) {
      if (cx >= 0 && cz >= 0 && cx < gx && cz < gz) test(cz * gx + cx);
      const tn = Math.min(tx, tz);
      if (best <= tn || tn >= tb) break;
      if (tx < tz) { cx += sx; tx = nextX(cx); } else { cz += sz; tz = nextZ(cz); }
      if ((cx < 0 && sx < 0) || (cz < 0 && sz < 0) || (cx >= gx && sx > 0) || (cz >= gz && sz > 0)) break;
    }
    return hit >= 0 ? [best, hit] : null;
  };
  // ---- the panes: upright glass whose foot is less than 3 m over the pavement outside it
  let rays = 0, down = 0, miss = 0, up = 0, panes = 0, through = 0, indoors = 0;
  const byHouse = new Map(), shown = [], blocked = process.env.BLOCKED ? new Map() : null, blockedAt = new Map();
  const B = [[1 / 3, 1 / 3], [0.8, 0.1], [0.1, 0.8], [0.1, 0.1], [0.45, 0.45], [0.45, 0.1], [0.1, 0.45], [0.94, 0.03], [0.03, 0.94], [0.03, 0.03]];
  for (let g = 0; g < nt; g++) {
    if (!glass[g]) continue;
    const nx0 = N[g * 3], ny = N[g * 3 + 1], nz0 = N[g * 3 + 2];
    if (Math.abs(ny) > 0.3) continue;
    const l = Math.hypot(nx0, nz0);
    if (l < 1e-6) continue;
    const cx = (T[g * 9] + T[g * 9 + 3] + T[g * 9 + 6]) / 3, cz = (T[g * 9 + 2] + T[g * 9 + 5] + T[g * 9 + 8]) / 3, foot = Math.min(T[g * 9 + 1], T[g * 9 + 4], T[g * 9 + 7]);
    let nx = nx0 / l, nz = nz0 / l;
    if (!open(cx + nx * 1.2, cz + nz * 1.2)) { if (open(cx - nx * 1.2, cz - nz * 1.2)) { nx = -nx; nz = -nz; } else continue; }
    const [hp] = groundAt(cx + nx * 1.2, cz + nz * 1.2);
    if (foot > hp + 3) continue;
    panes++;
    // LOW=m: a stricter test, a hit has to come within m of the pane's foot or the pavement
    const low = process.env.LOW ? Math.min(foot, hp) - +process.env.LOW : bottom[owner[g]] - 0.01;
    for (const d of [1, 2, 3.5]) for (const s of [-2, 0, 2]) {
      const ex = cx + nx * d - nz * s, ez = cz + nz * d + nx * s;
      if (!open(ex, ez)) continue;
      const ey = groundAt(ex, ez)[0] + 1.7;
      // an eye in a house (open on the ground map, but under the house's rooms: where the map's outline of a building is narrower than the house) is not in the street
      const over = cast(ex, ey, ez, 0, 1, 0, 0, 60);
      if (over && inner[mats[over[1]]]) { indoors++; continue; }
      for (const [b1, b2] of B) {
        const b0 = 1 - b1 - b2, px = T[g * 9] * b0 + T[g * 9 + 3] * b1 + T[g * 9 + 6] * b2, py = T[g * 9 + 1] * b0 + T[g * 9 + 4] * b1 + T[g * 9 + 7] * b2, pz = T[g * 9 + 2] * b0 + T[g * 9 + 5] * b1 + T[g * 9 + 8] * b2;
        let dx = px - ex, dy = py - ey, dz = pz - ez;
        const len = Math.hypot(dx, dy, dz);
        dx /= len; dy /= len; dz /= len;
        // only panes one looks at from the front side
        if (dx * nx + dz * nz > -0.05) continue;
        rays++;
        const before = cast(ex, ey, ez, dx, dy, dz, 0.05, len - 0.01);
        if (before) { if (blocked) { const k = j.meshes[owner[before[1]]].name + ' by ' + j.materials[mats[before[1]]]?.name; blocked.set(k, (blocked.get(k) ?? 0) + 1); if (!blockedAt.has(k)) blockedAt.set(k, `hit ${[ex + dx * before[0], ey + dy * before[0], ez + dz * before[0]].map((v) => v.toFixed(2)).join(',')} n ${[N[before[1] * 3], N[before[1] * 3 + 1], N[before[1] * 3 + 2]].map((v) => v.toFixed(2)).join(',')} eye ${[ex, ey, ez].map((v) => v.toFixed(2)).join(',')} pane ${[px, py, pz].map((v) => v.toFixed(2)).join(',')} triangle ${Array.from(T.subarray(before[1] * 9, before[1] * 9 + 9), (v) => v.toFixed(2)).join(',')}`); } continue; }
        const h = cast(ex, ey, ez, dx, dy, dz, len + 0.003, len + 60);
        if (dy >= 0) { if (!h && process.env.FLOOR) up++; continue; }
        down++;
        const tLow = (low - ey) / dy;
        if (h && h[0] <= tLow) continue;
        // out into the street again (through another pane), down onto the ground there
        let outside = false;
        for (let t = len; t < Math.min(h ? h[0] : Infinity, tLow); t += 0.1) { const x = ex + dx * t, y = ey + dy * t, z = ez + dz * t, [gh, k] = groundAt(x, z); if (k !== 255 && k !== -1 && y < gh) { outside = true; break; } }
        if (outside) continue;
        // out again through another pane of the house (not the other glass of its own window, parallel and close behind): through a bay from side to side or across
        // its corner, not down out of the house
        let out = null;
        for (let ta = len + 0.01, k = 0; k < 4; k++) {
          out = cast(ex, ey, ez, dx, dy, dz, ta, Math.min(h ? h[0] : Infinity, tLow), true);
          if (!out || out[0] > len + 0.3 || Math.abs(N[out[1] * 3] * nx + N[out[1] * 3 + 2] * nz) < 0.95) break;
          ta = out[0] + 0.003; out = null;
        }
        if (out && owner[out[1]] === owner[g]) { through++; continue; }
        miss++;
        const who = j.meshes[owner[g]].name, e = byHouse.get(who) ?? { n: 0, panes: new Set(), at: null };
        e.n++; e.panes.add(g);
        if (!e.at) e.at = [cx.toFixed(1), cz.toFixed(1)];
        byHouse.set(who, e);
        // WHY: where the ray is at the pane's foot, and the nearest floor (a face looking up) within a metre of it: how far, how high, of what
        let why = null;
        if (process.env.WHY) {
          const tf = (foot - 0.05 - ey) / dy, lx = ex + dx * tf, lz = ez + dz * tf;
          let bd = Infinity, bt = -1;
          for (let r = Math.floor((lz - 1 - z0) / S); r <= Math.floor((lz + 1 - z0) / S); r++) for (let q = Math.floor((lx - 1 - x0) / S); q <= Math.floor((lx + 1 - x0) / S); q++) {
            if (q < 0 || r < 0 || q >= gx || r >= gz) continue;
            for (let i = cnt[r * gx + q]; i < cnt[r * gx + q + 1]; i++) {
              const t = list[i];
              if (glass[t] || N[t * 3 + 1] < 0.7) continue;
              const cxt = (T[t * 9] + T[t * 9 + 3] + T[t * 9 + 6]) / 3, czt = (T[t * 9 + 2] + T[t * 9 + 5] + T[t * 9 + 8]) / 3, cyt = (T[t * 9 + 1] + T[t * 9 + 4] + T[t * 9 + 7]) / 3;
              if (Math.abs(cyt - foot) > 1.5) continue;
              // the distance from the point to the triangle in plan (0 inside it)
              const px2 = [T[t * 9], T[t * 9 + 3], T[t * 9 + 6]], pz2 = [T[t * 9 + 2], T[t * 9 + 5], T[t * 9 + 8]];
              let dd = Infinity, sg = 0;
              for (let c = 0; c < 3; c++) {
                const ax = px2[c], az = pz2[c], bx = px2[(c + 1) % 3], bz = pz2[(c + 1) % 3], ux = bx - ax, uz = bz - az, l2 = ux * ux + uz * uz || 1e-12;
                const tt = Math.max(0, Math.min(1, ((lx - ax) * ux + (lz - az) * uz) / l2));
                dd = Math.min(dd, Math.hypot(ax + ux * tt - lx, az + uz * tt - lz));
                sg += Math.sign(ux * (lz - az) - uz * (lx - ax));
              }
              if (Math.abs(sg) === 3) dd = 0;
              void cxt; void czt;
              if (dd < bd) { bd = dd; bt = t; }
            }
          }
          why = { at: [lx, foot - 0.05, lz].map((v) => +v.toFixed(2)), floor: bt < 0 ? null : { d: +bd.toFixed(2), y: +((T[bt * 9 + 1] + T[bt * 9 + 4] + T[bt * 9 + 7]) / 3).toFixed(2), mat: j.materials[mats[bt]]?.name, tri: Array.from(T.subarray(bt * 9, bt * 9 + 9), (v) => +v.toFixed(2)) } };
        }
        if (dump) dump.push(JSON.stringify({ why, tile, house: j.meshes[owner[g]].name, pane: [cx, foot, cz].map((v) => +v.toFixed(3)), out: [+nx.toFixed(3), +nz.toFixed(3)], pavement: +hp.toFixed(2), eye: [ex, ey, ez].map((v) => +v.toFixed(3)), dir: [dx, dy, dz].map((v) => +v.toFixed(4)), len: +len.toFixed(3), glass: j.materials[mats[g]]?.name, tri: Array.from(T.subarray(g * 9, g * 9 + 9), (v) => +v.toFixed(3)), hit: h ? [+(ey + dy * h[0]).toFixed(2), j.meshes[owner[h[1]]].name, j.materials[mats[h[1]]]?.name] : null }));
        if (shown.length < SHOW) {
          const tf = (foot - 0.05 - ey) / dy;
          shown.push(`  ${who}: pane at ${cx.toFixed(2)},${foot.toFixed(2)},${cz.toFixed(2)} out ${nx.toFixed(2)},${nz.toFixed(2)} pavement ${hp.toFixed(2)}; eye ${ex.toFixed(2)},${ey.toFixed(2)},${ez.toFixed(2)}; through ${px.toFixed(2)},${py.toFixed(2)},${pz.toFixed(2)}; at the pane's foot ${(ex + dx * tf).toFixed(2)},${(ez + dz * tf).toFixed(2)} (${((tf - len) * Math.hypot(dx, dz)).toFixed(2)} m in); ${h ? `meets ${j.meshes[owner[h[1]]].name} at y ${(ey + dy * h[0]).toFixed(2)}` : 'meets nothing'}`);
        }
      }
    }
  }
  console.log(`houses@${tile}: ${panes} ground floor panes (triangles), ${rays} rays to them, ${down} going down through them (${through} of them out through another pane of the house), misses: ${miss}${process.env.FLOOR ? `, up and out: ${up}` : ''}; houses with misses: ${byHouse.size}${indoors ? `; ${indoors} eyes left out, under the rooms of a house` : ''}`);
  for (const [who, e] of [...byHouse].sort((a, b) => b[1].n - a[1].n).slice(0, 12)) console.log(`  ${who}: ${e.n} rays through ${e.panes.size} pane triangles, near ${e.at.join(',')}`);
  for (const s of shown) console.log(s);
  if (blocked) for (const [k, v] of [...blocked].sort((a, b) => b[1] - a[1]).slice(0, 15)) console.log('  blocked before the pane:', v, k, blockedAt.get(k));
  allRays += down; allMiss += miss; allUp += up;
}
if (tiles.length > 1) console.log(`all: ${allRays} rays going down through ground floor panes, misses: ${allMiss}${process.env.FLOOR ? `, up and out: ${allUp}` : ''}`);
if (dump) writeFileSync(process.env.DUMP, dump.join('\n') + '\n');
