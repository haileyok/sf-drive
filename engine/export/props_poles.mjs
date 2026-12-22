/**
 * Poles of ring A as they stand after years in the street (part props): stickers and the last strips of torn-down flyers, tape, bands of signs
 * long gone, a bracket broken off with its sign, a conduit up the side to a grey box. All of it lies on the pole's own surface: its middle line
 * and radius are read from the model at every 5 cm of height, so a leaning or tapering pole carries them where it stands.
 * Each pole model gets a few dressings, made once; a pole takes one of them, or none, by the hash of its place.
 */
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';
import { openGlb, flatten, PYTHON, CACHE } from './glb.mjs';

/** Which kinds, how often one is dressed, and what may come on it. */
const KINDS = {
  sign_post: { p: 0.75, stickers: [1, 5], flyers: 0.25, tape: 0.25, bands: 0.55, bracket: 0.22, conduit: 0 },
  signal_post: { p: 0.85, stickers: [2, 7], flyers: 0.45, tape: 0.3, bands: 0.3, bracket: 0.12, conduit: 0 },
  signal_pole: { p: 0.8, stickers: [1, 5], flyers: 0.45, tape: 0.3, bands: 0.4, bracket: 0.15, conduit: 0.4 },
  lamp_cobra: { p: 0.75, stickers: [1, 4], flyers: 0.5, tape: 0.25, bands: 0.4, bracket: 0.15, conduit: 0.35 },
  lamp_acorn: { p: 0.6, stickers: [1, 3], flyers: 0.3, tape: 0.15, bands: 0.15, bracket: 0.05, conduit: 0 },
  muni_pole: { p: 0.75, stickers: [1, 4], flyers: 0.5, tape: 0.3, bands: 0.5, bracket: 0.2, conduit: 0.25 },
  bus_stop_pole: { p: 0.6, stickers: [1, 3], flyers: 0.2, tape: 0.2, bands: 0.2, bracket: 0, conduit: 0 },
  utility_pole: { p: 0.9, stickers: [2, 5], flyers: 0.8, tape: 0.3, bands: 0.3, bracket: 0.2, conduit: 0.3 },
};
export const POLE = new RegExp(`^(${Object.keys(KINDS).join('|')})$`);
const VARIANTS = 3, STEP = 0.05;

/** Deterministic random numbers from a string. */
function rng(seed) {
  let h = 2166136261;
  for (const c of seed) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return () => { h = Math.imul(h ^ (h >>> 15), 2246822519); h = Math.imul(h ^ (h >>> 13), 3266489917); h ^= h >>> 16; return (h >>> 0) / 4294967296; };
}

/** Triangles of a simple polygon (ear clipping), counter-clockwise or not. */
function earclip(P) {
  const n = P.length, idx = [...Array(n).keys()], out = [];
  let area = 0;
  for (let i = 0; i < n; i++) { const a = P[i], b = P[(i + 1) % n]; area += a[0] * b[1] - b[0] * a[1]; }
  const ccw = area > 0, cross = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  const inside = (p, a, b, c) => { const d1 = cross(a, b, p), d2 = cross(b, c, p), d3 = cross(c, a, p); return ccw ? d1 > 0 && d2 > 0 && d3 > 0 : d1 < 0 && d2 < 0 && d3 < 0; };
  let guard = 0;
  while (idx.length > 3 && guard++ < 10000) {
    let cut = false;
    for (let k = 0; k < idx.length; k++) {
      const i0 = idx[(k + idx.length - 1) % idx.length], i1 = idx[k], i2 = idx[(k + 1) % idx.length];
      const c = cross(P[i0], P[i1], P[i2]);
      if (ccw ? c <= 1e-12 : c >= -1e-12) continue;
      if (idx.some((j) => j !== i0 && j !== i1 && j !== i2 && inside(P[j], P[i0], P[i1], P[i2]))) continue;
      out.push(ccw ? [i0, i1, i2] : [i0, i2, i1]);
      idx.splice(k, 1);
      cut = true;
      break;
    }
    if (!cut) break;
  }
  if (idx.length === 3) out.push(ccw ? [idx[0], idx[1], idx[2]] : [idx[0], idx[2], idx[1]]);
  return out;
}

/** Splits triangles (2D points) at their longest edge until no edge is longer than `edge`; neighbours share the new points. */
function refine(P, T, edge) {
  P = P.map((p) => [...p]);
  const mid = new Map();
  const m = (a, b) => { const k = a < b ? `${a},${b}` : `${b},${a}`; if (!mid.has(k)) { mid.set(k, P.length); P.push([(P[a][0] + P[b][0]) / 2, (P[a][1] + P[b][1]) / 2]); } return mid.get(k); };
  const L = (i, j) => Math.hypot(P[i][0] - P[j][0], P[i][1] - P[j][1]);
  for (let pass = 0; pass < 14; pass++) {
    const next = [];
    let split = false;
    for (const t of T) {
      const e = [[t[0], t[1], t[2]], [t[1], t[2], t[0]], [t[2], t[0], t[1]]].sort((p, q) => L(q[0], q[1]) - L(p[0], p[1]))[0];
      // an edge already split by the neighbour is split here too, so no crack opens
      const [a, b, c] = e, k = a < b ? `${a},${b}` : `${b},${a}`;
      if (L(a, b) <= edge && !mid.has(k)) { next.push(t); continue; }
      split = true;
      const d = m(a, b);
      next.push([a, d, c], [d, b, c]);
    }
    T = next;
    if (!split) break;
  }
  return [P, T];
}

/** The pole's middle and radius at every STEP of height, from the model's triangles (sliced); null above its top. */
async function profile(file, node) {
  const g = await openGlb(file), E = [];
  let top = 0;
  for (const n of flatten(g, (nm) => nm === node)) for (const p of n.prims) {
    for (let i = 1; i < p.pos.length; i += 3) top = Math.max(top, p.pos[i]);
    for (let t = 0; t < p.idx.length; t += 3) for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) E.push([p.idx[t + a] * 3, p.idx[t + b] * 3, p.pos]);
  }
  const rows = [];
  for (let y = 0; y <= Math.min(top, 4.5); y += STEP) {
    const pts = [];
    for (const [a, b, P] of E) {
      const ya = P[a + 1], yb = P[b + 1];
      if ((ya - y) * (yb - y) >= 0) continue;
      const t = (y - ya) / (yb - ya), x = P[a] + t * (P[b] - P[a]), z = P[a + 2] + t * (P[b + 2] - P[a + 2]);
      if (Math.hypot(x, z) < 0.35) pts.push([x, z]);
    }
    if (pts.length < 6) { rows.push(null); continue; }
    const med = (v) => v.sort((p, q) => p - q)[v.length >> 1];
    const cx = med(pts.map((p) => p[0])), cz = med(pts.map((p) => p[1]));
    const r = pts.map((p) => Math.hypot(p[0] - cx, p[1] - cz)).sort((p, q) => p - q);
    rows.push({ cx, cz, r: r[Math.floor(r.length * 0.4)] });
  }
  return { rows, top };
}

export function poleDresser(part, count) {
  const sheet = JSON.parse(execFileSync(PYTHON, ['-I', join(import.meta.dirname, 'props_pole_stickers.py')], { input: JSON.stringify({ out: join(CACHE, 'pole_stickers') }) }).toString());
  const mat = {
    paper: part.material({ name: 'pole stickers', color: part.picture(sheet.file), rough: 0.55, metal: 0 }),
    steel: part.material({ name: 'pole band steel', base: [0.55, 0.55, 0.54], rough: 0.38, metal: 1 }),
    zinc: part.material({ name: 'pole conduit zinc', base: [0.42, 0.42, 0.40], rough: 0.55, metal: 0.8 }),
    box: part.material({ name: 'pole box grey', base: [0.2, 0.21, 0.2], rough: 0.6, metal: 0 }),
    rust: part.material({ name: 'pole bracket rust', base: [0.16, 0.09, 0.05], rough: 0.8, metal: 0.3 }),
  };
  const cells = sheet.cells, N = sheet.n;
  const made = new Map(), profiles = new Map();

  /** One dressing of one pole model: a mesh (scene units = the model's), or null. */
  function dressing(kind, key, prof, v) {
    const K = KINDS[kind], rnd = rng(`${key}#${v}`), { rows, top } = prof;
    const at = (y) => { const i = Math.round(y / STEP); return i >= 0 && i < rows.length ? rows[i] : null; };
    const pos = [], nrm = [], uv = [], idx = [], mats = [];
    const tri = (a, b, c, m) => { idx.push(a, b, c); mats.push(m); };
    const vert = (p, n, t = [0, 0]) => { pos.push(...p); nrm.push(...n); uv.push(...t); return pos.length / 3 - 1; };
    /** a point lying `off` metres out from the pole's surface at height y, angle a */
    const on = (y, a, off) => { const r = at(y); if (!r) return null; const c = Math.cos(a), s = Math.sin(a); return [[r.cx + (r.r + off) * c, y, r.cz + (r.r + off) * s], [c, 0, s], r.r]; };
    const free = []; // heights taken: [y0, y1, a0, a1]
    const clash = (y0, y1, a0, a1) => free.some(([b0, b1, c0, c1]) => y0 < b1 && b0 < y1 && a0 < c1 && c0 < a1);
    const room = (y) => at(y) !== null && y < top - 0.15;

    // a sticker or scrap, wrapped round the pole
    function sticker(c, y0, a0) {
      const r0 = at(y0);
      if (!r0) return false;
      const scale = c.w, hgt = Math.max(...c.poly.map((p) => p[1])) * scale, span = scale / r0.r;
      if (span > Math.PI * 0.8 || !room(y0 + hgt) || clash(y0, y0 + hgt, a0 - span / 2, a0 + span / 2)) return false;
      free.push([y0, y0 + hgt, a0 - span / 2, a0 + span / 2]);
      const tri2 = earclip(c.poly), [P, T] = refine(c.poly, tri2, Math.max(0.3 * r0.r, 0.012) / scale); // a quarter radian of the pole a triangle
      const u0 = (c.cell % N) / N, v0 = Math.floor(c.cell / N) / N, off = 0.0012 + rnd() * 0.0006; // v = 0 at the top of the sheet
      const tilt = (rnd() - 0.5) * 0.12;
      const base = pos.length / 3;
      for (const [u, w] of P) {
        const s = (u - 0.5) * scale, y = y0 + w * scale + s * tilt, r = at(y) ?? r0, a = a0 + s / r.r; // u to the right for somebody facing the pole (the scene's frame is left-handed)
        const q = on(y, a, off);
        vert(q ? q[0] : [r0.cx, y, r0.cz], q ? q[1] : [1, 0, 0], [u0 + u / N, v0 + (1 - w) / N]);
      }
      for (const [a, b, d] of T) tri(base + a, base + d, base + b, mat.paper); // outline counter-clockwise in (u, up), which faces inward here
      return true;
    }
    // a ring round the pole: a band clamp of steel (with its buckle) or a turn of tape
    function ring(y, h, out, m, cell = null) {
      if (!room(y + h)) return false;
      const n = 28, base = pos.length / 3;
      for (let i = 0; i <= n; i++) {
        const a = (i / n) * Math.PI * 2;
        for (const [dy, k] of [[0, 0], [h, 1]]) {
          const q = on(y + dy, a, out);
          const t = cell === null ? [0, 0] : [((cell % N) + (i / n)) / N, (Math.floor(cell / N) + 1 - k * 0.2) / N];
          vert(q[0], q[1], t);
        }
      }
      for (let i = 0; i < n; i++) { const a = base + i * 2; tri(a, a + 1, a + 3, m); tri(a, a + 3, a + 2, m); }
      return true;
    }
    /** a box standing out from the pole: w across, h high, d deep, its back `out` from the surface, its foot at height y */
    function box(y, a, w, h, d, out, m) {
      const q = on(y, a, out);
      if (!q) return false;
      const [p, n] = q, t = [-n[2], 0, n[0]], up = [0, 1, 0];
      const c = [p[0] + n[0] * d / 2, p[1] + h / 2, p[2] + n[2] * d / 2];
      const corner = (i, j, k) => [0, 1, 2].map((e) => c[e] + n[e] * i * d / 2 + t[e] * j * w / 2 + up[e] * k * h / 2);
      // each face: its normal and four corners counter-clockwise seen from outside
      const faces = [
        [n, [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]]], [[-n[0], 0, -n[2]], [[-1, 1, -1], [-1, -1, -1], [-1, -1, 1], [-1, 1, 1]]],
        [t, [[1, 1, -1], [-1, 1, -1], [-1, 1, 1], [1, 1, 1]]], [[-t[0], 0, -t[2]], [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]]],
        [up, [[1, -1, 1], [1, 1, 1], [-1, 1, 1], [-1, -1, 1]]], [[0, -1, 0], [[1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1]]],
      ];
      for (const [f, q4] of faces) {
        const k = pos.length / 3, P = q4.map(([i, j, l]) => corner(i, j, l));
        for (const v of P) vert(v, f);
        const e1 = P[1].map((x, e) => x - P[0][e]), e2 = P[2].map((x, e) => x - P[0][e]);
        const cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        if (cr[0] * f[0] + cr[1] * f[1] + cr[2] * f[2] > 0) { tri(k, k + 1, k + 2, m); tri(k, k + 2, k + 3, m); } else { tri(k, k + 2, k + 1, m); tri(k, k + 3, k + 2, m); }
      }
      return true;
    }
    function tube(y0, y1, a, out, r, m) {
      const n = 8, base = pos.length / 3, ys = [];
      for (let y = y0; y <= y1 + 1e-6; y += 0.1) ys.push(Math.min(y, y1));
      let rows_ = 0;
      for (const y of ys) {
        const q = on(Math.max(y, 0.02), a, out + r);
        if (!q) break;
        const [p, nn] = q, t = [-nn[2], 0, nn[0]];
        for (let i = 0; i <= n; i++) {
          const b = (i / n) * Math.PI * 2, c = Math.cos(b), s = Math.sin(b);
          const d = [nn[0] * c + t[0] * s, 0, nn[2] * c + t[2] * s];
          vert([p[0] + d[0] * r, y, p[2] + d[2] * r], d);
        }
        rows_++;
      }
      for (let j = 0; j < rows_ - 1; j++) for (let i = 0; i < n; i++) { const a0 = base + j * (n + 1) + i, a1 = a0 + n + 1; tri(a0, a1 + 1, a0 + 1, m); tri(a0, a1, a1 + 1, m); }
      return rows_ > 1;
    }

    const got = [];
    // stickers, most between hip and head height, some higher (somebody climbed a bin)
    const [lo, hi] = K.stickers, ns = lo + Math.floor(rnd() * (hi - lo + 1));
    const pool = cells.filter((c) => ![0, 1, 8, 13, 6, 12, 7].includes(c.cell));
    for (let i = 0, tries = 0; i < ns && tries < 40 && pool.length; tries++) {
      const j = Math.floor(rnd() * pool.length), c = pool[j], y = 0.95 + rnd() * rnd() * 1.3;
      if (sticker(c, y, rnd() * Math.PI * 2)) { i++; got.push('sticker'); pool.splice(j, 1); } // the same one twice on a pole looks made
    }
    // the top strips of flyers torn down, a scraped label, tape
    if (rnd() < K.flyers) for (let i = 0, k = 1 + Math.floor(rnd() * 2.2), tries = 0; i < k && tries < 20; tries++) {
      const c = cells[[0, 1, 8, 13, 7][Math.floor(rnd() * 5)]];
      if (sticker(c, 1.25 + rnd() * 0.6, rnd() * Math.PI * 2)) { i++; got.push('flyer'); }
    }
    if (rnd() < 0.35) { const c = cells[[6, 12, 7][Math.floor(rnd() * 3)]]; if (sticker(c, 1.1 + rnd() * 0.9, rnd() * Math.PI * 2)) got.push('tape'); }
    if (rnd() < K.tape) { const y = 1.05 + rnd() * 0.7; if (!clash(y, y + 0.05, -9, 9) && ring(y, 0.048, 0.0010, mat.paper, 6)) { free.push([y, y + 0.05, -9, 9]); got.push('tape round'); } }
    // bands of signs taken down: in pairs a sign's height apart, or one alone; a bracket broken off with its sign
    if (rnd() < K.bands) {
      const y = 1.75 + rnd() * 0.25, pair = rnd() < 0.5, a = rnd() * Math.PI * 2;
      for (const yy of pair ? [y, y + 0.30 + rnd() * 0.15] : [y]) {
        if (clash(yy, yy + 0.02, -9, 9) || !ring(yy, 0.019, 0.0016, mat.steel)) continue;
        free.push([yy - 0.01, yy + 0.03, -9, 9]);
        box(yy - 0.003, a, 0.026, 0.025, 0.010, 0.0016, mat.steel); // the buckle
        got.push('band');
        if (yy === y && rnd() < K.bracket / K.bands) { box(yy - 0.025, a, 0.005, 0.07, 0.04, 0.0016, rnd() < 0.4 ? mat.rust : mat.zinc); got.push('bracket'); } // what is left of a sign's bracket: a strip standing out
      }
    }
    // a conduit from the ground up the side to a grey box
    if (rnd() < K.conduit) {
      const a = rnd() * Math.PI * 2, yt = 2.1 + rnd() * 0.9;
      if (room(yt + 0.2) && !clash(0, yt + 0.2, a - 0.5, a + 0.5) && tube(-0.05, yt, a, 0.002, 0.011, mat.zinc)) {
        free.push([0, yt + 0.2, a - 0.5, a + 0.5]);
        for (let y = 0.5; y < yt - 0.1; y += 0.55 + rnd() * 0.15) box(y, a, 0.034, 0.016, 0.028, 0.0, mat.zinc); // straps
        box(yt, a, 0.11, 0.15, 0.07, 0.003, mat.box);
        got.push('conduit');
      }
    }
    if (!idx.length) return null;
    const m16 = Uint16Array.from(mats), one = mats.every((q) => q === mats[0]);
    const mesh = part.mesh({ name: `${key} dressing ${v}`, pos: Float32Array.from(pos), nrm: Float32Array.from(nrm), uv: Float32Array.from(uv), idx: Uint32Array.from(idx), ...(one ? { mat: mats[0] } : { mats: m16 }) });
    return { mesh, got };
  }

  /** Dresses one pole of ring A: (kind, model key, its file and node, its matrix, the hash of its place). */
  return async function dress(kind, key, file, node, M, h) {
    const K = KINDS[kind];
    if (!K || ((h >>> 5) & 1023) / 1024 >= K.p) return;
    if (!profiles.has(key)) profiles.set(key, await profile(file, node));
    const v = (h >>> 17) % VARIANTS, k = `${key}#${v}`;
    if (!made.has(k)) made.set(k, dressing(kind, key, profiles.get(key), v));
    const d = made.get(k);
    if (!d) return;
    part.instance(d.mesh, M);
    for (const g of new Set(d.got)) count(`poles with ${g}`);
  };
}
