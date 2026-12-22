import type { Edge, Part } from "./types";

/** One straight wall of the cleaned-up outline. */
export interface Wall {
  x0: number;
  z0: number;
  x1: number;
  z1: number;
  k: Edge["k"];
  shop: boolean;
  /** distance to the curb */
  d: number;
  /** ground height at both ends */
  ga: number;
  gb: number;
  /** ground between the ends where it is not straight: u, y, u, y, ... */
  gp: number[];
  /** the wall starts here, above a neighbour or a lower part; -Infinity when it stands on the ground */
  lo: number;
  /** projections found in the footprint, in metres along the wall */
  bays: { u0: number; u1: number; p: number }[];
  /** joins two pieces of one front that stand one behind the other */
  jog?: true;
}

interface E {
  ax: number; az: number; bx: number; bz: number; l: number; dx: number; dz: number;
  k: Edge["k"]; w: number; wa: number; wb: number; d: number; shop: boolean; lo: number; gp: number[];
}

function edgesOf(ring: number[], edges: Edge[] | undefined, y0: number): E[] {
  const n = ring.length / 2, out: E[] = [];
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n, e = edges?.[i];
    const ax = ring[i * 2], az = ring[i * 2 + 1], bx = ring[j * 2], bz = ring[j * 2 + 1], l = Math.hypot(bx - ax, bz - az);
    if (l < 0.02) continue;
    const w = e?.w ?? y0;
    out.push({ ax, az, bx, bz, l, dx: (bx - ax) / l, dz: (bz - az) / l, k: e?.k ?? "rear", w, wa: e?.wa ?? w, wb: e?.wb ?? w, d: e?.d ?? 99, shop: !!e?.shop, lo: e?.lo ?? -Infinity, gp: e?.gp ?? [] });
  }
  // merge almost collinear neighbours of the same kind
  for (let i = 0; i < out.length && out.length > 3; ) {
    const a = out[i], b = out[(i + 1) % out.length];
    if (a !== b && a.k === b.k && a.dx * b.dx + a.dz * b.dz > 0.9988 && a.shop === b.shop && a.lo === b.lo) {
      const l = Math.hypot(b.bx - a.ax, b.bz - a.az);
      const gp = a.k === "street" ? [...a.gp, a.l, (a.wb + b.wa) / 2, ...b.gp.map((v, j) => (j & 1 ? v : v + a.l))] : [];
      const m: E = { ...a, gp, bx: b.bx, bz: b.bz, l, dx: (b.bx - a.ax) / l, dz: (b.bz - a.az) / l, wb: b.wb, w: (a.w * a.l + b.w * b.l) / (a.l + b.l), d: (a.d * a.l + b.d * b.l) / (a.l + b.l) };
      out[i] = m;
      out.splice((i + 1) % out.length, 1);
      if (i >= out.length) i = out.length - 1;
    } else i++;
  }
  return out;
}

const plain = (e: E): Wall => ({ x0: e.ax, z0: e.az, x1: e.bx, z1: e.bz, k: e.k, shop: e.shop, d: e.d, ga: e.k === "street" ? e.wa : e.w, gb: e.k === "street" ? e.wb : e.w, gp: e.k === "street" ? e.gp : [], lo: e.lo, bays: [] });

/** Turns a run of street edges with small steps into straight walls, and reads bay windows out of the steps. */
function front(run: E[], wantBays: boolean): Wall[] {
  let tx = 0, tz = 0;
  for (const e of run) if (e.k === "street") { tx += e.dx * e.l * e.l; tz += e.dz * e.l * e.l; }
  const tl = Math.hypot(tx, tz); tx /= tl; tz /= tl;
  const ox = run[0].ax, oz = run[0].az;
  const U = (x: number, z: number) => (x - ox) * tx + (z - oz) * tz, W = (x: number, z: number) => (x - ox) * tz - (z - oz) * tx;
  const g: [number, number][] = [];
  let d = 0, dl = 0, shop = false;
  interface P { u0: number; u1: number; w: number }
  let ps: P[] = [];
  for (const e of run) {
    const u0 = U(e.ax, e.az), u1 = U(e.bx, e.bz);
    if (e.k === "street") { g.push([u0, e.wa], [u1, e.wb]); for (let j = 0; j < e.gp.length; j += 2) g.push([u0 + ((u1 - u0) * e.gp[j]) / e.l, e.gp[j + 1]]); d += (e.d + W((e.ax + e.bx) / 2, (e.az + e.bz) / 2)) * e.l; dl += e.l; shop ||= e.shop; }
    if (e.dx * tx + e.dz * tz > 0.86) ps.push({ u0, u1, w: W((e.ax + e.bx) / 2, (e.az + e.bz) / 2) });
  }
  if (!ps.length) return run.map(plain);
  g.sort((a, b) => a[0] - b[0]);
  const G = (u: number) => {
    if (u <= g[0][0]) return g[0][1];
    for (let i = 1; i < g.length; i++) if (u <= g[i][0]) { const s = g[i][0] - g[i - 1][0]; return s < 1e-3 ? g[i][1] : g[i - 1][1] + ((g[i][1] - g[i - 1][1]) * (u - g[i - 1][0])) / s; }
    return g[g.length - 1][1];
  };
  const lo = Math.min(...run.map((e) => e.lo));
  const ub = U(run[run.length - 1].bx, run[run.length - 1].bz);
  ps[0].u0 = 0; ps[ps.length - 1].u1 = ub;
  for (let i = 1; i < ps.length; i++) { const m = (ps[i - 1].u1 + ps[i].u0) / 2; ps[i - 1].u1 = ps[i].u0 = m; }
  ps = ps.filter((p) => p.u1 - p.u0 > 0.05);
  const merge = (tol: number) => {
    for (let i = 1; i < ps.length; ) {
      const a = ps[i - 1], b = ps[i];
      if (Math.abs(a.w - b.w) < tol) { const la = a.u1 - a.u0, lb = b.u1 - b.u0; a.w = (a.w * la + b.w * lb) / (la + lb); a.u1 = b.u1; ps.splice(i, 1); } else i++;
    }
  };
  merge(0.4);
  // very narrow pieces are noise
  for (let i = 0; i < ps.length && ps.length > 1; ) {
    if (ps[i].u1 - ps[i].u0 < 0.7) {
      const p = ps[i - 1] ?? ps[i + 1];
      if (p === ps[i - 1]) p.u1 = ps[i].u1; else p.u0 = ps[i].u0;
      ps.splice(i, 1);
    } else i++;
  }
  merge(0.4);
  const bays: { u0: number; u1: number; p: number }[] = [];
  if (wantBays) {
    for (let again = true; again; ) {
      again = false;
      for (let i = 0; i < ps.length; i++) {
        const l = ps[i - 1], r = ps[i + 1], p = ps[i], wide = p.u1 - p.u0;
        if (!l && !r) break;
        const dl2 = l ? p.w - l.w : Infinity, dr = r ? p.w - r.w : Infinity, dm = Math.min(dl2, dr);
        if (dm > 0.4 && dm < 1.9 && wide > 1.5 && wide < 5) {
          const w = Math.max(l?.w ?? -Infinity, r?.w ?? -Infinity);
          bays.push({ u0: p.u0, u1: p.u1, p: p.w - w });
          if (l && r && Math.abs(l.w - r.w) < 0.4) { l.w = (l.w + r.w) / 2; l.u1 = r.u1; ps.splice(i, 2); }
          else if (l && (!r || l.w >= r.w)) { l.u1 = p.u1; ps.splice(i, 1); }
          else { r!.u0 = p.u0; ps.splice(i, 1); }
          again = true;
          break;
        }
      }
    }
    merge(0.4);
  }
  const out: Wall[] = [];
  const X = (u: number, w: number) => ox + tx * u + tz * w, Z = (u: number, w: number) => oz + tz * u - tx * w;
  ps.forEach((p, i) => {
    if (i) { const q = ps[i - 1], y = G(p.u0); out.push({ x0: X(p.u0, q.w), z0: Z(p.u0, q.w), x1: X(p.u0, p.w), z1: Z(p.u0, p.w), k: "side", shop: false, d: 99, ga: y, gb: y, gp: [], lo, bays: [], jog: true }); }
    out.push({
      x0: X(p.u0, p.w), z0: Z(p.u0, p.w), x1: X(p.u1, p.w), z1: Z(p.u1, p.w), k: "street", shop, d: dl ? d / dl - p.w : 99, ga: G(p.u0), gb: G(p.u1), gp: g.filter((q) => q[0] > p.u0 + 0.01 && q[0] < p.u1 - 0.01).flatMap((q) => [q[0] - p.u0, q[1]]), lo,
      bays: bays.filter((b) => (b.u0 + b.u1) / 2 > p.u0 && (b.u0 + b.u1) / 2 < p.u1).map((b) => ({ u0: Math.max(0.05, b.u0 - p.u0), u1: Math.min(p.u1 - p.u0 - 0.05, b.u1 - p.u0), p: b.p })).sort((a, b) => a.u0 - b.u0),
    });
  });
  return out;
}

const area = (w: { x0: number; z0: number }[]) => {
  let s = 0;
  for (let i = 0; i < w.length; i++) { const a = w[i], b = w[(i + 1) % w.length]; s += a.x0 * b.z0 - b.x0 * a.z0; }
  return s / 2;
};

/**
 * A wall that comes out from behind the neighbour is two walls in one line: a short open one and the hidden rest. When the front was
 * moved past the short one, that is gone and the front meets the rest.
 */
function swallow(walls: Wall[]): Wall[] {
  const out = walls.slice();
  for (let i = 0; i < out.length && out.length > 4; i++) {
    const n = out.length, p = out[(i - 1 + n) % n], s = out[i], q = out[(i + 1) % n], ls = wallLength(s);
    if (ls > 2.2 || s.k === "street") continue;
    const sx = (s.x1 - s.x0) / ls, sz = (s.z1 - s.z0) / ls;
    const cross = (w: Wall) => ((w.x1 - w.x0) * sz - (w.z1 - w.z0) * sx) / (wallLength(w) || 1);
    const next = Math.abs(cross(q)) < 0.03, prev = Math.abs(cross(p)) < 0.03;
    if (next === prev) continue;
    const o = next ? p : q, l = next ? q : p, c = cross(o), ll = wallLength(l);
    if (Math.abs(c) < 0.4 || o.k !== "street") continue;
    // where the front's line crosses, in metres from the start of the short wall
    const fx = (o.x1 - o.x0) / wallLength(o), fz = (o.z1 - o.z0) / wallLength(o), u = ((o.x0 - s.x0) * fz - (o.z0 - s.z0) * fx) / (sx * fz - sz * fx);
    if (next ? u < ls - 0.05 || u > ls + Math.min(2.6, ll - 0.1) : u > 0.05 || u < -Math.min(2.6, ll - 0.1)) continue;
    const x = s.x0 + sx * u, z = s.z0 + sz * u;
    p.x1 = q.x0 = x; p.z1 = q.z0 = z;
    out.splice(i--, 1);
  }
  return out;
}

/** Closes the gaps between neighbouring walls: where their lines cross, or with a short extra wall. */
function join(walls: Wall[]): Wall[] {
  const n = walls.length, out: Wall[] = [];
  for (let i = 0; i < n; i++) {
    const a = walls[i], b = walls[(i + 1) % n];
    out.push(a);
    const gap = Math.hypot(b.x0 - a.x1, b.z0 - a.z1);
    if (gap < 1e-3) continue;
    const ax = a.x1 - a.x0, az = a.z1 - a.z0, bx = b.x1 - b.x0, bz = b.z1 - b.z0, la = Math.hypot(ax, az), lb = Math.hypot(bx, bz);
    const c = (ax * bz - az * bx) / (la * lb || 1);
    if (Math.abs(c) > 0.4) {
      const t = ((b.x0 - a.x0) * bz - (b.z0 - a.z0) * bx) / (ax * bz - az * bx);
      const x = a.x0 + ax * t, z = a.z0 + az * t;
      if (Math.hypot(x - a.x1, z - a.z1) < 2.6 && Math.hypot(x - b.x0, z - b.z0) < 2.6 && t > 0.1 && (x - b.x1) * bx + (z - b.z1) * bz < 0) {
        // a front that was moved out stands clear of the neighbour that hides the wall behind it: that much of the wall is seen
        const w = a.k === "street" && b.k !== "street" && b.lo > a.lo ? b : b.k === "street" && a.k !== "street" && a.lo > b.lo ? a : null;
        const px = w === b ? b.x0 : a.x1, pz = w === b ? b.z0 : a.z1, out1 = w === b ? ((px - x) * bx + (pz - z) * bz) / lb : ((x - px) * ax + (z - pz) * az) / la;
        if (w && out1 > 0.06) {
          const open = { k: "side" as const, shop: false, d: 99, ga: w === b ? a.gb : b.ga, gb: w === b ? a.gb : b.ga, gp: [], lo: Math.min(a.lo, b.lo), bays: [] };
          if (w === b) { a.x1 = x; a.z1 = z; } else { b.x0 = x; b.z0 = z; }
          out.push(w === b ? { ...open, x0: x, z0: z, x1: px, z1: pz } : { ...open, x0: px, z0: pz, x1: x, z1: z });
          continue;
        }
        a.x1 = b.x0 = x; a.z1 = b.z0 = z;
        continue;
      }
    }
    if (gap < 0.25) { a.x1 = b.x0; a.z1 = b.z0; continue; }
    out.push({ x0: a.x1, z0: a.z1, x1: b.x0, z1: b.z0, k: a.k === "street" ? b.k : a.k, shop: false, d: 99, ga: a.gb, gb: b.ga, gp: [], lo: Math.min(a.lo, b.lo), bays: [] });
  }
  return out;
}

export function outline(part: Part, wantBays: boolean): Wall[] {
  const E = edgesOf(part.ring, part.edges, part.y0), n = E.length;
  if (n < 3) return [];
  const raw = () => E.map(plain);
  if (!E.some((e) => e.k === "street")) return raw();
  // start behind a wall that can't be inside a street front
  let s = E.findIndex((e) => e.k !== "street" && e.l > 2.7);
  if (s < 0) s = E.findIndex((e, i) => { const q = E[(i + 1) % n]; return e.dx * q.dx + e.dz * q.dz < 0.4 && e.l > 2.7 && q.l > 2.7; });
  if (s < 0) return raw();
  const R = [...E.slice(s + 1), ...E.slice(0, s + 1)];
  const out: Wall[] = [];
  for (let i = 0; i < n; ) {
    const e = R[i];
    if (e.k !== "street") { out.push(plain(e)); i++; continue; }
    // what stands behind a lower part of the same house is a front of its own: drawn in one line with the open one, both would move
    const level = (q: E) => q.lo === e.lo || Math.abs(q.lo - e.lo) < 1;
    // direction of the front: the longest street edge near the start of the run
    let T = e;
    for (let j = i; j < Math.min(n, i + 7); j++) { if (R[j].k !== "street" && R[j].l > 2.6) break; if (R[j].k === "street" && level(R[j]) && R[j].l > T.l && R[j].dx * e.dx + R[j].dz * e.dz > 0.3) T = R[j]; }
    // a cut corner stays one: drawn in line with the long front after it, the two fronts would meet in a point a metre or two out over the pavement
    if (T !== e && e.l >= 0.8 && e.dx * T.dx + e.dz * T.dz < 0.86) { out.push(...front([e], wantBays)); i++; continue; }
    let end = i;
    for (let j = i; j < n; j++) {
      const q = R[j], dot = q.dx * T.dx + q.dz * T.dz;
      if (q.k === "street" && !level(q)) break;
      if (q.k === "street" && dot > 0.86) { end = j; continue; }
      if (q.l > 2.6 || dot < -0.5 || j - end > 3) break;
    }
    out.push(...front(R.slice(i, end + 1), wantBays));
    i = end + 1;
  }
  const j = join(swallow(out));
  const a = area(j), b = area(raw());
  return a > b * 0.7 && a < b * 1.35 ? j : raw();
}

/** Ground in front of a wall at u metres from its start. */
export function groundAt(w: Wall, u: number, len: number): number {
  let a = 0, ya = w.ga;
  for (let i = 0; i <= w.gp.length; i += 2) {
    const b = i < w.gp.length ? w.gp[i] : len, yb = i < w.gp.length ? w.gp[i + 1] : w.gb;
    if (u <= b || i === w.gp.length) return b - a < 1e-3 ? yb : ya + ((yb - ya) * (Math.min(Math.max(u, a), b) - a)) / (b - a);
    a = b; ya = yb;
  }
  return w.gb;
}

export const wallLength = (w: Wall) => Math.hypot(w.x1 - w.x0, w.z1 - w.z0);

/** Douglas-Peucker on a closed ring of walls, for distant buildings. */
export function simplify(walls: Wall[], tol: number): Wall[] {
  const n = walls.length;
  if (n <= 5) return walls;
  let far = 0, fd = -1;
  for (let i = 1; i < n; i++) { const d = Math.hypot(walls[i].x0 - walls[0].x0, walls[i].z0 - walls[0].z0); if (d > fd) { fd = d; far = i; } }
  const keep = new Uint8Array(n);
  keep[0] = keep[far] = 1;
  const rec = (a: number, b: number) => {
    const p = walls[a], q = walls[b % n], dx = q.x0 - p.x0, dz = q.z0 - p.z0, l = Math.hypot(dx, dz) || 1;
    let m = -1, md = tol;
    for (let i = a + 1; i < b; i++) { const d = Math.abs((walls[i].x0 - p.x0) * dz - (walls[i].z0 - p.z0) * dx) / l; if (d > md) { md = d; m = i; } }
    if (m > 0) { keep[m] = 1; rec(a, m); rec(m, b); }
  };
  rec(0, far); rec(far, n);
  // where a wall comes out from behind the neighbour, or one looks through the house there; a kilometre away nobody does
  for (let i = 0; i < n && tol < 2; i++) {
    const a = walls[i], b = walls[(i + 1) % n];
    if (Math.abs(a.lo - b.lo) < 1 || a.lo === b.lo) continue;
    const open = a.lo < b.lo ? a : b;
    if (wallLength(open) > tol * 0.4) keep[(i + 1) % n] = 1;
  }
  const ix = [...keep.keys()].filter((i) => keep[i]);
  if (ix.length < 3) return walls;
  return ix.map((i, k) => {
    const e = ix[(k + 1) % ix.length], last = walls[(e - 1 + n) % n];
    let best = walls[i], bl = -1;
    for (let j = i; j !== e; j = (j + 1) % n) { const l = wallLength(walls[j]) * (walls[j].k === "street" ? 1.5 : 1); if (l > bl) { bl = l; best = walls[j]; } }
    return { ...best, x0: walls[i].x0, z0: walls[i].z0, x1: last.x1, z1: last.z1, ga: walls[i].ga, gb: last.gb, gp: [], bays: [] };
  });
}
