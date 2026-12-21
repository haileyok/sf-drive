/*
 * Half of a house looks away from whoever looks at it, and what looks away costs the graphics card its corners for nothing. So the triangles of each unit (a block of neighbours, a far
 * tile, a house near the camera or a part of a large one) are sorted by where they face, and houses.ts leaves out those that nobody can see from about here.
 *
 * In this order, so that what is seen at once is few pieces: walls once around, undersides from low to high, slopes once around, what is always drawn, and tops from low to high. From below
 * one sees the high undersides, from above the low tops, so both join what is always drawn; and the walls of the next unit follow, so that one piece often goes on from unit to unit.
 * The walls begin with the direction in which most of the unit's walls look, whatever way the street runs: groups with even numbers are narrow and hold the walls that look exactly
 * along the street or across it, or halfway between; those with odd numbers hold all between them.
 *
 * A triangle faces where its corners say, as the graphics card has them (pack.ts); the maps of the sun know them less exactly, and what looks elsewhere there is always drawn.
 * What stands in a shop goes with the front of the shop: only who stands before that sees it (furniture.ts).
 */

import { FURNITURE } from "./layers";

const TOPS = 4, RING = 16, UNDER = 4, SLOPES = 8;
const WALLS = 0, DOWNS = WALLS + RING, SLOPE = DOWNS + UNDER, ALWAYS = SLOPE + SLOPES, HIGH = ALWAYS + 1;
/** How many groups there are. */
export const GROUPS = HIGH + TOPS;
/** Numbers per unit: middle of its box and its axes (x, z, cos, sin), half its length and width, its foot and its head, its lowest slope, the lowest point of each group of tops, the highest of each group of undersides, and the heading of its axes. */
export const UNIT = 18;
/** Pairs of numbers that `facing` answers with, at the most. */
export const PAIRS = 6;

/** Half the width of a narrow group, in eighths of a turn. */
const NARROW = 3 / 45, EIGHTH = Math.PI / 4;
/** How steep a wall may lean, and a top be, to count as one (sine). */
const LEAN = 0.02, FLAT = 0.004;
/** How far off the maps of the sun may see a triangle, and still know it by its group (cosine of 4 degrees); and with the 3 degrees that the sun may move until it is asked again (sine of both). */
const SURE = 0.99756, WANDER = 0.122;
/** How far the sun may move until everything is asked again (cosine of 3 degrees, a little less). */
export const NOON = 0.99866;
/** What a triangle is before the unit's axes are known. */
const TOP = 0, WALL = 1, ANY = 2, DOWN = 3, UP = 4, GOODS = 5;
/** So far behind its front one still sees what stands in a shop, from the recess of its door (furniture.ts), and a little more. */
const RECESS = 1.7;
/** Large houses near the camera are cut up into parts about this long and wide, of so many triangles at least. */
const CELL = 16, FEW = 1500;

/** Triangles from place `from` to `to` of an index list; v0, v1: their corners are these vertices, if that is known. */
export interface Part { pos: Float32Array; idx: Uint32Array; from: number; to: number; v0?: number; v1?: number }
/** What the triangles of a list are for (sink.ts), what they are, and where they look (radians from east to north). */
export interface Kinds { sort: Uint8Array; kind: Uint8Array; way: Float32Array }

/** The first step: what each triangle is. `sun`: are they for its maps, too? `dat` says with FURNITURE which vertices the shader puts elsewhere, and `uv` which way their front looks. */
export function kinds({ pos, idx, from, to }: Part, K: Kinds, sun: boolean, dat: Uint8Array, uv: Float32Array): void {
  const { kind, way } = K, O = 4194304.5;
  // some browsers never compile this: few steps rather than short ones. Neighbours often look the same way
  let lx = 9, lz = 9, last = 0;
  for (let k = from, t = from / 3; k < to; k += 3, t++) {
    const i = idx[k], a = i * 3, b = idx[k + 1] * 3, c = idx[k + 2] * 3;
    if (dat[i * 4] === FURNITURE) { kind[t] = GOODS; way[t] = (Math.floor(uv[i * 2 + 1] / 16) / 4096) * 2 * Math.PI - Math.PI / 2; continue; }
    const ax = (pos[a] * 4096 + O) | 0, ay = ((pos[a + 1] * 2048 + O) | 0) * 2, az = (pos[a + 2] * 4096 + O) | 0, bx = (pos[b] * 4096 + O) | 0, by = ((pos[b + 1] * 2048 + O) | 0) * 2, bz = (pos[b + 2] * 4096 + O) | 0, cx = (pos[c] * 4096 + O) | 0, cy = ((pos[c + 1] * 2048 + O) | 0) * 2, cz = (pos[c + 2] * 4096 + O) | 0;
    const ux = bx - ax, uy = by - ay, uz = bz - az, vx = cx - ax, vy = cy - ay, vz = cz - az;
    // Babylon's front face here is the one that runs clockwise
    let x = uz * vy - uy * vz, y = ux * vz - uz * vx, z = uy * vx - ux * vy, l = x * x + y * y + z * z;
    if (l < 1) { kind[t] = ANY; way[t] = 0; continue; }
    // whatever is thin may look elsewhere for the maps of the sun, which know places to 2 mm: l is twice the area, squared, so this asks for the height over the longest side
    if (sun && l < 90000 * Math.max(ux * ux + uy * uy + uz * uz, vx * vx + vy * vy + vz * vz, (ux - vx) * (ux - vx) + (uy - vy) * (uy - vy) + (uz - vz) * (uz - vz))) {
      const px = (bx & -8) - (ax & -8), py = (by & -4) - (ay & -4), pz = (bz & -8) - (az & -8), qx = (cx & -8) - (ax & -8), qy = (cy & -4) - (ay & -4), qz = (cz & -8) - (az & -8), X = pz * qy - py * qz, Y = px * qz - pz * qx, Z = py * qx - px * qy, L = X * X + Y * Y + Z * Z;
      if (L > 0 && X * x + Y * y + Z * z < SURE * Math.sqrt(L * l)) { kind[t] = ANY; way[t] = 0; continue; }
    }
    l = 1 / Math.sqrt(l); x *= l; y *= l; z *= l;
    if (y > LEAN) {
      if (x * x + z * z < FLAT * FLAT) { kind[t] = TOP; continue; }
      kind[t] = UP;
    } else if (y < -LEAN) { kind[t] = x * x + z * z < FLAT * FLAT ? DOWN : ANY; continue; } else kind[t] = WALL;
    const dx = x - lx, dz = z - lz;
    if (dx * dx + dz * dz > 1e-10) { last = Math.atan2(z, x); lx = x; lz = z; }
    way[t] = last;
  }
}

/** Where most walls look, whatever side: radians, less than a quarter turn. */
function heading(parts: readonly Part[], K: readonly Kinds[]): number {
  const many = new Float64Array(45), quarter = Math.PI / 2, per = 45 / quarter;
  for (let p = 0; p < parts.length; p++) {
    const { kind, way } = K[p];
    for (let t = parts[p].from / 3, e = parts[p].to / 3; t < e; t++) if (kind[t] === WALL) many[((way[t] + 2 * Math.PI) * per) % 45 | 0]++;
  }
  let best = 0, most = -1;
  for (let i = 0; i < 45; i++) { const n = many[i] + 0.7 * (many[(i + 1) % 45] + many[(i + 44) % 45]); if (n > most) { most = n; best = i; } }
  let sum = 0, n = 0;
  for (let i = -1; i < 2; i++) { const m = many[(best + i + 45) % 45]; sum += m * (best + i + 0.5); n += m; }
  return ((n ? sum / n : best) / 45) * quarter;
}

/** For a large house near the camera: in which part of it each triangle lies, mesh by mesh, and how many parts there are; null when it stays whole. */
export function split(parts: readonly Part[], K: readonly Kinds[]): { cell: Uint8Array[]; n: number; turn: number } | null {
  const all = parts.reduce((a, p) => a + (p.to - p.from) / 3, 0);
  if (all < 2 * FEW) return null;
  const turn = heading(parts, K), c = Math.cos(turn), s = Math.sin(turn);
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
  for (const { pos, v1: end = 0 } of parts) for (let q = 0, e = end * 3; q < e; q += 3) { const u = pos[q] * c + pos[q + 2] * s, v = pos[q + 2] * c - pos[q] * s; if (u < u0) u0 = u; if (u > u1) u1 = u; if (v < v0) v0 = v; if (v > v1) v1 = v; }
  let nu = Math.max(1, Math.round((u1 - u0) / CELL)), nv = Math.max(1, Math.round((v1 - v0) / CELL));
  while (nu * nv > Math.min(200, all / FEW)) if ((u1 - u0) / nu < (v1 - v0) / nv) nu--; else nv--;
  if (nu * nv < 2) return null;
  const fu = nu / (u1 - u0 + 1e-3), fv = nv / (v1 - v0 + 1e-3);
  return {
    n: nu * nv, turn,
    cell: parts.map(({ pos, idx, from, to }) => {
      const cell = new Uint8Array((to - from) / 3);
      for (let k = from, t = 0; k < to; k += 3, t++) {
        const a = idx[k] * 3, b = idx[k + 1] * 3, d = idx[k + 2] * 3, x = (pos[a] + pos[b] + pos[d]) / 3, z = (pos[a + 2] + pos[b + 2] + pos[d + 2]) / 3;
        cell[t] = (((x * c + z * s - u0) * fu) | 0) * nv + (((z * c - x * s - v0) * fv) | 0);
      }
      return cell;
    }),
  };
}

/** The second step: the unit that these triangles make, as numbers from place `o` of `U` on, and in `kind` the group of each. `turn`: which way its axes lie. */
export function unit(parts: readonly Part[], K: readonly Kinds[], U: Float32Array, o: number, ax: number, az: number, turn = heading(parts, K)): void {
  const c = Math.cos(turn), s = Math.sin(turn);
  let goods = 0;
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity, y0 = Infinity, y1 = -Infinity, slope = 1e9, t0 = Infinity, t1 = -Infinity, d0 = Infinity, d1 = -Infinity;
  for (let p = 0; p < parts.length; p++) {
    const { pos, idx, from, to, v0: first, v1: last } = parts[p], { kind } = K[p], known = first !== undefined && last !== undefined;
    for (let k = known ? first * 3 : from, e = known ? last * 3 : to; k < e; k += known ? 3 : 1) {
      const q = known ? k : idx[k] * 3, x = pos[q], y = pos[q + 1], z = pos[q + 2], u = x * c + z * s, v = z * c - x * s;
      if (u < u0) u0 = u; if (u > u1) u1 = u; if (v < v0) v0 = v; if (v > v1) v1 = v; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    for (let k = from, t = from / 3; k < to; k += 3, t++) {
      const what = kind[t];
      if (what === WALL || what === ANY) continue;
      if (what === GOODS) { goods = RECESS; continue; }
      for (let i = 0; i < 3; i++) {
        const y = pos[idx[k + i] * 3 + 1];
        if (what === TOP) { if (y < t0) t0 = y; if (y > t1) t1 = y; } else if (what === DOWN) { if (y < d0) d0 = y; if (y > d1) d1 = y; } else if (y < slope) slope = y;
      }
    }
  }
  const u = (u0 + u1) / 2, v = (v0 + v1) / 2, tops = (t1 - t0) / TOPS + 1e-3, downs = (d1 - d0) / UNDER + 1e-3;
  for (let i = 0; i < TOPS; i++) { U[o + 9 + i] = 1e9; U[o + 13 + i] = -1e9; }
  for (let p = 0; p < parts.length; p++) {
    const { pos, idx, from, to } = parts[p], { kind, way } = K[p];
    for (let k = from, t = from / 3; k < to; k += 3, t++) {
      const what = kind[t];
      if (what === ANY) kind[t] = ALWAYS;
      else if (what === TOP || what === DOWN) {
        const a = pos[idx[k] * 3 + 1], b = pos[idx[k + 1] * 3 + 1], d = pos[idx[k + 2] * 3 + 1];
        if (what === TOP) { const y = Math.min(a, b, d), i = Math.floor((y - t0) / tops); kind[t] = HIGH + i; if (y < U[o + 9 + i]) U[o + 9 + i] = y; }
        else { const y = Math.max(a, b, d), i = Math.floor((y - d0) / downs); kind[t] = DOWNS + i; if (y > U[o + 13 + i]) U[o + 13 + i] = y; }
      } else {
        const w = (way[t] - turn) / EIGHTH + 16;
        if (what === UP) { kind[t] = SLOPE + (((w + 0.5) | 0) % SLOPES); continue; }
        const j = (w + NARROW) | 0;
        kind[t] = WALLS + ((j * 2 + (w + NARROW - j < 2 * NARROW ? 0 : 1)) % RING);
      }
    }
  }
  if (!(u1 >= u0)) { U.fill(0, o, o + UNIT); return; }
  U[o] = u * c - v * s + ax; U[o + 1] = u * s + v * c + az; U[o + 2] = c; U[o + 3] = s; U[o + 4] = (u1 - u0) / 2 + 1e-3 + goods; U[o + 5] = (v1 - v0) / 2 + 1e-3 + goods; U[o + 6] = y0; U[o + 7] = y1; U[o + 8] = slope; U[o + 17] = turn;
}

/** Writes the groups that look into the half turn between L and H and what is beyond both ends, as pairs [first, last + 1); `whole`: all of them. */
let R: Uint8Array = new Uint8Array(0), n = 0, first = 0;
function put(a: number, b: number): void {
  if (b <= a) return;
  if (n > first && R[n - 1] === a) R[n - 1] = b;
  else { R[n++] = a; R[n++] = b; }
}
function walls(L: number, H: number): void {
  let a = L / EIGHTH + NARROW, j = Math.floor(a);
  const low = j * 2 + (a - j < 2 * NARROW ? 0 : 1);
  a = H / EIGHTH + NARROW; j = Math.floor(a);
  const m = j * 2 + (a - j < 2 * NARROW ? 0 : 1) - low + 1, first = ((low % RING) + RING) % RING;
  if (m >= RING) { put(WALLS, DOWNS); return; }
  if (first + m > RING) { put(WALLS, WALLS + first + m - RING); put(WALLS + first, DOWNS); } else put(WALLS + first, WALLS + first + m);
}
function slopes(L: number, H: number): void {
  const low = Math.floor(L / EIGHTH + 0.5), m = Math.floor(H / EIGHTH + 0.5) - low + 1, first = ((low % SLOPES) + SLOPES) % SLOPES;
  if (m >= SLOPES) { put(SLOPE, ALWAYS); return; }
  if (first + m > SLOPES) { put(SLOPE, SLOPE + first + m - SLOPES); put(SLOPE + first, ALWAYS); } else put(SLOPE + first, SLOPE + first + m);
}

/**
 * Which groups of the unit at place `o` of `U` an eye at x, y, z may see, and wherever it may be up to `slack` metres farther: pairs [first group, last + 1) in `into` from place `at` on.
 * Returns how many numbers these are.
 */
export function facing(U: Float32Array, o: number, x: number, y: number, z: number, slack: number, into: Uint8Array, at: number): number {
  const dx = x - U[o], dz = z - U[o + 1], c = U[o + 2], s = U[o + 3], u = dx * c + dz * s, v = dz * c - dx * s, foot = y - U[o + 6], head = U[o + 7] - y;
  // walls lean a little, tops slope a little
  const off = slack + LEAN * ((foot > head ? foot : head) + slack), far = (u < 0 ? -u : u) + (v < 0 ? -v : v) + U[o + 4] + U[o + 5], up = slack + FLAT * 1.1 * far, hu = U[o + 4] + off, hv = U[o + 5] + off;
  R = into; n = first = at;
  // from the corners of the box to the eye: x0..x1, z0..z1. The two that lie farthest to the right and to the left bound what can be seen
  const x0 = u - hu, x1 = u + hu, z0 = v - hv, z1 = v + hv, all = x0 <= 0 && x1 >= 0 && z0 <= 0 && z1 >= 0;
  let L = 0, H = 0;
  if (all) put(WALLS, DOWNS);
  else {
    if (x0 > 0) { L = Math.atan2(z0, z0 >= 0 ? x1 : x0); H = Math.atan2(z1, z1 >= 0 ? x0 : x1); }
    else if (x1 < 0) { L = Math.atan2(z1, z1 <= 0 ? x0 : x1); H = Math.atan2(z0, z0 <= 0 ? x1 : x0); }
    else if (z0 > 0) { L = Math.atan2(z0, x1); H = Math.atan2(z0, x0); }
    else { L = Math.atan2(z1, x0); H = Math.atan2(z1, x1); }
    if (H < L) H += 2 * Math.PI;
    L -= Math.PI / 2; H += Math.PI / 2;
    walls(L, H);
  }
  let i = 0;
  while (i < UNDER && U[o + 13 + i] < y - up) i++;
  put(DOWNS + i, SLOPE);
  // a slope that lies higher than the eye is seen only from where it looks to; from above, from anywhere
  if (U[o + 8] < 1e8) { if (all || U[o + 8] < y + slack) put(SLOPE, ALWAYS); else slopes(L, H); }
  i = TOPS;
  while (i > 0 && U[o + 8 + i] > y + up) i--;
  put(ALWAYS, HIGH + i);
  return n - at;
}

/** The same for the sun, and wherever it may be until it is asked again (NOON). `way`: where it stands (radians from east to north), `high`: tangent of its height. What slopes upwards may always be lit. */
export function lit(U: Float32Array, o: number, way: number, high: number, into: Uint8Array, at: number): number {
  R = into; n = first = at;
  const lean = WANDER * Math.sqrt(1 + high * high) + LEAN * high, wide = Math.PI / 2 + (lean < 1 ? Math.asin(lean) : Math.PI / 2);
  walls(way - wide - U[o + 17], way + wide - U[o + 17]);
  if (high <= 0.14) put(DOWNS, SLOPE);
  put(U[o + 8] < 1e8 ? SLOPE : ALWAYS, GROUPS);
  return n - at;
}
