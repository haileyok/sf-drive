import { type Wall, outline, simplify, wallLength } from "./outline";
import { BOARD, L, SASH, USE } from "./layers";
import { type Scheme, rnd, roofMat, scheme } from "./palette";
import { type RoofShape, domeRoof, flatRoof, offsetRing, pitchedRoof, ringOf, shapeOf } from "./roof";
import { clutter } from "./clutter";
import { buildFronts, gridWall, inShop, shutIn } from "./facade";
import { pavilion } from "./pavilion";
import { boss } from "./relief";
import { F_BACK, F_BOTTOM, F_FRONT, F_LEFT, F_RIGHT, F_TOP, Frame, type Mat, SEEN, type Sink, type WinSpec } from "./sink";
import type { Building, Lod, Part, Style } from "./types";

/** Heights of the floors, common to all walls of a building. */
export interface Levels {
  /** pavement at the main front */
  g: number;
  /** floor levels; [0] is the first floor above the base or the ground floor itself */
  floors: number[];
  fh: number;
  /** ground floor of shops, lobbies or garages: from g to floors[0] when there is a separate base */
  base: number;
}

/** Where joinery is made, if not everywhere: around x, z as far as reach; or between lo and hi along a level direction dx, dy (0), dz (facade.ts `beyond`). */
export type Eye =
  | readonly [x: number, z: number, reach: number]
  | readonly [dx: number, dy: number, dz: number, lo: number, hi: number]
  | readonly [dx: number, dy: number, dz: number, lo: number, hi: number, x: number, z: number, reach: number];

export interface Ctx {
  s: Sink;
  b: Building;
  lod: 0 | 1 | 2;
  c: Scheme;
  lv: Levels;
  r: (k: number) => number;
  /** who lives or works behind the windows */
  use: number;
  /** shops of the house so far, by the wall they are in */
  shops?: { F: Frame; u0: number; u1: number; key: number }[];
  /** next to the camera: joinery as geometry */
  fine?: boolean;
  /** x, z, distance: fronts and shops farther from there than that have none */
  eye?: Eye;
  /** how high above the pavement its windows have joinery (12 m at most: the three floors one gets near; houses.ts makes rooms behind no higher): a whole block of flats would have
   *  more than a million corners, and nobody stands close to its fifth floor */
  low: number;
  /** and how high they are more than a picture on the wall */
  high: number;
  /** a kilometre and more away: outline, roof, and one sheet of windows per wall */
  far?: boolean;
}

/** Usual storey, height of the ground floor and what the cornice takes, in metres. */
const STOREY: Record<Style, [number, number, number]> = {
  victorian: [3.55, 2.6, 0.9], edwardian: [3.2, 2.7, 0.7], marina: [3.0, 2.6, 0.5], midcentury: [2.8, 2.6, 0.35], modern_res: [3.05, 3.4, 0.4],
  apartment_old: [3.15, 3.5, 0.7], commercial_old: [3.8, 4.8, 1.0], warehouse: [4.2, 4.4, 0.6], storefront: [3.4, 4.3, 0.6], office_mid: [3.7, 5.0, 1.0],
  tower_glass: [3.9, 6.5, 2.0], tower_stone: [3.7, 6.0, 1.5], civic: [4.6, 5.0, 1.2], church: [6, 0, 0], shed: [2.8, 0, 0.1], pavilion: [3.6, 4.2, 0.4],
};

export function levels(b: Building, top: number, g: number): Levels {
  const [std, gf, cap] = STOREY[b.style] ?? STOREY.edwardian, H = top - g;
  const res = b.style === "victorian" || b.style === "edwardian" || b.style === "marina" || b.style === "midcentury";
  // houses with a shop have a higher ground floor
  const shop = res && b.parts.some((p) => p.edges?.some((e) => e.shop && e.k === "street"));
  let base = shop ? 3.55 : gf, n: number, fh: number;
  if (b.style === "church" || b.style === "shed") { base = 0.15; n = Math.max(1, Math.round((H - cap) / std)); fh = (H - cap - base) / n; }
  else if (H < base + std * 0.8 + cap * 0.5) {
    // low: a single floor, raised a little for houses
    base = res ? Math.min(1.1, Math.max(0.15, H - cap * 0.6 - 2.9)) : 0;
    n = 1; fh = Math.max(2.4, H - cap * 0.6 - base);
    // a store of one storey is all shop front under a parapet
    if (!res && H > 3 && (b.style === "storefront" || b.style === "pavilion" || b.use === "retail" || b.parts.some((p) => p.edges?.some((e) => e.shop && e.k === "street")))) { n = 0; base = H - cap * 0.6; fh = std; }
  } else {
    n = Math.max(1, Math.round((H - cap - base) / std));
    fh = (H - cap - base) / n;
    if (res && fh > std + 0.25) { const k = Math.min(0.6, (fh - std) * n * 0.6); base += k; fh = (H - cap - base) / n; }
    if (!res && fh > std + 0.3) { const k = Math.min(1.2, (fh - std) * n * 0.6); base += k; fh = (H - cap - base) / n; }
    if (fh < std - 0.25) { const k = Math.min(0.5, (std - fh) * n * 0.6); base -= k; fh = (H - cap - base) / n; }
  }
  const floors: number[] = [];
  for (let i = 0; i <= n; i++) floors.push(g + base + i * fh);
  return { g, floors, fh, base };
}

const useOf = (b: Building) =>
  b.use === "office" || b.use === "civic" || b.use === "school" || b.use === "hospital" || b.use === "industrial" ? USE.office : b.use === "parking" || /garage/i.test(b.name ?? "") ? USE.service : b.style === "church" ? USE.church : b.use === "hotel" ? USE.hotel : USE.home;

const q = (v: number, step: number) => Math.round(v / step) * step;

/** Window grid of a side or back wall, or of any wall seen from afar. */
export function gridSpec(x: Ctx, len: number, fh: number, front: boolean): { spec: WinSpec; n: number } {
  const { b, c, r } = x, st = b.style;
  let step = 2.9, w = 0.95, h = 1.6, sill = 0.8, kind: number = SASH.hung, casing = 0.09, reveal = 0.07;
  if (st === "victorian") { h = 2.0; w = 0.9; sill = 0.65; step = 2.6; }
  else if (st === "midcentury" || st === "marina") { w = 1.5; h = 1.3; sill = 0.9; kind = SASH.slider; casing = 0; reveal = 0.06; step = 3.4; }
  else if (st === "modern_res") { w = 1.7; h = 2.0; sill = 0.45; kind = SASH.casement; casing = 0; reveal = 0.1; step = 3.2; }
  else if (st === "apartment_old") { w = 1.05; h = 1.65; step = 2.7; casing = 0.06; reveal = 0.12; }
  else if (st === "commercial_old") { w = 1.5; h = 2.1; step = 2.7; casing = 0; reveal = 0.2; kind = SASH.hung; }
  else if (st === "warehouse") { w = 2.5; h = 2.3; step = 4.2; sill = 1.1; casing = 0; reveal = 0.2; kind = SASH.industrial; }
  else if (st === "storefront") { w = 1.3; h = 1.6; casing = 0; reveal = 0.12; step = 3.4; }
  else if (st === "office_mid") { step = 3.0; w = 2.3; h = 1.9; sill = 0.95; casing = 0; reveal = 0.25; kind = SASH.punched; }
  else if (st === "tower_glass") { step = 1.55; w = 1.5; h = fh - 1.0; sill = 0.85; casing = 0; reveal = 0; kind = SASH.curtain; }
  else if (st === "tower_stone") { step = 2.4; w = 1.45; h = 2.1; sill = 0.8; casing = 0; reveal = 0.25; }
  else if (st === "civic") { step = 3.6; w = 1.5; h = fh * 0.62; sill = 0.9; casing = 0.12; reveal = 0.25; }
  else if (st === "church") { step = 4; w = 1.3; h = fh * 0.55; sill = 1.6; casing = 0.12; reveal = 0.25; kind = SASH.lancet + 16; }
  if (!front && st !== "tower_glass" && st !== "office_mid" && st !== "tower_stone") step *= 1.25;
  h = Math.min(h, fh - 0.7);
  if (h < 0.5) h = 0.5;
  sill = Math.min(sill, fh - h - 0.3);
  const n = Math.max(1, Math.round(len / step)), cw = len / n;
  w = Math.min(w, cw - (kind === SASH.curtain ? 0.05 : 0.3));
  return {
    n, spec: {
      kind: kind | (front || kind === SASH.curtain || st === "office_mid" || st === "tower_stone" ? 0 : 32), use: useOf(b), cw, ch: fh, ww: q(Math.max(0.4, w), 0.025), wh: q(h, 0.025), sill: q(sill, 0.025),
      casing: x.lod === 2 && casing > 0 ? casing : casing, reveal, seed: Math.floor(r(500) * 255), trim: c.trimRgb, sash: c.sash,
    },
  };
}

/** Cell sizes must survive the trip through a byte, or the windows drift along a long wall. */
function wideGrid(x: Ctx, F: Frame, len: number, y0: number, y1: number, floor0: number, fh: number, g: { spec: WinSpec; n: number }): void {
  // each wall begins to count its windows anew
  const cw = Math.floor(g.spec.cw * 20) / 20, ch = Math.floor(fh * 40) / 40, seed = (g.spec.seed + Math.round(Math.abs(F.ox) * 13 + Math.abs(F.oz) * 29)) & 255;
  if (x.lod === 2) {
    // one sheet, its pattern pulled to the size of the wall
    const spec = { ...g.spec, cw, ch, ww: Math.min(g.spec.ww, cw - 0.05), seed };
    if (!x.far && floor0 > y0) x.s.front(F, 0, len, y0, floor0);
    x.s.window(F, spec, 0, len, x.far ? y0 : Math.max(y0, floor0), y1, 0, 0, floor0, 1, 1, (cw * g.n) / len, ch / fh);
    return;
  }
  const pad = (len - cw * g.n) / 2;
  const spec = { ...g.spec, cw, ch, ww: Math.min(g.spec.ww, cw - 0.05), seed };
  if (pad > 0.004) { x.s.front(F, 0, pad, y0, y1); x.s.front(F, len - pad, len, y0, y1); }
  // floors are drawn one by one because the rounded cell height would drift too
  const n = Math.max(1, Math.round((y1 - floor0) / fh));
  if (floor0 > y0) x.s.front(F, pad, len - pad, y0, floor0);
  if (Math.abs(ch - fh) * n < 0.06) { x.s.window(F, spec, pad, len - pad, floor0, floor0 + ch * n, 0, pad, floor0); if (floor0 + ch * n < y1) x.s.front(F, pad, len - pad, floor0 + ch * n, y1); return; }
  for (let i = 0; i < n; i++) {
    const v = floor0 + i * fh, e = i === n - 1 ? y1 : v + fh;
    x.s.window(F, { ...spec, seed: (spec.seed + i * 37) & 255 }, pad, len - pad, v, Math.min(e, v + ch), 0, pad, v);
    if (e > v + ch) x.s.front(F, pad, len - pad, v + ch, e);
  }
}

const BRICKS: number[] = [L.brickred, L.brickdark, L.brickbuff, L.brickpaint], BOARDS: number[] = [L.lap, L.drop, L.shake];
const PLATE: Mat = { layer: L.trim, r: 62, g: 58, b: 55, wear: 0.7 };

/**
 * A wall without windows towards a neighbour, seen over his roof or across a lot, as it was drawn: F, from `bottom` to `top(u)`; `lo` the neighbour's height (-Infinity: none);
 * `ends`: a street front meets it at its start, at its end; `m` the wall's skin (as the sink wrote it, with `shift` added to u and `seed`); `holes`: openings made in it
 * (u0, u1, v0, v1). For tools that dress such walls with what happened to them (engine/export/houses.ts).
 */
export interface BareWall { F: Frame; bottom: number; top: (u: number) => number; pitched: boolean; lo: number; ground: number; ends: [boolean, boolean]; m: Mat; shift: number; seed: number; b: Building; floors: number[]; holes: number[][] }
export const bare: { on: ((o: BareWall) => void) | null } = { on: null };
/** Tie-rod plates (anchors), told to houses.ts for the rust that runs down under each: the wall's frame, where the plate's middle is, its half size, the wall's skin and how its picture lies. */
export interface Anchor { F: Frame; u: number; v: number; half: number; m: Mat; shift: number; seed: number }
export const plates: { on: ((o: Anchor) => void) | null } = { on: null };
/**
 * The rear walls of houses of flats, over the yards behind them: frame, length, ground at both ends, the floor lines (f0, every fh, n storeys) and the top. For tools that
 * furnish yards (engine/export/houses.ts: back stairs and landings, fences, sheds, clothes lines).
 */
export interface RearWall { F: Frame; len: number; ga: number; gb: number; f0: number; fh: number; n: number; top: number; b: Building }
export const rears: { on: ((o: RearWall) => void) | null } = { on: null };
const YARDED: Partial<Record<Style, 1>> = { victorian: 1, edwardian: 1, marina: 1, apartment_old: 1, midcentury: 1, modern_res: 1 };

/** Floor lines up to the top of a part that is taller than the first, whose floors the levels are. */
function storeys(lv: Levels, top: number): number[] {
  const f = lv.floors.slice();
  while (lv.fh > 2 && f.length && f[f.length - 1] + lv.fh < top - 1.5) f.push(f[f.length - 1] + lv.fh);
  return f;
}

/** Posts and beams of a house of concrete, in the plane of a wall that is filled in between them. n: windows side by side, or none. */
function posts(x: Ctx, F: Frame, bottom: number, top: number, floors: number[], n: number): void {
  const { s, lod } = x, m = x.c.frame!, len = F.len, k = n ? Math.max(1, Math.round((5.4 * n) / len)) : 1, cells = n ? n : Math.max(1, Math.round(len / 5.4)), cw = len / cells;
  const slab = (u0: number, u1: number, v0: number, v1: number) => { if (lod) s.front(F, u0, u1, v0, v1, 0.014); else s.box(F, u0, u1, v0, v1, 0, 0.014, F_FRONT | F_LEFT | F_RIGHT | F_TOP | F_BOTTOM); };
  s.use(m);
  for (let i = 0; i <= cells; i += k) { const u = Math.min(len - 0.21, Math.max(0.21, i * cw)); slab(u - 0.21, u + 0.21, bottom, top); }
  if (cells % k) slab(len - 0.42, len, bottom, top);
  for (const f of floors) if (f > bottom + 0.4 && f < top - 0.3) slab(0, len, f - 0.24, f + 0.16);
}

/** What lies between the posts was laid field by field: each has a shade of its own, and some were mended with other bricks. `closed`: those with a walled-up window. */
function fields(x: Ctx, F: Frame, bottom: number, top: number, floors: number[], closed: Set<number>, key: number): void {
  const { s, r } = x, m = x.c.side, cells = Math.max(1, Math.round(F.len / 5.4)), cw = F.len / cells, rows = [bottom, ...floors.filter((f) => f > bottom + 0.4 && f < top - 0.3), top], low = floors.indexOf(rows[1]);
  for (let i = 0; i + 1 < rows.length; i++) for (let j = 0; j < cells; j++) {
    const q = r(2600 + key * 5 + i * 19 + j), t = 0.93 + 0.14 * r(2700 + key * 5 + i * 19 + j), v0 = rows[i], v1 = rows[i + 1];
    if (Math.abs(t - 1) < 0.015 || closed.has((low + i - 1) * 64 + j)) continue;
    s.use(q < 0.1 ? { ...m, r: m.r * 0.86, g: m.g * 0.9, b: m.b * 0.95 } : { ...m, r: m.r * t, g: m.g * t, b: m.b * t });
    s.front(F, j * cw + 0.1, (j + 1) * cw - 0.1, v0, q < 0.1 && v1 - v0 > 2 ? v0 + (v1 - v0) * (0.35 + 3 * q) : v1, 0.007, i ? 1 : 0.8, 1);
  }
}

/** Plates on the ends of the rods that hold the floors of a brick house to its walls, as the city wants it since the earthquakes. */
function anchors(x: Ctx, F: Frame, bottom: number, top: number, floors: number[], key: number): void {
  const { s, r } = x, sort = r(2210), n = Math.max(1, Math.round((F.len - 0.8) / (1.7 + 0.7 * r(2211)))), step = F.len / n;
  const wall: Mat = { layer: s.layer, r: s.r, g: s.g, b: s.b, wear: s.wear };
  s.use(r(2212) < 0.45 ? PLATE : { ...x.c.side, layer: L.trim, r: x.c.side.r * 0.8, g: x.c.side.g * 0.78, b: x.c.side.b * 0.75, wear: 0.7 });
  if (x.c.side.layer !== L.brickpaint) s.use(PLATE);
  for (const f of floors) {
    const v = f - 0.12;
    if (v < bottom + 0.35 || v > top - 0.3) continue;
    for (let i = 0; i < n; i++) {
      const u = (i + 0.5) * step + 0.12 * (r(2220 + key + i) - 0.5);
      if (sort < 0.4) s.box(F, u - 0.09, u + 0.09, v - 0.09, v + 0.09, 0, 0.012);
      boss(s, F, u, v, sort < 0.4 ? 0.012 : 0, sort < 0.4 ? [0.026, 0, 0.026, 0.024, 0, 0.026] : [0.125, 0, 0.12, 0.012, 0.028, 0.016, 0.026, 0.04, 0, 0.042], sort < 0.4 ? 6 : sort < 0.72 ? 4 : 10);
      plates.on?.({ F, u, v, half: sort < 0.4 ? 0.09 : sort < 0.72 ? 0.125 : 0.125, m: wall, shift: s.shift, seed: s.seed });
    }
  }
}

/**
 * Wall towards a neighbour that is seen over his roof or across a lot. Before he built there were windows in some of them: they are
 * walled up, a hand deep in the wall, with their sills and lintels. Flats have small windows in it over the neighbour's roof, for a bathroom or a stair, one above the other.
 * Returns the skin it was drawn in and the openings made.
 */
function bareWall(x: Ctx, F: Frame, bottom: number, top: number, key: number): [Mat, number[][]] {
  const { s, b, c, r, lod, lv } = x, m = weathered(x, c.side), brick = BRICKS.includes(m.layer), len = F.len, old = !b.year || b.year < 1942;
  const floors = storeys(lv, top), closed = new Set<number>(), holes: number[][] = [];
  s.use(m);
  let y = bottom, ao = 0.8;
  const flats = b.style === "apartment_old" || b.style === "edwardian" || b.style === "victorian" || b.style === "marina" || b.style === "midcentury" || (b.style === "commercial_old" && b.units > 1);
  if (flats && !lod && len > 3 && top - bottom > 2.4 && lv.fh > 2.4 && r(2260 + key) < 0.6) {
    // small windows, in one or two stacks: hung or fixed, frosted or not as the room behind wants (window.ts)
    const stacks = len > 9 && r(2261 + key) < 0.5 ? 2 : 1, ww = q(0.55 + 0.25 * r(2262 + key), 0.025), wh = q(Math.min(lv.fh - 1.6, 0.85 + 0.4 * r(2263 + key)), 0.025), sill = q(Math.min(lv.fh - wh - 0.35, 1.15 + 0.3 * r(2264 + key)), 0.025), cw = q(ww + 0.5, 0.05);
    const at = Array.from({ length: stacks }, (_, j) => q(Math.min(len - cw / 2 - 0.4, Math.max(cw / 2 + 0.4, len * (stacks === 1 ? 0.3 + 0.4 * r(2265 + key) : j ? 0.62 + 0.2 * r(2266 + key) : 0.18 + 0.2 * r(2267 + key)))), 0.05));
    const spec: WinSpec = { kind: r(2268 + key) < 0.7 ? SASH.hung : SASH.fixed, use: useOf(b), cw, ch: lv.fh, ww, wh, sill, casing: 0, reveal: 0.1, seed: Math.floor(r(2269 + key) * 255), trim: c.trimRgb, sash: c.sash };
    for (let i = 0; i + 1 < floors.length; i++) {
      const v0 = floors[i], v1 = floors[i + 1];
      if (v0 + sill < y + 0.4 || v1 > top - 0.25 || wh < 0.6) continue;
      const cells = at.filter((_, j) => r(2280 + key * 3 + i * 7 + j) < 0.85).map((u) => [u - cw / 2, u + cw / 2]);
      if (!cells.length) continue;
      s.use(m);
      if (v0 > y) s.front(F, 0, len, y, v0, 0, ao, 1);
      let u = 0;
      for (const [a, e] of cells) { s.front(F, u, a, v0, v1); u = e; }
      s.front(F, u, len, v0, v1);
      for (const [a, e] of cells) { s.window(F, { ...spec, seed: (spec.seed + i * 37) & 255 }, a, e, v0, v1, 0, a, v0); holes.push([a + (cw - ww) / 2, e - (cw - ww) / 2, v0 + sill, v0 + sill + wh]); }
      y = v1; ao = 1;
    }
  } else if (old && len > 4.5 && top - bottom > 2.6 && (brick || m.layer === L.concrete || m.layer === L.boardform || m.layer === L.stucco) && r(2230 + key) < 0.55) {
    const n = Math.max(1, Math.round(len / (c.frame ? 5.4 : 3.3))), cw = len / n, wide = 1.0 + 0.5 * r(2231), high = Math.min(1.95, lv.fh - 1.35), q = r(2232), conc: Mat = c.frame ?? { layer: L.concrete, r: 176, g: 171, b: 161, wear: 0.5 };
    const fill: Mat = !brick ? { ...m, r: m.r * 0.93, g: m.g * 0.94, b: m.b * 0.95 } : m.layer === L.brickpaint ? (q < 0.6 ? { ...m, layer: L.stucco } : m) : q < 0.45 ? { ...m, r: m.r * 0.78, g: m.g * 0.80, b: m.b * 0.84 } : q < 0.75 ? { layer: L.brickpaint, r: 158, g: 154, b: 146, wear: 0.5 } : { layer: L.stucco, r: 168, g: 160, b: 148, wear: 0.6 };
    if (high > 1) for (let i = 0; i + 1 < floors.length; i++) {
      const v0 = floors[i] + 0.85, v1 = v0 + high;
      if (v0 < y + 0.3 || v1 > top - 0.5) continue;
      const at: number[] = [];
      for (let j = 0; j < n; j++) if (r(2240 + key + j) < 0.5 && r(2300 + key * 3 + i * 17 + j) < 0.86) { at.push((j + 0.5) * cw); closed.add(i * 64 + j); }
      if (!at.length) continue;
      s.use(m);
      s.front(F, 0, len, y, v0, 0, ao, 1);
      let u = 0;
      for (const c0 of at) { s.front(F, u, c0 - wide / 2, v0, v1); u = c0 + wide / 2; }
      s.front(F, u, len, v0, v1);
      for (const c0 of at) {
        const a = c0 - wide / 2, e = c0 + wide / 2, d = lod ? 0 : 0.06;
        holes.push([a - 0.14, e + 0.14, v0 - 0.1, v1 + 0.2]);
        if (d) s.only(SEEN, () => { s.use(m); s.cross(F, a, v0, v1, -d, 0, 1, 0.6, 0.9); s.cross(F, e, v0, v1, -d, 0, -1, 0.6, 0.9); s.flat(F, a, e, -d, 0, v1, false, 0.55); });
        s.use(fill);
        s.front(F, a, e, v0, v1, -d, 0.95, 0.8);
        if (lod) continue;
        s.use(conc);
        s.box(F, a - 0.07, e + 0.07, v0 - 0.1, v0, -d, 0.035);
        if (r(2233) < 0.7) s.box(F, a - 0.14, e + 0.14, v1, v1 + 0.2, 0, 0.007);
      }
      y = v1; ao = 1;
    }
  }
  s.use(m);
  s.front(F, 0, len, y, top, 0, ao, 1);
  if (c.frame) { if (brick) fields(x, F, bottom, top, floors, closed, key); posts(x, F, bottom, top, floors, 0); }
  else if (brick && old && !lod && len > 3 && r(2234) < 0.6) anchors(x, F, bottom, top, floors, key);
  return [m, holes];
}

/** Where a street front ends, its stone, brick or plaster goes a little way round the corner, and boards end at a post. */
function turnCorner(x: Ctx, F: Frame, start: boolean, bottom: number, top: number): void {
  const { s, c, b } = x, wood = BOARDS.includes(c.body.layer) || (BOARDS.includes(c.side.layer) && c.body.layer === L.stucco), vic = b.style === "victorian" || b.style === "edwardian";
  if (c.side.layer === c.body.layer && c.side.r === c.body.r && !(wood && vic)) return;
  const d = wood ? 0.13 : c.body.layer === L.stucco ? 0.22 : 0.46, t = wood ? 0.028 : 0.012;
  if (F.len < d + 0.3 || top - bottom < 0.5) return;
  s.use(wood && vic ? c.trim : c.body);
  s.box(F, start ? 0 : F.len - d, start ? d : F.len, bottom, top, 0, t, F_FRONT | (start ? F_RIGHT : F_LEFT), 0.95);
}

/** Wall without windows, following the roof under a gable. */
function plainWall(x: Ctx, w: Wall, bottom: number, extra: number, shape: RoofShape, ends: [boolean, boolean] = [false, false]): void {
  const F = Frame.between(w.x0, w.z0, w.x1, w.z1), top = (u: number) => Math.max(bottom, shape.at(F.x(u, 0), F.z(u, 0)) + extra);
  const seen = x.lod < 2 && w.k !== "street" && !w.jog && F.len > 1.8;
  const tell = (m: Mat, holes: number[][], tp: (u: number) => number) => bare.on?.({ F, bottom, top: tp, pitched: shape.pitched, lo: w.lo, ground: Math.min(w.ga, w.gb), ends, m, shift: x.s.shift, seed: x.s.seed, b: x.b, floors: storeys(x.lv, tp(F.len / 2)), holes });
  if (!shape.pitched) {
    if (top(0) <= bottom) return;
    if (seen) { const t = top(0), [m, holes] = bareWall(x, F, bottom, t, 7 + (Math.round(Math.abs(w.x0) * 3 + Math.abs(w.z0) * 5) % 50)); tell(m, holes, () => t); } else x.s.front(F, 0, F.len, bottom, top(0), 0, 0.8, 1);
    return;
  }
  const us = [0, F.len];
  for (const f of shape.fold) { const a = f(w.x0, w.z0), b = f(w.x1, w.z1); if (a * b < 0) us.splice(1, 0, (F.len * a) / (a - b)); }
  const was: Mat = { layer: x.s.layer, r: x.s.r, g: x.s.g, b: x.s.b, wear: x.s.wear }, m = seen ? weathered(x, was) : was;
  x.s.use(m);
  for (let i = 0; i + 1 < us.length; i++) x.s.frontSlant(F, us[i], us[i + 1], bottom, top(us[i]), bottom, top(us[i + 1]));
  if (seen && top(F.len / 2) > bottom + 0.5) tell(m, [], top);
}

/** Boards of a wall towards a neighbour that nobody painted for decades: gone silver and brown, or the old paint chalky. Concrete there shows the boards it was cast in. */
function weathered(x: Ctx, m: Mat): Mat {
  const { b, r } = x, old = !b.year || b.year < 1942;
  if (BOARDS.includes(m.layer) && old && r(2250) < 0.7) {
    const q = r(2251), k = 0.9 + 0.2 * r(2252);
    const c = q < 0.35 ? [132, 122, 108] : q < 0.6 ? [112, 104, 94] : q < 0.8 ? [150, 140, 124] : [m.r * 0.9 + 22, m.g * 0.9 + 22, m.b * 0.9 + 20];
    return { layer: m.layer, r: Math.min(255, c[0] * k), g: Math.min(255, c[1] * k), b: Math.min(255, c[2] * k), wear: 0.95 };
  }
  if (m.layer === L.concrete && r(2253) < 0.6) return { ...m, layer: L.boardform };
  return m;
}

/**
 * The first metre of a wall behind the neighbour, from a corner that is not hidden. Fronts are straightened when they are drawn, so
 * the neighbour's corner can stand up to 0.8 m further back than in the data: without this one looks through the house there.
 */
function hiddenEnds(x: Ctx, part: Part, walls: Wall[], i: number, bottom: number): void {
  const w = walls[i], n = walls.length, len = wallLength(w), top = Math.min(w.lo, part.y1), d = Math.min(0.9, len);
  if (len < 0.05 || top < bottom + 1) return;
  const seen = (q: Wall) => q.lo < top - 1, a = seen(walls[(i + n - 1) % n]), b = seen(walls[(i + 1) % n]);
  if (!a && !b) return;
  const F = Frame.between(w.x0, w.z0, w.x1, w.z1);
  x.s.use(x.c.side);
  if (a && b && len < 1.8) { x.s.front(F, 0, len, bottom, top, 0, 0.8, 1); return; }
  if (a) x.s.front(F, 0, d, bottom, top, 0, 0.8, 1);
  if (b) x.s.front(F, len - d, len, bottom, top, 0, 0.8, 1);
}

/** How far the wall rises above a flat roof: at the street, and on the other sides. */
function parapets(b: Building, part: Part, r: (k: number) => number): [number, number] {
  const p = part.roof?.parapet ?? 0.5;
  switch (b.style) {
    case "victorian": return [Math.max(p, 0.65 + 0.4 * r(20)), 0.3];
    case "edwardian": case "apartment_old": return [Math.max(p, 0.55 + 0.35 * r(20)), 0.35];
    case "marina": return [Math.max(p, 0.45 + 0.3 * r(20)), 0.35];
    case "midcentury": case "shed": return [Math.min(p, 0.35), 0.2];
    default: { const v = Math.min(1.5, Math.max(p, 0.6 + 0.5 * r(20))); return [v, Math.max(0.4, v - 0.25)]; }
  }
}

/** Hangs in the air: a canopy, or a building over a street. `y0` is the base of the building for all other parts. */
const raised = (b: Building, p: Part) => p.y0 > b.base + 0.5;

/** A wall around a shut-in yard so near behind a shop front that it would stand in the picture of the shop's room: it begins above the shop, at the first floor. */
function behindShop(b: Building, w: Wall, floor: number, top: number): number {
  const near = inShop(b, (w.x0 + w.x1) / 2, (w.z0 + w.z1) / 2) || inShop(b, w.x0, w.z0) || inShop(b, w.x1, w.z1), F = Frame.between(w.x0, w.z0, w.x1, w.z1);
  return near && floor < top - 1 && shutIn(b, F, F.len / 2) ? floor : -Infinity;
}

const inRing = (r: number[], x: number, z: number): boolean => {
  let c = false;
  for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) if (r[i + 1] > z !== r[j + 1] > z && x < r[i] + ((z - r[i + 1]) / (r[j + 1] - r[i + 1])) * (r[j] - r[i])) c = !c;
  return c;
};

/** Metal of canopies: charcoal, white, green, bronze; glass ones have charcoal or green frames. */
const CANOPY = [[62, 66, 68], [214, 216, 213], [70, 88, 78], [116, 106, 90]];
const GLASSY: Mat = { layer: L.trim, r: 150, g: 168, b: 170, wear: 0.05 };
/** The three companies of the filling stations (blender/items/recipes_lots.py gas_pump, price_sign): face of the fascia and posts, and its band, white tubes behind coloured glass. */
const FUEL = [
  { face: [232, 230, 224], band: [31, 93, 140] },
  { face: [43, 46, 51], band: [217, 131, 28] },
  { face: [236, 231, 216], band: [168, 50, 42] },
];
/** Light of the band and of the ceiling under it: a box without letters (BOARD.band) that burns all night, in white (F_TONES, shader.ts); the colour is that of the glass. */
const BAND = BOARD.band * 32 + 7 * 4;
/** How deep the fascia of a filling station is: its underside is where the data have the roof begin, and where the lamps of items_courts.py hang. */
const FASCIA = 0.8;
/**
 * Roof on posts (building=roof): filling stations, bus stops, market and stage canopies. The data have 0.8 m for all, but each is a plate of 15 to 30 cm on slim posts: folded metal, or glass
 * on a frame of bars where it is small and low enough to be over a door, some tables or a stage. A filling station (`fuel`) has a box 0.8 m deep instead, its fascia in the company's colours with a
 * band round it that is lit all night, on posts as thick as a man, and a ceiling of pale panels.
 */
function canopy(x: Ctx, part: Part, walls: Wall[], ring: number[]): void {
  const { s, b, c, lod, r } = x, h = part.y0 - b.base;
  let area = 0;
  for (let i = 0, j = ring.length - 2; i < ring.length; j = i, i += 2) area += ring[j] * ring[i + 1] - ring[i] * ring[j + 1];
  area = Math.abs(area) / 2;
  const co = b.fuel === undefined ? null : FUEL[b.fuel % FUEL.length];
  const T = co ? FASCIA : Math.min(0.3, 0.15 + area / 2500), top = part.y1, y0 = top - T, glass = !co && area < 150 && h < 6 && r(23) < 0.55;
  const q = co ? co.face : CANOPY[glass ? (r(22) < 0.5 ? 0 : 2) : Math.floor(r(22) * CANOPY.length)], skin: Mat = { layer: L.trim, r: q[0], g: q[1], b: q[2], wear: co ? 0.08 : 0.15 };
  const edge = offsetRing(walls, () => 0);
  s.use(skin);
  if (lod === 2) for (const w of walls) s.front(Frame.between(w.x0, w.z0, w.x1, w.z1), 0, wallLength(w), y0, top, 0, 0.95, 1);
  // its edge a folded sheet with a drip; a glass one has a thin bar round it; the fascia of a filling station has a lip at the top
  else s.sweep(edge, true, y0, co ? [-0.03, 0, 0, 0, 0, T - 0.05, 0.025, T - 0.045, 0.025, T, -0.12, T] : glass ? [0, 0, 0, T, -0.06, T] : [-0.02, 0.025, -0.02, 0, 0, 0, 0, T - 0.04, 0.015, T - 0.035, 0.015, T, -0.1, T]);
  if (co) {
    // the band: a lit box without letters (uv beyond the sheet of names), from afar too, since that is what one knows them by
    s.use({ layer: L.names0, r: co.band[0], g: co.band[1], b: co.band[2], wear: 0 });
    s.mark = BAND;
    for (const w of walls) { const len = wallLength(w); if (len > 0.3) s.decal(Frame.between(w.x0, w.z0, w.x1, w.z1), 0, len, y0 + 0.2, y0 + 0.5, 0.012, 1.2, 1.2, 1.8, 1.8); }
    s.mark = -1;
  }
  flatRoof(s, offsetRing(walls, () => -0.02), part.holes, top - 0.015, glass ? GLASSY : { ...c.roof, layer: L.corr }, true);
  // the ceiling of a filling station: pale panels that its lamps light all night, so it glows a little itself (BOARD.band with 1 in the hour bits)
  if (co) { s.mark = BAND + 1; flatRoof(s, offsetRing(walls, () => -0.03), part.holes, y0 + 0.004, { layer: L.names0, r: 206, g: 207, b: 203, wear: 0 }, false); s.mark = -1; }
  else flatRoof(s, offsetRing(walls, () => -0.02), part.holes, y0 + 0.02, glass ? GLASSY : { ...skin, r: Math.min(255, q[0] + 18), g: Math.min(255, q[1] + 18), b: Math.min(255, q[2] + 18) }, false);
  if (lod === 2) return;
  // posts on a grid along the longest side, set in from the edge
  const l = walls.reduce((a, w) => (wallLength(w) > wallLength(a) ? w : a)), F = Frame.between(l.x0, l.z0, l.x1, l.z1);
  let u0 = Infinity, u1 = -Infinity, d1 = -Infinity;
  for (let i = 0; i < ring.length; i += 2) {
    const px = ring[i] - F.ox, pz = ring[i + 1] - F.oz, u = px * F.tx + pz * F.tz, d = -(px * F.nx + pz * F.nz);
    u0 = Math.min(u0, u); u1 = Math.max(u1, u); d1 = Math.max(d1, d);
  }
  const lu = u1 - u0, small = Math.min(lu, d1) < 7, e = Math.min(1.8, lu * 0.18, d1 * 0.22), nu = Math.max(1, Math.round((lu - 2 * e) / 8)), nd = small && d1 < 7 ? 0 : Math.max(1, Math.round((d1 - 2 * e) / 8));
  // under glass, bars across it every metre and a bit
  if (glass && lod === 0) for (let k = 1, n = Math.round(lu / 1.25); k < n; k++) { const u = u0 + (lu * k) / n; s.box(new Frame(F.x(u, 0), F.z(u, 0), -F.nx, -F.nz, 1), 0.04, d1 - 0.04, y0 - 0.06, y0 + 0.02, -0.025, 0.025, F_FRONT | F_BACK | F_BOTTOM, 0.9); }
  const m = co ? 0.19 : h > 6 ? 0.11 : h > 3.4 ? 0.075 : 0.05, foot: Mat = { layer: L.concrete, r: 172, g: 170, b: 163, wear: 0.45 };
  if (co) s.use(skin);
  const posts: number[] = [], post = (X: number, Z: number) => {
    if (!inRing(ring, X, Z) || part.holes?.some((o) => inRing(o, X, Z))) return;
    posts.push(X, Z);
    const P = new Frame(X, Z, F.tx, F.tz, 1);
    s.box(P, -m, m, b.base - 0.6, y0 + 0.01, -m, m, F_FRONT | F_LEFT | F_RIGHT | F_BACK, 0.9);
    // at a filling station a concrete foot against the bumpers
    if (co) { s.use(foot); s.box(P, -m - 0.07, m + 0.07, b.base - 0.6, b.base + 0.9, -m - 0.07, m + 0.07, F_FRONT | F_LEFT | F_RIGHT | F_BACK | F_TOP, 0.8); s.use(skin); }
  };
  for (let i = 0; i <= nu; i++) for (let j = 0; j <= nd; j++) { const u = u0 + e + ((lu - 2 * e) * i) / nu, d = nd ? e + ((d1 - 2 * e) * j) / nd : d1 / 2; post(F.x(u, -d), F.z(u, -d)); }
  // one of angular shape would hang in the air where the grid misses it
  const inner = offsetRing(simplify(walls, 1.2), () => -0.7);
  for (let i = 0; i < inner.length; i += 2) { const X = inner[i], Z = inner[i + 1]; let near = Infinity; for (let j = 0; j < posts.length; j += 2) near = Math.min(near, Math.hypot(posts[j] - X, posts[j + 1] - Z)); if (near > 4) post(X, Z); }
}

function buildPart(x: Ctx, part: Part): void {
  const { s, b, c, lod, lv, r } = x;
  const res = b.style === "victorian" || b.style === "edwardian" || b.style === "marina" || b.style === "midcentury" || b.style === "modern_res" || b.style === "apartment_old";
  let walls = outline(part, lod < 2 && res);
  if (walls.length < 3) return;
  if (b.style === "pavilion") { pavilion(x, part, walls); return; }
  if (lod === 2) walls = simplify(walls, x.far ? 2.2 : 0.8);
  const ring = ringOf(walls), shape = shapeOf(part, ring), up = raised(b, part);
  if (up && b.parts.every((p) => raised(b, p))) { canopy(x, part, walls, ring); return; }
  const [pf, ps] = shape.pitched ? [0, 0] : parapets(b, part, r);
  const done = lod < 2 ? buildFronts(x, part, walls, shape, STOREY[b.style]?.[2] ?? 0.7, pf) : null;
  const tower = b.style === "tower_glass" || b.style === "tower_stone" || b.style === "office_mid" || b.style === "civic";
  for (const [i, w] of walls.entries()) {
    if (lod < 2 && Number.isFinite(w.lo)) hiddenEnds(x, part, walls, i, up ? part.y0 : Math.min(part.y0, w.ga, w.gb) - 0.5);
    if (done?.has(w)) continue;
    const len = wallLength(w);
    if (len < 0.05 || w.lo >= part.y1) continue;
    const ground = Math.min(w.ga, w.gb), bottom = Math.max(w.lo, up ? part.y0 : Math.min(part.y0, ground) - 0.5, !x.far && !up ? behindShop(b, w, lv.floors[0], part.y1) : -Infinity);
    const over = w.k === "street" ? pf : ps, top = part.y1 + over;
    // a short wall between two street fronts is part of the front (a step or a cut corner), not a party wall laid bare: boards of concrete between two strips of brick
    const between = w.k !== "party" && len < 2.5 && walls[(i + walls.length - 1) % walls.length].k === "street" && walls[(i + 1) % walls.length].k === "street";
    const F = Frame.between(w.x0, w.z0, w.x1, w.z1), skin = w.k === "street" || w.jog || between || (tower && lod < 2) ? c.body : c.side;
    if (lod < 2 && w.k !== "street" && !w.jog && !tower && b.style !== "church") {
      const front = (q: Wall) => q.k === "street" && q.lo < top - 1, end = shape.pitched ? part.y1 - 0.1 : top;
      if (front(walls[(i + walls.length - 1) % walls.length])) turnCorner(x, F, true, bottom, end);
      if (front(walls[(i + 1) % walls.length])) turnCorner(x, F, false, bottom, end);
    }
    s.use(skin);
    if (!shape.pitched && lod < 2 && over > 0.05) {
      s.box(F, -0.02, len + 0.02, part.y1 - 0.05, top, -0.2, 0, F_BACK, 0.9);
      s.only(SEEN, () => s.flat(F, -0.02, len + 0.02, -0.2, 0, top, true, 0.9));
    }
    if (w.k === "party" || len < 1.8 || b.style === "shed" || b.style === "church") { plainWall(x, w, bottom, over, shape, [walls[(i + walls.length - 1) % walls.length].k === "street", walls[(i + 1) % walls.length].k === "street"]); continue; }
    if (tower && lod < 2 && !shape.pitched && len > 3) {
      const cap = STOREY[b.style][2], n = Math.max(0, Math.round((part.y1 - cap - lv.floors[0]) / lv.fh)), fl: number[] = [];
      for (let i = 0; i <= n; i++) fl.push(i === n && n ? part.y1 - cap : lv.floors[0] + i * lv.fh);
      gridWall(x, { s, c, hi: lod === 0, fine: x.fine, low: ground + x.low, high: ground + x.high, seed: b.seed, use: x.use, signs: b.signs }, F, fl, n, top, bottom, false, 7 + Math.round(w.x0));
      continue;
    }
    let f0 = lv.floors[0];
    while (f0 < Math.max(bottom, ground - 0.5)) f0 += lv.fh;
    while (f0 - lv.fh > ground + 0.9 && f0 - lv.fh > bottom) f0 -= lv.fh;
    const n = Math.round((part.y1 - f0) / lv.fh);
    if (n < 1) { plainWall(x, w, bottom, over, shape); continue; }
    const end = Math.min(part.y1, f0 + n * lv.fh);
    if (x.far && !shape.pitched) { wideGrid(x, F, len, bottom, top, f0, (end - f0) / n, gridSpec(x, len, (end - f0) / n, w.k === "street")); continue; }
    const grid = gridSpec(x, len, (end - f0) / n, w.k === "street");
    wideGrid(x, F, len, bottom, end, f0, (end - f0) / n, grid);
    if (lod < 2 && w.k === "rear" && YARDED[b.style] && !up) rears.on?.({ F, len, ga: w.ga, gb: w.gb, f0, fh: (end - f0) / n, n, top: part.y1, b });
    if (lod < 2 && w.k !== "street" && !w.jog && len > 3) {
      const lines = Array.from({ length: n + 1 }, (_, j) => f0 + (j * (end - f0)) / n);
      if (c.frame) posts(x, F, bottom, shape.pitched ? end : top, lines, grid.n);
      else if (!lod && BRICKS.includes(c.side.layer) && (!b.year || b.year < 1942) && r(2234) < 0.6) anchors(x, F, bottom, top, lines, 3 + i);
      s.use(skin);
    }
    if (shape.pitched) plainWall(x, w, end, 0, shape); else s.front(F, 0, len, end, top);
  }
  // courtyards
  part.holes?.forEach((h, hi) => {
    const m = h.length / 2;
    let a = 0;
    for (let i = 0; i < m; i++) { const j = (i + 1) % m; a += h[i * 2] * h[j * 2 + 1] - h[j * 2] * h[i * 2 + 1]; }
    // seen from the yard the wall runs the other way round
    for (let i = 0; i < m; i++) {
      const p = a > 0 ? (m - i) % m : i, e = a > 0 ? m - 1 - i : (i + 1) % m, F = Frame.between(h[p * 2], h[p * 2 + 1], h[e * 2], h[e * 2 + 1]);
      if (F.len < 0.05) continue;
      const lo = part.holeEdges?.[hi]?.[a > 0 ? e : p]?.lo ?? -Infinity, bottom = Math.max(lo, part.y0 - 0.5), n = Math.round((part.y1 - lv.floors[0]) / lv.fh);
      if (bottom >= part.y1) continue;
      s.use(c.side);
      if (F.len > 2.2 && n > 0 && bottom < lv.floors[0] + 0.1) { const end = Math.min(part.y1, lv.floors[0] + n * lv.fh); wideGrid(x, F, F.len, bottom, end, lv.floors[0], (end - lv.floors[0]) / n, gridSpec(x, F.len, (end - lv.floors[0]) / n, false)); s.front(F, 0, F.len, end, part.y1 + ps); }
      else s.front(F, 0, F.len, bottom, part.y1 + ps, 0, 0.6, 1);
    }
  });
  if (shape.pitched) pitchedRoof(s, lod === 2 ? ring : offsetRing(walls, (w) => (w.k === "party" ? 0 : w.k === "street" ? 0.42 : 0.3)), shape, roofMat(b, true), c.trim, 0.16, lod === 0, !x.far);
  else {
    flatRoof(s, ring, part.holes, part.y1, c.roof);
    if (up) flatRoof(s, ring, part.holes, part.y0, c.body, false);
    if (part.roof?.type === "dome" && part.roof.ridge! > part.y1 + 0.5) domeRoof(s, ring, part.y1, part.roof.ridge!, roofMat(b, true));
    else if (lod < 2 && !part.holes?.length) {
      let a = 0;
      for (let i = 0; i < ring.length; i += 2) { const j = (i + 2) % ring.length; a += ring[i] * ring[j + 1] - ring[j] * ring[i + 1]; }
      clutter(x, ring, part.y1, Math.abs(a) / 2);
    }
  }
}

/** `less`: how many times lower the storeys end that have relief, for those that would be too large otherwise. */
export function buildBuilding(s: Sink, b: Building, level: Lod, fine = false, less = 1, eye?: Eye): void {
  const lod = level === 3 ? 2 : level;
  const r = (k: number) => rnd(b.seed, k);
  s.seed = Math.floor(r(0) * 255);
  s.shift = r(11) * 40;
  // pavement at the main front
  let g = b.base, best = -1, top = -Infinity;
  for (const p of b.parts) {
    top = Math.max(top, p.y1);
    const n = p.ring.length / 2;
    p.edges?.forEach((e, i) => {
      if (e.k !== "street" || e.w === undefined) return;
      const j = (i + 1) % n, l = Math.hypot(p.ring[j * 2] - p.ring[i * 2], p.ring[j * 2 + 1] - p.ring[i * 2 + 1]) / (1 + (e.d ?? 20) / 12);
      if (l > best) { best = l; g = e.w; }
    });
  }
  s.ground = g;
  let front = 0;
  for (const p of b.parts) p.edges?.forEach((e, i) => { const j = ((i + 1) % (p.ring.length / 2)) * 2; if (e.k === "street" && (e.lo ?? 0) < g + 9) front += Math.hypot(p.ring[j] - p.ring[i * 2], p.ring[j + 1] - p.ring[i * 2 + 1]); });
  const x: Ctx = { s, b, lod, c: scheme(b), lv: levels(b, b.parts[0]?.y1 ?? top, g), r, use: useOf(b), fine, eye, low: Math.max(4.6, Math.min(12, 800 / front)) / less, high: Math.max(20, Math.min(45, 6000 / front)) / less, far: level === 3 };
  for (const p of b.parts) buildPart(x, p);
}
