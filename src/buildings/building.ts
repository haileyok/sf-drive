import { type Wall, outline, simplify, wallLength } from "./outline";
import { SASH, USE } from "./layers";
import { type Scheme, rnd, roofMat, scheme } from "./palette";
import { type RoofShape, domeRoof, flatRoof, offsetRing, pitchedRoof, ringOf, shapeOf } from "./roof";
import { clutter } from "./clutter";
import { buildFronts, gridWall, inShop, shutIn } from "./facade";
import { F_BACK, F_FRONT, F_LEFT, F_RIGHT, Frame, SEEN, type Sink, type WinSpec } from "./sink";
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
  /** how high above the pavement its windows have joinery: a whole block of flats would have more than a million corners, and nobody stands close to its fifth floor */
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
  tower_glass: [3.9, 6.5, 2.0], tower_stone: [3.7, 6.0, 1.5], civic: [4.6, 5.0, 1.2], church: [6, 0, 0], shed: [2.8, 0, 0.1],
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
    if (!res && H > 3 && (b.style === "storefront" || b.use === "retail" || b.parts.some((p) => p.edges?.some((e) => e.shop && e.k === "street")))) { n = 0; base = H - cap * 0.6; fh = std; }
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

/** Wall without windows, following the roof under a gable. */
function plainWall(x: Ctx, w: Wall, bottom: number, extra: number, shape: RoofShape): void {
  const F = Frame.between(w.x0, w.z0, w.x1, w.z1), top = (u: number) => Math.max(bottom, shape.at(F.x(u, 0), F.z(u, 0)) + extra);
  if (!shape.pitched) { if (top(0) > bottom) x.s.front(F, 0, F.len, bottom, top(0), 0, 0.8, 1); return; }
  const us = [0, F.len];
  for (const f of shape.fold) { const a = f(w.x0, w.z0), b = f(w.x1, w.z1); if (a * b < 0) us.splice(1, 0, (F.len * a) / (a - b)); }
  for (let i = 0; i + 1 < us.length; i++) x.s.frontSlant(F, us[i], us[i + 1], bottom, top(us[i]), bottom, top(us[i + 1]));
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
  x.s.use(x.c.body);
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

/** Roof on posts: filling stations, bus stops, market halls. */
function canopy(x: Ctx, part: Part, walls: Wall[], ring: number[]): void {
  const { s, b, c, lod, r } = x, h = part.y0 - b.base;
  s.use(c.trim);
  for (const w of walls) if (w.lo < part.y1) s.front(Frame.between(w.x0, w.z0, w.x1, w.z1), 0, wallLength(w), Math.max(part.y0, w.lo), part.y1, 0, 0.95, 1);
  flatRoof(s, ring, part.holes, part.y1, c.roof);
  flatRoof(s, ring, part.holes, part.y0, c.trim, false);
  if (lod === 2) return;
  // posts on a grid along the longest side, set in from the edge
  const l = walls.reduce((a, w) => (wallLength(w) > wallLength(a) ? w : a)), F = Frame.between(l.x0, l.z0, l.x1, l.z1);
  let u0 = Infinity, u1 = -Infinity, d1 = -Infinity;
  for (let i = 0; i < ring.length; i += 2) {
    const px = ring[i] - F.ox, pz = ring[i + 1] - F.oz, u = px * F.tx + pz * F.tz, d = -(px * F.nx + pz * F.nz);
    u0 = Math.min(u0, u); u1 = Math.max(u1, u); d1 = Math.max(d1, d);
  }
  const lu = u1 - u0, small = Math.min(lu, d1) < 7, e = Math.min(1.8, lu * 0.18, d1 * 0.22), nu = Math.max(1, Math.round((lu - 2 * e) / 8)), nd = small && d1 < 7 ? 0 : Math.max(1, Math.round((d1 - 2 * e) / 8));
  const m = h > 6 ? 0.28 : h > 3.4 ? 0.2 : 0.07;
  s.use(r(21) < 0.5 ? c.trim : { ...c.trim, r: 176, g: 178, b: 178, wear: 0.3 });
  for (let i = 0; i <= nu; i++) for (let j = 0; j <= nd; j++) {
    const u = u0 + e + ((lu - 2 * e) * i) / nu, d = nd ? e + ((d1 - 2 * e) * j) / nd : d1 / 2, X = F.x(u, -d), Z = F.z(u, -d);
    if (!inRing(ring, X, Z) || part.holes?.some((o) => inRing(o, X, Z))) continue;
    const G = new Frame(X, Z, F.tx, F.tz, 1);
    s.box(G, -m, m, b.base - 0.6, part.y0 + 0.01, -m, m, F_FRONT | F_LEFT | F_RIGHT | F_BACK, 0.9);
  }
}

function buildPart(x: Ctx, part: Part): void {
  const { s, b, c, lod, lv, r } = x;
  const res = b.style === "victorian" || b.style === "edwardian" || b.style === "marina" || b.style === "midcentury" || b.style === "modern_res" || b.style === "apartment_old";
  let walls = outline(part, lod < 2 && res);
  if (walls.length < 3) return;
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
    const F = Frame.between(w.x0, w.z0, w.x1, w.z1);
    s.use(c.body);
    if (!shape.pitched && lod < 2 && over > 0.05) {
      s.box(F, -0.02, len + 0.02, part.y1 - 0.05, top, -0.2, 0, F_BACK, 0.9);
      s.only(SEEN, () => s.flat(F, -0.02, len + 0.02, -0.2, 0, top, true, 0.9));
    }
    if (w.k === "party" || len < 1.8 || b.style === "shed" || b.style === "church") { plainWall(x, w, bottom, over, shape); continue; }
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
    wideGrid(x, F, len, bottom, end, f0, (end - f0) / n, gridSpec(x, len, (end - f0) / n, w.k === "street"));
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
      s.use(c.body);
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
export function buildBuilding(s: Sink, b: Building, level: Lod, fine = false, less = 1): void {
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
  const x: Ctx = { s, b, lod, c: scheme(b), lv: levels(b, b.parts[0]?.y1 ?? top, g), r, use: useOf(b), fine, low: Math.max(4.6, Math.min(16, 800 / front)) / less, high: Math.max(20, Math.min(45, 6000 / front)) / less, far: level === 3 };
  for (const p of b.parts) buildPart(x, p);
}
