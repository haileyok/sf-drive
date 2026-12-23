/** Street fronts: where bays, windows, doors, garages and shops go for every building style, and what crowns the wall. */
import type { Ctx } from "./building";
import { inside } from "./clutter";
import { L, SASH, USE } from "./layers";
import { type Wall, groundAt, wallLength } from "./outline";
import { canopy, courses, guard, plinth, quoins } from "./masonry";
import { type Hall, hallDoor, hallFrame, hallOf, marqueeF, marqueePlain } from "./hall";
import { GOLD, pick } from "./palette";
import { BEHIND, type Bay, type Look, type Op, type Trim, bayPlan, beltOf, waterOf, brackets, dentils, door, fireEscape, garageDoor, lookAt, panel, pediment, q, rail, railAlong, shopFront, steps, strip, upright, windowIn, world } from "./parts";
import { FRAME, bracketsF, cheek, colonetteF, columnF, crownF, crownOver, finial, friezeF, gateF, lining, newel, pedimentF, pipeF, railF, ring, shell, sidelight, stepsF, stoopKind, surfaceWindow, transomF } from "./relief";
import type { RoofShape } from "./roof";
import { F_BACK, F_BOTTOM, F_FRONT, F_LEFT, F_RIGHT, F_TOP, Frame, type Mat, SEEN, type WinSpec } from "./sink";
import type { Part, Style } from "./types";

/** One opening at the foot of a street wall, for tools that ask where doors, stairs and garages ended up (dev/doors.ts). */
export interface Opening {
  kind: "stairs" | "path" | "garage";
  F: Frame;
  u0: number;
  u1: number;
  /** level of the door sill or garage floor */
  y: number;
  /** how far the steps reach out from the wall, and the level at their foot */
  out: number;
  foot: number;
  /** lowest point of the sides of the steps */
  bottom: number;
  /** distance from the wall to the kerb */
  kerb: number;
  /** a flight that buildings_ground.py has to fit to the ground */
  steps: boolean;
  porch: boolean;
}
export const probe: { on: ((o: Opening) => void) | null } = { on: null };
/** Every fire escape, for tools that ask where its lowest deck hangs (dev/escapes.ts): from u0 to u1 on F, the underside of the deck at y, d metres out. */
export const escapes: { on: ((F: Frame, u0: number, u1: number, y: number, d: number) => void) | null } = { on: null };

const ALL = F_FRONT | F_TOP | F_BOTTOM | F_LEFT | F_RIGHT, SIDES = F_FRONT | F_LEFT | F_RIGHT;
const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);

interface Front {
  w: Wall;
  F: Frame;
  /** pavement or yard next to the wall */
  gnd: (u: number) => number;
  gmin: number;
  gmax: number;
  /** wall reaches the pavement: doors, garages and shops are possible */
  grounded: boolean;
  bottom: number;
  bays: Bay[];
  /** how much of either end belongs to the recess of a shop door round the corner */
  keep: [number, number];
  main: boolean;
  key: number;
  /** tells the walls of one part from those of another, which have the same keys */
  salt: number;
}

const RES: Partial<Record<Style, 1>> = { victorian: 1, edwardian: 1, marina: 1, midcentury: 1, modern_res: 1, apartment_old: 1, shed: 1 };
const isStreet = (w: Wall) => w.k === "street" && wallLength(w) >= 1.6;

/** How likely the recessed entry of a house of each part of town is closed at its mouth by an iron gate ("": elsewhere). */
const GATES: Record<string, number> = { mission: 0.45, soma: 0.4, richmond: 0.18, hayes: 0.16, castro: 0.12, chinatown: 0.3, northbeach: 0.1, marina: 0.03, "": 0.07 };
/** How likely a house of each part of town has bars over the windows of its street floor ("": outside the parts of town that have a look of their own). */
const BARS: Record<string, number> = { mission: 0.5, soma: 0.55, richmond: 0.22, castro: 0.12, hayes: 0.18, marina: 0.04, "": 0.1 };
/**
 * The paint of garage doors where the part of town has its own: white, cream and stained wood in the Marina and the Richmond, strong colours in the Mission, the greys,
 * black and oxide red of the workshops South of Market, dark and wood in Hayes Valley; how many doors have it (the rest are painted like their house). Roll-up doors of works.
 */
const GARAGE_PAINT: Record<string, [number, number[][]]> = {
  marina: [0.75, [[240, 238, 230], [236, 230, 214], [226, 218, 200], [150, 112, 78], [120, 86, 58], [244, 244, 242], [200, 196, 186]]],
  richmond: [0.6, [[238, 236, 228], [222, 214, 196], [180, 172, 160], [140, 104, 72], [242, 242, 240], [96, 100, 104]]],
  mission: [0.45, [[38, 120, 126], [178, 40, 36], [230, 178, 40], [62, 96, 160], [120, 60, 120], [30, 30, 32], [226, 120, 52], [40, 120, 70], [236, 236, 232]]],
  soma: [0.6, [[52, 54, 56], [96, 98, 100], [150, 40, 34], [40, 52, 70], [180, 182, 180], [200, 160, 40]]],
  hayes: [0.4, [[30, 32, 34], [96, 72, 52], [46, 62, 56], [230, 226, 216]]],
};
function garagePaint(d: string | undefined, q: number, k: number, works = false): number[] | null {
  const p = GARAGE_PAINT[d ?? ""];
  if (!p || q >= (works ? Math.min(0.85, p[0] + 0.2) : p[0])) return null;
  return p[1][Math.floor(k * p[1].length) % p[1].length];
}

/** Levels of one part: floor lines from the lowest to the ceiling of the last storey. */
function floorsOf(x: Ctx, part: Part, cap: number): number[] {
  const { lv, b } = x, f = lv.floors;
  if (part === b.parts[0] && Math.abs(part.y1 - (f[f.length - 1] + cap)) < 0.6) return f;
  const n = Math.max(0, Math.round((part.y1 - cap - f[0]) / lv.fh)), out: number[] = [];
  if (part.y1 < f[0] + 1.6) return [Math.max(part.y1 - Math.min(cap, 0.5), part.y1 - 0.8)];
  for (let i = 0; i <= n; i++) out.push(i === n && n > 0 ? part.y1 - cap : f[0] + i * lv.fh);
  return n ? out : [f[0]];
}

/** Draws all walls towards the street. Returns the walls it has dealt with. */
export function buildFronts(x: Ctx, part: Part, walls: Wall[], shape: RoofShape, cap: number, ph: number): Set<Wall> {
  const { s, b, c, lod } = x, done = new Set<Wall>();
  const k: Look = { s, c, hi: lod === 0, fine: x.fine, seed: b.seed, use: x.use, signs: b.signs };
  const st = b.style, res = !!RES[st], floors = floorsOf(x, part, cap), n = floors.length - 1;
  const top = part.y1 + ph;
  // the main front has the door: the one nearest a normal lot width, next to the street
  let main: Wall | null = null, best = Infinity;
  for (const w of walls) {
    if (!isStreet(w)) continue;
    const l = wallLength(w), v = res ? Math.abs(l - 8) + (w.bays.length ? -2 : 0) + (l < 3.4 ? 12 : 0) + Math.max(0, w.d - 14) * 0.5 : -l + Math.max(0, w.d - 14);
    if (v < best) { best = v; main = w; }
  }
  const fronts: Front[] = [];
  walls.forEach((w, i) => {
    if (!isStreet(w) || part.y1 <= w.lo) return;
    const F = Frame.between(w.x0, w.z0, w.x1, w.z1), len = F.len;
    const gnd = (u: number) => groundAt(w, u, len), ys = [w.ga, w.gb, ...w.gp.filter((_, j) => j & 1)], gmin = Math.min(...ys), gmax = Math.max(...ys);
    const grounded = w.lo < gmin + 0.8 && part.y0 <= b.base + 0.5;
    fronts.push({ w, F, gnd, gmin, gmax, grounded, bottom: grounded ? Math.min(gmin, part.y0) - 0.6 : Math.max(w.lo, part.y0), bays: [], keep: [0, 0], main: w === main, key: 100 + i * 200, salt: b.parts.indexOf(part) * 90001 });
  });
  // a shop door on the other side of a corner stands in a recess of its own: the hall of the house keeps out of it
  for (const f of fronts) for (const o of fronts) {
    if (o === f || !o.grounded || !o.w.shop || floors[0] - o.gmin <= 2.75) continue;
    for (const e of [0, 1] as const) {
      const U = e ? f.F.len : 0, V = e ? 0 : o.F.len, d = e ? 1 : -1;
      if (Math.hypot(f.F.x(U, 0) - o.F.x(V, 0), f.F.z(U, 0) - o.F.z(V, 0)) > 0.05 || d * (o.F.tx * f.F.nx + o.F.tz * f.F.nz) > 0) continue;
      const cos = -(f.F.tx * o.F.tx + f.F.tz * o.F.tz), sin = Math.max(0.3, Math.sqrt(Math.max(0, 1 - cos * cos))), t = cos > 0 ? (1.75 + 1.16 * cos) / sin : 0.85;
      f.keep[e] = Math.max(f.keep[e], Math.min(3, t * cos + 1.16 * sin + 0.22));
    }
  }
  // the main front first: a corner shop has its door there
  for (const f of [...fronts].sort((p, o) => Number(o.main) - Number(p.main))) {
    done.add(f.w);
    k.fine = x.fine && !beyond(x, f.F, 0, f.F.len);
    k.low = f.gmax + x.low;
    k.high = f.gmax + x.high;
    if (st === "church") church(x, k, f, part, shape);
    else if (res) residential(x, k, f, floors, n, shape.pitched ? part.y1 : top);
    else commercial(x, k, f, floors, n, top);
    if (shape.pitched && st !== "church") gable(x, k, f, part, shape);
  }
  k.fine = x.fine;
  k.low = Math.max(...fronts.map((f) => f.gmax), x.lv.g) + x.low;
  if (n >= 0 && !(shape.pitched && st === "church")) crown(x, lookAt(k, floors[Math.max(0, n)]), walls, fronts, floors[n], shape.pitched ? part.y1 : top, part.y1, shape.pitched);
  return done;
}

/** Evenly spaced windows of width w between a and b. */
function row(a: number, b: number, w: number, step: number, make: (u0: number, u1: number, i: number) => Op | null): Op[] {
  const l = b - a, n = Math.min(Math.max(1, Math.round(l / step)), Math.floor((l - 0.35) / (w + 0.4)));
  if (n < 1) return [];
  const out: Op[] = [];
  for (let i = 0; i < n; i++) { const c = a + (l * (i + 0.5)) / n, o = make(c - w / 2, c + w / 2, i); if (o) out.push(o); }
  return out;
}

// ------------------------------------------------------------------------------------------------ houses and flats

interface ResLook {
  w: number;
  h: number;
  sill: number;
  step: number;
  kind: number;
  trim: Trim;
  rev: number;
  hood: number;
  /** lot width; 0: one front for the whole building */
  unit: number;
  /** chance of a bay where the footprint shows none, its width and depth, angled or a box */
  bay: number;
  bw: number;
  bp: number;
  angled: boolean;
  /** panes of the wide front face */
  bk: number;
  garage: number;
  stoop: number;
}

function resLook(x: Ctx): ResLook {
  const z = resBase(x), b = x.b;
  if (z.unit && (b.stories >= 5 || b.units > 9)) { z.unit = 0; z.stoop = 0; }
  return z;
}

function resBase(x: Ctx): ResLook {
  const { r, b } = x, hood = Math.floor(r(30) * 3);
  switch (b.style) {
    case "victorian": return { w: 0.86, h: 2.05, sill: 0.62, step: 1.9, kind: SASH.hung, trim: "vic", rev: 0.09, hood, unit: 7.6, bay: 0.92, bw: 2.9, bp: 0.85, angled: r(31) < 0.72, bk: SASH.hung, garage: 0.45, stoop: 0.92 };
    case "edwardian": return { w: 0.95, h: 1.72, sill: 0.72, step: 2.2, kind: SASH.hung, trim: "edw", rev: 0.09, hood: hood === 1 ? 1 : 0, unit: 7.8, bay: 0.85, bw: 2.8, bp: 0.75, angled: r(31) < 0.86, bk: SASH.hung, garage: 0.72, stoop: 0.3 };
    case "marina": return { w: 1.15, h: 1.45, sill: 0.8, step: 2.8, kind: r(32) < 0.5 ? SASH.hungMulti : SASH.casement, trim: r(33) < 0.6 ? "flat" : "none", rev: 0.12, hood: 0, unit: 7.7, bay: 0.8, bw: 3.7, bp: 0.6, angled: r(31) < 0.55, bk: r(34) < 0.5 ? SASH.picture : SASH.casement, garage: 0.97, stoop: 0.35 };
    case "midcentury": return { w: 1.75, h: 1.4, sill: 0.85, step: 3.1, kind: SASH.slider, trim: r(33) < 0.45 ? "flat" : "none", rev: 0.08, hood: 0, unit: 8.0, bay: 0.4, bw: 3.6, bp: 0.6, angled: false, bk: SASH.picture, garage: 0.97, stoop: 0.15 };
    case "modern_res": return { w: pick([1.9, 1.3, 2.3, 0.95], r(32)), h: pick([2.25, 2.2, 1.7, 2.3], r(32)), sill: pick([0.25, 0.25, 0.75, 0.2], r(32)), step: pick([2.9, 2.3, 3.3, 1.75], r(32)), kind: SASH.casement, trim: "none", rev: 0.13, hood: 0, unit: 7.8, bay: 0.55, bw: 3.6, bp: 0.75, angled: false, bk: SASH.picture, garage: 0.85, stoop: 0.1 };
    case "shed": return { w: 0.9, h: 1.1, sill: 1.0, step: 3.4, kind: SASH.slider, trim: "flat", rev: 0.05, hood: 0, unit: 0, bay: 0, bw: 0, bp: 0, angled: false, bk: 0, garage: 0.6, stoop: 0 };
    default: return { w: 1.0, h: 1.65, sill: 0.75, step: 2.5, kind: r(32) < 0.75 ? SASH.hung : SASH.hung2, trim: r(33) < 0.45 ? "edw" : "stone", rev: 0.12, hood: r(35) < 0.4 ? 1 : 0, unit: 0, bay: 0.72, bw: 3.0, bp: 0.8, angled: r(31) < 0.75, bk: SASH.hung, garage: 0.5, stoop: 0 };
  }
}

function placeBays(x: Ctx, f: Front, z: ResLook): void {
  const { b, r } = x, len = f.F.len, st = b.style;
  for (const y of f.w.bays) {
    const c = (y.u0 + y.u1) / 2, w = clamp(y.u1 - y.u0, 2.1, st === "marina" ? 4.4 : 3.6), a = clamp(c - w / 2, 0.12, Math.max(0.12, len - w - 0.12));
    if (a + w > len - 0.1 || f.bays.some((o) => a < o.u1 + 0.25 && a + w > o.u0 - 0.25)) continue;
    f.bays.push({ u0: a, u1: a + w, p: clamp(y.p, 0.5, 1.05), angled: z.angled });
  }
  if (f.bays.length || !z.bay || len < 5.2) return;
  if (!f.main) {
    // the long side of a corner house: a bay or two
    if ((st === "victorian" || st === "edwardian" || st === "apartment_old") && f.w.d < 14) {
      const n = Math.floor(len / 6.5);
      for (let i = 0; i < n; i++) if (r(f.key + 60 + i) < 0.55 && len > 9) { const c = (len * (i + 0.5)) / n; f.bays.push({ u0: c - z.bw / 2, u1: c + z.bw / 2, p: z.bp, angled: z.angled }); }
    }
    return;
  }
  if (z.unit) {
    const n = Math.max(1, Math.round(len / z.unit)), uw = len / n, flip = r(36) < 0.5, two = b.style === "edwardian" && r(37) < 0.45 && uw > 7.2;
    if (r(38) > z.bay) return;
    for (let i = 0; i < n; i++) {
      const a = i * uw, w = Math.min(z.bw, uw * 0.5);
      if (two) { const e = Math.min(2.4, uw * 0.32); f.bays.push({ u0: a + 0.3, u1: a + 0.3 + e, p: z.bp, angled: z.angled }, { u0: a + uw - 0.3 - e, u1: a + uw - 0.3, p: z.bp, angled: z.angled }); }
      else { const g = 0.3, u = flip ? a + uw - g - w : a + g; f.bays.push({ u0: u, u1: u + w, p: z.bp, angled: z.angled }); }
    }
  } else if (r(38) < z.bay) {
    const n = Math.max(1, Math.round(len / 5.6)), uw = len / n;
    if (n === 1) { f.bays.push({ u0: len / 2 - z.bw / 2, u1: len / 2 + z.bw / 2, p: z.bp, angled: z.angled }); return; }
    for (let i = 0; i < n; i++) { if (n % 2 && n > 2 && i === (n - 1) / 2) continue; const c = (i + 0.5) * uw; f.bays.push({ u0: c - z.bw / 2, u1: c + z.bw / 2, p: z.bp, angled: z.angled }); }
  }
}

/**
 * A front door as made, for what the export puts in and around it (tiles, a mat, numbers, bells, a letter slot): its recess from u0 to u1 and D deep, the landing at y from
 * -D to -inn, the leaves on the back wall (middle, width, height), the transom panes over them (v0, v1) and the floor of the landing.
 */
export interface Doorway { F: Frame; u0: number; u1: number; y: number; head: number; D: number; inn: number; porch: boolean; hall: boolean; leaves: { u: number; w: number; h: number }[]; kind: number; transom: number[] | null; lined: boolean; style: Style; units: number; key: number; wood: boolean; fine: boolean }
export const doorways: { on: ((o: Doorway) => void) | null } = { on: null };

interface Entry {
  u0: number;
  u1: number;
  /** level of the door, pavement in front */
  y: number;
  g: number;
  /** ceiling of the recess */
  head: number;
  /** stairs outside and inside the wall, and depth of the landing behind them */
  out: number;
  inn: number;
  land: number;
  porch: boolean;
  doors: number;
  /** lowest point of the outside steps, below all ground around them */
  bottom: number;
  /** a door in the wall and nothing around it */
  plain?: boolean;
  /** opens on the roof of a wing */
  wing?: boolean;
  /** the way into a big house of flats: a glass wall with a hall behind it */
  hall?: boolean;
}

function residential(x: Ctx, k: Look, f: Front, floors: number[], n: number, top: number): void {
  const { s, b, c, r } = x, { F, w } = f, len = F.len, z = resLook(x), st = b.style;
  placeBays(x, f, z);
  f.bays.sort((p, o) => p.u0 - o.u0);
  // the storey where the bays begin: the first that stands clear of what hides the foot of the wall
  const clear = f.grounded ? 0 : floors.findIndex((v) => v >= f.bottom - 0.3);
  if (clear < 0 || clear >= n) f.bays.length = 0;
  const f0 = floors[0], fhOf = (i: number) => (i < n ? floors[i + 1] - floors[i] : Math.max(2.3, top - floors[i] - 0.4)), bays = f.bays;
  const win = (u0: number, u1: number, v: number, i: number, h = z.h, sill = z.sill, kind = z.kind, hood = z.hood): Op => {
    const fh = i < n ? fhOf(i) : 3, hh = Math.min(h, fh - 0.55), ss = Math.min(sill, fh - hh - 0.35);
    return { u0, u1, v0: v + ss, v1: v + ss + hh, kind, trim: z.trim, rev: z.rev, hood, key: f.key * 7 + i * 41 + Math.round(u0 * 9), room: f.key * 7 + i * 41 + Math.floor(u0 / 3.4) * 5 + 20000 + f.salt, nth: Math.floor(u0 * 1.7), arch: st === "marina" && z.trim === "none" && i === n - 1 && r(39) < 0.35 };
  };
  const baseH = (u: number) => f0 - f.gnd(u);
  // room for the door next to the bays
  if (f.main && f.grounded && z.unit) {
    const m = Math.max(1, Math.round(len / z.unit)), uw = len / m;
    for (let i = 0; i < m; i++) {
      const inU = bays.filter((y) => (y.u0 + y.u1) / 2 >= i * uw && (y.u0 + y.u1) / 2 < (i + 1) * uw), used = inU.reduce((a, y) => a + y.u1 - y.u0, 0), need = 1.7 + 0.25 * inU.length - (uw - used);
      if (need <= 0 || !inU.length) continue;
      const y = inU.reduce((a, o) => (o.u1 - o.u0 > a.u1 - a.u0 ? o : a));
      if (y.u1 - y.u0 - need < 1.9) bays.splice(bays.indexOf(y), 1);
      else if (y.u0 - i * uw > (i + 1) * uw - y.u1) y.u0 += need; else y.u1 -= need;
    }
  }
  // ---- ground level: doors, garages, shops
  const fitted = (e: Entry): Entry => {
    // the pipeline knows the ground in front of the wall; the flight ends where it meets it
    const m = (e.u0 + e.u1) / 2, X = F.x(m, 0), Z = F.z(m, 0), q = b.steps?.find((p) => Math.abs(p[0] - X) < 0.3 && Math.abs(p[1] - Z) < 0.3);
    if (!q) return e;
    const R = Math.max(0, e.y - q[3]) * 1.52;
    e.out = q[2]; e.g = q[3]; e.bottom = q[4]; e.porch = q[5] === 1;
    e.inn = e.porch ? 0 : Math.max(0, R - e.out);
    e.land = e.inn > 0.2 ? 1.1 : 1.25;
    return e;
  };
  const units = f.main && f.grounded ? (z.unit ? Math.max(1, Math.round(len / z.unit)) : 1) : 0;
  const entries: Entry[] = [], garages: { u0: number; u1: number; v0: number; v1: number; kind: number }[] = [], guarded = new Set<Op>();
  // garages given up for a real tree, meter or lamp in front: middle and width
  const dropped: [number, number][] = [];
  const shops = f.grounded && w.shop && f0 - f.gmin > 2.75;
  const free = (a: number, e: number): [number, number] => {
    // widest stretch without a bay between a and e
    let bu = a, be = a, at = a;
    for (const y of [...bays, { u0: e, u1: e }]) { if (y.u1 <= a || y.u0 > e) continue; if (y.u0 - at > be - bu) { bu = at; be = y.u0; } at = Math.max(at, y.u1); }
    if (e - at > be - bu) { bu = at; be = e; }
    return [Math.max(a, bu), Math.min(e, be)];
  };
  const canGarage = (u: number) => baseH(u) > 2.25;
  let bayFrom = 0;
  if (units) {
    const uw = len / units, garageAt = r(40) < z.garage && st !== "shed";
    for (let i = 0; i < units; i++) {
      const a = i * uw, e = a + uw, [p0, p1] = besideWing(b, F, ...free(a, e)), gap = p1 - p0;
      const apt = !z.unit, dw = apt ? Math.min(2.4, uw * 0.4) : clamp(gap - 0.5, 1.2, st === "edwardian" ? 1.9 : 1.5);
      let uc = gap > dw + 0.3 ? (p0 + p1) / 2 : r(41) < 0.5 ? a + dw / 2 + 0.35 : e - dw / 2 - 0.35;
      if (gap > 3.4 && !apt) uc = p0 - a < e - p1 ? p0 + dw / 2 + 0.4 : p1 - dw / 2 - 0.4;
      if (apt) uc = len / 2;
      const wing = wingAt(b, F, uc);
      if (wing > -Infinity) {
        // a wing covers the front here: its roof is the terrace of this floor, with a few steps where it lies lower, or there is no way in on this side
        const y = Math.max(f0, wing + 0.12), up = y - wing, out = up > 0.4 ? up * 1.52 : 0;
        if (up > 2.4 || wing - f0 > 1 || (out && wingAt(b, F, uc, out + 0.7) !== wing)) continue;
        entries.push({ u0: uc - dw / 2, u1: uc + dw / 2, y, g: out ? wing : y - 0.02, head: y + Math.min(2.7, fhOf(0) - 0.35), out, inn: 0.1, land: 0.7, porch: false, doors: 1, bottom: wing - 0.05, wing: true });
        continue;
      }
      const g = Math.max(f.gnd(uc - dw / 2), f.gnd(uc + dw / 2)), rise = f0 - g, R = Math.max(0, rise) * 1.52;
      const out = clamp(w.d - 2.7, 0, R), inn = R - out;
      // nothing above the storey at the street: the door is in that one, its roof is a terrace
      const low = n < 1 && st !== "shed";
      const stoop = !low && !apt && rise > 0.05 && (rise <= 2.3 || (r(42) < z.stoop && inn < 3.0)) && gap > dw + 0.1;
      if (stoop) entries.push(fitted({ u0: uc - dw / 2, u1: uc + dw / 2, y: f0, g, head: f0 + Math.min(2.85, fhOf(0) - 0.35), out, inn, land: inn > 0.2 ? 1.1 : 1.25, porch: st === "victorian" && out >= R - 0.01 && w.d > R + 3.4 && r(43) < 0.6, doors: st === "edwardian" && dw > 1.7 ? 2 : 1, bottom: g - 1.2 }));
      else if (rise > (low ? 2.05 : 2.3)) entries.push({ u0: uc - dw / 2, u1: uc + dw / 2, y: g + (low ? 0.1 : 0.17), g, head: Math.min(f0 - (low ? 0.03 : 0.2), g + (apt ? 3.1 : 2.65)), out: 0.0, inn: 0.32, land: apt ? 1.4 : 1.3, porch: false, doors: dw > 1.75 ? 2 : 1, bottom: g - 1.2, hall: apt && dw > 1.45 && r(105) < 0.72 });
      else if (!low && rise <= 0.05) entries.push({ u0: uc - dw / 2, u1: uc + dw / 2, y: g + 0.05, g, head: Math.min(f0 + 2.6, floors[Math.min(1, n)] - 0.3), out: 0, inn: 0.1, land: 0.6, porch: false, doors: 1, bottom: g - 1.2 });
      const E = entries[entries.length - 1];
      if (E && E.u1 > a && !E.wing) {
        const lo = Math.max(a + 0.15, f.keep[0]), hi = Math.min(e - 0.15, len - f.keep[1]), by = hi - lo < E.u1 - E.u0 ? 0 : clamp(E.u0, lo, hi - (E.u1 - E.u0)) - E.u0;
        if ((f.keep[0] || f.keep[1]) && by) { E.u0 += by; E.u1 += by; }
      }
      if (garageAt && !shops) {
        // under the bay, or beside the door
        const spans: [number, number][] = [];
        const lim0 = a + 0.3, lim1 = e - 0.3;
        if (E) { if (E.u0 - lim0 > 2.5) spans.push([lim0, E.u0 - 0.35]); if (lim1 - E.u1 > 2.5) spans.push([E.u1 + 0.35, lim1]); } else spans.push([lim0, lim1]);
        for (const [q0, q1] of spans) {
          const gw = 2.45 + 0.25 * r(44), m = z.unit ? (st === "midcentury" && q1 - q0 > gw * 2 + 0.6 ? 2 : 1) : Math.min(2, Math.floor((q1 - q0) / (gw + 0.6)));
          for (let j = 0; j < m; j++) {
            const bc = bays.find((y) => (y.u0 + y.u1) / 2 > q0 + gw / 2 && (y.u0 + y.u1) / 2 < q1 - gw / 2), c0 = m > 1 ? q0 + ((q1 - q0) * (j + 0.5)) / m : bc ? (bc.u0 + bc.u1) / 2 : (q0 + q1) / 2;
            const cc = driveAt(b, F, c0, gw, q0 + gw / 2, q1 - gw / 2, w.d, garages);
            if (cc === null) { dropped.push([c0, gw]); continue; }
            const g0 = f.gnd(cc - gw / 2), g1 = f.gnd(cc + gw / 2), v = Math.min(g0, g1) + Math.abs(g0 - g1) * 0.4;
            if (!canGarage(cc) || f0 - v < 2.2 || isShut(b, F, cc)) continue;
            garages.push({ u0: cc - gw / 2, u1: cc + gw / 2, v0: v, v1: v + Math.min(2.15, f0 - v - 0.22), kind: Math.floor(r(45) * 4) });
          }
        }
      }
    }
    if (st === "victorian" && !garages.length && w.d > 1.4 && r(46) < 0.75) bayFrom = -1;
  }
  const apt = st === "apartment_old" && !z.unit;
  if (apt && !units && f.grounded && !shops && len > 8.5 && w.d < 7) {
    // the long side of a large house on a corner: the tenants' cars where the street lies lowest, a door for bins and boilers beside them
    const low = f.gnd(0) < f.gnd(len) ? 0 : 1, cars = r(f.key + 95) < z.garage + 0.12 ? (len > 13 && r(f.key + 96) < 0.55 ? 2 : 1) : 0;
    let at = 0.9;
    for (let i = 0; i < cars; i++) {
      // a real tree or lamp in the drive: a little farther along, or none
      const gw = 2.45 + 0.2 * r(44), c0 = low ? len - at - gw / 2 : at + gw / 2, cc = driveAt(b, F, c0, gw, low ? Math.max(gw / 2 + 0.3, c0 - 3) : c0, low ? c0 : Math.min(len - gw / 2 - 0.3, c0 + 3), w.d, garages);
      if (cc === null) { at += gw + 0.7; continue; }
      const g0 = f.gnd(cc - gw / 2), g1 = f.gnd(cc + gw / 2), v = Math.min(g0, g1) + Math.abs(g0 - g1) * 0.4;
      at = (low ? len - cc : cc) + gw / 2 + 0.7;
      if (!canGarage(cc) || f0 - v < 2.2 || isShut(b, F, cc)) continue;
      garages.push({ u0: cc - gw / 2, u1: cc + gw / 2, v0: v, v1: v + Math.min(2.15, f0 - v - 0.22), kind: Math.floor(r(45) * 4) });
    }
    const dc = low ? len - at - 0.7 : at + 0.7, g = Math.max(f.gnd(dc - 0.5), f.gnd(dc + 0.5));
    if (r(f.key + 97) < 0.8 && f0 - g > 2.4 && at + 1.4 < len) entries.push({ u0: dc - 0.5, u1: dc + 0.5, y: g + 0.06, g, head: Math.min(f0 - 0.2, g + 2.3), out: 0, inn: 0.02, land: 0.24, porch: false, doors: 1, bottom: g - 1.2, plain: true });
  }
  // a bay that would hang over the roadway side of the pavement at head height is fine; lower ones need a yard
  if (!f.grounded || f0 - f.gmin < 1.8) bayFrom = bayFrom < 0 || w.d > 1.2 ? -1 : 0;
  if (shops) bayFrom = 0;
  // ---- base storey
  const wall = c.body, baseM = c.base, ops: Op[] = [];
  if (f.grounded) {
    for (const e of entries) { const lo = e.inn > 0.12 || e.y < f0 - 0.3 ? f.bottom - 1 : e.y; if (lo < f0) ops.push({ u0: e.u0, u1: e.u1, v0: lo < e.y ? f.gmin - 9 : lo, v1: Math.min(e.head, f0), kind: 0, trim: "none", rev: 0, key: 0, hole: true }); }
    for (const e of garages) ops.push({ u0: e.u0, u1: e.u1, v0: e.v0, v1: e.v1, kind: 0, trim: "none", rev: 0, key: 0, hole: true });
    if (shops) {
      const spans: [number, number][] = [];
      let at = 0.35;
      for (const e of [...ops].sort((p, o) => p.u0 - o.u0)) { if (e.u0 - at > 2) spans.push([at, e.u0 - 0.35]); at = e.u1 + 0.35; }
      if (len - 0.35 - at > 2) spans.push([at, len - 0.35]);
      spans.forEach(([p, e], i) => {
        const m = Math.max(1, Math.round((e - p) / 5.2)), sw = (e - p) / m;
        for (let j = 0; j < m; j++) {
          const u0 = p + j * sw + (j ? 0.2 : 0), u1 = p + (j + 1) * sw - (j < m - 1 ? 0.2 : 0), g0 = f.gnd(u0), g1 = f.gnd(u1), t = f0 - 0.25;
          if (t - Math.max(g0, g1) < 2.5) continue;
          const inner = within(b, F, u0, u1);
          // no piers either: they would stand in the room
          if (inner) { if (inner > 1) ops.push({ u0: u0 - (j ? 0.2 : 0), u1: u1 + (j < m - 1 ? 0.2 : 0), v0: Math.min(g0, g1) - 0.5, v1: t, kind: 0, trim: "none", rev: 0, key: 0, hole: true }); continue; }
          const side = corner(x, F, u0, u1), key = side ?? f.key + i * 13 + j;
          (x.shops ??= []).push({ F, u0, u1, key });
          shopFront(beyond(x, F, u0, u1) ? { ...k, fine: false } : k, F, { u0, u1, g0, g1, top: t, key, sign: true, side: side !== null }, baseM, c.accent);
          ops.push({ u0, u1, v0: Math.min(g0, g1) - 0.5, v1: t, kind: 0, trim: "none", rev: 0, key: 0, hole: true });
        }
      });
    } else {
      // where a garage would stand behind a real tree there never was one: a room at street level, a pair of windows, often barred
      for (const [m, gw] of dropped) {
        const g = Math.max(f.gnd(m - gw / 2), f.gnd(m + gw / 2)), H = f0 - g, ww = clamp(z.w, 0.75, 1.0), two = gw > 2 * ww + 0.45;
        const v0 = H > 2.6 ? g + 1.05 : g + 0.6, v1 = Math.min(f0 - 0.35, v0 + (H > 2.6 ? 1.4 : 0.85));
        if (v1 - v0 < 0.5) continue;
        const room = f.key * 3 + Math.round(m * 7) + 60000 + f.salt, bars = r(f.key + 130) < 0.55;
        for (const [j, u] of (two ? [m - ww - 0.08, m + 0.08] : [m - ww / 2]).entries()) {
          const o: Op = { u0: u, u1: u + ww, v0, v1, kind: z.kind, trim: z.trim === "vic" ? "edw" : z.trim, rev: 0.08, key: f.key + 700 + Math.round(m * 7) + j, use: USE.home, room, nth: j };
          if (ops.some((p) => p.u0 < o.u1 + 0.3 && p.u1 > o.u0 - 0.3) || (bayFrom < 0 && bays.some((y) => y.u0 < o.u1 && y.u1 > o.u0))) continue;
          ops.push(o);
          if (bars && k.hi) { guard(k, F, o.u0, o.u1, o.v0, o.v1, 0, Math.floor(r(f.key + 131) * 3)); guarded.add(o); }
        }
      }
      // small windows of the garage or basement
      const sorted = [...ops].sort((p, o) => p.u0 - o.u0);
      let at = 0;
      const add: Op[] = [];
      for (const e of [...sorted, { u0: len, u1: len } as Op]) {
        const g = f.gnd(clamp((at + e.u0) / 2, 0, len)), H = f0 - g;
        const wide = z.unit === 0 && st !== "shed";
        if (e.u0 - at > 1.5 && H > 1.5)
          add.push(...row(at + 0.15, e.u0 - 0.15, wide ? z.w : 0.7, wide ? z.step : 2.6, (a, q1, i) => {
            const gg = Math.max(f.gnd(a), f.gnd(q1)), v0 = H > 2.3 ? gg + (wide ? 1.2 : 1.45) : gg + 0.55, v1 = Math.min(f0 - 0.4, v0 + (wide ? 1.5 : 0.75));
            return v1 - v0 < 0.35 || r(f.key + 90 + i) < 0.25 ? null : { u0: a, u1: q1, v0, v1, kind: wide ? z.kind : SASH.fixed, trim: z.trim === "vic" ? "edw" : z.trim, rev: 0.08, key: f.key + 300 + i, use: wide ? USE.home : USE.service };
          }));
        at = e.u1;
      }
      ops.push(...add);
    }
    ops.sort((p, o) => p.u0 - o.u0);
    // a garage door frame and sloping ground
    strip(k, F, 0, len, f.bottom, f0, ops, baseM, 0, 0.8, 1);
    if (apt && k.hi && !shops && f0 - f.gmax > 1) {
      const cut = r(110), foot = r(111);
      if (baseM.layer === L.stucco && cut < 0.62) courses(k, F, 0, len, Math.max(f.bottom, f.gmin - 0.2), f0 - 0.14, f.gnd, ops, baseM, 0.4 + 0.08 * r(112), cut < 0.24);
      if (foot < 0.75) plinth(k, F, 0, len, f.gnd, ops, foot < 0.4 ? { layer: L.granite, r: 176, g: 172, b: 166, wear: 0.4 } : { ...baseM, r: baseM.r * 0.7, g: baseM.g * 0.7, b: baseM.b * 0.7, wear: Math.min(1, baseM.wear + 0.15) }, 0.3 + 0.35 * r(113));
      if (k.fine && r(114) < 0.62) for (const o of ops) if (!o.hole && o.v0 - f.gnd((o.u0 + o.u1) / 2) < 2.2) { guard(k, F, o.u0, o.u1, o.v0, o.v1, 0, Math.floor(r(115) * 3)); guarded.add(o); }
    }
    // bars over the windows of the street floor where the street is hard on houses: often in the Mission and South of Market, now and then anywhere
    if (k.hi && r(116) < (BARS[b.district ?? ""] ?? 0)) {
      const sort = Math.floor(r(117) * 3);
      for (const o of ops) if (!o.hole && !guarded.has(o) && o.v1 - o.v0 > 0.45 && o.u1 - o.u0 < 2.6 && o.v0 - f.gnd((o.u0 + o.u1) / 2) < 2.3) { guard(k, F, o.u0, o.u1, o.v0, o.v1, 0, sort); guarded.add(o); }
    }
    for (const g of garages) {
      s.use(baseM);
      s.front(F, g.u0, g.u1, Math.min(f.gnd(g.u0), f.gnd(g.u1)) - 0.4, g.v0, 0, 0.8, 0.9);
      s.layer = L.concrete; s.r = 150; s.g = 148; s.b = 142;
      s.flat(F, g.u0, g.u1, -0.3, 0, g.v0, true, 0.7);
      probe.on?.({ kind: "garage", F, u0: g.u0, u1: g.u1, y: g.v0, out: 0, foot: g.v0, bottom: g.v0, kerb: f.w.d, steps: false, porch: false });
      garageDoor(k, F, g.u0, g.u1, g.v0, g.v1, 0.28, g.kind, garagePaint(b.district, r(147), r(148)) ?? (r(47) < 0.6 ? c.trimRgb : c.accentRgb), c.trim);
    }
  } else if (f.bottom < f0) { s.use(wall); s.front(F, 0, len, f.bottom, f0); }
  for (const e of entries) {
    if (!e.wing) probe.on?.({ kind: e.out > 0.1 || e.porch ? "stairs" : "path", F, u0: e.u0, u1: e.u1, y: e.y, out: e.out + (e.porch ? 1.05 : 0), foot: e.g, bottom: e.bottom, kerb: f.w.d, steps: e.y >= f0 - 0.01 && e.y > e.g + 0.05, porch: e.porch });
    entry(x, k, f, e, baseM, st);
    // an iron gate across the mouth of a recessed entry, at the top of its stoop
    if (k.hi && f.main && !e.wing && !e.plain && !e.porch && !e.hall && e.inn < 0.05 && e.u1 - e.u0 > 0.8 && e.u1 - e.u0 < 2.6 && e.head - e.y > 2.05 && r(f.key + 150 + Math.round(e.u0 * 7)) < (GATES[b.district ?? ""] ?? 0.07))
      gateF(k, F, e.u0 + 0.01, e.u1 - 0.01, e.y, Math.min(e.head - 0.02, e.y + 2.35), -0.03);
    if (apt && k.hi && !e.plain && !shops && r(100) < 0.3 && f0 - e.head < 1.4) canopy(k, F, e.u0 - 0.45, e.u1 + 0.45, e.head + 0.32, 1.3, r(101) < 0.5 ? { ...c.accent, wear: 0.2 } : { ...c.trim, r: 58, g: 56, b: 52, wear: 0.3 }, r(102) < 0.5);
  }
  // ---- storeys
  const soot = sootOf(x);   // only where there is a moulding (flatBelt): elsewhere the wall goes on, and a dark upper edge under a light lower one was a line across the whole house
  // a wall that comes up behind a lower roof starts there, in the middle of a storey
  const low = f.grounded ? -Infinity : f.bottom;
  const inEntry = entries.filter((e) => e.head > f0 + 0.5);
  for (let i = 0; i < n; i++) {
    const v0 = floors[i], v1 = i === n - 1 ? top : floors[i + 1];
    if (v1 <= low + 0.03) continue;
    let at = 0;
    for (const y of [...bays, { u0: len, u1: len } as Bay]) {
      const a = at, e = y.u0;
      at = y.u1;
      if (e - a < 0.02) continue;
      const cut = i === 0 ? inEntry.filter((h) => h.u0 >= a - 0.01 && h.u1 <= e + 0.01) : [];
      const ops: Op[] = [];
      let p = a;
      for (const h of [...cut, { u0: e, u1: e } as Entry]) {
        if (h.u0 - p > z.w + 0.5) {
          ops.push(...row(p, h.u0, z.w, z.step, (u0, u1, j) => (Math.max(f.gnd(u0), f.gnd(u1)) > v0 + z.sill || low > v0 + z.sill - 0.12 || (!f.main && n < 5 && r(f.key + 20 + i * 9 + j) < 0.1) ? null : win(u0, u1, v0, i))));
        }
        if (h.u1 > h.u0) ops.push({ u0: h.u0, u1: h.u1, v0: h.y, v1: h.head, kind: 0, trim: "none", rev: 0, key: 0, hole: true });
        p = h.u1;
      }
      const mat = st === "modern_res" && r(48) < 0.34 && i > 1 && i === n - 1 ? c.body2 : wall;
      strip(k, F, a, e, Math.max(v0, low - 0.05), v1, ops, mat, 0, i ? 1 : 0.95, i === n - 1 ? Math.min(0.8, soot) : i === 0 || i === n - 2 ? soot : 1);
      if (k.hi && st === "victorian" && i > 0 && r(63) < 0.4 && c.body2.layer !== c.body.layer) { s.use(c.body2); s.front(F, a, e, v0 + 0.02, v0 + Math.min(0.42, z.sill - 0.18), 0.012); }
      if (st === "modern_res" && i > 0 && e - a > 2.2 && r(49) < 0.6)
        ops.forEach((o, j) => {
          if (o.hole || (ops.length > 1 && (j + (r(64) < 0.5 ? 1 : 0)) % 2)) return;
          const u0 = Math.max(a + 0.1, o.u0 - 0.55), u1 = Math.min(e - 0.1, o.u1 + 0.55), d = 1.2;
          s.use(c.accent);
          s.box(F, u0, u1, v0 - 0.16, v0 - 0.02, 0, d, ALL, 0.9);
          railAlong(k, F, u0, u1, d - 0.04, v0, c.accent, 1.05, 0.11, 0.014);
          if (k.hi) for (const u of [u0 + 0.02, u1 - 0.02]) { s.bar(F.x(u, 0), v0 + 1.05, F.z(u, 0), F.x(u, d - 0.04), v0 + 1.05, F.z(u, d - 0.04), 0.035); for (let m = 1; m < 9; m++) upright(lookAt(k, v0), F, u, (d * m) / 9, v0, v0 + 1.05, 0.007); }
        });
    }
  }
  if (n < 1) { s.use(wall); s.front(F, 0, len, Math.max(f0, f.bottom), top, 0, 1, 0.85); }
  bays.forEach((y, bi) => {
    if (clear > 0 && floors[clear] > low) { s.use(wall); s.front(F, y.u0, y.u1, low - 0.05, floors[clear]); }
    bay(x, k, f, y, bi, clear > 0 ? floors.slice(clear) : floors, n - Math.max(0, clear), top, bayFrom, z, wall);
  });
  // ---- belts
  const banded = st === "victorian" && r(63) < 0.4;
  if (k.hi && (st === "victorian" || st === "edwardian" || st === "apartment_old") && n > 0) {
    if (f.grounded && f0 - f.gmin > 0.7 && !entries.some((e) => e.head > f0 && e.porch)) {
      s.use(c.trim);
      const cuts = inEntry.length ? inEntry : [];
      let from = 0;
      const pts = bayFrom < 0 ? bays : [];
      for (const e of [...cuts, { u0: len, u1: len } as Entry]) {
        const seg = [from, 0, ...pts.filter((y) => y.u0 >= from && y.u1 <= e.u0).flatMap(bayPlan), e.u0, 0];
        if (e.u0 - from > 0.2) s.sweep(world(F, seg), false, f0 - 0.12, apt ? STRING : waterOf(k), true, 0.95);
        from = e.u1;
      }
    }
    if (st === "apartment_old" || banded || r(50) < 0.4) for (let i = 1; i < n; i++) if (st !== "apartment_old" || i === 1 || i === n - 1) flatBelt(x, k, f, bays, floors[i] - 0.08, len);
  }
  // corner boards and a downspout
  if (k.hi && (st === "victorian" || st === "edwardian" || st === "midcentury")) {
    s.use(c.trim);
    if (st !== "midcentury") for (const u of [0, len - 0.13]) s.box(F, u, u + 0.13, Math.max(f0, f.bottom), top - 0.5, 0, 0.03, SIDES, 0.95);
    if (r(51) < 0.7 && f.grounded) { const u = r(52) < 0.5 ? 0.24 : len - 0.24; if (k.fine) pipeF(k, F, u, f.gnd(u), top - 0.4, pipeMat(wall, c.trim, r(77) < 0.6)); else s.shaft(F.x(u, 0.09), F.z(u, 0.09), 0.045, 0.045, f.gnd(u), top - 0.4, 6); }
  }
  if (apt && k.hi) {
    const room = Math.min(len, ...bays.map((y) => Math.min(y.u0, len - y.u1))), v0 = Math.max(f0 + 0.2, f.bottom);
    const blocks = wall.layer === L.stucco && r(103) < 0.3 && room > 0.62;
    if (blocks) { quoins(k, F, 0, 1, v0, top - 0.95, c.trim); quoins(k, F, len, -1, v0, top - 0.95, c.trim); }
    if (f.grounded && r(51) < 0.75) {
      // rain pipes: beside the bays, or not far from the ends
      const want = len > 24 ? 3 : len > 13 ? 2 : 1, cols = Math.max(1, Math.round(len / z.step)), end = blocks ? 0.68 : 0.24;
      const spots = bays.length ? bays.flatMap((y) => [y.u0 - 0.16, y.u1 + 0.16]).filter((u) => u > 0.15 && u < len - 0.15) : [end, (len * Math.round(cols / 2)) / cols, len - end];
      for (let i = 0; i < Math.min(want, spots.length); i++) {
        const u = spots[Math.floor(((i + r(52)) / want) * spots.length) % spots.length];
        if (ops.some((o) => u > o.u0 - 0.27 && u < o.u1 + 0.27)) continue;
        if (k.fine) pipeF(k, F, u, f.gnd(u), top - 0.6, pipeMat(wall, c.trim, r(77) < 0.75)); else { s.use(pipeMat(wall, c.trim, r(77) < 0.75)); s.shaft(F.x(u, 0.09), F.z(u, 0.09), 0.045, 0.045, f.gnd(u), top - 0.6, 6); }
      }
    }
  }
  // ---- fire escape: old apartment houses, and the larger Edwardian ones of many flats
  if ((st === "apartment_old" ? r(53) < 0.8 : st === "edwardian" && b.units >= 6 && r(53) < 0.55) && n >= 3 && len > 6 && b.escape !== 0) {
    const gaps: [number, number][] = [];
    let at = 0.2;
    for (const y of bays) { gaps.push([at, y.u0 - 0.1]); at = y.u1 + 0.1; }
    gaps.push([at, len - 0.2]);
    const g = gaps.filter((p) => p[1] - p[0] > 2.0).sort((p, o) => Math.abs((p[0] + p[1]) / 2 - len / 2) - Math.abs((o[0] + o[1]) / 2 - len / 2))[0];
    if (g) {
      // the lowest deck hangs 2.4 m clear of the highest ground under it, not of the lowest along the wall: on a hill that is a storey or two higher
      const m = (g[0] + g[1]) / 2, h = Math.min(1.7, (g[1] - g[0]) / 2);
      let top = -Infinity;
      for (let u = m - h; u <= m + h + 1e-6; u += h / 4) top = Math.max(top, f.gnd(u));
      const first = floors.findIndex((y, i) => i < n && y - 0.11 - top >= 2.4);
      if (first >= 0 && first < n - 1) { escapes.on?.(F, m - h, m + h, floors[first] - 0.11, 1.0); fireEscape(k, F, m - h, m + h, floors, first, n - 1, r(54) < (b.district === "chinatown" ? 0.12 : 0.5) ? undefined : { ...c.trim, wear: 0.6 }); }
    }
  }
}

/** Moulding between the street floor of a large house and what rests on it. */
const STRING = [0, 0, 0.03, 0, 0.034, 0.014, 0.034, 0.12, 0.05, 0.135, 0.075, 0.145, 0.105, 0.17, 0.135, 0.21, 0.15, 0.215, 0.15, 0.262, 0, 0.3] as const;

function flatBelt(x: Ctx, k: Look, f: Front, bays: Bay[], y: number, len: number): void {
  x.s.use(x.c.trim);
  let at = 0;
  for (const b of [...bays, { u0: len, u1: len } as Bay]) { if (b.u0 - at > 0.3) x.s.sweep(world(f.F, [at, 0, b.u0, 0]), false, y, beltOf(lookAt(k, y)), true, 0.95); at = b.u1; }
}

/** How dark the wall is under the mouldings between the storeys of a large old house, where the rain leaves its dirt. */
const sootOf = ({ b, r }: Ctx): number => (b.style === "apartment_old" ? 0.66 + 0.26 * r(120) : 1);

function bay(x: Ctx, k: Look, f: Front, y: Bay, bi: number, floors: number[], n: number, top: number, from: number, z: ResLook, wall: Mat): void {
  const { s, c, b, r } = x, { F } = f, st = b.style, pl = bayPlan(y), path = world(F, pl);
  const start = from < 0 ? f.bottom : floors[0], P = [F.sub(pl[0], pl[1], pl[2], pl[3]), F.sub(pl[2], pl[3], pl[4], pl[5]), F.sub(pl[4], pl[5], pl[6], pl[7])];
  for (const Q of P) Q.bay = P[0].tx * P[1].tx + P[0].tz * P[1].tz > 0.5;
  const mat = ((st === "modern_res" || st === "midcentury") && r(55) < 0.6) || (st === "edwardian" && r(55) < 0.2) ? c.body2 : wall;
  const vic = st === "victorian", orn = vic && r(56) < 0.75, gild = vic && r(57) < 0.12;
  const soot = sootOf(x);
  if (from < 0) for (let j = 0; j < 3; j++) {
    const Q = P[j], H = floors[0] - f.gmin, ops: Op[] = [];
    if (H > 1.7 && j === 1) ops.push({ u0: Q.len / 2 - 0.4, u1: Q.len / 2 + 0.4, v0: floors[0] - 1.05, v1: floors[0] - 0.45, kind: SASH.fixed, trim: "edw", rev: 0.07, key: f.key + 500 + bi, use: USE.service });
    strip(k, Q, 0, Q.len, f.bottom, floors[0], ops, c.base, 0, 0.8, 1);
  }
  for (let i = 0; i < n; i++) {
    const v0 = floors[i], v1 = i === n - 1 ? top : floors[i + 1], fh = floors[i + 1] - v0;
    for (let j = 0; j < 3; j++) {
      const Q = P[j], ops: Op[] = [], wide = j === 1;
      const hh = Math.min(z.h + (wide && z.bk === SASH.picture ? 0.15 : 0), fh - 0.55), ss = Math.min(z.sill, fh - hh - 0.35);
      const op = (u0: number, u1: number, kind: number, e: number): Op => ({ u0, u1, v0: v0 + ss, v1: v0 + ss + hh, kind, trim: z.trim, rev: z.rev, hood: 0, key: f.key * 5 + bi * 97 + i * 31 + j * 7 + e, room: f.key * 5 + bi * 97 + i * 31 + 40000 + f.salt, nth: j * 3 + e, arch: vic && i === n - 1 && r(58) < 0.12 && !wide });
      const m = z.trim === "none" ? 0.12 : 0.24;
      if (wide) {
        const cnt = z.bk === SASH.hung ? (Q.len > 1.95 ? 2 : 1) : 1, cw = Q.len / cnt, ww = Math.min(z.bk === SASH.hung ? (cnt > 1 ? 0.86 : 1.15) : 4, cw - m * 2 * 0.85);
        for (let e = 0; e < cnt; e++) ops.push(op(cw * (e + 0.5) - ww / 2, cw * (e + 0.5) + ww / 2, z.bk, e));
      } else if (Q.len > 0.72) { const ww = Math.min(0.75, Q.len - m * 1.55); if (ww > 0.28) ops.push(op(Q.len / 2 - ww / 2, Q.len / 2 + ww / 2, z.bk === SASH.picture ? SASH.fixed : z.kind === SASH.slider ? SASH.fixed : z.kind, 0)); }
      strip(k, Q, 0, Q.len, v0, v1, ops, mat, 0, 0.97, Math.min(i === n - 1 ? 0.8 : 0.95, soot));
      if (k.hi && vic && !orn && i > 0 && r(63) < 0.4 && c.body2.layer !== c.body.layer) { s.use(c.body2); s.front(Q, 0, Q.len, v0 + 0.02, v0 + Math.min(0.42, z.sill - 0.18), 0.012); }
      if (k.hi && orn && wide && fh > 3) {
        // panels under the windows with carved ornament
        const h = ss - 0.32;
        if (h > 0.2) {
          for (const o of ops) { s.use(c.trim); if (k.fine) ring(s, Q, o.u0 - 0.05, o.u1 + 0.05, v0 + 0.14, v0 + 0.14 + h, 0, FRAME, false); else panel(s, Q, o.u0 - 0.05, o.u1 + 0.05, v0 + 0.14, v0 + 0.14 + h, 0); }
          if (r(59) < 0.5) { s.layer = L.ornament; const col = gild ? GOLD : c.accentRgb; s.r = col[0]; s.g = col[1]; s.b = col[2]; const t = Math.floor(r(60) * 4); for (const o of ops) s.decal(Q, o.u0, o.u1, v0 + 0.17, v0 + 0.11 + h, 0.012, 0.05, 1 - (t + 1) / 4 + 0.01, 0.05 + (o.u1 - o.u0) / 1.6, 1 - t / 4 - 0.01); }
        }
      }
    }
    if (k.hi && (st === "victorian" || st === "edwardian" || st === "apartment_old" || st === "marina") && i > 0) { s.use(c.trim); s.sweep(path, false, v0 - 0.1, vic ? waterOf(lookAt(k, v0)) : beltOf(lookAt(k, v0)), true, 0.95); }
  }
  if (k.hi && (vic || st === "edwardian")) {
    // slim posts on the edges of the bay
    s.use(c.trim);
    for (let j = 1; j < 3; j++) { const px = pl[j * 2], pw = pl[j * 2 + 1]; if (k.fine) { const cx = F.x(px, pw), cz = F.z(px, pw), w0 = (j - 1) * 2, w1 = (j + 1) * 2; colonetteF(k, cx, cz, from < 0 ? f.gmin : floors[0], top - 0.45, floors.slice(0, n), [F.x(pl[w0], pl[w0 + 1]) - cx, F.z(pl[w0], pl[w0 + 1]) - cz, F.x(pl[w1], pl[w1 + 1]) - cx, F.z(pl[w1], pl[w1 + 1]) - cz]); } else s.shaft(F.x(px, pw), F.z(px, pw), 0.06, 0.06, from < 0 ? f.gmin : floors[0], top - 0.45, 6, false, 0.95); }
  }
  if (from >= 0 && start > f.gmin + 0.5) {
    // underside, with a moulding that leads back to the wall
    s.use(c.trim);
    const quad = [path[0], path[1], path[2], path[3], path[4], path[5], path[6], path[7]];
    // without a moulding it lies a little inside the walls, so that no crack is left along their lower edge
    const bare = st === "modern_res" || st === "midcentury";
    s.cap(quad, [0, 1, 2, 0, 2, 3], start + (bare ? 0.015 : k.hi ? -0.02 : 0), false, 0.6);
    if (bare) { s.use(wall); s.front(F, Math.min(pl[0], pl[6]), Math.max(pl[0], pl[6]), start - 0.03, start + 0.016, 0.008); }
    if (k.hi && !bare) s.sweep(path, false, start - 0.26, [-0.25, 0, -0.08, 0.02, -0.03, 0.1, 0.05, 0.14, 0.05, 0.26, 0, 0.27], false, 0.8);
  }
  // lid; the cornice covers it
  s.use(c.roof);
  s.cap([path[0], path[1], path[2], path[3], path[4], path[5], path[6], path[7]], [0, 1, 2, 0, 2, 3], top - 0.02, true, 0.9);
}

const res = (st: Style) => !!RES[st];
const deckMat = (r: number, g: number, b: number): Mat => ({ layer: L.trim, r, g, b, wear: 0.5 });
/** Paint for wooden steps and porches. */
const DECK = [deckMat(112, 108, 102), deckMat(92, 62, 48), deckMat(74, 78, 82), deckMat(136, 126, 110), deckMat(88, 40, 34), deckMat(60, 70, 62)];

function entry(x: Ctx, k: Look, f: Front, e: Entry, wall: Mat, st: Style): void {
  if (e.head < e.y + 1.8) e.head = e.y + 1.8;
  const { s, b, c, r } = x, { F } = f, D = e.inn + e.land, vic = st === "victorian";
  const stone: Mat = vic && r(70) < 0.65 ? { ...c.trim, r: 168, g: 160, b: 148, wear: 0.6 } : { layer: L.concrete, r: 176, g: 170, b: 160, wear: 0.4 };
  const paint = st === "edwardian" && r(71) < 0.5 ? c.trim : wall, y0 = Math.min(e.g, f.gnd(e.u0), f.gnd(e.u1), e.bottom + 0.1) - 0.5;
  // ---- the recess
  s.use(paint);
  if (e.inn > 0.12) { s.cross(F, e.u0, y0, e.head, -D, 0, 1, 0.45, 0.85); s.cross(F, e.u1, y0, e.head, -D, 0, -1, 0.45, 0.85); }
  else { s.cross(F, e.u0, e.y, e.head, -D, 0, 1, 0.45, 0.85); s.cross(F, e.u1, e.y, e.head, -D, 0, -1, 0.45, 0.85); }
  s.flat(F, e.u0, e.u1, -D, 0, e.head, false, 0.4);
  if (k.fine) shell(k, F, e.u0, e.u1, D, y0, e.head);
  if (k.fine && res(st)) {
    lining(k, F.sub(e.u0, 0, e.u0, -D), e.inn + 0.04, D, e.y, e.head, c.trim, paint);
    lining(k, F.sub(e.u1, -D, e.u1, 0), 0, D - e.inn - 0.04, e.y, e.head, c.trim, paint);
  }
  // ---- back wall with the doors
  const leaves: Doorway["leaves"] = [];
  let doorKind = -1, transom: number[] | null = null;
  if (e.hall) { const W = e.u1 - e.u0, lw = Math.min(0.95, Math.max(0.7, (W - 0.1) / (W > 1.75 ? 2 : 1))); leaves.push({ u: (e.u0 + e.u1) / 2, w: W > 1.75 ? 2 * lw : lw, h: 2.3 }); }
  if (e.hall) hallDoor(k, F, { u0: e.u0, u1: e.u1, y: e.y + 0.01, hd: e.head, D, g: e.g, inn: e.inn, lined: k.fine && res(st), ...hallOf(b, r(106)) });
  else {
    const wide = e.u1 - e.u0, dw = e.doors > 1 ? 0.88 : Math.min(1.0, wide - 0.2), dh = Math.min(2.2, e.head - e.y - 0.1), kind = Math.floor(r(72) * (st === "midcentury" || st === "modern_res" ? 8 : 6)), vm = e.y + dh;
    const span = e.doors * dw + (e.doors - 1) * 0.12, a = (e.u0 + e.u1) / 2 - span / 2;
    s.use(c.trim);
    s.front(F, e.u0, e.u1, e.y, e.head, -D, 0.6, 0.4);
    const room = a - e.u0;
    if (k.fine && room > 0.3) for (const u of [e.u0 + 0.05, e.u1 - room + 0.09]) sidelight(k, F, u, u + room - 0.14, e.y, vm, -D);
    doorKind = kind;
    for (let i = 0; i < e.doors; i++) {
      const uc = a + dw / 2 + i * (dw + 0.12);
      door(k, F, uc, e.y + 0.01, -D + 0.03, kind, c.door, dw, dh, 0.75);
      leaves.push({ u: uc, w: dw, h: dh });
      if (e.head - vm > 0.42) transom = [vm + 0.075, vm + 0.06 + q(Math.min(0.7, e.head - vm - 0.12))];
      if (e.head - vm > 0.42) {
        // transom: the hall light shows through it
        const sp: WinSpec = { kind: SASH.fixed, use: USE.lobby, cw: 3, ch: 3.2, ww: q(dw - 0.08), wh: q(Math.min(0.7, e.head - vm - 0.12)), sill: 2.3, casing: 0, reveal: 0, seed: Math.floor(r(73) * 255), trim: c.trimRgb, sash: c.sash };
        if (k.fine) transomF(k, F, uc - sp.ww / 2, uc + sp.ww / 2, vm + 0.075, vm + 0.06 + sp.wh, -D, sp, r(79));
        else s.window(F, sp, uc - sp.ww / 2, uc + sp.ww / 2, vm + 0.06, vm + 0.06 + sp.wh, -D + 0.035, uc - 1.5, vm + 0.06 - 2.3, 0.7, 0.6);
      }
    }
  }
  // ---- stairs
  const u0 = e.u0, u1 = e.u1, R = e.out + e.inn, rise = e.y - e.g, ow = e.porch ? 1.05 : 0;
  const guard = stoopKind(b.seed, vic), wood = (guard === "turned" || guard === "square") && r(78) < 0.8, deck: Mat = { ...pick(DECK, r(76)), wear: 0.5 };
  const tread = wood ? deck : stone, riser = wood ? c.trim : stone, side = wood || guard === "wall" ? wall : stone;
  if (!e.plain && !e.wing) doorways.on?.({ F, u0: e.u0, u1: e.u1, y: e.y, head: e.head, D, inn: e.inn, porch: e.porch, hall: !!e.hall, leaves, kind: doorKind, transom, lined: !!k.fine && res(st), style: st, units: b.units, key: f.key, wood, fine: !!k.fine });
  s.use(tread);
  s.flat(F, u0, u1, -D, -e.inn + 0.001, e.y, true, 0.7);
  const flight = (w0: number, w1: number, low: number | null) => {
    if (k.fine) stepsF(k, F, u0, u1, e.g, e.y, w0, w1, tread, riser, side, low, wood);
    else steps(k, F, u0, u1, e.g, e.y, w0, w1, tread, low, side);
  };
  if (e.porch) {
    s.use(side); s.box(F, u0 - 0.12, u1 + 0.12, y0 - 0.5, e.y - 0.05, 0, ow, SIDES, 0.9);
    s.use(tread); s.box(F, u0 - 0.15, u1 + 0.15, e.y - 0.05, e.y, 0, ow + 0.03, ALL, 0.95);
    flight(ow + e.out, ow, e.bottom);
    s.use(riser); s.front(F, u0, u1, e.bottom, e.g, ow + e.out, 0.7, 0.8);
  } else if (rise > 0.03) {
    flight(e.out, -e.inn, e.out > 0.02 ? e.bottom : null);
    s.use(riser); s.front(F, u0, u1, Math.min(y0, e.bottom), e.g, e.out, 0.7, 0.8);
  }
  if (rise > 0.6 && e.out > 0.5) {
    // the line over the edges of the steps lies one riser above the one from foot to sill
    const n = Math.max(1, Math.round(rise / 0.178)), one = rise / n, end = e.porch ? ow : 0.02, foot = ow + e.out, yf = e.g + one, yt = e.porch ? e.y : Math.min(e.y, e.g + (rise * (e.out - end)) / R + one);
    const m: Mat = guard === "iron" ? { layer: L.trim, r: 30, g: 30, b: 32, wear: 0.3 } : c.trim;
    for (const e2 of [0, 1]) {
      if (guard === "wall") {
        const a0 = e2 ? u1 : u0 - 0.17, a1 = a0 + 0.17;
        cheek(k, F, a0, a1, foot, yf, end, yt, e.bottom, 0.6, wall, c.trim, e2 ? 1 : -1);
        if (k.hi) { s.use(wall); s.box(F, a0 - 0.05, a1 + 0.05, e.bottom, yf + 0.66, foot - 0.02, foot + 0.25, SIDES, 0.92); s.use(c.trim); s.box(F, a0 - 0.085, a1 + 0.085, yf + 0.66, yf + 0.73, foot - 0.05, foot + 0.285, ALL | F_BACK); if (k.fine) finial(k, F.x((a0 + a1) / 2, foot + 0.115), F.z((a0 + a1) / 2, foot + 0.115), yf + 0.73, r(83)); }
        if (e.porch) cheek(k, F, a0, a1, ow, e.y, 0, e.y, e.y - 0.05, 0.72, wall, c.trim, e2 ? 1 : -1);
        continue;
      }
      const u = e2 ? u1 - 0.07 : u0 + 0.07;
      if (k.fine) {
        railF(k, F, u, foot, yf, end, yt, guard, m, 0.86, [false, false]);
        newel(k, F.x(u, foot + 0.05), F.z(u, foot + 0.05), F, e.g - 0.05, yf + 0.98, guard, m);
        if (e.porch) { railF(k, F, u, ow, e.y, 0.05, e.y, guard, m, 0.86, [false, false]); newel(k, F.x(u, ow - 0.03), F.z(u, ow - 0.03), F, e.y - 0.02, e.y + 0.98, guard, m); }
      } else {
        const [gap, t] = guard === "iron" ? [0.14, 0.018] : [0.19, 0.045];
        rail(k, F, u, foot, yf, end, yt, m, 0.86, gap, t);
        if (e.porch) rail(k, F, u, ow, e.y, 0, e.y, m, 0.86, gap, t);
      }
    }
  }
  if (e.plain) { if (k.hi) { s.use(c.trim); for (const u of [e.u0 - 0.09, e.u1]) s.box(F, u, u + 0.09, e.y, e.head + 0.09, 0, 0.025, SIDES); s.box(F, e.u0, e.u1, e.head, e.head + 0.09, 0, 0.025, F_FRONT | F_BOTTOM | F_TOP); } return; }
  if (!k.hi && !e.porch) return;
  // ---- frame around it
  const hd = e.head, col = (u: number, w: number, r0: number, a0: number, a1: number) => {
    if (k.fine) { columnF(k, F, u, w, r0, a0, a1); return; }
    s.use(c.trim);
    const n = k.hi ? 10 : 5;
    s.shaft(F.x(u, w), F.z(u, w), r0, r0 * 0.84, a0 + 0.22, a1 - 0.2, n);
    s.box(F, u - r0 * 1.35, u + r0 * 1.35, a0, a0 + 0.22, w - r0 * 1.35, w + r0 * 1.35, ALL | F_BACK);
    s.box(F, u - r0 * 1.4, u + r0 * 1.4, a1 - 0.2, a1, w - r0 * 1.4, w + r0 * 1.4, ALL | F_BACK);
  };
  if (e.porch) {
    for (const u of [u0 + 0.02, u1 - 0.02]) col(u, ow - 0.14, 0.085, e.y, hd);
    s.use(c.trim);
    s.box(F, u0 - 0.16, u1 + 0.16, hd, hd + 0.3, 0, ow, ALL, 0.9);
    const path = [u0 - 0.16, 0, u0 - 0.16, ow, u1 + 0.16, ow, u1 + 0.16, 0];
    s.sweep(world(F, path), false, hd + 0.3, k.fine ? crownF(0.19, 0.19, 0) : [0, 0, 0.05, 0.02, 0.07, 0.07, 0.17, 0.1, 0.19, 0.17, 0, 0.19], true);
    if (k.fine) { friezeF(k, world(F, path), hd + 0.05, hd + 0.25, 0.5, 0.08, c.accent); bracketsF(k, world(F, path), hd + 0.3, 0.26, 0.15, 0.07, 0.5, Math.floor(r(97) * 3), c.accent); }
    if (r(74) < 0.55 && k.fine) pedimentF(k, F, u0 - 0.33, u1 + 0.33, hd + 0.48, 0.5, 0, ow + 0.12, c.body2);
    else if (r(74) < 0.55) pediment(s, F, u0 - 0.33, u1 + 0.33, hd + 0.48, 0.5, 0, ow + 0.12);
    else { s.use(c.roof); s.flat(F, u0 - 0.16, u1 + 0.16, 0, ow, hd + 0.49, true); railAlong(k, F, u0 - 0.1, u1 + 0.1, ow - 0.05, hd + 0.49, c.trim, 0.55, 0.15, 0.04); }
    return;
  }
  const jamb = (u: number) => (e.inn > 0.12 ? Math.min(f.gnd(u), f.gnd(u + pw)) - 0.03 : e.y);
  s.use(c.trim);
  const pw = 0.17, t = 0.06;
  if (st === "victorian" || st === "edwardian" || st === "apartment_old") {
    const U0 = u0 - pw - 0.02, U1 = u1 + pw + 0.02;
    for (const u of [u0 - pw, u1]) {
      const y1 = jamb(u);
      if (!k.fine) { s.box(F, u, u + pw, y1, hd + 0.02, 0, t, SIDES); s.box(F, u - 0.02, u + pw + 0.02, y1, y1 + 0.24, 0, t + 0.03, ALL); s.box(F, u - 0.025, u + pw + 0.025, hd - 0.16, hd, 0, t + 0.035, ALL); continue; }
      s.bevel(F, u, u + pw, y1, hd + 0.02, 0, t, 0.004, SIDES, 0.95);
      s.bevel(F, u - 0.02, u + pw + 0.02, y1, y1 + 0.22, 0, t + 0.03, 0.005, ALL, 0.92);
      s.sweep(world(F, [u - 0.02, 0, u - 0.02, t + 0.03, u + pw + 0.02, t + 0.03, u + pw + 0.02, 0]), false, y1 + 0.22, [0, 0, -0.008, 0.02, -0.03, 0.035], false);
      // sunk field with a bead, capital of two rings and a square top
      const yb = Math.max(y1 + 0.3, e.y + 0.1);
      if (hd - 0.24 - yb > 0.5) ring(s, F, u + 0.03, u + pw - 0.03, yb, hd - 0.26, t, [0, 0, 0, 0.006, 0.006, 0.01, 0.012, 0.004, 0.012, -0.006], true, 0.92);
      crownOver(s, F, u, u + pw, hd - 0.16, 0, t, 0.045, 0.13);
      s.bevel(F, u - 0.045, u + pw + 0.045, hd - 0.036, hd + 0.004, 0, t + 0.048, 0.004, ALL);
      s.bevel(F, u - 0.006, u + pw + 0.006, hd - 0.225, hd - 0.205, 0, t + 0.012, 0.005, ALL);
    }
    s.box(F, U0, U1, hd, hd + 0.26, 0, t + 0.02, SIDES);
    if (k.fine) {
      const G = F.sub(U0, t + 0.02, U1, t + 0.02);
      s.bevel(F, U0 - 0.012, U1 + 0.012, hd + 0.02, hd + 0.045, 0, t + 0.034, 0.005, ALL);
      s.use(c.accent); ring(s, G, pw + 0.05, G.len - pw - 0.05, hd + 0.075, hd + 0.225, 0, FRAME, true, 0.9);
      s.use(c.trim);
      crownOver(s, F, U0, U1, hd + 0.26, 0, t + 0.02, 0.18, 0.17);
      if (vic) {
        if (r(74) < 0.5) pedimentF(k, F, U0 - 0.17, U1 + 0.17, hd + 0.43, 0.42, 0, 0.27, r(98) < 0.5 ? c.accent : c.body2);
        bracketsF(k, world(F, [u0 - pw, t + 0.02, u1 + pw, t + 0.02]), hd + 0.3, 0.3, 0.13, 0.08, 1.4, Math.floor(r(97) * 3), c.accent);
      }
    } else {
      s.sweep(world(F, [U0, 0, U0, t + 0.02, U1, t + 0.02, U1, 0]), false, hd + 0.26, [0, 0, 0.04, 0.02, 0.06, 0.06, 0.16, 0.09, 0.18, 0.15, 0, 0.17], true);
      if (vic) {
        if (r(74) < 0.5) pediment(s, F, u0 - pw - 0.12, u1 + pw + 0.12, hd + 0.42, 0.42, 0, 0.24);
        brackets(s, world(F, [u0 - pw, t + 0.02, u1 + pw, t + 0.02]), hd + 0.27, 0.22, 0.13, 0.08, 1.4);
      }
    }
  } else if (st === "marina" && r(75) < 0.5) {
    s.layer = L.clay; s.r = 255; s.g = 246; s.b = 236;
    s.sweep(world(F, [u0 - 0.3, 0, u1 + 0.3, 0]), false, hd + 0.12, [0, -0.06, 0.38, -0.02, 0.38, 0.03, 0, 0.26], true);
  } else if (st === "midcentury" || st === "modern_res") s.box(F, u0 - 0.15, u1 + 0.15, hd, hd + 0.14, 0, 0.55, ALL);
}

/** Wall under a gable that faces the street: shingles, an attic window, and the eaves come from the roof. */
function gable(x: Ctx, k: Look, f: Front, part: Part, shape: RoofShape): void {
  const { s, c, b, r } = x, { F, w } = f, us = [0, F.len];
  for (const g of shape.fold) { const p = g(w.x0, w.z0), e = g(w.x1, w.z1); if (p * e < 0) us.splice(1, 0, (F.len * p) / (p - e)); }
  const vic = b.style === "victorian" || b.style === "edwardian";
  s.use(vic ? c.body2 : c.body);
  let peak = part.y1, pu = F.len / 2;
  for (let i = 0; i + 1 < us.length; i++) {
    const a = shape.at(F.x(us[i], 0), F.z(us[i], 0)), e = shape.at(F.x(us[i + 1], 0), F.z(us[i + 1], 0));
    s.frontSlant(F, us[i], us[i + 1], part.y1, Math.max(part.y1, a), part.y1, Math.max(part.y1, e));
    if (e > peak) { peak = e; pu = us[i + 1]; }
  }
  const h = peak - part.y1;
  if (h < 1.5 || us.length < 3) return;
  const ww = clamp(h * 0.45, 0.7, 1.5), wh = clamp(h * 0.42, 0.7, 1.5), v0 = part.y1 + h * 0.16, sp: WinSpec = { kind: ww > 1.1 ? SASH.hung2 : SASH.hung, use: k.use, cw: q(ww + 1, 0.05), ch: q(wh + 1), ww: q(ww), wh: q(wh), sill: 0.5, casing: k.hi ? 0 : 0.13, reveal: 0, seed: Math.floor(r(80) * 255), trim: c.trimRgb, sash: c.sash };
  if (k.fine) surfaceWindow(k, F, pu - ww / 2, pu + ww / 2, v0, v0 + wh, sp, vic);
  const m = k.hi ? 0 : 0.2;
  // stands a little proud of the shingles, so nothing has to be cut out
  if (!k.fine) s.window(F, sp, pu - ww / 2 - m, pu + ww / 2 + m, v0 - m, v0 + wh + m, 0.015, pu - sp.cw / 2, v0 - 0.5);
  if (!k.hi) return;
  s.use(c.trim);
  if (!k.fine) {
    s.box(F, pu - ww / 2 - 0.12, pu - ww / 2, v0, v0 + wh, 0, 0.07, ALL);
    s.box(F, pu + ww / 2, pu + ww / 2 + 0.12, v0, v0 + wh, 0, 0.07, ALL);
    s.box(F, pu - ww / 2 - 0.16, pu + ww / 2 + 0.16, v0 - 0.1, v0, 0, 0.11, ALL);
    s.box(F, pu - ww / 2 - 0.16, pu + ww / 2 + 0.16, v0 + wh, v0 + wh + 0.16, 0, 0.09, ALL);
  }
  if (vic && !k.fine) pediment(s, F, pu - ww / 2 - 0.2, pu + ww / 2 + 0.2, v0 + wh + 0.16, 0.24, 0, 0.13);
  if (vic && h > 2.4 && r(81) < 0.6) { s.layer = L.ornament; s.r = c.accentRgb[0]; s.g = c.accentRgb[1]; s.b = c.accentRgb[2]; const e = Math.min(0.8, (peak - v0 - wh) * 0.4), v = v0 + wh + 0.5; if (v + e * 0.5 < peak - e * 0.5) s.decal(F, pu - e, pu + e, v, v + e * 0.5, 0.02, 0.0, 0.01, 1.0, 0.24); }
}

// ------------------------------------------------------------------------------------------------ cornices

const CROWN_V = [0, 0, 0.05, 0, 0.07, 0.07, 0.4, 0.1, 0.42, 0.18, 0.5, 0.3, 0.52, 0.36, -0.3, 0.4] as const;
const CROWN_E = [0, 0, 0.05, 0, 0.09, 0.08, 0.55, 0.1, 0.56, 0.2, 0.66, 0.32, 0.67, 0.38, -0.3, 0.42] as const;
const CROWN_C = [0, 0, 0.08, 0, 0.12, 0.12, 0.62, 0.16, 0.64, 0.34, 0.8, 0.52, 0.82, 0.62, -0.3, 0.68] as const;
const scaleP = (p: readonly number[], a: number, b: number) => p.map((v, i) => (i & 1 ? v * b : v * a));

/** What finishes the wall at the top, along all neighbouring street walls and around their bays. */
function crown(x: Ctx, k: Look, walls: Wall[], fronts: Front[], y0: number, top: number, roof: number, pitched: boolean): void {
  const { s, c, b, r } = x, st = b.style, n = walls.length, at = new Map(fronts.map((f) => [f.w, f]));
  const link = (w: Wall) => at.has(w) || ((w.k === "side" || w.k === "street") && wallLength(w) < 1.6);
  // chains of walls
  const chains: { path: number[]; closed: boolean }[] = [];
  let s0 = walls.findIndex((w) => !link(w));
  const closed = s0 < 0;
  if (closed) s0 = 0;
  let cur: number[] | null = null, any = false;
  const flush = () => { if (cur && any && cur.length >= 4) chains.push({ path: cur, closed: false }); cur = null; any = false; };
  for (let i = 0; i < n; i++) {
    const w = walls[(s0 + i + (closed ? 0 : 1)) % n];
    if (!link(w)) { flush(); continue; }
    const first = !cur, last = !closed && !link(walls[(s0 + i + 2) % n]);
    if (!cur) cur = [w.x0, w.z0];
    const f = at.get(w);
    let end = [w.x1, w.z1];
    if (f) {
      any = true;
      f.bays.forEach((y, j) => {
        const p = bayPlan(y), prev = f.bays[j - 1], next = f.bays[j + 1];
        // no room for the cornice to return to the wall between two close bays: it runs straight across
        const L = prev && y.u0 - prev.u1 < 1.5, R = next && next.u0 - y.u1 < 1.5;
        // nor between a bay and the end of the front: there it runs on to the property line
        const stub = y.angled ? 0.5 : 0.95, E0 = first && !prev && y.u0 < stub, E1 = last && !next && f.F.len - y.u1 < stub;
        for (const [on, a, e, u, dir] of [[E0, 0, y.u0 + (p[2] - p[0]), 0, -1], [E1, y.u1 - (p[6] - p[4]), f.F.len, f.F.len, 1]] as const) {
          if (!on) continue;
          s.use(c.trim);
          s.flat(f.F, a, e, 0, y.p, top - 0.45, false, 0.6);
          s.flat(f.F, a, e, 0, y.p, top - 0.03, true);
          s.cross(f.F, u, top - 0.45, top - 0.03, 0, y.p, dir);
        }
        if (E0) cur = world(f.F, [0, y.p]);
        if (E1) end = world(f.F, [f.F.len, y.p]);
        if (R) { s.use(c.trim); s.flat(f.F, y.u1 - (p[6] - p[4]), next.u0 + (p[2] - p[0]), 0, Math.min(y.p, next.p), top - 0.45, false, 0.6); s.flat(f.F, y.u1 - (p[6] - p[4]), next.u0 + (p[2] - p[0]), 0, Math.min(y.p, next.p), top - 0.03, true); }
        cur!.push(...world(f.F, p.slice(L || E0 ? 2 : 0, R || E1 ? 6 : 8)));
      });
    }
    cur.push(end[0], end[1]);
  }
  if (closed && cur && any) { (cur as number[]).splice(-2, 2); chains.push({ path: cur, closed: true }); } else flush();
  const zone = top - y0, hi = k.hi;
  for (const { path, closed: cl } of chains) {
    const segs = cl ? [...path, path[0], path[1]] : path;
    // back of the parapet
    if (!pitched && top - roof > 0.1) {
      s.use(c.body);
      for (const f of fronts) { s.box(f.F, 0, f.F.len, roof - 0.05, top - 0.03, -0.24, 0, F_BACK, 0.9); s.only(SEEN, () => s.flat(f.F, 0, f.F.len, -0.24, 0, top - 0.03, true, 0.9)); }
    }
    s.use(c.trim);
    const crownP = (p: readonly number[], a: number, h: number) => {
      const full = scaleP(p, a, h);
      if (k.fine) return crownF(full[full.length - 4], full[full.length - 1], full[full.length - 2]);
      if (hi) return full;
      const m = full.length;
      return [0, 0, full[m - 4], full[5], full[m - 4], full[m - 3], full[m - 2], full[m - 1]];
    };
    if (st === "victorian") {
      const kH = clamp(zone / 1.5, 0.7, 1.15), ch = 0.4 * kH, yc = top - ch, fr = clamp(zone * 0.42, 0.3, 0.75), yf = yc - fr;
      s.sweep(path, cl, yc, crownP(CROWN_V, 0.9 + 0.25 * r(85), kH), true);
      if (hi) {
        s.sweep(path, cl, yf - 0.1, beltOf(k), true);
        const two = r(92) < 0.5, gild = r(57) < 0.12 ? GOLD : !two && r(86) < 0.6 ? c.accentRgb : c.trimRgb, t = Math.floor(r(87) * 4);
        if (two) { s.use(c.accent); s.sweep(path, cl, yf + 0.03, [0.006, 0, 0.006, fr - 0.04], false, 0.9); }
        if (r(88) < 0.7) { s.layer = L.ornament; s.r = gild[0]; s.g = gild[1]; s.b = gild[2]; s.sweep(path, cl, yf + 0.06, [0.012, 0, 0.012, fr - 0.1], false, 0.85, { t0: 1 - (t + 1) / 4 + 0.012, t1: 1 - t / 4 - 0.012, per: ((fr - 0.1) / 0.4) * 1.6 }); }
        s.use(r(91) < 0.4 ? c.accent : c.trim);
        const bg = r(89) < 0.5 ? 0.62 : 0.95;
        if (k.fine) { bracketsF(k, segs, yc + 0.1 * kH, Math.min(0.62, fr * 0.95), 0.36, 0.1, bg, Math.floor(r(97) * 3), c.accent, bg > 0.8 && r(99) < 0.5); if (r(88) >= 0.7) friezeF(k, segs, yf + 0.08, yc - 0.06, bg, 0.1, two ? c.trim : c.accent); }
        else brackets(s, segs, yc + 0.1 * kH, Math.min(0.62, fr * 0.95), 0.36, 0.1, bg);
        s.use(c.trim);
        if (r(90) < 0.7) dentils(s, segs, yc - 0.12, 0.1, 0, 0.07, 0.15, k.fine);
      }
    } else if (st === "edwardian" || st === "apartment_old") {
      const big = st === "apartment_old" ? 1.15 : 0.95, yc = top - 0.42 * big, fr = clamp(zone * 0.35, 0.25, 0.8);
      if (r(84) < 0.12) { s.sweep(path, cl, top - 0.1, [0, 0, 0.06, 0, 0.06, 0.1, -0.3, 0.12], true); continue; }
      s.sweep(path, cl, yc, crownP(CROWN_E, big, big), true);
      if (hi) {
        s.sweep(path, cl, yc - fr - 0.08, beltOf(k), true);
        dentils(s, segs, yc - 0.14, 0.12, 0, 0.09, 0.2, k.fine);
        if (k.fine) bracketsF(k, segs, yc + 0.1 * big, 0.17, 0.46 * big, 0.12, 0.42, Math.floor(r(97) * 3), c.trim); else brackets(s, segs, yc + 0.1 * big, 0.17, 0.46 * big, 0.12, 0.42);
        if (r(88) < 0.35) { s.layer = L.ornament; s.r = c.trimRgb[0]; s.g = c.trimRgb[1]; s.b = c.trimRgb[2]; const t = Math.floor(r(87) * 4); s.sweep(path, cl, yc - fr + 0.05, [0.012, 0, 0.012, fr - 0.24], false, 0.85, { t0: 1 - (t + 1) / 4 + 0.012, t1: 1 - t / 4 - 0.012, per: ((fr - 0.24) / 0.4) * 1.6 }); }
      }
    } else if (st === "marina") {
      if (r(84) < 0.62) {
        const p = 0.3 + 0.12 * r(85);
        s.sweep(path, cl, top - 0.3, [0, -0.02, 0.06, 0, p - 0.03, 0.02], false, 0.7);
        s.layer = L.clay; s.r = 255; s.g = 244; s.b = 232; s.wear = 0.3;
        s.sweep(path, cl, top - 0.3, [p - 0.03, 0.02, p, 0.02, p, 0.07, -0.28, 0.36], false);
        s.use(c.trim);
        if (hi && r(86) < 0.6) dentils(s, segs, top - 0.44, 0.14, 0, 0.13, 0.42, k.fine);
      } else { s.sweep(path, cl, top - 0.12, [0, 0, 0.07, 0.02, 0.07, 0.1, -0.28, 0.12], true); if (hi) s.sweep(path, cl, top - 0.62, beltOf(k), true); }
    } else if (st === "midcentury") {
      const p = r(84) < 0.5 ? 0.42 : 0.1;
      s.sweep(path, cl, top - 0.2, [0, 0, p, 0, p, 0.2, -0.28, 0.21], true);
    } else if (st === "modern_res" || st === "shed" || st === "storefront" || st === "tower_glass" || st === "office_mid" || st === "warehouse") {
      if (st === "storefront" && r(84) < 0.45) { s.sweep(path, cl, top - 0.4, crownP(CROWN_E, 0.6, 0.9), true); if (hi) dentils(s, segs, top - 0.52, 0.1, 0, 0.07, 0.18, k.fine); }
      else if (st === "warehouse" && r(84) < 0.5) { s.sweep(path, cl, top - 0.55, [0, 0, 0.06, 0.02, 0.06, 0.2, 0.12, 0.24, 0.12, 0.42, 0.2, 0.46, 0.2, 0.55, -0.28, 0.56], true); }
      else s.sweep(path, cl, top - 0.12, [0, 0, 0.035, 0, 0.035, 0.12, -0.28, 0.13], true);
    } else {
      // commercial_old, tower_stone, civic
      const big = clamp(zone / 1.9, 0.75, 1.5) * (st === "commercial_old" ? 1 : 0.95), yc = top - 0.68 * big - (st === "civic" ? 0.5 : 0);
      s.sweep(path, cl, yc, crownP(CROWN_C, big, big), true);
      if (hi) {
        if (k.fine) bracketsF(k, segs, yc + 0.16 * big, 0.26 * big, 0.55 * big, 0.17, 0.62, Math.floor(r(97) * 3), c.trim); else brackets(s, segs, yc + 0.16 * big, 0.26 * big, 0.55 * big, 0.17, 0.62);
        dentils(s, segs, yc - 0.2, 0.17, 0, 0.1, 0.28, k.fine);
        s.sweep(path, cl, yc - 0.32, beltOf(k), true);
        s.sweep(path, cl, y0 - 0.1, beltOf(k), true);
      }
      if (st === "civic") {
        // balustrade
        s.sweep(path, cl, top - 0.12, [-0.24, 0, 0.0, 0, 0.0, 0.12, -0.26, 0.13], true);
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------ shops, offices, lofts, towers

interface ComLook {
  /** structural bay, windows in it, window size */
  bay: number;
  m: number;
  w: number;
  h: number;
  sill: number;
  kind: number;
  trim: Trim;
  rev: number;
  hood: number;
  /** pier width and how far it stands out */
  pw: number;
  pd: number;
  arch: boolean;
}

function comLook(x: Ctx, fh: number): ComLook {
  const { b, r } = x, a = r(30), e = r(31);
  if (b.use === "parking" || /garage/i.test(b.name ?? "")) return { bay: 1.6, m: 1, w: 1.6, h: Math.max(1.1, fh - 1.5), sill: 1.05, kind: SASH.fixed, trim: "none", rev: 0.45, hood: 0, pw: 0.7, pd: 0, arch: false };
  switch (b.style) {
    case "commercial_old": return a < 0.34 ? { bay: 4.6, m: 1, w: 3.3, h: 2.15, sill: 0.75, kind: SASH.chicago, trim: "none", rev: 0.24, hood: 0, pw: 0.8, pd: 0.14, arch: false }
      : { bay: 4.8, m: 2, w: 1.35, h: 2.15, sill: 0.8, kind: SASH.hung, trim: e < 0.6 ? "stone" : "none", rev: 0.22, hood: r(32) < 0.4 ? 1 : 0, pw: 0.75, pd: e < 0.7 ? 0.14 : 0, arch: r(33) < 0.2 };
    case "warehouse": return { bay: 4.8, m: 1, w: 3.5, h: Math.min(2.7, fh - 1.2), sill: 0.95, kind: SASH.industrial, trim: "none", rev: 0.24, hood: 0, pw: 0.7, pd: a < 0.6 ? 0.12 : 0, arch: false };
    case "storefront": return { bay: 6, m: 2, w: 1.45, h: 1.6, sill: 0.85, kind: a < 0.5 ? SASH.hung : SASH.slider, trim: a < 0.5 ? "flat" : "none", rev: 0.12, hood: 0, pw: 0.5, pd: 0, arch: false };
    case "office_mid": return a < 0.45 ? { bay: 3.2, m: 1, w: 2.5, h: 1.95, sill: 0.9, kind: SASH.punched, trim: "none", rev: 0.38, hood: 0, pw: 0.5, pd: 0.22, arch: false }
      : a < 0.75 ? { bay: 1.6, m: 1, w: 1.55, h: 1.9, sill: 0.95, kind: SASH.fixed, trim: "none", rev: 0.22, hood: 0, pw: 0.7, pd: 0, arch: false }
      : { bay: 2.4, m: 1, w: 1.5, h: 2.1, sill: 0.8, kind: SASH.fixed, trim: "none", rev: 0.42, hood: 0, pw: 0.6, pd: 0.1, arch: false };
    case "tower_glass": return { bay: 1.5, m: 1, w: 1.5, h: fh - 1.0, sill: 0.8, kind: SASH.curtain, trim: "none", rev: 0, hood: 0, pw: 0.06, pd: 0.1 + 0.12 * e, arch: false };
    case "tower_stone": return { bay: 2.6, m: 1, w: 1.45, h: 2.15, sill: 0.8, kind: SASH.hung, trim: "none", rev: 0.3, hood: 0, pw: 0.85, pd: a < 0.6 ? 0.2 : 0, arch: false };
    default: return { bay: 3.8, m: 1, w: 1.55, h: Math.min(3.0, fh * 0.6), sill: 0.95, kind: SASH.hung2, trim: "stone", rev: 0.32, hood: 1, pw: 0.7, pd: a < 0.6 ? 0.18 : 0, arch: a > 0.7 };
  }
}

/** Upper storeys on a common grid. All walls of an office block use it, not only the ones to the street. */
export function gridWall(x: Ctx, k: Look, F: Frame, floors: number[], n: number, top: number, bottom: number, street: boolean, key: number): void {
  const { s, c, b, r } = x, len = F.len, fh0 = n > 0 ? floors[1] - floors[0] : 3.5, z = comLook(x, fh0), st = b.style;
  if (n < 1 || len < 1.4) { s.use(c.body); s.front(F, 0, len, bottom, top); return; }
  const nb = Math.max(1, Math.round((len - z.pw * 0.5) / z.bay)), cols = nb * z.m, cw = Math.floor((len / cols) * 20) / 20, pad = (len - cw * cols) / 2;
  const ribbon = z.bay === 1.6, curtain = z.kind === SASH.curtain;
  const w = q(Math.min(z.w, cw - (curtain || ribbon ? 0.05 : z.pw / z.m)), 0.05);
  if (floors[0] > bottom) { s.use(c.body); s.front(F, 0, len, bottom, floors[0]); }
  const y0 = Math.max(floors[0], bottom);
  if (!k.hi && pad > 0.003) { s.use(c.body); s.front(F, 0, pad, y0, top); s.front(F, len - pad, len, y0, top); }
  for (let i = 0; i < n; i++) {
    const v0 = floors[i], v1 = i === n - 1 ? top : floors[i + 1], fh = floors[i + 1] - v0;
    if (v1 <= bottom + 0.1) continue;
    const h = q(Math.min(z.h, fh - 0.6)), sill = q(Math.min(z.sill, fh - h - 0.25)), ch = Math.min(6.35, Math.floor(fh * 40) / 40);
    // big arches or a taller piano nobile would go here; the last storey of old blocks is often arched
    const arch = z.arch && i === n - 1;
    const relief = k.hi && v0 < Math.min(x.lv.g + 60, k.high ?? 1e9);
    const sp: WinSpec = { kind: z.kind | (arch ? 16 : 0), use: street && i === 0 && st !== "tower_glass" ? k.use : k.use, cw, ch, ww: w, wh: h, sill, casing: 0, reveal: relief ? 0 : z.rev, seed: (Math.floor(r(500 + key) * 255) + i * 37) & 255, trim: c.trimRgb, sash: c.sash };
    s.use(c.body);
    if (k.hi && pad > 0.003) { s.front(F, 0, pad, v0, v1); s.front(F, len - pad, len, v0, v1); }
    if (v1 > v0 + ch) s.front(F, pad, len - pad, v0 + ch, v1, 0, 1, i === n - 1 ? 0.8 : 1);
    if (!relief || curtain) { s.use(c.body); s.window(F, sp, pad, len - pad, v0, Math.min(v1, v0 + ch), 0, pad, v0); continue; }
    const t = Math.min(v1, v0 + ch);
    if (ribbon) {
      s.front(F, pad, len - pad, v0, v0 + sill, 0, 1, 0.7);
      s.front(F, pad, len - pad, v0 + sill + h, t, 0, 0.92, 1);
      s.flat(F, pad, len - pad, -z.rev, 0, v0 + sill, true, 0.9);
      s.flat(F, pad, len - pad, -z.rev, 0, v0 + sill + h, false, 0.5);
      s.cross(F, pad, v0 + sill, v0 + sill + h, -z.rev, 0, 1, 0.6, 0.9);
      s.cross(F, len - pad, v0 + sill, v0 + sill + h, -z.rev, 0, -1, 0.6, 0.9);
      s.window(F, sp, pad, len - pad, v0 + sill, v0 + sill + h, -z.rev, pad, v0, 0.95, 0.7);
      continue;
    }
    // wall in long strips, windows cut between them
    s.plate(F, pad, len - pad, v0, t, -z.rev - BEHIND);
    s.front(F, pad, len - pad, v0, v0 + sill, 0, 1, 0.75);
    s.front(F, pad, len - pad, v0 + sill + h, t, 0, 0.92, 1);
    let at = pad;
    for (let j = 0; j < cols; j++) {
      const u0 = pad + j * cw + (cw - w) / 2, u1 = u0 + w;
      s.use(c.body);
      s.front(F, at, u0, v0 + sill, v0 + sill + h);
      windowIn(k, F, { u0, u1, v0: v0 + sill, v1: v0 + sill + h, kind: z.kind, trim: z.trim, rev: z.rev, hood: z.hood, arch, key: 0 }, c.body, 0, sp, pad, v0);
      at = u1;
    }
    s.use(c.body);
    s.front(F, at, len - pad, v0 + sill, v0 + sill + h);
    if (st === "commercial_old" && z.kind === SASH.chicago && r(61) < 0.6 && sill > 0.6)
      for (let j = 0; j < cols; j++) { s.use(c.trim); panel(s, F, pad + j * cw + (cw - w) / 2, pad + j * cw + (cw + w) / 2, v0 + 0.12, v0 + sill - 0.2, 0, 0.06, 0.03); }
  }
  if (k.hi && st === "office_mid" && !curtain) {
    // slabs that show as bands, or the joints between cast panels: each storey, and between the windows
    const high = Math.min(x.lv.g + 60, k.high ?? 1e9), slab = r(62) < 0.4 ? 0.05 + 0.09 * r(63) : 0, line: Mat = { ...c.body, r: c.body.r * 0.42, g: c.body.g * 0.41, b: c.body.b * 0.4 };
    for (let i = 0; i < n; i++) {
      const v = floors[i];
      if (v < bottom + 0.1 || v > high) continue;
      s.use(slab ? c.body : line);
      if (slab) s.box(F, 0, len, v - 0.16, v + 0.2, 0, slab, ALL, 0.95);
      else s.front(F, 0, len, v - 0.009, v + 0.009, 0.006);
    }
    if (!slab && !ribbon && z.pd < 0.05 && y0 < high) { s.use(line); for (let j = 1; j < nb; j++) { const u = pad + j * cw * z.m; s.front(F, u - 0.008, u + 0.008, y0, Math.min(top - 0.4, high), 0.006); } }
  }
  // piers
  if (z.pd > 0.05 && n > 0 && (k.hi || !curtain)) {
    const y1 = Math.max(y0, curtain ? top - 0.12 : floors[n] - 0.05);
    s.use(curtain ? c.trim : st === "office_mid" ? c.body : c.trim);
    const hw = Math.min(z.pw / 2, (cw * z.m - (z.m === 1 ? w : w + cw * (z.m - 1))) / 2 - 0.02 + (curtain ? 1 : 0));
    if (hw > 0.1 || curtain)
      for (let j = 0; j <= nb; j++) {
        const u = clamp(pad + j * cw * z.m, hw, len - hw);
        s.box(F, u - hw, u + hw, y0, y1, 0, z.pd, SIDES | (y0 > bottom + 0.1 ? F_BOTTOM : 0) | F_TOP);
        if (k.hi && !curtain && st !== "office_mid") { s.box(F, u - hw - 0.05, u + hw + 0.05, y1 - 0.3, y1, 0, z.pd + 0.07, ALL); s.box(F, u - hw - 0.04, u + hw + 0.04, y0, y0 + 0.35, 0, z.pd + 0.05, ALL); }
      }
  }
  if (k.hi && curtain) for (let i = 1; i < n; i++) if (floors[i] < x.lv.g + 60) s.box(F, 0, len, floors[i] - 0.05, floors[i] + 0.05, 0, 0.05, F_FRONT | F_TOP | F_BOTTOM);
}

/** Roof level of a wing of the house that stands right in front of this place on the wall; -Infinity: open ground. */
function wingAt(b: Ctx["b"], F: Frame, u: number, w = 0.5): number {
  let y = -Infinity;
  if (b.parts.length > 1) for (const p of b.parts) if (p.y0 <= b.base + 0.5 && p.y1 > y && inside(p.ring, F.x(u, w), F.z(u, w))) y = p.y1;
  return y;
}

/** The widest piece between p and e with no wing in front of it; all of it, if none is wide enough for a door. */
function besideWing(b: Ctx["b"], F: Frame, p: number, e: number): [number, number] {
  if (b.parts.length < 2) return [p, e];
  let from = p, to = p, at = p;
  for (let u = p; u <= e; u += 0.2) {
    if (wingAt(b, F, u) > -Infinity) at = u + 0.2;
    else if (u - at > to - from) { from = at; to = u; }
  }
  return to - from < 1.6 || to - from > e - p - 0.4 ? [p, e] : [from, to];
}

/** Does this place lie in the room behind a shop front of the house? */
export const inShop = (b: Ctx["b"], x: number, z: number): boolean => b.parts.some((p) => p.y0 <= b.base + 0.5 && p.edges?.some((e, i) => {
  if (e.k !== "street" || !e.shop) return false;
  const r = p.ring, j = ((i + 1) * 2) % r.length, G = Frame.between(r[i * 2], r[i * 2 + 1], r[j], r[j + 1]), u = (x - G.ox) * G.tx + (z - G.oz) * G.tz, d = -((x - G.ox) * G.nx + (z - G.oz) * G.nz);
  return u > 0.2 && u < G.len - 0.2 && d > 0.3 && d < 6.2;
}));

/**
 * The shop of another front in whose room these panes would stand, round the corner: it has windows to both streets, one name and one door. Its key, null where there is none.
 * Else one would look through a door into the recess of the next and from there into a room that can't be there.
 */
function corner(x: Ctx, F: Frame, u0: number, u1: number): number | null {
  for (const o of x.shops ?? []) {
    const G = o.F;
    if (G === F || Math.abs(F.tx * G.tx + F.tz * G.tz) > 0.8) continue;
    for (const u of [u0 + 0.4, u1 - 0.4]) {
      const px = F.x(u, 0) - G.ox, pz = F.z(u, 0) - G.oz, a = px * G.tx + pz * G.tz, d = -(px * G.nx + pz * G.nz);
      if (d > -0.2 && d < 5.6 && a > o.u0 - 1.4 && a < o.u1 + 1.4) return o.key;
    }
  }
  return null;
}

/** Is the ground before this wall a yard shut in by the house itself? Whichever way one looks from it (at u), there is the house again. */
export function shutIn(b: Ctx["b"], F: Frame, u: number): boolean {
  const x = F.x(u, 0), z = F.z(u, 0);
  for (let k = 0; k < 8; k++) {
    const a = ((k + 0.5) / 8 - 0.5) * Math.PI * 0.94, dx = F.nx * Math.cos(a) + F.tx * Math.sin(a), dz = F.nz * Math.cos(a) + F.tz * Math.sin(a);
    let hit = false;
    for (let t = 0.4; t < 14 && !hit; t += 0.4) hit = b.parts.some((p) => p.y0 <= b.base + 0.5 && inside(p.ring, x + dx * t, z + dz * t) && !p.holes?.some((h) => inside(h, x + dx * t, z + dz * t)));
    if (!hit) return false;
  }
  return true;
}

/**
 * Does another street front of the house stand in front of this piece of wall, so near that its shop reaches back to here? 1: yes, with open ground between them.
 * 2: yes, and between them is the inside of the house or a yard that nobody can look into: the room of that shop goes on through here, and there is no wall.
 */
function within(b: Ctx["b"], F: Frame, u0: number, u1: number): 0 | 1 | 2 {
  let found: 0 | 1 | 2 = 0;
  for (const p of b.parts) {
    const n = p.ring.length / 2;
    if (p.y0 > b.base + 0.5) continue;
    for (let i = 0; i < n; i++) {
      if (p.edges?.[i]?.k !== "street") continue;
      const j = (i + 1) % n, ax = p.ring[i * 2] - F.ox, az = p.ring[i * 2 + 1] - F.oz, bx = p.ring[j * 2] - F.ox, bz = p.ring[j * 2 + 1] - F.oz;
      const a = ax * F.tx + az * F.tz, c = bx * F.tx + bz * F.tz, wa = ax * F.tz - az * F.tx, wc = bx * F.tz - bz * F.tx, w = (wa + wc) / 2;
      // walls run the same way round, so one that looks the same way has the same direction
      if (c - a < 0.5 || Math.abs(wc - wa) > (c - a) * 0.35 || w < 0.3 || w > 6.3) continue;
      const lo = Math.max(a, u0), hi = Math.min(c, u1);
      if (hi - lo < 0.4) continue;
      const x = F.x((lo + hi) / 2, w / 2), z = F.z((lo + hi) / 2, w / 2);
      if (!b.parts.some((q) => q.y0 <= b.base + 0.5 && inside(q.ring, x, z)) && !shutIn(b, F, (lo + hi) / 2)) return 1;
      found = 2;
    }
  }
  return found;
}

/**
 * A house too large to have its joinery everywhere has it only around whoever looks (`buildTile`), only in some of its slabs (index.ts `slabs`), or both: is this piece of a wall wholly
 * outside the band of those slabs, or farther away than that from the eye?
 */
function beyond(x: Ctx, F: Frame, u0: number, u1: number): boolean {
  const e = x.eye;
  if (!e) return false;
  if (e.length > 3) {
    const [dx, , dz, lo, hi] = e as readonly number[], a = F.x(u0, 0) * dx + F.z(u0, 0) * dz, b = F.x(u1, 0) * dx + F.z(u1, 0) * dz;
    if (Math.max(a, b) < lo - 6 || Math.min(a, b) > hi + 6) return true;
    if (e.length === 5) return false;
  }
  const [ex, ez, reach] = e.length === 8 ? [e[5], e[6], e[7]] : e, u = clamp((ex - F.ox) * F.tx + (ez - F.oz) * F.tz, u0, u1);
  return Math.hypot(F.x(u, 0) - ex, F.z(u, 0) - ez) > reach;
}

/** A rain pipe is painted like the trim or like the wall it runs down, never made of what the wall is made of. */
function pipeMat(wall: Mat, trim: Mat, like: boolean): Mat {
  if (!like) return trim;
  const bare: Partial<Record<number, readonly number[]>> = { [L.brickred]: [118, 66, 50], [L.brickdark]: [74, 52, 45], [L.brickbuff]: [172, 148, 114] }, c = bare[wall.layer] ?? [wall.r, wall.g, wall.b];
  return { layer: L.trim, r: c[0], g: c[1], b: c[2], wear: 0.25 };
}

/** A garage that no drive could reach (pipeline/buildings_doors.py). */
const isShut = (b: Ctx["b"], F: Frame, u: number): boolean => !!b.shut?.some((p) => Math.abs(p[0] - F.x(u, 0)) < 0.3 && Math.abs(p[1] - F.z(u, 0)) < 0.3);

/**
 * Where near `c`, between `lo` and `hi`, a garage door `gw` wide has a drive straight out to the kerb (`reach`) in which no real tree, meter, sign post, lamp, pole or hydrant stands
 * (`keep`, pipeline/buildings_drives.py), as wide as the door and the thing's half-size and 5 cm, and that keeps clear of the garages already there: `c` itself if it has one, null if nowhere.
 */
function driveAt(b: Ctx["b"], F: Frame, c: number, gw: number, lo: number, hi: number, reach: number | undefined, taken: { u0: number; u1: number }[]): number | null {
  const K = b.keep;
  if (!K?.length) return c;
  // the kerb of the edge is measured at its middle and may lie a little farther out at the door; the other side of the street is farther still
  const out = Math.min(reach ?? 15, 15) + 2;
  const free = (x: number) =>
    !taken.some((g) => x + gw / 2 > g.u0 - 0.3 && x - gw / 2 < g.u1 + 0.3) &&
    !K.some(([X, Z, h]) => { const dx = X - F.ox, dz = Z - F.oz, u = dx * F.tx + dz * F.tz, w = dx * F.tz - dz * F.tx; return w > -0.1 && w < out && u > x - gw / 2 - h - 0.05 && u < x + gw / 2 + h + 0.05; });
  if (free(c)) return c;
  for (let s = 0.1; s <= hi - lo + 1e-6; s += 0.1) for (const x of [c - s, c + s]) if (x >= lo - 1e-6 && x <= hi + 1e-6 && free(x)) return x;
  return null;
}

function commercial(x: Ctx, k: Look, f: Front, floors: number[], n: number, top: number): void {
  const { s, b, c, r } = x, { F, w } = f, len = F.len, f0 = floors[0], st = b.style;
  gridWall(x, k, F, floors, n, top, Math.max(f0, f.bottom), true, 0);
  if (!f.grounded) { if (f.bottom < f0) { s.use(c.body); s.front(F, 0, len, f.bottom, f0); } return; }
  // ---- ground floor
  const H = f0 - f.gmax, retail = w.shop || b.use === "retail" || b.use === "mixed" || (st === "storefront"), parking = b.use === "parking";
  const bw = st === "tower_glass" ? 6 : st === "tower_stone" ? 5.2 : st === "office_mid" ? 6.4 : st === "civic" ? 3.8 : st === "warehouse" ? 4.8 : 4.8;
  const nb = Math.max(1, Math.round(len / bw)), cw = len / nb, pw = Math.min(cw * 0.3, st === "storefront" ? 0.45 : st === "tower_glass" ? 0.5 : 0.8), baseM = c.base, topV = f0 - (st === "storefront" || st === "warehouse" ? 0.2 : 0.4);
  const ops: Op[] = [];
  // a wall to a shut-in yard, behind a shop: only that shop shows it, right in its room
  const lost = (u: number) => inShop(b, F.x(u, 0), F.z(u, 0)) && shutIn(b, F, u);
  const lobby = f.main && len > 9 && st !== "storefront" ? Math.floor(nb / 2) : -1;
  for (let i = 0; i < nb; i++) {
    const u0 = i * cw + pw / 2, u1 = (i + 1) * cw - pw / 2, g0 = f.gnd(u0), g1 = f.gnd(u1), g = Math.max(g0, g1), h = topV - g;
    const hole = (v0: number, v1: number) => ops.push({ u0, u1, v0, v1, kind: 0, trim: "none", rev: 0, key: 0, hole: true });
    if (h < 2.3 || H < -3) {
      if (h > 1.2) ops.push({ u0: (u0 + u1) / 2 - 0.7, u1: (u0 + u1) / 2 + 0.7, v0: g + 0.4, v1: g + h - 0.2, kind: SASH.fixed, trim: "none", rev: 0.15, key: f.key + i, use: USE.service });
      continue;
    }
    if (i === lobby || (st === "civic" && i === Math.floor(nb / 2))) {
      const hd = Math.min(g + 4.2, topV);
      hole(Math.min(g0, g1) - 0.6, hd);
      lobbyDoor(x, k, f, u0, u1, g, hd);
    } else if ((parking || (st === "warehouse" && !retail && r(f.key + i) < 0.4)) && !isShut(b, F, (u0 + u1) / 2) && driveAt(b, F, (u0 + u1) / 2, Math.min(u1 - u0, 3.8), 0, 0, w.d, []) !== null) {
      const rw = Math.min(u1 - u0, 3.8), uc = (u0 + u1) / 2, v1 = Math.min(g + 3.3, topV);
      ops.push({ u0: uc - rw / 2, u1: uc + rw / 2, v0: g, v1, kind: 0, trim: "none", rev: 0, key: 0, hole: true });
      probe.on?.({ kind: "garage", F, u0: uc - rw / 2, u1: uc + rw / 2, y: g, out: 0, foot: g, bottom: g, kerb: f.w.d, steps: false, porch: false });
      garageDoor(k, F, uc - rw / 2, uc + rw / 2, g, v1, 0.35, 3, garagePaint(b.district, r(f.key + i + 147), r(f.key + i + 148), true) ?? [120, 122, 120], c.trim);
      s.layer = L.concrete; s.r = 150; s.g = 148; s.b = 142;
      s.flat(F, uc - rw / 2, uc + rw / 2, -0.38, 0, g, true, 0.7);
    } else if (retail || (st === "tower_glass" || st === "office_mid") && r(26) < 0.75) {
      const inner = lost(u0) || lost(u1) ? 2 : within(b, F, u0, u1);
      if (inner !== 1) hole(Math.min(g0, g1) - 0.5, topV);
      if (!inner) {
        // two fronts at a corner are one shop
        const side = corner(x, F, u0, u1), key = side ?? f.key + i;
        (x.shops ??= []).push({ F, u0, u1, key });
        shopFront(beyond(x, F, u0, u1) ? { ...k, fine: false } : k, F, { u0, u1, g0, g1, top: topV, key, sign: retail, side: side !== null }, baseM, st === "storefront" ? c.accent : baseM);
      }
    } else {
      const ww = Math.min(u1 - u0 - 0.3, st === "warehouse" ? 3.4 : st === "civic" ? 1.6 : 2.4), uc = (u0 + u1) / 2, v0 = g + 1.15, v1 = Math.min(topV - 0.2, v0 + 2.8);
      if (v1 - v0 > 0.6) ops.push({ u0: uc - ww / 2, u1: uc + ww / 2, v0, v1, kind: st === "warehouse" ? SASH.industrial : SASH.casement, trim: st === "civic" ? "stone" : "none", rev: 0.28, key: f.key + 40 + i, arch: st === "civic" && r(28) < 0.6 && v1 - v0 > ww });
    }
  }
  // no piers inside a shop either
  const pier = (i: number) => [clamp(i * cw - pw / 2, 0, len), clamp(i * cw + pw / 2, 0, len)], gone = Array.from({ length: nb + 1 }, (_, i) => { const [u0, u1] = pier(i); return u1 - u0 > 0.05 && (lost((u0 + u1) / 2) || within(b, F, u0 - 0.01, Math.max(u1, u0 + 0.42)) === 2 && within(b, F, Math.min(u0, u1 - 0.42), u1 + 0.01) === 2); });
  gone.forEach((q, i) => { if (q) { const [u0, u1] = pier(i); ops.push({ u0, u1, v0: Math.min(f.gnd(u0), f.gnd(u1)) - 0.5, v1: topV, kind: 0, trim: "none", rev: 0, key: 0, hole: true }); } });
  ops.sort((p, o) => p.u0 - o.u0);
  strip(k, F, 0, len, f.bottom, f0, ops, baseM, 0, 0.8, 1);
  // bars over the street floor's windows of works and offices, as on the houses round them
  if (k.hi && r(f.key + 118) < (BARS[b.district ?? ""] ?? 0) * (st === "warehouse" || st === "commercial_old" ? 1.2 : 0.6)) {
    const sort = Math.floor(r(f.key + 119) * 3);
    for (const o of ops) if (!o.hole && o.use !== USE.service && o.v1 - o.v0 > 0.45 && o.u1 - o.u0 < 3.6 && o.v0 - f.gnd((o.u0 + o.u1) / 2) < 2.3) guard(k, F, o.u0, o.u1, o.v0, o.v1, 0, sort);
  }
  // ---- fire escape: rooms and hotels over the shops of an old commercial house, from the first storey over them
  if (st === "commercial_old" && n >= 2 && len > 7 && r(58) < 0.65 && b.escape !== 0) {
    const m = len * (r(59) < 0.5 ? 0.5 : r(59) < 0.75 ? 0.3 : 0.7), h = Math.min(1.7, m - 0.3, len - m - 0.3);
    let high = -Infinity;
    for (let u = m - h; u <= m + h + 1e-6; u += h / 4) high = Math.max(high, f.gnd(u));
    const first = floors.findIndex((y, i) => i < n && y - 0.11 - high >= 2.8);
    if (h > 1.1 && first >= 0 && first < n - 1) { escapes.on?.(F, m - h, m + h, floors[first] - 0.11, 1.0); fireEscape(k, F, m - h, m + h, floors, first, n - 1, r(60) < (b.district === "chinatown" ? 0.12 : 0.6) ? undefined : { ...c.trim, wear: 0.6 }); }
  }
  if (!k.hi) return;
  s.use(st === "tower_glass" || st === "office_mid" ? c.body : c.trim);
  if (st !== "tower_glass" && st !== "warehouse") s.sweep(world(F, [0, 0, len, 0]), false, f0 - 0.3, scaleP(beltOf(k), 1.2, 1.5), true);
  // plinths
  s.use(baseM);
  for (let i = 0; i <= nb; i++) { if (gone[i]) continue; const [u0, u1] = pier(i), g = Math.min(f.gnd(u0), f.gnd(u1)); s.box(F, u0, u1, g - 0.5, Math.max(f.gnd(u0), f.gnd(u1)) + 0.55, 0, 0.05, SIDES | F_TOP); }
}

/** Main door of an office, hotel or public building: glass and bronze in a deep opening. */
function lobbyDoor(x: Ctx, k: Look, f: Front, u0: number, u1: number, g: number, hd: number): void {
  const { s, c, b, r } = x, { F } = f, D = 0.9, y = g + 0.02, hall: Hall = { u0, u1, y, hd, D, g, inn: 0, ...hallOf(b, r(97)) };
  probe.on?.({ kind: "path", F, u0, u1, y, out: 0, foot: g, bottom: g, kerb: f.w.d, steps: false, porch: false });
  s.use(c.base);
  s.front(F, u0, u1, Math.min(f.gnd(u0), f.gnd(u1)) - 0.6, y, 0, 0.8);
  s.cross(F, u0, y - 0.6, hd, -D, 0, 1, 0.55, 0.9);
  s.cross(F, u1, y - 0.6, hd, -D, 0, -1, 0.55, 0.9);
  s.flat(F, u0, u1, -D, 0, hd, false, 0.5);
  s.layer = L.granite; s.r = 150; s.g = 146; s.b = 140;
  s.flat(F, u0, u1, -D, 0, y, true, 0.8);
  const marquee = b.use === "hotel" || (b.style === "commercial_old" && r(96) < 0.35), framed = !marquee && b.style !== "tower_glass" && b.style !== "office_mid", v = Math.min(hd - 0.2, y + 3.2);
  hallDoor(k, F, hall);
  if (k.fine) {
    if (marquee) marqueeF(k, F, u0, u1, v, 2.0, c.accent);
    else if (framed) hallFrame(k, F, u0, u1, y, hd);
    return;
  }
  if (!k.hi) return;
  if (marquee) marqueePlain(k, F, u0, u1, v, 1.8, c.accent);
  else if (framed) {
    s.use(c.trim);
    for (const u of [u0 - 0.28, u1]) s.box(F, u, u + 0.28, y, hd + 0.1, 0, 0.13, SIDES);
    s.box(F, u0 - 0.36, u1 + 0.36, hd + 0.1, hd + 0.36, 0, 0.24, ALL);
  }
}

function church(x: Ctx, k: Look, f: Front, part: Part, shape: RoofShape): void {
  const { s, c, r } = x, { F, w } = f, len = F.len, top = part.y1 + (shape.pitched ? 0 : 0.5), g = f.gmax, H = top - g, main = f.main && f.grounded;
  const nb = Math.max(1, Math.round(len / 4.2)), cw = len / nb, ops: Op[] = [], wh = clamp(H * 0.45, 1.5, 6), ww = clamp(wh * 0.32, 0.8, 1.6), v0 = g + clamp(H * 0.24, 1.4, 3.2);
  const mid = main ? Math.floor(nb / 2) : -1;
  for (let i = 0; i < nb; i++) {
    const uc = (i + 0.5) * cw;
    if (i === mid && nb % 2) { ops.push({ u0: uc - 1.1, u1: uc + 1.1, v0: f.bottom - 1, v1: g + 3.5, kind: 0, trim: "none", rev: 0, key: 0, hole: true }); portal(x, k, f, uc, g); continue; }
    ops.push({ u0: uc - ww / 2, u1: uc + ww / 2, v0, v1: Math.min(v0 + wh, top - 0.6), kind: SASH.lancet, trim: "stone", rev: 0.25, use: USE.church, arch: true, key: 700 + i });
  }
  strip(k, F, 0, len, f.bottom, top, ops, c.body, 0, 0.85, 0.95);
  // buttresses
  s.use(c.trim);
  for (let i = 0; i <= nb; i++) { const u = clamp(i * cw, 0.25, len - 0.25); s.box(F, u - 0.25, u + 0.25, f.bottom, g + H * 0.62, 0, 0.4, SIDES | F_TOP); s.box(F, u - 0.2, u + 0.2, g + H * 0.62, g + H * 0.86, 0, 0.2, SIDES | F_TOP); }
  if (shape.pitched) {
    const us = [0, len];
    for (const e of shape.fold) { const p = e(w.x0, w.z0), o = e(w.x1, w.z1); if (p * o < 0) us.splice(1, 0, (len * p) / (p - o)); }
    s.use(c.body);
    for (let i = 0; i + 1 < us.length; i++) s.frontSlant(F, us[i], us[i + 1], top, Math.max(top, shape.at(F.x(us[i], 0), F.z(us[i], 0))), top, Math.max(top, shape.at(F.x(us[i + 1], 0), F.z(us[i + 1], 0))));
    if (us.length > 2) {
      // round window in the gable
      const u = us[1], hh = shape.at(F.x(u, 0), F.z(u, 0)) - top;
      if (hh > 2.5) { const d = q(Math.min(2.2, hh * 0.4)); s.window(F, { kind: SASH.lancet | 16, use: USE.church, cw: q(d + 0.6, 0.05), ch: q(d + 0.6), ww: d, wh: d, sill: 0.3, casing: 0.15, reveal: 0, seed: Math.floor(r(82) * 255), trim: c.trimRgb, sash: c.sash }, u - d / 2 - 0.2, u + d / 2 + 0.2, top + 0.3, top + d + 0.7, 0.02, u - q(d + 0.6, 0.05) / 2, top + 0.2); }
    }
  }
}

function portal(x: Ctx, k: Look, f: Front, uc: number, g: number): void {
  const { s, c } = x, { F } = f, D = 0.8;
  probe.on?.({ kind: "path", F, u0: uc - 1.1, u1: uc + 1.1, y: g + 0.05, out: 0, foot: g, bottom: g, kerb: f.w.d, steps: false, porch: false });
  s.use(c.body);
  s.cross(F, uc - 1.1, f.bottom, g + 3.5, -D, 0, 1, 0.5, 0.9); s.cross(F, uc + 1.1, f.bottom, g + 3.5, -D, 0, -1, 0.5, 0.9);
  s.flat(F, uc - 1.1, uc + 1.1, -D, 0, g + 3.5, false, 0.5);
  s.front(F, uc - 1.1, uc + 1.1, g, g + 3.5, -D, 0.7, 0.5);
  s.layer = L.concrete; s.r = 170; s.g = 166; s.b = 158;
  s.box(F, uc - 1.1, uc + 1.1, f.bottom, g + 0.05, -D, 0.02, F_FRONT | F_TOP);
  for (const e of [-0.52, 0.52]) door(k, F, uc + e, g + 0.06, -D + 0.03, 1, [92, 56, 34], 1.0, 2.7, 0.8);
  if (!k.hi) return;
  s.use(c.trim);
  for (const u of [uc - 1.4, uc + 1.1]) s.box(F, u, u + 0.3, f.bottom, g + 3.6, 0, 0.14, SIDES);
  pediment(s, F, uc - 1.6, uc + 1.6, g + 3.6, 1.0, 0, 0.35);
  s.box(F, uc - 1.6, uc + 1.6, g + 3.5, g + 3.62, 0, 0.35, ALL);
}
