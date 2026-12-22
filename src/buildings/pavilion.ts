import type { Ctx } from "./building";
import { L } from "./layers";
import { type Wall, simplify, wallLength } from "./outline";
import { type Look, shopFront } from "./parts";
import { flatRoof, offsetRing } from "./roof";
import { F_BACK, F_BOTTOM, F_FRONT, F_LEFT, F_RIGHT, F_TOP, Frame, type Mat } from "./sink";
import type { Part } from "./types";

const STONE: Mat = { layer: L.ashlar, r: 224, g: 217, b: 203, wear: 0.3 }, STEEL: Mat = { layer: L.trim, r: 184, g: 187, b: 186, wear: 0.12 }, SOFFIT: Mat = { layer: L.trim, r: 232, g: 230, b: 224, wear: 0.08 };
/** Names on the sign boards whose room is the usual cafe (SHOP_ROOMS, LOOK_OF in layers.ts). */
const CAFES = [26, 28, 30, 33, 34, 36];
const SLAB = 0.26, OVER = 0.18, POST = 0.055, SHADE = 1.5, COLUMN = 0.14;
const WHITE: Mat = { layer: L.trim, r: 228, g: 229, b: 226, wear: 0.1 };

/**
 * A cafe that stands free on a square: glass on all sides between slim posts of light grey steel (as both on Union Square), on a stone foot, under a thin flat roof; round grey
 * columns stand before the glass, and a sunshade of white slats on arms reaches out 1.5 m all round (as on the one of Bancarella). It carries no name.
 */
export function pavilion(x: Ctx, part: Part, outline: Wall[]): void {
  const { s, b, lod, r } = x, walls = simplify(outline, x.far ? 2.2 : 1.05);
  const eaves = part.y1 - SLAB, beam = eaves - 0.16, roof = offsetRing(walls, () => OVER);
  const k: Look = { s, c: x.c, hi: lod === 0, fine: x.fine, seed: b.seed, use: x.use, signs: [0, CAFES[Math.floor(r(31) * CAFES.length)]] };
  // people come in from the street, through the longest front there, and through one more if there is a second long one
  const ways = walls.filter((w) => wallLength(w) > 4.5).sort((p, q) => wallLength(q) * (q.k === "street" ? 2 : 1) - wallLength(p) * (p.k === "street" ? 2 : 1)).slice(0, 2);
  // which corners stand out (a column there, an arm on the diagonal) and which go in
  let area = 0;
  for (const w of walls) area += w.x0 * w.z1 - w.x1 * w.z0;
  const out = walls.map((b, i) => { const a = walls[(i + walls.length - 1) % walls.length]; return ((a.x1 - a.x0) * (b.z1 - b.z0) - (a.z1 - a.z0) * (b.x1 - b.x0)) * area > 0; });
  // how far a slat at 1 m out runs on past each end of its side (less than nothing where the corner goes in), so that the slats of two sides meet on the mitre whatever the angle
  const one = offsetRing(walls, () => 1), past = walls.map((w, j) => {
    const l = wallLength(w) || 1, tx = (w.x1 - w.x0) / l, tz = (w.z1 - w.z0) / l, k = (j + 1) % walls.length;
    return [-((one[2 * j] - w.x0) * tx + (one[2 * j + 1] - w.z0) * tz), (one[2 * k] - w.x1) * tx + (one[2 * k + 1] - w.z1) * tz];
  });
  for (const [j, w] of walls.entries()) {
    const F = Frame.between(w.x0, w.z0, w.x1, w.z1), low = Math.min(w.ga, w.gb, part.y0), [o0, o1] = past[j];
    if (x.far || F.len < 0.9) { s.use(STEEL); s.front(F, 0, F.len, low - 0.5, eaves); continue; }
    s.use(STEEL);
    s.front(F, 0, F.len, beam, eaves, 0, 0.6, 0.45);
    // one key for all sides: the foot is equally high all round, and the light inside is one
    shopFront(k, F, { u0: POST, u1: F.len - POST, g0: w.ga, g1: w.gb, top: beam, key: 0, sign: false, side: !ways.includes(w), steel: [STEEL.r, STEEL.g, STEEL.b] }, STEEL, STONE);
    if (lod === 2) continue;
    s.use(STONE);
    s.box(F, -0.09, F.len + 0.09, low - 0.5, Math.max(w.ga, w.gb) + 0.02, 0, 0.09);
    s.use(STEEL);
    const m = Math.max(1, Math.round(F.len / 2.9));
    for (let i = 0; i < m; i++) s.box(new Frame(F.x((F.len * i) / m, 0.0), F.z((F.len * i) / m, 0.0), F.tx, F.tz, 1), -POST, POST, low, eaves, i ? 0 : -POST, i ? 2 * POST : POST, F_FRONT | F_LEFT | F_RIGHT | F_BACK, 0.92);
    // columns before the glass, between them the arms of the sunshade, and its slats along the side
    const c = Math.max(1, Math.round(F.len / 3.6)), top = eaves - 0.04;
    for (let i = 0; i < c; i++) {
      const u = (F.len * i) / c;
      // at an outer corner the arm runs out on the diagonal, to where the slats meet
      const arm = i ? new Frame(F.x(u, 0), F.z(u, 0), F.nx, F.nz, SHADE + 0.06) : out[j] ? Frame.between(w.x0, w.z0, F.x(-o0 * (SHADE + 0.06), SHADE + 0.06), F.z(-o0 * (SHADE + 0.06), SHADE + 0.06)) : null;
      if (i) s.shaft(F.x(u, 0.24), F.z(u, 0.24), COLUMN, COLUMN, low - 0.1, top - 0.2, lod === 0 ? 14 : 8, false, 0.9);
      s.use(WHITE);
      if (arm) s.box(arm, 0, arm.len, top - 0.2, top, -0.04, 0.04, F_FRONT | F_BACK | F_RIGHT | F_BOTTOM, 0.9);
      s.use(STEEL);
    }
    s.use(WHITE);
    for (let d = 0.36; d < SHADE; d += lod === 0 ? 0.13 : 0.39) if (F.len + (o0 + o1) * d > 0.1) s.box(F, -o0 * d, F.len + o1 * d, top - 0.07, top - 0.01, d - 0.012, d + 0.012, F_FRONT | F_BACK | F_BOTTOM, 0.95);
    // the edge: its outer side to the mitre where the corner stands out, its inner side where it goes in, so that the two meet without a slit
    const e = SHADE + 0.06, e0 = o0 * (o0 > 0 ? e : SHADE), e1 = o1 * (o1 > 0 ? e : SHADE);
    if (F.len + e0 + e1 > 0.1) s.box(F, -e0, F.len + e1, top - 0.12, top + 0.02, SHADE, e, F_FRONT | F_BACK | F_BOTTOM | F_TOP, 0.95);
  }
  // a column at each corner, out on the diagonal
  if (!x.far && lod < 2) {
    const corners = offsetRing(walls, () => 0.24);
    s.use(STEEL);
    for (let i = 0; i < corners.length; i += 2) if (out[i / 2]) s.shaft(corners[i], corners[i + 1], COLUMN, COLUMN, part.y0 - 0.1, eaves - 0.24, lod === 0 ? 14 : 8, false, 0.9);
  }
  // the roof: its edge a folded sheet with a drip, a shadow under it
  s.use(STEEL);
  s.sweep(roof, true, eaves, lod === 0 ? [-0.03, 0.03, -0.03, 0, 0, 0, 0, SLAB - 0.05, 0.02, SLAB - 0.045, 0.02, SLAB, -0.12, SLAB] : [0, 0, 0, SLAB, -0.12, SLAB]);
  flatRoof(s, offsetRing(walls, () => OVER - 0.02), undefined, eaves + (lod === 0 ? 0.03 : 0), SOFFIT, false);
  flatRoof(s, offsetRing(walls, () => OVER - 0.1), undefined, part.y1 - 0.04, x.c.roof);
}
