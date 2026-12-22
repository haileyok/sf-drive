import type { Ctx } from "./building";
import { L } from "./layers";
import { type Wall, simplify, wallLength } from "./outline";
import { type Look, shopFront } from "./parts";
import { flatRoof, offsetRing } from "./roof";
import { F_BACK, F_FRONT, F_LEFT, F_RIGHT, Frame, type Mat } from "./sink";
import type { Part } from "./types";

const STONE: Mat = { layer: L.ashlar, r: 224, g: 217, b: 203, wear: 0.3 }, STEEL: Mat = { layer: L.trim, r: 184, g: 187, b: 186, wear: 0.12 }, SOFFIT: Mat = { layer: L.trim, r: 232, g: 230, b: 224, wear: 0.08 };
/** Names on the sign boards whose room is the usual cafe (SHOP_ROOMS, LOOK_OF in layers.ts). */
const CAFES = [26, 28, 30, 33, 34, 36];
const SLAB = 0.26, OVER = 0.95, POST = 0.055;

/** A cafe that stands free on a square: glass on all sides between slim posts of light grey steel (as both on Union Square), on a stone foot, under a thin flat roof that reaches out over it. It carries no name. */
export function pavilion(x: Ctx, part: Part, outline: Wall[]): void {
  const { s, b, lod, r } = x, walls = simplify(outline, x.far ? 2.2 : 1.05);
  const eaves = part.y1 - SLAB, beam = eaves - 0.16, roof = offsetRing(walls, () => OVER);
  const k: Look = { s, c: x.c, hi: lod === 0, fine: x.fine, seed: b.seed, use: x.use, signs: [0, CAFES[Math.floor(r(31) * CAFES.length)]] };
  // people come in from the street, through the longest front there, and through one more if there is a second long one
  const ways = walls.filter((w) => wallLength(w) > 4.5).sort((p, q) => wallLength(q) * (q.k === "street" ? 2 : 1) - wallLength(p) * (p.k === "street" ? 2 : 1)).slice(0, 2);
  for (const w of walls) {
    const F = Frame.between(w.x0, w.z0, w.x1, w.z1), low = Math.min(w.ga, w.gb, part.y0);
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
  }
  // the roof: its edge a folded sheet with a drip, a shadow under it
  s.use(STEEL);
  s.sweep(roof, true, eaves, lod === 0 ? [-0.03, 0.03, -0.03, 0, 0, 0, 0, SLAB - 0.05, 0.02, SLAB - 0.045, 0.02, SLAB, -0.12, SLAB] : [0, 0, 0, SLAB, -0.12, SLAB]);
  flatRoof(s, offsetRing(walls, () => OVER - 0.02), undefined, eaves + (lod === 0 ? 0.03 : 0), SOFFIT, false);
  flatRoof(s, offsetRing(walls, () => OVER - 0.1), undefined, part.y1 - 0.04, x.c.roof);
}
