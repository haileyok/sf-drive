/** Doors of offices, hotels and big blocks of flats: glass and metal in a deep opening, and the hall behind it. */
import { furniture } from "./furniture";
import { BARE, BOARD, FURNISHED, HALL, L, SASH, SPILL, USE } from "./layers";
import { FRAMES, type Look, q } from "./parts";
import { FRAME, crownOver, metal, ring } from "./relief";
import { F_BOTTOM, F_FRONT, F_LEFT, F_RIGHT, F_TOP, type Frame, type Mat, type WinSpec } from "./sink";
import type { Building } from "./types";

const ALL = F_FRONT | F_TOP | F_BOTTOM | F_LEFT | F_RIGHT, SIDES = F_FRONT | F_LEFT | F_RIGHT;
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const BRASS = metal(198, 166, 108, 0.3), STEEL = metal(176, 178, 180, 0.3);

/** Which of the three halls a house has (HALL, layers.ts), and the colour of its door: bronze, steel or dark paint. */
export function hallOf(b: Building, r: number): { byte: number; frame: readonly number[]; bare: boolean; /** panels and a crown on its side walls (`lining`) */ lined?: boolean } {
  const flats = b.use === "apartments" || b.use === "flats" || b.use === "mixed" && b.style !== "commercial_old", now = b.style === "tower_glass" || b.style === "office_mid";
  if (b.style === "apartment_old") return r < 0.75 || b.use === "hotel" ? { byte: HALL, frame: r < 0.4 ? [92, 76, 58] : [176, 150, 104], bare: true } : { byte: HALL + 2, frame: FRAMES[r < 0.9 ? 0 : 5], bare: false };
  const kind = b.use === "hotel" ? (now && r < 0.5 ? 1 : 0) : b.style === "warehouse" || flats ? 2 : now ? 1 : 0;
  // bare metal, but for the painted frames of flats and works
  return kind === 2 ? { byte: HALL + 2, frame: FRAMES[r < 0.6 ? 0 : r < 0.8 ? 2 : 3], bare: false } : now ? { byte: HALL + kind, frame: r < 0.3 ? [44, 45, 48] : [150, 152, 152], bare: true } : { byte: HALL + kind, frame: r < 0.6 ? [92, 76, 58] : [176, 150, 104], bare: true };
}

/** `y`: floor, `hd`: top of the opening, `D`: how far behind the wall the glass is, `inn`: how much of that is steps, `g`: the pavement. */
export interface Hall { g: number; inn: number; u0: number; u1: number; y: number; hd: number; D: number; byte: number; frame: readonly number[]; bare: boolean; /** panels and a crown on its side walls (`lining`) */ lined?: boolean }

/** What the shader has to know of a pane whose middle is at u: where it stands in the hall, how wide and high that is (as `inside` in shopPlan). */
function hallPane(o: Hall, u: number, w: number): Pick<WinSpec, "use" | "sill" | "casing" | "reveal" | "seed" | "ch" | "wh" | "cw" | "ww"> {
  const h = o.hd - o.y;
  return { use: USE.shop, sill: 0, casing: (128 + Math.round((u - (o.u0 + o.u1) / 2) * 10)) * 0.005, reveal: Math.round(wide(o) * 10) * 0.005, seed: o.byte, cw: q(w, 0.05), ww: q(w - 0.03), ch: Math.min(6.35, q(h + 0.4)), wh: Math.min(6.2, q(h - 0.02)) };
}
/** A hall is a little wider than its door. */
const wide = (o: Hall) => clamp(o.u1 - o.u0 + 0.7, 5, 9);

/** The glass wall with its door: panes that show the hall and a few bars, or made of its pieces. */
export function hallDoor(k: Look, F: Frame, o: Hall): void {
  if (k.fine) { hallF(k, F, o); return; }
  const { s } = k, { u0, u1, y, hd, D, frame: c } = o, w = u1 - u0, n = Math.max(2, Math.round(w / 1.05)), cw = w / n, m: Mat = { layer: L.trim, r: c[0], g: c[1], b: c[2], wear: 0.15 };
  s.use(m);
  for (let i = 0; i < n; i++) {
    const at = u0 + (i + 0.5) * cw, sp: WinSpec = { ...hallPane(o, at, cw), kind: SASH.transom, trim: c, sash: c[0] > 140 && c[2] > 140 ? 5 : c[0] < 70 ? 2 : 6 };
    s.window(F, sp, at - cw / 2, at + cw / 2, y, hd, -D, at - sp.cw / 2, y, 0.9, 0.6);
  }
  if (!k.hi) return;
  s.use(m);
  for (let i = 0; i <= n; i++) s.box(F, clamp(u0 + i * cw - 0.03, u0, u1), clamp(u0 + i * cw + 0.03, u0, u1), y, hd, -D, -D + 0.07, SIDES);
  if (hd - y > OVER) s.box(F, u0, u1, y + leafTop(o), y + leafTop(o) + 0.11, -D, -D + 0.07, F_FRONT | F_TOP | F_BOTTOM);
  for (let i = 0; i < n; i++) if (n < 4 || (i > 0 && i < n - 1)) { const u = u0 + (i + (i % 2 ? 0.12 : 0.88)) * cw; s.box(F, u - 0.018, u + 0.018, y + 0.7, y + 1.6, -D + 0.04, -D + 0.1, SIDES); }
}
/** An opening higher than that has a row of panes above the door. */
const OVER = 2.5, leafTop = (o: Hall): number => { const h = o.hd - o.y; return h > OVER ? Math.min(o.byte === HALL ? 2.4 : 2.32, h - 0.48) : h - 0.06; };

function hallF(k: Look, F: Frame, o: Hall): void {
  const { s } = k, { u0, u1, y, hd, D, byte, frame, g: low0 } = o, W = u1 - u0, H = hd - y, uc = (u0 + u1) / 2, old = byte === HALL, G = F.sub(u0, -D, u1, -D);
  const m: Mat = o.bare ? metal(frame[0] * 1.12, frame[1] * 1.12, frame[2] * 1.12, old ? 0.36 : 0.4) : { layer: L.trim, r: frame[0], g: frame[1], b: frame[2], wear: 0.12 };
  const furnished = furniture(s, G, byte, W / 2, y, Math.round(wide(o) * 10) / 10, Math.max(3, H + 0.35), null, 0, 0.05, [0, W]), g = 0.035;
  const pane = (a: number, b: number, v0: number, v1: number) => {
    if (b - a < 0.05 || v1 - v0 < 0.05) return;
    const at = (a + b) / 2, sp: WinSpec = { ...hallPane(o, u0 + at, b - a), kind: SASH.shop | BARE | (furnished ? FURNISHED : 0), trim: frame, sash: 5, turn: 0, deep: 0.02 };
    s.window(G, sp, a, b, v0, v1, g, at - sp.cw / 2, y, 0.85, 0.6);
  };
  // one leaf or two in the middle, fixed panes beside them, a row of panes above
  const post = old ? 0.07 : 0.05, two = W > 1.75, lw = clamp((W - 2 * post) / (two ? 2 : 1), 0.7, old ? 1.0 : 0.95), zone = (two ? 2 : 1) * lw, z0 = (W - zone) / 2, z1 = z0 + zone, over = H > OVER, dh = leafTop(o), bar = old ? 0.13 : 0.08, side = z0 > 0.3;
  const cuts = [0];
  if (side) { const n = Math.max(1, Math.round((z0 - post) / 1.25)); for (let i = 1; i <= n; i++) cuts.push(((z0 - post / 2) * i) / n); for (let i = 0; i <= n; i++) cuts.push(W - ((z0 - post / 2) * (n - i)) / n); } else cuts.push(W);
  s.use(m);
  // what is left beside a door in a narrow opening
  if (!side && z0 > 0.004) { s.bevel(G, 0, z0, y, hd, 0, 0.09, 0.005, SIDES, 0.8); s.bevel(G, z1, W, y, hd, 0, 0.09, 0.005, SIDES, 0.8); }
  if (side) for (const [i, c] of cuts.entries()) { const e = i === 0 ? [0, post] : i === cuts.length - 1 ? [W - post, W] : [c - post / 2, c + post / 2]; s.bevel(G, e[0], e[1], y, hd, 0, 0.1, 0.006, SIDES, 0.85); }
  s.bevel(G, 0, W, hd - 0.06, hd, 0, 0.095, 0.005, F_FRONT | F_BOTTOM, 0.7);
  if (over) { s.bevel(G, 0, W, y + dh, y + dh + bar, 0, 0.13, 0.008, ALL, 0.88); if (old) s.bevel(G, 0, W, y + dh + 0.03, y + dh + bar - 0.03, 0.13, 0.142, 0.005, ALL, 0.9); }
  const foot = old ? 0.42 : 0.1;
  for (let i = 0; i + 1 < cuts.length; i++) {
    const a = cuts[i], b = cuts[i + 1], door = side && a < W / 2 && b > W / 2;
    if (over) {
      pane(a + (i ? 0 : post * 0.4), b, y + dh + bar - 0.01, hd - 0.05);
      if (old) {
        // upright bars before the panes above, held by a rail
        s.use(m); const n = Math.max(2, Math.round((b - a) / 0.17)), v0 = y + dh + bar - 0.005, v1 = hd - 0.055, vm = v0 + (v1 - v0) * 0.72;
        for (let j = 1; j < n; j++) s.bevel(G, a + ((b - a) * j) / n - 0.007, a + ((b - a) * j) / n + 0.007, v0, v1, g + 0.012, g + 0.03, 0.003, SIDES, 0.85);
        s.bevel(G, a, b, vm - 0.012, vm + 0.012, g + 0.01, g + 0.036, 0.004, F_FRONT | F_TOP | F_BOTTOM, 0.85);
      }
    }
    if (door || !side) continue;
    const top = over ? y + dh + 0.01 : hd - 0.05;
    pane(a, b, y + foot - 0.01, top);
    s.use(m);
    s.bevel(G, a, b, y, y + foot, 0, 0.075, 0.006, F_FRONT | F_TOP, 0.8);
    if (old) ring(s, G, a + post * 0.9, b - post * 0.9, y + 0.07, y + foot - 0.06, 0.075, FRAME, false, 0.85);
  }
  // the leaves
  const st = old ? 0.105 : 0.055, low = old ? 0.3 : 0.1, gap = 0.004;
  // what the leaves close against: without it the day shines through the slits round them
  s.use({ layer: L.trim, r: 22, g: 21, b: 20, wear: 0.2 });
  for (const [a, b, v0, v1] of [[z0 - 0.002, z0 + 0.018, y, y + dh], [z1 - 0.018, z1 + 0.002, y, y + dh], [z0, z1, y + dh - 0.018, y + dh + 0.002], ...(two ? [[z0 + lw - 0.018, z0 + lw + 0.018, y, y + dh]] : [])]) s.box(G, a, b, v0, v1, 0, 0.01, F_FRONT);
  for (let i = 0; i < (two ? 2 : 1); i++) {
    const a = z0 + i * lw + gap, b = a + lw - 2 * gap, v0 = y + 0.012, v1 = y + dh - gap, w0 = 0.012, w1 = 0.062, meet = i ? a : b, turn = two && i ? 1 : -1;
    pane(a + st - 0.008, b - st + 0.008, v0 + low - 0.008, v1 - st + 0.008);
    s.use(m);
    s.bevel(G, a, a + st, v0, v1, w0, w1, 0.006, SIDES, 0.86); s.bevel(G, b - st, b, v0, v1, w0, w1, 0.006, SIDES, 0.86);
    s.bevel(G, a + st - 0.008, b - st + 0.008, v0, v0 + low, w0, w1, 0.006, F_FRONT | F_TOP, 0.8); s.bevel(G, a + st - 0.008, b - st + 0.008, v1 - st, v1, w0, w1, 0.006, F_FRONT | F_BOTTOM, 0.8);
    const x = meet + turn * (st * 0.5 + (old ? 0 : 0.035));
    if (old) {
      // where feet push it, and where hands do
      s.use(BRASS);
      s.bevel(G, a + 0.03, b - 0.03, v0 + 0.03, v0 + low - 0.05, w1, w1 + 0.003, 0.0015, ALL, 0.82);
      s.bevel(G, x - 0.034, x + 0.034, y + 0.93, y + 1.33, w1, w1 + 0.004, 0.002, ALL, 0.92);
      s.shaft(G.x(x, w1 + 0.052), G.z(x, w1 + 0.052), 0.0125, 0.0125, y + 0.96, y + 1.3, 10, true);
      for (const v of [0.99, 1.27]) s.bar(G.x(x, w1), y + v, G.z(x, w1), G.x(x, w1 + 0.052), y + v, G.z(x, w1 + 0.052), 0.016);
    } else {
      s.use(STEEL);
      const v = o.bare ? [0.35, 1.95] : [0.75, 1.45];
      s.shaft(G.x(x, w1 + 0.06), G.z(x, w1 + 0.06), 0.016, 0.016, y + v[0], y + v[1], 12, true);
      for (const e of [v[0] + 0.14, v[1] - 0.14]) s.bar(G.x(x, g), y + e, G.z(x, g), G.x(x, w1 + 0.06), y + e, G.z(x, w1 + 0.06), 0.014);
    }
  }
  s.use(old ? BRASS : STEEL);
  s.bevel(G, z0, z1, y, y + 0.012, 0, 0.13, 0.004, F_FRONT | F_TOP, 0.8);
  // a mat before it, sunk in its frame
  const a = Math.max(u0 + 0.15, u0 + z0 - 0.2), b = Math.min(u1 - 0.15, u0 + z1 + 0.2), P = (u: number, d: number, v: number) => [F.x(u, d), v, F.z(u, d)];
  const front = -o.inn - 0.12;
  if (D - o.inn > 0.7) {
    s.use({ layer: L.concrete, r: 34, g: 33, b: 33, wear: 0.9 }); s.flat(F, a, b, -D + 0.17, front, y + 0.006, true, 0.7);
    s.use(old ? BRASS : STEEL);
    for (const [p, e, c, d] of [[a - 0.02, b + 0.02, -D + 0.15, -D + 0.17], [a - 0.02, b + 0.02, front, front + 0.02], [a - 0.02, a, -D + 0.17, front], [b, b + 0.02, -D + 0.17, front]]) s.flat(F, p, e, c, d, y + 0.008, true, 0.8);
  }
  // lamps in the ceiling of the recess, and what the hall throws on its sides and on the pavement
  const n = Math.max(1, Math.round(W / 1.7)), r = 0.055;
  for (let i = 0; i < n; i++) {
    const u = u0 + (W * (i + 0.5)) / n;
    s.use(m); s.lathe(F.x(u, -D * 0.45), F.z(u, -D * 0.45), hd - 0.014, [r + 0.012, 0, r + 0.02, 0.004, r + 0.022, 0.014], 14, 0.8);
    s.use({ layer: L.names0, r: 235, g: 230, b: 220, wear: 0 }); s.mark = BOARD.lens * 32 + (old ? 2 : 7) * 4 + 3;
    s.flat(F, u - r * 0.75, u + r * 0.75, -D * 0.45 - r * 0.75, -D * 0.45 + r * 0.75, hd - 0.012, false); s.mark = -1;
  }
  // the light lies before everything that stands out from the walls: panels, rail and crown were black at night
  // not even: the lamps shine down, so the sides are brightest high up and towards the door, the ceiling round them dim (it was a flat cream lightbox)
  const lit = (p: number[], strength: number | number[]) => s.spill(SPILL.near, p, [0, 0, 0, 0, 0, 0, 0, 0], byte, 0, [0, 0, 0], strength), d0 = -D + 0.11, e = o.lined ? 0.04 : 0.012, c = o.lined ? 0.08 : e, top = o.lined ? hd - 0.1 : hd, over_ = hd - 0.012;
  const mid = y + Math.min(1.3, (top - y) * 0.5), lo = [0.08, 0.2, 0.32, 0.2], hi = [0.2, 0.4, 0.52, 0.32];
  s.use({ layer: L.trim, r: 170, g: 165, b: 156, wear: 0.2 });
  for (const [v0, v1, k] of [[y, mid, lo], [mid, top, hi]] as const) {
    lit([...P(u0 + e, 0, v0), ...P(u0 + e, 0, v1), ...P(u0 + e, d0, v1), ...P(u0 + e, d0, v0)], [k[0], k[1], k[2], k[3]]);
    lit([...P(u1 - e, d0, v0), ...P(u1 - e, d0, v1), ...P(u1 - e, 0, v1), ...P(u1 - e, 0, v0)], [k[3], k[2], k[1], k[0]]);
  }
  if (o.lined) {
    lit([...P(u0 + e, 0, top), ...P(u0 + c, 0, over_), ...P(u0 + c, d0, over_), ...P(u0 + e, d0, top)], [0.4, 0.4, 0.5, 0.5]);
    lit([...P(u1 - e, d0, top), ...P(u1 - c, d0, over_), ...P(u1 - c, 0, over_), ...P(u1 - e, 0, top)], [0.5, 0.5, 0.4, 0.4]);
  }
  lit([...P(u0 + c, d0, over_), ...P(u0 + c, 0, over_), ...P(u1 - c, 0, over_), ...P(u1 - c, d0, over_)], [0.24, 0.13, 0.13, 0.24]);
  lit([...P(u0, -o.inn, y + 0.02), ...P(u0, d0, y + 0.02), ...P(u1, d0, y + 0.02), ...P(u1, -o.inn, y + 0.02)], [0.28, 0.5, 0.5, 0.28]);
  s.use({ layer: 0, r: 132, g: 128, b: 122, wear: 0 });
  const p0 = u0 - 1.6, p1 = u1 + 1.6, v = low0 + 0.035, out = 4.6;
  s.spill(SPILL.ground, [...P(p0, out, v), ...P(p0, 0.02, v), ...P(p1, 0.02, v), ...P(p1, out, v)], [p0 - uc, out, p0 - uc, 0.02, p1 - uc, 0.02, p1 - uc, out], byte, 0, [W, y - low0 + 0.1, hd - low0]);
}

/** Stone or painted frame around it, and a cornice on top. */
export function hallFrame(k: Look, F: Frame, u0: number, u1: number, y: number, hd: number): void {
  const { s } = k, m = 0.28;
  s.use(k.c.trim);
  for (const u of [u0 - m, u1]) { s.bevel(F, u, u + m, y - 0.4, hd + 0.1, 0, 0.13, 0.006, SIDES, 0.95); ring(s, F, u + 0.05, u + m - 0.05, y + 0.42, hd - 0.04, 0.13, FRAME, false, 0.95); s.bevel(F, u - 0.015, u + m + 0.015, y - 0.4, y + 0.32, 0, 0.155, 0.008, ALL, 0.92); }
  s.bevel(F, u0 - m - 0.04, u1 + m + 0.04, hd + 0.1, hd + 0.4, 0, 0.16, 0.006, ALL, 0.95);
  ring(s, F, u0 - m + 0.06, u1 + m - 0.06, hd + 0.15, hd + 0.35, 0.16, FRAME, false, 0.95);
  crownOver(s, F, u0 - m - 0.04, u1 + m + 0.04, hd + 0.4, 0, 0.16, 0.2, 0.17);
}

/** Roofs over doors that the exporter dresses further (engine/export/houses.ts: the house's number on the front of the fascia): from u0 to u1, underside v, h high, D out. */
export const marquees: { on: ((o: { F: Frame; u0: number; u1: number; v: number; h: number; D: number }) => void) | null } = { on: null };

/**
 * The roof over the door of a hotel or an old office house where the look is not fine: a fascia of painted metal 0.36 m high and D out, a thin metal edge at its top and
 * bottom, two rods up to the wall, and lamps let into its underside every 0.9 m in two rows, that burn at night.
 */
export function marqueePlain(k: Look, F: Frame, u0: number, u1: number, v: number, D: number, face: Mat): void {
  const { s } = k, a = u0 - 0.4, b = u1 + 0.4, h = 0.36, paint: Mat = { ...face, layer: L.trim, wear: Math.min(face.wear, 0.12) };
  s.use(paint); s.box(F, a, b, v, v + h, 0, D, ALL);
  s.use(face.r + face.g + face.b > 420 ? STEEL : BRASS);
  for (const [p, e] of [[v - 0.01, v + 0.03], [v + h - 0.03, v + h + 0.01]]) s.box(F, a - 0.01, b + 0.01, p, e, 0, D + 0.012, F_FRONT | F_LEFT | F_RIGHT | F_TOP | F_BOTTOM);
  s.use(metal(60, 62, 64, 0.4));
  for (const u of [a + 0.3, b - 0.3]) s.bar(F.x(u, 0.02), v + h + 1.4, F.z(u, 0.02), F.x(u, D - 0.25), v + h, F.z(u, D - 0.25), 0.02);
  const n = Math.max(2, Math.round((b - a) / 0.9)), r = 0.05;
  s.use({ layer: L.names0, r: 235, g: 230, b: 220, wear: 0 }); s.mark = BOARD.lens * 32 + 2 * 4 + 3;
  for (let i = 0; i < n; i++) for (const w of [D * 0.3, D * 0.72]) { const u = a + ((b - a) * (i + 0.5)) / n; s.flat(F, u - r, u + r, w - r, w + r, v - 0.004, false); }
  s.mark = -1;
  marquees.on?.({ F, u0: a, u1: b, v, h, D: D + 0.012 });
}

/** The roof over a hotel's door: a flat box on rods, lamps close together beneath it. */
export function marqueeF(k: Look, F: Frame, u0: number, u1: number, v: number, D: number, face: Mat): void {
  const { s } = k, a = u0 - 0.4, b = u1 + 0.4, h = 0.42;
  marquees.on?.({ F, u0: a, u1: b, v, h, D: D + 0.014 });
  s.use(face); s.bevel(F, a, b, v, v + h, 0, D, 0.012, ALL);
  s.use(BRASS);
  for (const [p, e] of [[v - 0.012, v + 0.035], [v + h - 0.035, v + h + 0.012]]) s.bevel(F, a - 0.012, b + 0.012, p, e, 0, D + 0.014, 0.006, ALL);
  s.use(metal(150, 120, 74, 0.4));
  for (const u of [u0 + 0.1, u1 - 0.1]) { s.bar(F.x(u, 0.02), v + h + 1.5, F.z(u, 0.02), F.x(u, D - 0.25), v + h, F.z(u, D - 0.25), 0.024); s.bevel(F, u - 0.06, u + 0.06, v + h + 1.42, v + h + 1.58, 0, 0.03, 0.006, ALL); }
  const n = Math.max(3, Math.round((b - a) / 0.42)), m = Math.max(2, Math.round(D / 0.42)), r = 0.036;
  s.use({ layer: L.names0, r: 235, g: 230, b: 220, wear: 0 }); s.mark = BOARD.lens * 32 + 2 * 4 + 3;
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const u = a + ((b - a) * (i + 0.5)) / n, w = (D * (j + 0.5)) / m; s.flat(F, u - r, u + r, w - r, w + r, v - 0.004, false); }
  s.mark = -1;
}
