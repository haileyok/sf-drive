/**
 * Joinery for the fronts next to the camera: sashes, casings, crowns, panelled doors, stairs with nosings, turned posts, scrolled brackets.
 * Same places and outer sizes as the plain versions in parts.ts, so the change between the two is a matter of centimetres.
 * w is always the distance from the wall plane towards the street, u along the wall, v up.
 */
import { furniture } from "./furniture";
import { BARE, FURNISHED, L, METAL, SASH, SASH_COLORS, SASH_TABLE, USE, BOARD, SPILL } from "./layers";
import { AWNINGS, boardPlan, type Look, type Op, type Shop, q, ramp, shopPlan, shopProbe, shopSpill, signText, world } from "./parts";
import { rnd } from "./palette";
import { F_BACK, F_BOTTOM, F_FRONT, F_LEFT, F_RIGHT, F_TOP, Frame, type Mat, PLAIN_LOOK, SEEN, SHADE, SHADE_NEAR, SLIM, type Sink, type WinSpec } from "./sink";

const ALL = F_FRONT | F_TOP | F_BOTTOM | F_LEFT | F_RIGHT, SIDES = F_FRONT | F_LEFT | F_RIGHT;
/** Layers that are laid or cast, not joined: a panel or a board drawn in one of them shows its joints running across it. */
const MASONRY = [L.stucco, L.brickred, L.brickdark, L.brickbuff, L.brickpaint, L.ashlar, L.granite, L.concrete, L.boardform];
type Prof = readonly number[];

/** Crown mould of projection 1 and height 1: bead, cove, corona, cyma. */
const CROWN: Prof = [0, 0, 0.1, 0, 0.1, 0.08, 0.13, 0.13, 0.2, 0.19, 0.31, 0.23, 0.7, 0.24, 0.7, 0.5, 0.74, 0.52, 0.76, 0.6, 0.82, 0.7, 0.92, 0.77, 0.98, 0.86, 1, 0.97, -0.2, 1.03];
/** Belt and water table. */
export const BELT_F: Prof = [0, 0, 0.022, 0.004, 0.04, 0.02, 0.048, 0.042, 0.048, 0.1, 0.062, 0.106, 0.078, 0.122, 0.085, 0.142, 0.085, 0.168, 0, 0.2];
export const WATER_F: Prof = [0, 0, 0.03, 0, 0.03, 0.15, 0.036, 0.166, 0.052, 0.178, 0.078, 0.183, 0.078, 0.212, 0, 0.262];
export const scaled = (p: Prof, a: number, b: number): number[] => p.map((v, i) => (i & 1 ? v * b : v * a));
/** A profile of pairs with the points left out that lie within tol of the line between the ones kept (Douglas and Peucker); ends stay. sx, sy: metres per unit. */
export function thinProf(p: Prof, tol: number, sx = 1, sy = 1): number[] {
  const n = p.length / 2;
  if (n < 3 || tol <= 0) return [...p];
  const keep = new Uint8Array(n);
  keep[0] = keep[n - 1] = 1;
  const stack: [number, number][] = [[0, n - 1]];
  while (stack.length) {
    const [a, b] = stack.pop()!;
    const ax = p[a * 2] * sx, ay = p[a * 2 + 1] * sy, dx = p[b * 2] * sx - ax, dy = p[b * 2 + 1] * sy - ay, l = Math.hypot(dx, dy);
    let far = -1, most = tol;
    for (let i = a + 1; i < b; i++) {
      const px = p[i * 2] * sx - ax, py = p[i * 2 + 1] * sy - ay, d = l > 1e-9 ? Math.abs(px * dy - py * dx) / l : Math.hypot(px, py);
      if (d > most) { most = d; far = i; }
    }
    if (far >= 0) { keep[far] = 1; stack.push([a, far], [far, b]); }
  }
  const out: number[] = [];
  for (let i = 0; i < n; i++) if (keep[i]) out.push(p[i * 2], p[i * 2 + 1]);
  return out;
}
/** How finely a moulding is drawn at height y: within reach of the eyes as made, above them without what lies within SLIM.tolMid of a line, out of reach within SLIM.tol. */
const tolAt = (s: Sink, y: number) => (s.high(y) ? SLIM.tol : s.raised(y) ? SLIM.tolMid : 0);

export const metal = (r: number, g: number, b: number, rough: number): Mat => ({ layer: METAL, r, g, b, wear: rough });
const BRASS = metal(198, 166, 108, 0.3), STEEL = metal(176, 178, 180, 0.3), IRON: Mat = { layer: L.trim, r: 26, g: 26, b: 28, wear: 0.25 };
const sashMat = (k: Look): Mat => { const c = SASH_COLORS[k.c.sash]; return { layer: L.trim, r: c[0], g: c[1], b: c[2], wear: k.c.trim.wear }; };

/** Mouldings that run round a rectangle on the wall: profile of (distance inwards, height over w). `fill`: closes the middle. */
export function ring(s: Sink, F: Frame, u0: number, u1: number, v0: number, v1: number, w: number, p0: Prof, fill = true, ao = 1): void {
  const p = thinProf(p0, tolAt(s, v0) * 0.6), n = p.length / 2;
  if (u1 - u0 < 2.2 * p[p.length - 2] || v1 - v0 < 2.2 * p[p.length - 2]) { if (fill) s.front(F, u0, u1, v0, v1, w + p[1], ao, ao); return; }
  const Q = (u: number, v: number, d: number): [number, number, number] => [F.x(u, w + d), v, F.z(u, w + d)];
  s.only(SEEN, () => { for (let i = 0; i + 1 < n; i++) {
    const a = p[i * 2], d = p[i * 2 + 1], b = p[i * 2 + 2], e = p[i * 2 + 3], o = e < d ? ao * 0.82 : ao;
    s.quad(...Q(u0 + a, v0 + a, d), ...Q(u0 + b, v0 + b, e), ...Q(u1 - b, v0 + b, e), ...Q(u1 - a, v0 + a, d), o);
    s.quad(...Q(u0 + b, v1 - b, e), ...Q(u0 + a, v1 - a, d), ...Q(u1 - a, v1 - a, d), ...Q(u1 - b, v1 - b, e), o);
    s.quad(...Q(u0 + a, v0 + a, d), ...Q(u0 + a, v1 - a, d), ...Q(u0 + b, v1 - b, e), ...Q(u0 + b, v0 + b, e), o);
    s.quad(...Q(u1 - b, v0 + b, e), ...Q(u1 - b, v1 - b, e), ...Q(u1 - a, v1 - a, d), ...Q(u1 - a, v0 + a, d), o);
  } });
  const m = p[n * 2 - 2];
  if (fill) s.front(F, u0 + m, u1 - m, v0 + m, v1 - m, w + p[n * 2 - 1], ao, ao);
}
/** Raised field of a door panel, sunk behind the stiles. */
const FIELD: Prof = [0, 0, 0.004, -0.009, 0.014, -0.012, 0.022, -0.013, 0.052, -0.003];
/** Picture-frame moulding laid on a wall. */
export const FRAME: Prof = [0, 0, 0, 0.012, 0.006, 0.02, 0.018, 0.022, 0.026, 0.014, 0.034, 0.012, 0.04, 0.003, 0.04, 0];

/** Turned on an axis that points out of the wall: knobs, rosettes. Profile of (radius, height), from the wall outwards. */
export function boss(s: Sink, F: Frame, u: number, v: number, w: number, p0: Prof, n0: number, ao = 1): void {
  // above the eyes a rosette of a few centimetres needs neither twelve sides nor every step of its rings (a square plate stays square)
  const t = tolAt(s, v), plain = PLAIN_LOOK.on && s.high(v), p = plain && p0.length > 4 ? [p0[0], p0[1], p0[p0.length - 2], p0[p0.length - 1]] : thinProf(p0, t * 0.8), n = plain ? Math.min(n0, 6) : t > 0 && n0 > 6 ? Math.max(6, Math.round((n0 * 2) / 3)) : n0;
  s.only(SEEN, () => { for (let i = 0; i + 3 < p.length; i += 2)
    for (let j = 0; j < n; j++) {
      const a = (j / n) * Math.PI * 2, b = ((j + 1) / n) * Math.PI * 2;
      const Q = (t: number, r: number, d: number): [number, number, number] => [F.x(u + Math.cos(t) * r, w + d), v + Math.sin(t) * r, F.z(u + Math.cos(t) * r, w + d)];
      s.quad(...Q(b, p[i], p[i + 1]), ...Q(a, p[i], p[i + 1]), ...Q(a, p[i + 2], p[i + 3]), ...Q(b, p[i + 2], p[i + 3]), ao);
    } });
}
const KNOB: Prof = [0.032, 0, 0.032, 0.006, 0.012, 0.01, 0.011, 0.03, 0.024, 0.036, 0.03, 0.048, 0.027, 0.06, 0.014, 0.067, 0, 0.068];
const ROSETTE: Prof = [0.05, 0, 0.05, 0.012, 0.04, 0.018, 0.032, 0.01, 0.024, 0.01, 0.018, 0.018, 0.008, 0.024, 0, 0.025];

// ------------------------------------------------------------------------------------------------ windows

/** One sash: stiles, rails and bars in front of the glass. */
function sash(s: Sink, F: Frame, u0: number, u1: number, v0: number, v1: number, face: number, glass: number, f: number, fb: number, ft: number, cols: number, rows: number, mw: number, ao: number): void {
  const b = 0.004;
  s.bevel(F, u0, u0 + f, v0, v1, glass, face, b, F_FRONT | F_RIGHT, ao);
  s.bevel(F, u1 - f, u1, v0, v1, glass, face, b, F_FRONT | F_LEFT, ao);
  s.bevel(F, u0 + f, u1 - f, v0, v0 + fb, glass, face, b, F_FRONT | F_TOP, ao);
  s.bevel(F, u0 + f, u1 - f, v1 - ft, v1, glass, face, b, F_FRONT | F_BOTTOM, ao * 0.9);
  const cu = (u1 - u0 - 2 * f + mw) / cols, cv = (v1 - v0 - fb - ft + mw) / rows;
  for (let i = 1; i < cols; i++) { const u = u0 + f + cu * i - mw; s.bevel(F, u, u + mw, v0 + fb, v1 - ft, glass, face - 0.003, b, SIDES, ao); }
  for (let j = 1; j < rows; j++) { const v = v0 + fb + cv * j - mw; s.bevel(F, u0 + f, u1 - f, v, v + mw, glass, face - 0.0035, b, F_FRONT | F_TOP | F_BOTTOM, ao); }
}

/** Crown with mitred returns over an opening or a door: from a to b, standing t in front of w. */
export function crownOver(s: Sink, F: Frame, a: number, b: number, v: number, w: number, t: number, p: number, h: number, ao = 1): void {
  let prof = thinProf(scaled(CROWN, p, h), tolAt(s, v));
  // out of reach nobody sees the top of a crown over a window: it ends at its upper edge (the last point runs back over the wall)
  if (s.high(v) && prof.length > 6) prof = prof.slice(0, -2);
  s.sweep(world(F, [a, w, a, w + t, b, w + t, b, w]), false, v, prof, false, ao);
}

/** Small console under a sill or hood. */
function console_(s: Sink, F: Frame, u: number, v: number, wd: number, h: number, w: number, d: number): void {
  const P: Prof = [0, -h, d * 0.16, -h * 0.97, d * 0.24, -h * 0.85, d * 0.2, -h * 0.68, d * 0.3, -h * 0.5, d * 0.62, -h * 0.34, d * 0.9, -h * 0.26, d, -h * 0.12, d, 0];
  const a = u - wd / 2, b = u + wd / 2;
  s.wedge(F, a, b, v - h, v, d, d < 0.08 ? SHADE_NEAR : SHADE, w);
  s.only(SEEN, () => { for (let i = 0; i + 3 < P.length; i += 2) {
    const d0 = w + P[i], v0 = v + P[i + 1], d1 = w + P[i + 2], v1 = v + P[i + 3];
    s.quad(F.x(a, d0), v0, F.z(a, d0), F.x(a, d1), v1, F.z(a, d1), F.x(b, d1), v1, F.z(b, d1), F.x(b, d0), v0, F.z(b, d0), i === 0 ? 0.55 : 0.92);
    s.quad(F.x(a, w), v0, F.z(a, w), F.x(a, w), v1, F.z(a, w), F.x(a, d1), v1, F.z(a, d1), F.x(a, d0), v0, F.z(a, d0), 0.8);
    s.quad(F.x(b, d0), v0, F.z(b, d0), F.x(b, d1), v1, F.z(b, d1), F.x(b, w), v1, F.z(b, w), F.x(b, w), v0, F.z(b, w), 0.8);
  } });
}

/** Triangular pediment with a raking crown and a panelled field. */
export function pedimentF(k: Look, F: Frame, u0: number, u1: number, v: number, h: number, w: number, d: number, field: Mat): void {
  const { s } = k, um = (u0 + u1) / 2, half = um - u0, t = Math.min(0.1, h * 0.36);
  s.use(field);
  s.tri(F.x(u0, w + d * 0.35), v, F.z(u0, w + d * 0.35), F.x(um, w + d * 0.35), v + h, F.z(um, w + d * 0.35), F.x(u1, w + d * 0.35), v, F.z(u1, w + d * 0.35), 0.8);
  if (h > 0.34) {
    // rising sun
    const r0 = h * 0.16, r1 = h * 0.62, n = 9;
    s.use(k.c.trim);
    for (let i = 1; i < n; i++) {
      const a = (Math.PI * i) / n, c = Math.cos(a), e = Math.sin(a), lim = Math.min(r1, (h * 0.82) / (e + (h / half) * Math.abs(c)));
      if (lim < r0 * 1.3) continue;
      s.pull(F.x(um + c * r0, w + d * 0.35), v + 0.02 + e * r0, F.z(um + c * r0, w + d * 0.35), F.x(um + c * lim, w + d * 0.35), v + 0.02 + e * lim, F.z(um + c * lim, w + d * 0.35), F.nx, F.nz, [0, -0.008, 0.016, 0, 0, 0.008], false, true, false, 0.9);
    }
    boss(s, F, um, v + 0.03, w + d * 0.35, [r0 * 0.9, 0, r0 * 0.9, 0.012, r0 * 0.6, 0.02, 0, 0.022], 12);
  }
  s.use(k.c.trim);
  // raking crowns; their section stands square to the slope
  const P: Prof = [0, -t * 0.15, d * 0.5, -t * 0.15, d * 0.52, t * 0.1, d * 0.84, t * 0.16, d * 0.84, t * 0.5, d * 0.92, t * 0.6, d, t * 0.85, d, t, 0, t];
  s.pull(F.x(u0, w), v, F.z(u0, w), F.x(um, w), v + h, F.z(um, w), F.nx, F.nz, P, false, false);
  s.pull(F.x(um, w), v + h, F.z(um, w), F.x(u1, w), v, F.z(u1, w), F.nx, F.nz, P, false, false);
}

/** How this house's carpenter finished windows: chosen once per building. */
const casingOf = (k: Look) => Math.floor(rnd(k.seed, 1201) * 4);

export function windowF(k: Look, F: Frame, o: Op, wall: Mat, w: number, sp: WinSpec, ou: number, ov: number, m: number): void {
  const { s, c } = k, { u0, u1, v0, v1, rev } = o, wood = m > 0, inner = wood ? c.trim : wall, T = SASH_TABLE[o.kind & 15];
  const hung = o.kind === SASH.hung || o.kind === SASH.hung2 || o.kind === SASH.hungMulti, sm = sashMat(k), H = v1 - v0, r = o.arch ? (u1 - u0) / 2 : 0, vs = v1 - r;
  const g = w - rev, up = g, lowF = hung ? g - 0.036 : g, split = v0 + T[4] * H, f = Math.min(T[5], (u1 - u0) * 0.09), mw = T[6];
  const bare: WinSpec = { ...sp, kind: sp.kind | BARE };
  const two = T[4] > 0 && T[4] < 1, deep = lowF - 0.016, back = hung ? deep : up - 0.016;
  // For the sun there's a plate behind it all (strip), and the edge of the wall.
  s.only(SEEN, () => {
    // ---- glass, one pane per sash
    if (two) { s.window(F, bare, u0, u1, v0, split, deep, ou, ov, 0.95, 0.85); s.window(F, bare, u0, u1, split, v1, up - 0.016, ou, ov, 0.9, 0.7); }
    else s.window(F, bare, u0, u1, v0, v1, up - 0.016, ou, ov, 0.95, 0.7);
    // ---- the light of the room on the reveals and on the sill
    if (rev > 0.03 && (o.kind & 15) !== SASH.curtain && (sp.use === USE.home || sp.use === USE.hotel || sp.use === USE.office)) {
      const e = 0.004, P = (u: number, d: number, y: number) => [F.x(u, d), y, F.z(u, d)], on = (a: number, b: number, c_: number, d: number, y0: number, y1: number, y2: number, y3: number, d0: number, d1: number, d2: number, d3: number) =>
        s.glow(sp, inner, [...P(a, d0, y0), ...P(b, d1, y1), ...P(c_, d2, y2), ...P(d, d3, y3)], [a, y0, b, y1, c_, y2, d, y3].map((q_, i) => (i & 1 ? Math.max(q_, v0 + 0.01) - ov : q_ - ou)));
      on(u0 + e, u0 + e, u0 + e, u0 + e, v0, vs, vs, v0, w, w, back, back);
      on(u1 - e, u1 - e, u1 - e, u1 - e, v0, vs, vs, v0, back, back, w, w);
      if (!o.arch) on(u0, u0, u1, u1, v1 - e, v1 - e, v1 - e, v1 - e, back, w, w, back);
      on(u0, u0, u1, u1, v0 - 0.008, v0 + 0.008, v0 + 0.008, v0 - 0.008, w, back, back, w);
    }
    // ---- sashes
    if (o.kind !== SASH.curtain) {
      s.use(sm);
      if (two) {
        const mr = hung ? 0.034 : f * 0.8;
        sash(s, F, u0, u1, v0, split + mr / 2, lowF, deep, f, hung ? 0.085 : f, mr, T[2], T[3], mw, 0.88);
        sash(s, F, u0, u1, split - mr / 2, v1, up, up - 0.016, f, mr, f, T[0], T[1], mw, 0.92);
        if (hung) {
          // the lock on the meeting rail, and lifts
          s.use(BRASS); const um = (u0 + u1) / 2;
          s.box(F, um - 0.025, um + 0.025, split + mr / 2, split + mr / 2 + 0.012, lowF - 0.01, up + 0.004, ALL);
        }
      } else sash(s, F, u0, u1, v0, v1, up, up - 0.016, f, f, f, T[4] === 0 ? T[0] : T[2], T[4] === 0 ? T[1] : T[3], mw, 0.92);
    }
    // ---- reveals; a stop holds the sash
    s.use(inner);
    if (o.arch) {
      const uc = (u0 + u1) / 2, n = 12;
      for (let i = 0; i < n; i++) {
        const a = Math.PI * (1 - i / n), b = Math.PI * (1 - (i + 1) / n), ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
        const Q = (e: number, h: number, R: number, d: number): [number, number, number] => [F.x(uc + R * e, d), vs + R * h, F.z(uc + R * e, d)];
        s.use(wall);
        s.frontSlant(F, uc + r * ca, uc + r * cb, vs + r * sa, v1, vs + r * sb, v1, w, 0.92);
        s.use(inner);
        s.quad(...Q(ca, sa, r, back), ...Q(ca, sa, r, w), ...Q(cb, sb, r, w), ...Q(cb, sb, r, back), 0.55, 0.85);
        s.use(sm);
        s.quad(...Q(ca, sa, r - f, up), ...Q(ca, sa, r, up), ...Q(cb, sb, r, up), ...Q(cb, sb, r - f, up), 0.85);
        s.quad(...Q(ca, sa, r - f, back), ...Q(ca, sa, r - f, up), ...Q(cb, sb, r - f, up), ...Q(cb, sb, r - f, back), 0.7);
        if (o.trim !== "none") {
          s.use(c.trim);
          const rims: [number, number][] = [[r, 0.03], [r + m * 0.2, 0.034], [r + m * 0.75, 0.034], [r + m * 0.8, 0.055], [r + m, 0.055], [r + m, 0]];
          for (let j = 0; j + 1 < rims.length; j++) s.quad(...Q(ca, sa, rims[j][0], w + rims[j][1]), ...Q(ca, sa, rims[j + 1][0], w + rims[j + 1][1]), ...Q(cb, sb, rims[j + 1][0], w + rims[j + 1][1]), ...Q(cb, sb, rims[j][0], w + rims[j][1]), 0.95);
        }
      }
      if (o.trim === "vic") { s.use(c.accent); s.bevel(F, uc - 0.05, uc + 0.05, v1 - 0.02, v1 + m + 0.07, w, w + 0.09, 0.01, ALL); }
    } else s.flat(F, u0, u1, back, w, v1, false, 0.5);
    s.use(inner);
    s.cross(F, u0, v0, vs, back, w, 1, 0.55, 0.95);
    s.cross(F, u1, v0, vs, back, w, -1, 0.55, 0.95);
    if (hung) { s.bevel(F, u0, u0 + 0.014, v0, vs, back, g + 0.014, 0.003, F_FRONT | F_RIGHT, 0.8); s.bevel(F, u1 - 0.014, u1, v0, vs, back, g + 0.014, 0.003, F_FRONT | F_LEFT, 0.8); if (!o.arch) s.bevel(F, u0, u1, v1 - 0.014, v1, back, g + 0.014, 0.003, F_FRONT | F_BOTTOM, 0.7); }
  });
  // the sill slopes out, so that the rain runs off
  const horn = wood ? m + 0.03 : o.trim === "stone" ? 0.1 : 0.0, out = o.trim === "none" ? 0.012 : 0.085, th = wood ? 0.045 : 0.1;
  const slope = (a: number, b: number, d0: number, d1: number, y0: number, y1: number, e: number) => s.quad(F.x(a, d1), y1, F.z(a, d1), F.x(a, d0), y0, F.z(a, d0), F.x(b, d0), y0, F.z(b, d0), F.x(b, d1), y1, F.z(b, d1), 1, e);
  s.only(SEEN, () => slope(u0, u1, back, w, v0 + 0.004, v0 - 0.012, 0.7));
  if (o.trim === "none") { s.bevel(F, u0, u1, v0 - 0.045, v0 - 0.012, w, w + out, 0.004, ALL, 0.95); return; }
  s.use(c.trim);
  s.only(SEEN, () => slope(u0 - horn, u1 + horn, w, w + out - 0.006, v0 - 0.012, v0 - 0.026, 1));
  s.bevel(F, u0 - horn, u1 + horn, v0 - 0.026 - th, v0 - 0.024, w, w + out, 0.006, F_FRONT | F_BOTTOM | F_LEFT | F_RIGHT, 0.97);
  if (o.trim === "stone") {
    if (!o.arch) {
      s.bevel(F, u0 - 0.12, u1 + 0.12, v1, v1 + 0.24, w, w + 0.035, 0.008, ALL, 0.96);
      if (o.hood) { s.bevel(F, (u0 + u1) / 2 - 0.11, (u0 + u1) / 2 + 0.11, v1 - 0.015, v1 + 0.32, w, w + 0.08, 0.012, ALL, 0.96); crownOver(s, F, u0 - 0.13, u1 + 0.13, v1 + 0.24, w, 0.035, 0.11, 0.12); }
    }
    return;
  }
  const flatT = o.trim === "flat", sty = flatT ? 0 : casingOf(k), t = flatT ? 0.02 : 0.03, vb = v0 - 0.024;
  // ---- side casings
  for (const e of [0, 1]) {
    const a = e ? u1 : u0 - m, b = e ? u1 + m : u0, top = o.arch ? vs : v1;
    s.use(c.trim);
    if (flatT) { s.bevel(F, a, b, vb, top, w, w + t, 0.003, SIDES, 0.97); continue; }
    if (sty === 1) {
      // reeded, with a block and a rosette at the head
      s.bevel(F, a, b, vb, top, w, w + t, 0.003, SIDES, 0.95);
      const n = 3, st = (m - 0.03) / n;
      for (let i = 0; i < n; i++) s.bevel(F, a + 0.015 + i * st + 0.006, a + 0.015 + (i + 1) * st - 0.006, vb + 0.09, top - 0.02, w + t, w + t + 0.008, 0.004, F_FRONT | F_LEFT | F_RIGHT | F_TOP | F_BOTTOM, 0.95);
      s.bevel(F, a - 0.004, b + 0.004, vb, vb + 0.08, w, w + t + 0.014, 0.004, SIDES | F_TOP, 0.97);
      if (!o.arch) { s.bevel(F, a - 0.006, b + 0.006, v1, v1 + m + 0.01, w, w + t + 0.016, 0.004, ALL, 0.97); s.use(k.c.accent); boss(s, F, (a + b) / 2, v1 + m / 2 + 0.005, w + t + 0.016, scaled(ROSETTE, m / 0.13, 1), 12); }
    } else {
      s.bevel(F, a, b, vb, top, w, w + t, 0.003, SIDES, 0.95);
      // back band outside, bead inside
      const [x0, x1] = e ? [b - 0.024, b] : [a, a + 0.024], [y0, y1] = e ? [a, a + 0.014] : [b - 0.014, b];
      s.bevel(F, x0, x1, vb, top, w + t, w + t + 0.022, 0.005, SIDES, 0.97);
      s.bevel(F, y0, y1, vb, top, w + t, w + t + 0.009, 0.004, SIDES, 0.95);
      if (sty === 2) { s.bevel(F, a - 0.004, b + 0.004, vb, vb + 0.13, w, w + t + 0.028, 0.004, SIDES | F_TOP, 0.97); s.bevel(F, a - 0.004, b + 0.004, top - 0.06, top, w, w + t + 0.03, 0.005, ALL, 0.97); }
    }
  }
  if (o.arch) return;
  // ---- head
  const hv = v1 + m * 1.5, ear = sty === 3 ? 0.045 : 0, a = u0 - m - ear, b = u1 + m + ear, fr = c.trim;
  s.use(fr);
  if (sty === 1) s.bevel(F, u0, u1, v1, v1 + m, w, w + t, 0.003, F_FRONT | F_BOTTOM, 0.95);
  else {
    s.bevel(F, a, b, v1, hv, w, w + t + 0.004, 0.003, ALL, 0.95);
    if (!flatT) s.bevel(F, u0 - 0.005, u1 + 0.005, v1, v1 + 0.014, w + t, w + t + 0.012, 0.004, F_FRONT | F_BOTTOM | F_TOP, 0.9);
    if (ear) for (const e of [a, b - ear]) s.bevel(F, e, e + ear, v1 - 0.11, v1, w, w + t + 0.004, 0.003, SIDES | F_BOTTOM, 0.95);
  }
  if (flatT) return;
  const h = o.hood ?? 0, top = sty === 1 ? v1 + m + 0.01 : hv, vic = o.trim === "vic";
  let y = top;
  if (vic && h > 0 && !(sty & 1)) {
    // frieze with a panel between two consoles
    const fh = 0.13;
    s.use(c.trim);
    s.bevel(F, a, b, y, y + fh, w, w + t, 0.003, SIDES, 0.92);
    s.use(k.c.accent); ring(s, F, u0 + 0.02, u1 - 0.02, y + 0.022, y + fh - 0.022, w + t, FRAME, true, 0.9);
    s.use(c.trim);
    for (const e of [a + m * 0.5, b - m * 0.5]) console_(s, F, e, y + fh, m * 0.62, fh + 0.13, w + t, 0.095);
    y += fh;
  }
  const p = vic ? 0.13 : 0.11, ch = vic ? 0.12 : 0.095;
  crownOver(s, F, a, b, y, w, t, p, ch);
  if (vic && h === 1) pedimentF(k, F, a - p, b + p, y + ch, Math.min(0.34, (b - a) * 0.26), w, t + p, rnd(k.seed, 1202) < 0.5 ? c.accent : c.trim);
  else if (vic && h === 2) { s.use(c.trim); s.bevel(F, a - 0.02, b + 0.02, y + ch, y + ch + 0.05, w, w + t + 0.05, 0.01, ALL); }
  // ---- apron
  if (vic) {
    const av = v0 - 0.026 - th;
    for (const e of [u0 - m * 0.5, u1 + m * 0.5]) console_(s, F, e, av, 0.06, 0.15, w, 0.06);
  } else { s.bevel(F, u0 - m * 0.8, u1 + m * 0.8, v0 - 0.026 - th - 0.05, v0 - 0.026 - th, w, w + 0.024, 0.006, SIDES | F_BOTTOM, 0.9); }
}

// ------------------------------------------------------------------------------------------------ doors

type Cell = readonly [number, number, "p" | "g" | "a"];
type Rows = readonly (readonly [number, number, ...Cell[]])[];
/** Leaves by the kinds of the door atlas: rows from the bottom as shares of the height, cells as shares of the width. */
const LEAF: Rows[] = [
  [[0.09, 0.2, [0.17, 0.83, "p"]], [0.24, 0.37, [0.17, 0.83, "p"]], [0.44, 0.93, [0.17, 0.83, "a"]]],
  [[0.1, 0.42, [0.2, 0.8, "p"]], [0.48, 0.94, [0.2, 0.8, "a"]]],
  [[0.1, 0.66, [0.15, 0.32, "p"], [0.415, 0.585, "p"], [0.68, 0.85, "p"]], [0.76, 0.93, [0.15, 0.34, "g"], [0.405, 0.595, "g"], [0.66, 0.85, "g"]]],
  [[0.1, 0.94, [0.72, 0.82, "g"]]],
  [[0.09, 0.22, [0.15, 0.45, "p"], [0.55, 0.85, "p"]], [0.28, 0.62, [0.15, 0.45, "p"], [0.55, 0.85, "p"]], [0.68, 0.94, [0.15, 0.45, "p"], [0.55, 0.85, "p"]]],
  [[0.1, 0.34, [0.16, 0.84, "p"]], [0.4, 0.93, [0.16, 0.84, "g"]]],
  [[0.68, 0.9, [0.34, 0.66, "g"]]],
  [[0.05, 0.48, [0.08, 0.92, "g"]], [0.53, 0.96, [0.08, 0.92, "g"]]],
];

const lit = (k: Look, w: number, h: number, sill: number, key: number): WinSpec => ({ kind: SASH.fixed | BARE, use: USE.lobby, cw: 3, ch: 3.2, ww: q(Math.max(0.05, w)), wh: q(Math.max(0.05, Math.min(3, h))), sill, casing: 0, reveal: 0, seed: Math.floor(rnd(k.seed, key) * 255), trim: k.c.trimRgb, sash: k.c.sash });

/** One leaf with stiles, rails, panels, glass and what one opens it with. w: the face of the stiles. */
function leaf(k: Look, F: Frame, u0: number, u1: number, v0: number, v1: number, w: number, rows: Rows, m: Mat, hinge: number, ao: number, hard: Mat): void {
  const { s } = k, W = u1 - u0, H = v1 - v0;
  let at = v0;
  for (const [a, b, ...cells] of rows) {
    const y0 = v0 + a * H, y1 = v0 + b * H;
    s.use(m);
    s.front(F, u0, u1, at, y0, w, ao, ao);
    let x = u0;
    for (const [p, e, t] of cells) {
      const x0 = u0 + p * W, x1 = u0 + e * W;
      s.use(m);
      s.front(F, x, x0, y0, y1, w, ao, ao);
      x = x1;
      if (t === "p") { ring(s, F, x0, x1, y0, y1, w, FIELD, true, ao); continue; }
      const gd = w - 0.018, uc = (x0 + x1) / 2, sp = lit(k, x1 - x0, y1 - y0, 0.9, 1300);
      s.window(F, sp, x0, x1, y0, y1, gd, uc - 1.5, y0 - 0.9, 0.8, 0.7);
      s.use(m);
      const r = t === "a" ? (x1 - x0) / 2 : 0, vs = y1 - r, n = 10;
      s.cross(F, x0, y0, vs, gd, w, 1, 0.6, 0.9); s.cross(F, x1, y0, vs, gd, w, -1, 0.6, 0.9); s.flat(F, x0, x1, gd, w, y0, true, 0.9);
      if (!r) s.flat(F, x0, x1, gd, w, y1, false, 0.6);
      for (let i = 0; r && i < n; i++) {
        const A = Math.PI * (1 - i / n), B = Math.PI * (1 - (i + 1) / n), ua = uc + r * Math.cos(A), ub = uc + r * Math.cos(B), va = vs + r * Math.sin(A), vb = vs + r * Math.sin(B);
        s.frontSlant(F, ua, ub, va, y1, vb, y1, w, ao);
        s.quad(F.x(ua, gd), va, F.z(ua, gd), F.x(ua, w), va, F.z(ua, w), F.x(ub, w), vb, F.z(ub, w), F.x(ub, gd), vb, F.z(ub, gd), 0.6, 0.8);
      }
      if (!r) ring(s, F, x0 - 0.016, x1 + 0.016, y0 - 0.016, y1 + 0.016, w, [0, 0, 0, 0.006, 0.008, 0.01, 0.016, 0.004, 0.016, 0], false, ao);
    }
    s.use(m);
    s.front(F, x, u1, y0, y1, w, ao, ao);
    at = y1;
  }
  s.front(F, u0, u1, at, v1, w, ao, ao);
  // knob, escutcheon, dead bolt, kick plate
  const uk = hinge < 0 ? u1 - 0.065 : u0 + 0.065;
  s.use(hard);
  s.bevel(F, uk - 0.024, uk + 0.024, v0 + 0.86, v0 + 1.08, w, w + 0.005, 0.002, ALL, ao);
  boss(s, F, uk, v0 + 0.95, w + 0.005, KNOB, 12, ao);
  boss(s, F, uk, v0 + 1.2, w, [0.024, 0, 0.024, 0.008, 0.018, 0.014, 0, 0.015], 12, ao);
  if (rnd(k.seed, 1310) < 0.35) s.bevel(F, u0 + 0.05, u1 - 0.05, v0 + 0.03, v0 + 0.19, w, w + 0.003, 0.0015, ALL, ao);
}

/** Door in the back of a recess with its own frame; w: the back wall. */
export function doorF(k: Look, F: Frame, uc: number, v: number, w: number, kind: number, color: readonly number[], width: number, height: number, ao: number): void {
  const { s, c } = k, u0 = uc - width / 2, u1 = uc + width / 2, m: Mat = { layer: L.trim, r: color[0], g: color[1], b: color[2], wear: 0.12 }, face = w + 0.012, hard = rnd(k.seed, 1311) < 0.65 ? BRASS : STEEL;
  if (kind === 1) { leaf(k, F, u0, uc - 0.002, v, v + height, face, LEAF[1], m, -1, ao, hard); leaf(k, F, uc + 0.002, u1, v, v + height, face, LEAF[1], m, 1, ao, hard); s.use(m); s.bevel(F, uc - 0.018, uc + 0.014, v, v + height, face, face + 0.012, 0.004, SIDES, ao); }
  else leaf(k, F, u0, u1, v, v + height, face, LEAF[kind & 7], m, rnd(k.seed, 1312) < 0.5 ? -1 : 1, ao, hard);
  if (kind === 3) {
    // grooves and a long pull
    s.use({ ...m, r: m.r * 0.35, g: m.g * 0.35, b: m.b * 0.35 });
    for (let i = 1; i < 8; i++) s.box(F, u0, u0 + width * 0.7, v + (height * i) / 8 - 0.003, v + (height * i) / 8 + 0.003, face, face + 0.0006, F_FRONT);
    s.use(STEEL); const x = u0 + 0.13;
    s.shaft(F.x(x, face + 0.05), F.z(x, face + 0.05), 0.014, 0.014, v + 0.55, v + 1.55, 10, true);
    for (const y of [0.7, 1.4]) s.box(F, x - 0.008, x + 0.008, v + y - 0.008, v + y + 0.008, face, face + 0.05, ALL & ~F_FRONT);
  }
  // casing and threshold
  s.use(c.trim);
  const cw = 0.075, d = w + 0.045;
  s.bevel(F, u0 - cw, u0 - 0.004, v, v + height + 0.004, w, d, 0.005, SIDES, ao);
  s.bevel(F, u1 + 0.004, u1 + cw, v, v + height + 0.004, w, d, 0.005, SIDES, ao);
  s.bevel(F, u0 - cw, u1 + cw, v + height + 0.004, v + height + cw * 0.7, w, d + 0.004, 0.005, ALL, ao * 0.95);
  s.use(metal(150, 140, 120, 0.45));
  s.bevel(F, u0, u1, v - 0.02, v + 0.012, w, w + 0.07, 0.006, F_FRONT | F_TOP, ao);
}

/** Wrought gate across the mouth of an entry at the pavement. */
export function gateF(k: Look, F: Frame, u0: number, u1: number, v0: number, v1: number, w: number): void {
  const { s } = k, h = Math.min(v1 - v0, 2.5), n = Math.max(3, Math.round((u1 - u0) / 0.115)), t = 0.007;
  s.use(IRON);
  for (const u of [u0 + 0.02, u1 - 0.02]) s.box(F, u - 0.018, u + 0.018, v0 + 0.03, v0 + h, w - 0.018, w + 0.018, SIDES | F_BACK | F_TOP);
  for (const y of [0.07, 0.95, 1.12, h - 0.03]) s.box(F, u0, u1, v0 + y - 0.016, v0 + y + 0.016, w - 0.01, w + 0.01, ALL | F_BACK);
  for (let i = 1; i < n; i++) { const u = u0 + ((u1 - u0) * i) / n; s.box(F, u - t, u + t, v0 + 0.07, v0 + h - 0.03, w - t, w + t, SIDES | F_BACK); }
  const um = (u0 + u1) / 2;
  s.box(F, um - 0.05, um + 0.05, v0 + 0.95, v0 + 1.12, w - 0.02, w + 0.022, ALL | F_BACK);
  s.use(BRASS); boss(s, F, um + 0.02, v0 + 1.03, w + 0.022, scaled(KNOB, 0.8, 0.8), 8);
  // a row of rings between the two middle rails
  s.use(IRON);
  for (let i = 0; i < n; i++) { const u = u0 + ((u1 - u0) * (i + 0.5)) / n; boss(s, F, u, v0 + 1.035, w - 0.006, [0.03, 0.012, 0.045, 0.012, 0.045, 0], 8); }
}

const RAISED: Prof = [0, 0, 0.012, -0.007, 0.035, -0.008, 0.065, 0.004];
/** Garage door of the kinds in the atlas: sections with raised fields, carriage doors, planks, roll-up. */
export function garageF(k: Look, F: Frame, u0: number, u1: number, v0: number, v1: number, rev: number, kind: number, color: readonly number[], frame: Mat): void {
  const { s } = k, W = u1 - u0, H = v1 - v0, w = -rev, m: Mat = { layer: L.trim, r: color[0], g: color[1], b: color[2], wear: 0.4 }, ao = 0.88;
  s.use({ layer: L.trim, r: 22, g: 21, b: 20, wear: 0.6 });
  s.front(F, u0, u1, v0, v1, w - 0.03, 0.5, 0.4);
  s.box(F, u0, u1, v0, v0 + 0.022, w - 0.03, w - 0.002, F_FRONT);          // rubber seal
  const b0 = v0 + 0.02, h = H - 0.02;
  const glass = (a: number, e: number, y0: number, y1: number) => { s.window(F, { ...lit(k, e - a, y1 - y0, 1.6, 1320), use: USE.service }, a, e, y0, y1, w - 0.018, (a + e) / 2 - 1.5, y0 - 1.6, 0.7, 0.6); ring(s, F, a - 0.02, e + 0.02, y0 - 0.02, y1 + 0.02, w, [0, 0, 0, 0.008, 0.014, 0.008, 0.02, -0.018], false, ao); };
  if (kind === 0 || kind === 4) {
    const rows = 4, cols = 4, rh = h / rows, cw = W / cols, win = rnd(k.seed, 1321) < 0.7;
    for (let i = 0; i < rows; i++) {
      const a = b0 + i * rh + 0.003, e = b0 + (i + 1) * rh - 0.003;
      s.use(m);
      s.flat(F, u0, u1, w - 0.03, w, e, true, 0.8); s.flat(F, u0, u1, w - 0.03, w, a, false, 0.6);
      s.front(F, u0, u1, a, a + 0.09, w, ao, ao); s.front(F, u0, u1, e - 0.09, e, w, ao, ao);
      for (let j = 0; j < cols; j++) {
        const x0 = u0 + j * cw + 0.055, x1 = u0 + (j + 1) * cw - 0.055;
        s.use(m);
        s.front(F, u0 + j * cw, x0, a + 0.09, e - 0.09, w, ao, ao); s.front(F, x1, u0 + (j + 1) * cw, a + 0.09, e - 0.09, w, ao, ao);
        if (i === rows - 1 && win) glass(x0 + 0.02, x1 - 0.02, a + 0.11, e - 0.11);
        ring(s, F, x0, x1, a + 0.09, e - 0.09, w, i === rows - 1 && win ? [0, 0, 0.02, 0] : RAISED, !(i === rows - 1 && win), ao);
      }
    }
    s.use(STEEL); s.bevel(F, u0 + W / 2 - 0.07, u0 + W / 2 + 0.07, b0 + rh * 0.42, b0 + rh * 0.42 + 0.03, w, w + 0.03, 0.006, ALL);
  } else if (kind === 1) {
    for (const e of [0, 1]) {
      const a = u0 + (e * W) / 2 + (e ? 0.004 : 0), z = u0 + ((e + 1) * W) / 2 - (e ? 0 : 0.004), st = 0.11, mid = b0 + h * 0.64, top = b0 + h;
      s.use(m);
      s.front(F, a, z, b0, b0 + 0.14, w, ao, ao); s.front(F, a, z, mid, mid + 0.1, w, ao, ao); s.front(F, a, z, top - 0.1, top, w, ao, ao);
      s.front(F, a, a + st, b0 + 0.14, mid, w, ao, ao); s.front(F, z - st, z, b0 + 0.14, mid, w, ao, ao); s.front(F, a, a + st, mid + 0.1, top - 0.1, w, ao, ao); s.front(F, z - st, z, mid + 0.1, top - 0.1, w, ao, ao);
      s.cross(F, e ? a : z, b0, top, w - 0.03, w, e ? -1 : 1, 0.5, 0.8);
      // boards
      const n = Math.max(3, Math.round((z - a - 2 * st) / 0.09)), bw = (z - a - 2 * st) / n;
      for (let i = 0; i < n; i++) { const x = a + st + i * bw; s.bevel(F, x + 0.001, x + bw - 0.001, b0 + 0.14, mid, w - 0.02, w - 0.012, 0.005, SIDES, 0.85); }
      s.flat(F, a + st, z - st, w - 0.02, w, b0 + 0.14, true, 0.7); s.flat(F, a + st, z - st, w - 0.02, w, mid, false, 0.6);
      s.cross(F, a + st, b0 + 0.14, mid, w - 0.02, w, 1, 0.6, 0.85); s.cross(F, z - st, b0 + 0.14, mid, w - 0.02, w, -1, 0.6, 0.85);
      const gn = 4, gw = (z - a - 2 * st + 0.03) / gn;
      for (let i = 0; i < gn; i++) glass(a + st + i * gw + 0.004, a + st + (i + 1) * gw - 0.034, mid + 0.104, top - 0.104);
      s.use(m); for (let i = 1; i < gn; i++) s.front(F, a + st + i * gw - 0.03, a + st + i * gw, mid + 0.1, top - 0.1, w, ao, ao);
      s.use(IRON);
      const hx = e ? z : a, dir = e ? -1 : 1;
      for (const y of [b0 + 0.24, mid + 0.05]) { const p = hx + dir * 0.02, e2 = hx + dir * 0.44; s.bevel(F, Math.min(p, e2), Math.max(p, e2), y - 0.022, y + 0.022, w, w + 0.008, 0.003, ALL); for (const t of [0.08, 0.22, 0.38]) boss(s, F, hx + dir * t, y, w + 0.008, [0.011, 0, 0.008, 0.006, 0, 0.007], 6); }
      const px = e ? a + 0.05 : z - 0.05;
      s.bar(F.x(px, w + 0.035), b0 + 0.95, F.z(px, w + 0.035), F.x(px, w + 0.035), b0 + 1.15, F.z(px, w + 0.035), 0.018);
      for (const y of [0.95, 1.15]) s.box(F, px - 0.009, px + 0.009, b0 + y - 0.009, b0 + y + 0.009, w, w + 0.035, ALL & ~F_FRONT);
    }
  } else if (kind === 2) {
    const n = Math.round(W / 0.2), bw = W / n;
    for (let i = 0; i < n; i++) { s.use(m); s.bevel(F, u0 + i * bw + 0.0015, u0 + (i + 1) * bw - 0.0015, b0, b0 + h, w - 0.012, w, 0.006, SIDES, ao); }
    s.use(m);
    s.bevel(F, u0, u1, b0, b0 + 0.12, w, w + 0.018, 0.004, F_FRONT | F_TOP, ao); s.bevel(F, u0, u1, b0 + h - 0.12, b0 + h, w, w + 0.018, 0.004, F_FRONT | F_BOTTOM, ao);
    for (const a of [u0, u1 - 0.1]) s.bevel(F, a, a + 0.1, b0 + 0.12, b0 + h - 0.12, w, w + 0.018, 0.004, SIDES, ao);
    s.use(STEEL); s.bevel(F, u0 + W / 2 - 0.08, u0 + W / 2 + 0.08, b0 + 0.74, b0 + 0.78, w, w + 0.035, 0.008, ALL); boss(s, F, u0 + W / 2, b0 + 1.0, w, [0.03, 0, 0.03, 0.006, 0.02, 0.012, 0, 0.012], 10);
  } else {
    // roll-up: curved slats
    const n = Math.max(8, Math.round(h / 0.085)), sh = h / n;
    s.use({ ...m, wear: 0.5 });
    const p: number[] = [];
    for (let i = 0; i < n; i++) p.push(-0.012, i * sh, 0.002, i * sh + sh * 0.2, 0.006, i * sh + sh * 0.5, 0.002, i * sh + sh * 0.8);
    p.push(-0.012, n * sh);
    s.sweep(world(F, [u0, w, u1, w]), false, b0, p, false, ao);
    s.use(STEEL); s.bevel(F, u0 + 0.02, u1 - 0.02, b0, b0 + 0.05, w, w + 0.016, 0.004, F_FRONT | F_TOP);
  }
  // opening: reveals, stops, casing
  s.use(frame);
  s.cross(F, u0, v0 - 0.05, v1, -rev - 0.03, 0, 1, 0.5, 0.9); s.cross(F, u1, v0 - 0.05, v1, -rev - 0.03, 0, -1, 0.5, 0.9);
  s.flat(F, u0, u1, -rev - 0.03, 0, v1, false, 0.45);
  s.bevel(F, u0, u0 + 0.03, v0, v1, w, w + 0.03, 0.004, F_FRONT | F_RIGHT, 0.8); s.bevel(F, u1 - 0.03, u1, v0, v1, w, w + 0.03, 0.004, F_FRONT | F_LEFT, 0.8); s.bevel(F, u0, u1, v1 - 0.03, v1, w, w + 0.03, 0.004, F_FRONT | F_BOTTOM, 0.7);
  s.bevel(F, u0 - 0.1, u0, v0 - 0.02, v1, 0, 0.026, 0.004, SIDES, 0.97); s.bevel(F, u1, u1 + 0.1, v0 - 0.02, v1, 0, 0.026, 0.004, SIDES, 0.97);
  s.bevel(F, u0 - 0.1, u1 + 0.1, v1, v1 + 0.11, 0, 0.03, 0.004, ALL, 0.97);
  crownOver(s, F, u0 - 0.1, u1 + 0.1, v1 + 0.11, 0, 0.03, 0.045, 0.05);
}

// ------------------------------------------------------------------------------------------------ stairs

const TURNED: Prof = [0.022, 0, 0.022, 0.1, 0.013, 0.112, 0.02, 0.125, 0.013, 0.14, 0.018, 0.17, 0.025, 0.24, 0.023, 0.3, 0.014, 0.42, 0.011, 0.5, 0.017, 0.515, 0.011, 0.53, 0.012, 0.6, 0.02, 0.615, 0.02, 0.72];
/** Moulded handrail, 6 x 6 cm, over the line; and a plain lower rail. */
const HAND: Prof = [-0.022, -0.03, 0.022, -0.03, 0.026, -0.012, 0.034, 0, 0.034, 0.014, 0.024, 0.026, 0.01, 0.031, -0.01, 0.031, -0.024, 0.026, -0.034, 0.014, -0.034, 0, -0.026, -0.012];
const box2 = (a: number, b: number): Prof => [-a, -b, a, -b, a, b, -a, b];

export type RailKind = "turned" | "square" | "iron" | "wall";

/** Post at the end of a rail. */
export function newel(k: Look, x: number, z: number, F: Frame, y0: number, y1: number, kind: RailKind, m: Mat): void {
  const { s } = k, G = new Frame(x, z, F.tx, F.tz, 1), four = SIDES | F_BACK;
  s.use(m);
  if (kind === "iron") {
    s.box(G, -0.016, 0.016, y0, y1, -0.016, 0.016, four);
    s.lathe(x, z, y1, [0.024, 0, 0.024, 0.008, 0.012, 0.014, 0.02, 0.026, 0.026, 0.042, 0.02, 0.058, 0.007, 0.066, 0, 0.068], 10);
    return;
  }
  const a = 0.058;
  s.box(G, -a, a, y0, y1, -a, a, four, 0.95);
  s.box(G, -a - 0.012, a + 0.012, y0, y0 + 0.16, -a - 0.012, a + 0.012, four | F_TOP, 0.9);
  const h = y1 - y0;
  if (h > 0.7) ring(s, G, -a + 0.016, a - 0.016, y0 + 0.24, y1 - 0.09, a, [0, 0, 0, 0.005, 0.008, 0.005, 0.014, -0.004], false, 0.95);
  // cap and ball
  for (const [e, v0, v1] of [[a + 0.012, y1 - 0.05, y1 - 0.03], [a + 0.026, y1, y1 + 0.022]] as const) s.box(G, -e, e, v0, v1, -e, e, four | F_TOP | F_BOTTOM, 0.95);
  s.lathe(x, z, y1 + 0.022, kind === "turned" ? [0.05, 0, 0.05, 0.012, 0.022, 0.024, 0.02, 0.034, 0.042, 0.052, 0.054, 0.08, 0.052, 0.104, 0.036, 0.128, 0.012, 0.14, 0, 0.141] : [0.07, 0, 0.066, 0.01, 0.02, 0.036, 0, 0.04], kind === "turned" ? 14 : 4);
}

/** Rail along a sloping or level line at u from (w0, y0) at its foot to (w1, y1). */
export function railF(k: Look, F: Frame, u: number, w0: number, y0: number, w1: number, y1: number, kind: RailKind, m: Mat, h = 0.92, posts: [boolean, boolean] = [true, true], plain = false): void {
  const { s } = k, X = (w: number) => F.x(u, w), Z = (w: number) => F.z(u, w), l = Math.hypot(w1 - w0), sl = (y1 - y0) / Math.max(1e-4, l), at = (t: number) => w0 + (w1 - w0) * t, up = (t: number) => y0 + (y1 - y0) * t;
  if (posts[0]) newel(k, X(w0), Z(w0), F, y0 - 0.02, y0 + h + 0.1, kind, m);
  if (posts[1]) newel(k, X(w1), Z(w1), F, y1 - 0.02, y1 + h + 0.1, kind, m);
  s.use(m);
  const iron = kind === "iron", low = iron ? 0.1 : 0.12, cs = Math.sqrt(1 + sl * sl);
  s.pull(X(w0), y0 + h, Z(w0), X(w1), y1 + h, Z(w1), F.tx, F.tz, iron ? [-0.022, -0.006, 0.022, -0.006, 0.02, 0.004, 0.008, 0.01, -0.008, 0.01, -0.02, 0.004] : scaled(HAND, 1, cs), !iron, false, true);
  s.pull(X(w0), y0 + low, Z(w0), X(w1), y1 + low, Z(w1), F.tx, F.tz, iron ? box2(0.012, 0.006) : box2(0.024, 0.026), false, false, true);
  const gap = iron ? 0.115 : kind === "turned" ? 0.13 : 0.12, n = Math.max(1, Math.round(l / gap));
  for (let i = 1; i < n; i++) {
    const t = i / n, w = at(t), y = up(t), x = X(w), z = Z(w), b0 = y + low + (iron ? 0 : 0.02), b1 = y + h - (iron ? 0 : 0.028 * cs);
    if (kind === "turned") s.lathe(x, z, b0, scaled(TURNED, 1, (b1 - b0) / 0.72), 8, 0.95);
    else {
      const e = iron ? 0.007 : 0.017, G = new Frame(x, z, F.tx, F.tz, 1);
      s.box(G, -e, e, b0, b1, -e, e, SIDES | F_BACK, 0.95);
      if (iron && !plain && i % 2) s.lathe(x, z, y + h * 0.56, [0.007, 0, 0.016, 0.01, 0.018, 0.02, 0.016, 0.03, 0.007, 0.04], 6);
    }
  }
}

/** Solid balustrade beside a flight: wall with a cap that follows the steps. */
export function cheek(k: Look, F: Frame, u0: number, u1: number, w0: number, y0: number, w1: number, y1: number, b: number, h: number, wall: Mat, cap: Mat, out: -1 | 1): void {
  const { s } = k, Q = (u: number, w: number, v: number): [number, number, number] => [F.x(u, w), v, F.z(u, w)];
  s.use(wall);
  s.quad(...Q(u0, w1, b), ...Q(u0, w1, y1 + h), ...Q(u0, w0, y0 + h), ...Q(u0, w0, b), 0.9);
  s.quad(...Q(u1, w0, b), ...Q(u1, w0, y0 + h), ...Q(u1, w1, y1 + h), ...Q(u1, w1, b), 0.9);
  s.front(F, u0, u1, b, y0 + h, w0, 0.8, 1);
  s.use(cap);
  const c = (u0 + u1) / 2, a = (u1 - u0) / 2 + 0.028;
  s.pull(F.x(c, w0 + 0.03), y0 + h - ((y1 - y0) / Math.max(1e-3, w0 - w1)) * 0.03, F.z(c, w0 + 0.03), F.x(c, w1), y1 + h, F.z(c, w1), F.tx, F.tz, [-a, 0, a, 0, a, 0.035, a - 0.014, 0.05, -a + 0.014, 0.05, -a, 0.035], false, false, true);
  const long = w0 - w1;
  if (!k.fine || long < 0.9) return;
  // outside: a band along the steps, and on plaster a panel framed by a moulding between it and the cap
  const u = out < 0 ? u0 : u1, ox = F.tx * out, oz = F.tz * out, rise = (y1 - y0) / long, at = (w: number) => y0 + (w0 - w) * rise;
  const line = (wa: number, wb: number, v: number, P: Prof, caps = false) => s.pull(F.x(u, wa), at(wa) + v, F.z(u, wa), F.x(u, wb), at(wb) + v, F.z(u, wb), ox, oz, P, false, false, caps);
  line(w0, w1, -0.09, [-0.004, 0, 0.024, 0, 0.024, 0.05, 0.012, 0.066, -0.004, 0.07], true);
  if (wall.layer !== L.stucco || h < 0.5) return;
  const m = 0.15, P: Prof = [-0.004, 0, 0.012, 0, 0.02, 0.01, 0.02, 0.026, 0.008, 0.036, -0.004, 0.036], lo = 0.1, hi = h - 0.13, wa = w0 - m, wb = w1 + m;
  line(wa, wb, lo, P); line(wa, wb, hi - 0.036, P);
  for (const w of [wa, wb]) s.pull(F.x(u, w), at(w) + lo, F.z(u, w), F.x(u, w), at(w) + hi, F.z(u, w), ox, oz, [-0.004, -0.018, 0.012, -0.018, 0.02, -0.008, 0.02, 0.008, 0.012, 0.018, -0.004, 0.018], false, false, false);
}

/** Flight with nosings. wood: boards on closed strings; else cast steps with a rounded edge. */
export function stepsF(k: Look, F: Frame, u0: number, u1: number, y0: number, y1: number, w0: number, w1: number, tread: Mat, riser: Mat, side: Mat, b: number | null, wood: boolean): void {
  const { s } = k, n = Math.max(1, Math.round((y1 - y0) / 0.178)), rise = (y1 - y0) / n, run = (w0 - w1) / n, o = wood ? 0.026 : 0.012, th = wood ? 0.034 : 0.03;
  const P: Prof = wood ? [0, 0, o * 0.8, 0.002, o, 0.012, o, 0.022, o * 0.7, 0.032, o * 0.2, th] : [0, 0, o, 0.006, o, 0.014, o * 0.5, 0.026, -0.004, th];
  for (let i = 0; i < n; i++) {
    const a = w0 - i * run, v = y0 + (i + 1) * rise;
    s.use(riser);
    s.front(F, u0, u1, v - rise, v - th, a, 0.62, 0.72);
    s.use(tread);
    s.sweep(world(F, [u0, a, u1, a]), false, v - th, P, false, 0.97);
    s.flat(F, u0, u1, a - run - 0.001, a + P[P.length - 2], v, true, 0.95);
  }
  if (b === null) return;
  s.use(side);
  const Q = (u: number, w: number, v: number): [number, number, number] => [F.x(u, w), v, F.z(u, w)];
  s.quad(...Q(u0, w1, b), ...Q(u0, w1, y1), ...Q(u0, w0, y0 + rise), ...Q(u0, w0, b), 0.85);
  s.quad(...Q(u1, w0, b), ...Q(u1, w0, y0 + rise), ...Q(u1, w1, y1), ...Q(u1, w1, b), 0.85);
  if (!wood) return;
  // string boards along both sides
  s.use(riser);
  for (const e of [0, 1]) {
    const c = e ? u1 + 0.014 : u0 - 0.014, sl = (y1 - y0 - rise) / Math.max(1e-3, w0 - w1);
    s.pull(F.x(c, w0 + 0.01), y0 + rise + 0.03 - sl * 0.01, F.z(c, w0 + 0.01), F.x(c, w1), y1 + 0.03, F.z(c, w1), F.tx, F.tz, [-0.014, -0.3, 0.014, -0.3, 0.014, 0.0, 0.02, 0.006, 0.02, 0.022, -0.02, 0.022, -0.02, 0.006, -0.014, 0], false, false, true, 0.95);
  }
}

const COLUMN = (r: number, h: number): number[] => [
  r * 1.42, 0, r * 1.42, 0.03, r * 1.5, 0.045, r * 1.5, 0.065, r * 1.4, 0.08, r * 1.15, 0.088, r * 1.15, 0.1, r * 1.26, 0.112, r * 1.26, 0.13, r * 1.08, 0.145, r, 0.165,
  r * 1.01, h * 0.35, r * 0.95, h * 0.65, r * 0.84, h - 0.27, r * 0.95, h - 0.262, r * 0.95, h - 0.245, r * 0.84, h - 0.238, r * 0.86, h - 0.2, r * 1.02, h - 0.16, r * 0.96, h - 0.145, r * 1.05, h - 0.1, r * 1.34, h - 0.055, r * 1.3, h - 0.04];
/** Column with base, swelling shaft and a leafy capital. */
export function columnF(k: Look, F: Frame, u: number, w: number, r: number, y0: number, y1: number): void {
  const { s, c } = k, G = new Frame(F.x(u, w), F.z(u, w), F.tx, F.tz, 1), h = y1 - y0, p = r * 1.5;
  s.use(c.trim);
  s.box(G, -p, p, y0, y0 + 0.055, -p, p, ALL | F_BACK, 0.95);
  s.lathe(G.ox, G.oz, y0 + 0.055, COLUMN(r, h - 0.055), 18);
  s.box(G, -p, p, y1 - 0.04, y1, -p, p, ALL | F_BACK, 0.95);
  // volutes at the corners
  s.use(c.trim);
  for (const [a, b] of [[1, 1], [-1, 1], [1, -1], [-1, -1]]) { const x = G.x(a * r * 1.12, b * r * 1.12), z = G.z(a * r * 1.12, b * r * 1.12); s.lathe(x, z, y1 - 0.105, [0.006, 0, r * 0.2, 0.012, r * 0.26, 0.035, r * 0.18, 0.058, r * 0.22, 0.066], 6, 0.9); }
}

/** Slim turned post on the corner of a bay, with rings at every storey. `walls`: the directions (x, z) of the two walls that meet at the post; the part of it between them is inside the bay and not made. */
export function colonetteF(k: Look, x: number, z: number, y0: number, y1: number, floors: number[], walls?: readonly number[]): void {
  const { s, c } = k, r = 0.045, p: number[] = [r * 1.5, 0, r * 1.5, 0.1, r * 1.2, 0.115, r * 1.3, 0.13, r * 1.3, 0.15, r, 0.165];
  s.use(c.trim);
  for (const f of floors) {
    const h = f - y0;
    if (h < 0.7 || h > y1 - y0 - 0.5) continue;
    for (const d of [-0.42, 0.32]) {
      // out of reach the groove of a centimetre in the ring is a line for the normal map
      const band = s.high(y0 + h + d) ? [r, h + d, r * 1.35, h + d + 0.012, r * 1.35, h + d + 0.068, r, h + d + 0.08] : [r, h + d, r * 1.35, h + d + 0.012, r * 1.35, h + d + 0.03, r * 1.1, h + d + 0.04, r * 1.35, h + d + 0.05, r * 1.35, h + d + 0.068, r, h + d + 0.08];
      p.push(...band);
    }
  }
  const h = y1 - y0;
  p.push(...thinProf([r * 0.95, h - 0.2, r * 1.2, h - 0.19, r * 1.2, h - 0.17, r, h - 0.16, r * 1.1, h - 0.1, r * 1.5, h - 0.05, r * 1.5, h], tolAt(s, y1 - 0.2)));
  let from = 0, span = Math.PI * 2, n = 10;
  if (walls && SLIM.on) {
    // what lies between the walls is in the bay; the rest, and a little more for the rings, is turned with as fine a step as before
    const ta = Math.atan2(walls[1], walls[0]), tb = Math.atan2(walls[3], walls[2]);
    let inner = tb - ta;
    inner = Math.atan2(Math.sin(inner), Math.cos(inner));
    const m = 0.15;
    if (Math.abs(inner) > 0.3 && Math.abs(inner) < Math.PI - 0.2) { from = (inner > 0 ? tb : ta) - m; span = Math.PI * 2 - Math.abs(inner) + 2 * m; n = Math.max(6, Math.ceil((10 * span) / (Math.PI * 2))); }
  }
  s.lathe(x, z, y0, p, n, 0.95, from, span);
}

// ------------------------------------------------------------------------------------------------ cornices

/** Outline of a bracket as shares of depth and height, from the foot at the wall to the front under the cornice. */
const SCROLLS: Prof[] = [
  [0, -1, 0.1, -1, 0.2, -0.96, 0.26, -0.88, 0.25, -0.78, 0.19, -0.7, 0.22, -0.6, 0.32, -0.5, 0.48, -0.42, 0.68, -0.37, 0.84, -0.33, 0.95, -0.25, 1, -0.15, 0.96, -0.07, 0.98, 0],
  [0, -1, 0.14, -0.98, 0.2, -0.9, 0.2, -0.62, 0.26, -0.58, 0.26, -0.52, 0.36, -0.36, 0.55, -0.25, 0.8, -0.2, 0.92, -0.2, 0.92, -0.14, 1, -0.12, 1, 0],
  [0, -1, 0.3, -0.98, 0.42, -0.9, 0.46, -0.78, 0.4, -0.66, 0.44, -0.5, 0.58, -0.36, 0.78, -0.27, 0.95, -0.24, 1, -0.16, 1, 0],
];
export function bracketsF(k: Look, path: number[], y: number, h: number, d: number, width: number, gap: number, sort: number, face: Mat, pairs = false): void {
  const { s, c } = k, P0 = SCROLLS[sort % SCROLLS.length], t0 = tolAt(s, y - h), P = thinProf(P0, t0, d, h);
  // the raised strip runs from the scroll's fifth point (or the last kept one below it) to two points before its end
  let st = 0;
  for (let q = 0; q < P.length / 2; q++) if (P[q * 2 + 1] <= P0[9] + 1e-9) st = q;
  const DROP = [0, 0, 0.016, 0.01, 0.024, 0.03, 0.014, 0.048, 0.022, 0.056, 0.022, 0.075], drop = thinProf(DROP, t0 * 0.6), dn = t0 > 0 ? 6 : 8;
  for (let i = 0; i + 3 < path.length; i += 2) {
    const F = Frame.between(path[i], path[i + 1], path[i + 2], path[i + 3]);
    if (F.len < width * 2.2) continue;
    const n = Math.max(1, Math.round((F.len - width * 1.6) / gap)), us: number[] = [];
    for (let j = 0; j <= n; j++) { const u = width * 0.8 + ((F.len - width * 1.6) * j) / n; if (pairs && n > 1 && j > 0 && j < n) us.push(u - width * 0.85, u + width * 0.85); else us.push(u); }
    // each side one flat outline: the wall from foot to top, the scroll back down
    const out: number[] = [];
    for (let p = 0; p < P.length; p += 2) out.push(P[p] * d, P[p + 1] * h);
    out.push(0, 0);
    for (const u of us) {
      const a = u - width / 2, b = u + width / 2;
      s.use(c.trim);
      s.wedge(F, a, b, y - h, y, d);
      s.only(SEEN, () => {
      for (let p = 0; p + 3 < P.length; p += 2) {
        const d0 = P[p] * d, v0 = y + P[p + 1] * h, d1 = P[p + 2] * d, v1 = y + P[p + 3] * h, o = p === 0 ? 0.6 : 0.92;
        s.quad(F.x(a, d0), v0, F.z(a, d0), F.x(a, d1), v1, F.z(a, d1), F.x(b, d1), v1, F.z(b, d1), F.x(b, d0), v0, F.z(b, d0), o);
      }
      s.side(F, a, -1, y, out, 0.78);
      s.side(F, b, 1, y, out, 0.78);
      if (h > 0.3) {
        // a raised strip down the front in the second colour, and a drop below
        s.use(face);
        const e = width * 0.24, t = 0.01;
        for (let p = st * 2; p + 5 < P.length; p += 2) { const d0 = P[p] * d + t, v0 = y + P[p + 1] * h, d1 = P[p + 2] * d + t, v1 = y + P[p + 3] * h; s.quad(F.x(u - e, d0), v0, F.z(u - e, d0), F.x(u - e, d1), v1, F.z(u - e, d1), F.x(u + e, d1), v1, F.z(u + e, d1), F.x(u + e, d0), v0, F.z(u + e, d0), 0.95); }
        s.use(c.trim);
        s.lathe(F.x(u, d * 0.13), F.z(u, d * 0.13), y - h - 0.075, drop, dn, 0.9);
        s.bevel(F, a - 0.012, b + 0.012, y - 0.03, y, 0, d + 0.012, 0.004, ALL & ~F_TOP, 0.85);
      }
      });
    }
  }
}

/** Sunk panels along a frieze, between the brackets. */
export function friezeF(k: Look, path: number[], v0: number, v1: number, gap: number, width: number, field: Mat): void {
  const { s } = k;
  for (let i = 0; i + 3 < path.length; i += 2) {
    const F = Frame.between(path[i], path[i + 1], path[i + 2], path[i + 3]);
    if (F.len < width * 2.2 || v1 - v0 < 0.14) continue;
    const n = Math.max(1, Math.round((F.len - width * 1.6) / gap)), st = (F.len - width * 1.6) / n;
    s.use(field);
    for (let j = 0; j < n; j++) { const a = width * 0.8 + j * st + width * 0.75, b = width * 0.8 + (j + 1) * st - width * 0.75; if (b - a > 0.16) ring(s, F, a, b, v0, v1, 0, FRAME, true, 0.9); }
  }
}

/** Fine crown profile for a cornice of this reach and height; the top runs back over the wall. */
export const crownF = (p: number, h: number, back = -0.3): number[] => { const c = scaled(CROWN, p, h * 0.94); c[c.length - 2] = back; c[c.length - 1] = h; return c; };

/** Rain pipe with straps, a head under the cornice and a shoe at the pavement. */
export function pipeF(k: Look, F: Frame, u: number, y0: number, y1: number, m: Mat): void {
  const { s } = k, w = 0.075, r = 0.042;
  s.use(m);
  s.shaft(F.x(u, w), F.z(u, w), r, r, y0 + 0.16, y1 - 0.1, 12);
  s.bevel(F, u - 0.085, u + 0.085, y1 - 0.24, y1 - 0.04, 0, 0.16, 0.01, ALL);
  s.shaft(F.x(u, w), F.z(u, w), r * 1.25, r * 1.1, y1 - 0.3, y1 - 0.24, 12);
  s.pull(F.x(u, w), y0 + 0.17, F.z(u, w), F.x(u, w + 0.12), y0 + 0.05, F.z(u, w + 0.12), F.tx, F.tz, Array.from({ length: 20 }, (_, i) => (i & 1 ? Math.sin(((i >> 1) / 10) * 2 * Math.PI) : Math.cos(((i >> 1) / 10) * 2 * Math.PI)) * r), true, true);
  for (let v = y0 + 0.7; v < y1 - 0.5; v += 1.75) { s.box(F, u - 0.075, u + 0.075, v, v + 0.03, 0, 0.006, F_FRONT | F_TOP | F_BOTTOM); s.shaft(F.x(u, w), F.z(u, w), r + 0.004, r + 0.004, v, v + 0.03, 12); }
  for (let v = y0 + 3; v < y1 - 0.5; v += 3) s.lathe(F.x(u, w), F.z(u, w), v, [r, 0, r + 0.007, 0.004, r + 0.007, 0.05, r, 0.054], 12);
}

/** Window that stands on the wall instead of in it (attics): sash, casing, sill and a small pediment. */
export function surfaceWindow(k: Look, F: Frame, u0: number, u1: number, v0: number, v1: number, sp: WinSpec, vic: boolean): void {
  const { s, c } = k, T = SASH_TABLE[sp.kind & 15], ou = (u0 + u1) / 2 - sp.cw / 2, ov = v0 - sp.sill, split = v0 + T[4] * (v1 - v0), m = 0.12, bare: WinSpec = { ...sp, kind: sp.kind | BARE, casing: 0 };
  s.window(F, bare, u0, u1, v0, split, 0.012, ou, ov, 0.9, 0.85); s.window(F, bare, u0, u1, split, v1, 0.03, ou, ov, 0.85, 0.7);
  s.use(sashMat(k));
  sash(s, F, u0, u1, v0, split + 0.017, 0.028, 0.012, 0.05, 0.08, 0.034, T[2], T[3], T[6], 0.9);
  sash(s, F, u0, u1, split - 0.017, v1, 0.046, 0.03, 0.05, 0.034, 0.05, T[0], T[1], T[6], 0.92);
  s.use(c.trim);
  for (const [a, b] of [[u0 - m, u0], [u1, u1 + m]]) { s.bevel(F, a, b, v0 - 0.02, v1, 0, 0.07, 0.004, ALL, 0.95); s.bevel(F, a + (a < u0 ? 0 : m - 0.022), a + (a < u0 ? 0.022 : m), v0 - 0.02, v1, 0.07, 0.09, 0.005, SIDES, 0.95); }
  s.bevel(F, u0 - m - 0.035, u1 + m + 0.035, v0 - 0.07, v0 - 0.015, 0, 0.125, 0.006, ALL, 0.97);
  s.bevel(F, u0 - m, u1 + m, v1, v1 + 0.14, 0, 0.075, 0.004, ALL, 0.95);
  crownOver(s, F, u0 - m, u1 + m, v1 + 0.14, 0, 0.075, 0.08, 0.08);
  if (vic) pedimentF(k, F, u0 - m - 0.08, u1 + m + 0.08, v1 + 0.22, 0.26, 0, 0.15, c.accent);
}

// ------------------------------------------------------------------------------------------------ shops

const TILE_Q: Prof = [0, 0, 0.0025, 0.004];
/** Glazed shop front as in parts.ts, with frames, stall riser, recessed door and sign board made of their pieces. Awnings and hanging signs are items. */
export function shopF(k: Look, F: Frame, o: Shop, wall: Mat, bulk: Mat): void {
  const plan = shopPlan(k, o), { s } = k, { r, dw, dc, floor, sill, head, bh, frame, name, entry, inside } = plan, shop = inside(0).seed;
  const alu = frame[0] === 150, fm: Mat = alu ? metal(168, 170, 170, 0.38) : { layer: L.trim, r: frame[0], g: frame[1], b: frame[2], wear: 0.15 };
  const rev = 0.16, D = 1.0, way = dw / 2 + 0.44;
  // before anything is made of it: the panes have to know
  const furnished = furniture(s, F, shop, (o.u0 + o.u1) / 2, floor, Math.max(3, Math.round((o.u1 - o.u0) * 10) / 10), Math.max(3, head - floor + 0.35), dc > 0 ? [Math.max(o.u0 + 0.5, dc - way) - 0.08, Math.min(o.u1 - 0.5, dc + way) + 0.08] : null, rev + D + 0.14, rev + 0.04);
  s.use(bulk);
  s.front(F, o.u0, o.u1, Math.min(o.g0, o.g1) - 0.5, floor + 0.02, -0.02, 0.7, 0.9);
  s.use(wall);
  s.cross(F, o.u0, floor - 0.6, head, -rev, 0, 1, 0.6, 0.95);
  s.cross(F, o.u1, floor - 0.6, head, -rev, 0, -1, 0.6, 0.95);
  s.flat(F, o.u0, o.u1, -rev, 0, head, false, 0.5);
  if (o.top > head) s.front(F, o.u0, o.u1, head, o.top, 0, 0.9, 1);
  // what is right beside the glass has the light of the shop on it: jambs, head, sill, the walls and the floor of the recess
  const lit = (p: number[], strength: number) => s.spill(SPILL.near, p, [0, 0, 0, 0, 0, 0, 0, 0], shop, 0, [0, 0, 0], strength), P = (u: number, d: number, y: number) => [F.x(u, d), y, F.z(u, d)], g0 = -rev + 0.03, e = 0.008;
  lit([...P(o.u0 + e, 0, floor + bh), ...P(o.u0 + e, 0, head), ...P(o.u0 + e, g0, head), ...P(o.u0 + e, g0, floor + bh)], 0.42);
  lit([...P(o.u1 - e, g0, floor + bh), ...P(o.u1 - e, g0, head), ...P(o.u1 - e, 0, head), ...P(o.u1 - e, 0, floor + bh)], 0.42);
  lit([...P(o.u0, g0, head - e), ...P(o.u0, 0, head - e), ...P(o.u1, 0, head - e), ...P(o.u1, g0, head - e)], 0.42);
  const sort = o.steel ? 3 : Math.floor(r(9) * 4), light = head - floor > 3.0 ? Math.max(0.45, (head - floor) * 0.2) : 0;
  const sash_ = frame[0] > 200 ? 0 : frame[0] > 100 ? 5 : 2;
  const pane = (G: Frame, a: number, b: number, v0: number, v1: number, d: number, ou: number, cw: number, at = ou, deep = 0.14, turn = 0) => {
    if (b - a < 0.05 || v1 - v0 < 0.05) return;
    const sp: WinSpec = { kind: SASH.shop | BARE | (furnished ? FURNISHED : 0), use: USE.shop, cw: Math.min(12.7, q(Math.max(cw, 0.2), 0.05)), ch: Math.min(6.35, q(head - floor + 0.4)), ww: Math.min(6.35, q(cw)), wh: Math.min(6.35, q(head - floor - bh)), sill: q(bh), ...inside(at), trim: frame, sash: sash_, turn, deep };
    s.window(G, sp, a, b, v0, v1, d, ou - sp.cw / 2, floor, 0.95, 0.75);
  };
  const glass = (a: number, b: number) => {
    const n = Math.max(1, Math.round((b - a) / 2.4)), pw = (b - a) / n, g = -rev + 0.02, f = 0.05, tv = light ? head - light : head;
    for (let i = 0; i < n; i++) {
      const p = a + i * pw, e = p + pw;
      pane(F, p, e, floor + bh, head, g, (p + e) / 2, pw);
      s.use(fm);
      s.bevel(F, p, p + (i ? f / 2 : f), floor + bh, head, g, g + 0.055, 0.005, SIDES, 0.92);
      s.bevel(F, e - (i < n - 1 ? f / 2 : f), e, floor + bh, head, g, g + 0.055, 0.005, SIDES, 0.92);
      if (light) {
        s.bevel(F, p, e, tv - 0.05, tv + 0.02, g, g + 0.065, 0.006, F_FRONT | F_TOP | F_BOTTOM, 0.92);
        const m = Math.max(2, Math.round(pw / 0.42));
        for (let j = 1; j < m; j++) s.bevel(F, p + (pw * j) / m - 0.012, p + (pw * j) / m + 0.012, tv + 0.02, head - 0.05, g, g + 0.03, 0.004, SIDES, 0.9);
      }
    }
    s.use(fm);
    s.bevel(F, a, b, head - 0.05, head, g, g + 0.055, 0.005, F_FRONT | F_BOTTOM, 0.85);
    // stall riser: tiles, panels, boards or plain. Panels and boards are joinery: painted in the colour of the base, not cut in its brick or stone
    const d = -rev + 0.035, top = floor + bh, joinery = (sort === 1 || sort === 2) && MASONRY.includes(bulk.layer);
    s.use(sort === 0 || joinery ? { ...bulk, layer: L.trim, wear: sort === 0 ? 0.12 : Math.min(bulk.wear, 0.3) } : bulk);
    if (sort === 0) {
      const tw = 0.152, m = Math.max(1, Math.floor((b - a) / tw)), th = 0.076, nv = Math.max(1, Math.floor((bh - 0.09) / th)), pad = (b - a - m * tw) / 2;
      s.use({ layer: L.concrete, r: 90, g: 88, b: 84, wear: 0.5 }); s.front(F, a, b, floor, top, d - 0.003, 0.7, 0.9);
      const base = AWNINGS[Math.floor(r(10) * AWNINGS.length)];
      for (let j = 0; j < nv; j++) for (let i = 0; i < m; i++) { const e = 0.88 + 0.2 * rnd(k.seed + i * 7, j * 13 + 5); s.use({ layer: L.trim, r: base[0] * e, g: base[1] * e, b: base[2] * e, wear: 0.02 }); const x = a + pad + i * tw + (j & 1 ? 0 : 0); ring(s, F, x + 0.0015, x + tw - 0.0015, floor + 0.045 + j * th + 0.0015, floor + 0.045 + (j + 1) * th - 0.0015, d - 0.003, TILE_Q, true, 0.78 + (0.17 * j) / nv); }
    } else {
      s.front(F, a, b, floor, top, d, 0.72, 0.95);
      if (sort === 1) { const m = Math.max(1, Math.round((b - a) / 0.85)), cw = (b - a) / m; for (let i = 0; i < m; i++) ring(s, F, a + i * cw + 0.08, a + (i + 1) * cw - 0.08, floor + 0.09, top - 0.08, d, FRAME, true, 0.9); }
      else if (sort === 2) { const m = Math.max(2, Math.round((b - a) / 0.09)), cw = (b - a) / m; for (let i = 0; i < m; i++) s.bevel(F, a + i * cw + 0.001, a + (i + 1) * cw - 0.001, floor + 0.08, top - 0.03, d, d + 0.01, 0.005, SIDES, 0.88); }
    }
    s.use(fm);
    s.bevel(F, a, b, top - 0.045, top + 0.02, -rev, -rev + 0.12, 0.008, ALL, 0.95);
    lit([...P(a, -rev + 0.12, top + 0.026), ...P(a, -rev + 0.05, top + 0.026), ...P(b, -rev + 0.05, top + 0.026), ...P(b, -rev + 0.12, top + 0.026)], 0.4);
    s.bevel(F, a, b, floor, floor + 0.05, -rev, -rev + 0.05, 0.005, F_FRONT | F_TOP, 0.7);
  };
  if (dc > 0) {
    const a = dc - dw / 2 - 0.12, b = dc + dw / 2 + 0.12, sp = 0.32, v = sill, back = -rev - D;
    const la = Math.max(o.u0 + 0.5, a - sp), lb = Math.min(o.u1 - 0.5, b + sp);
    glass(o.u0, la);
    glass(lb, o.u1);
    // where the riser turns into the recess
    s.use(sort === 0 ? fm : bulk);
    for (const [p, e] of [[la - 0.03, la + 0.014], [lb - 0.014, lb + 0.03]]) s.bevel(F, p, e, floor, floor + bh + 0.004, -rev - 0.03, -rev + 0.044, 0.004, SIDES, 0.85);
    // splayed sides: glass over the same riser
    for (const [G, ou] of [[F.sub(la, -rev + 0.02, a, back), la], [F.sub(b, back, lb, -rev + 0.02), lb]] as const) {
      pane(G, 0, G.len, floor + bh, head, 0, G.len / 2, G.len, ou === la ? (la + a) / 2 : (lb + b) / 2, rev + (D - 0.02) / 2, ou === la ? Math.atan2(D + 0.02, a - la) : -Math.atan2(D + 0.02, lb - b));
      s.use(bulk); s.front(G, 0, G.len, floor, floor + bh, 0.01, 0.6, 0.8);
      s.use(fm); s.bevel(G, 0, G.len, floor + bh - 0.045, floor + bh + 0.02, 0, 0.04, 0.006, ALL, 0.85);
      s.bevel(G, 0, 0.05, floor + bh, head, 0, 0.04, 0.005, SIDES, 0.85); s.bevel(G, G.len - 0.05, G.len, floor + bh, head, 0, 0.04, 0.005, SIDES, 0.85); s.bevel(G, 0, G.len, head - 0.05, head, 0, 0.04, 0.005, F_FRONT | F_BOTTOM, 0.7);
    }
    // door: a glass leaf in its frame with a pull and a transom above
    const u0 = dc - dw / 2, u1 = dc + dw / 2, dh = 2.15, g = back + 0.03, st = alu ? 0.055 : 0.1;
    s.use(fm);
    s.front(F, a - 0.02, u0, v, head, back, 0.55, 0.45); s.front(F, u1, b + 0.02, v, head, back, 0.55, 0.45);
    if (head - v - dh <= 0.3) s.front(F, u0, u1, v + dh, head, back, 0.55, 0.45);
    pane(F, u0 + st, u1 - st, v + (alu ? 0.12 : 0.28), v + dh - st, g, dc, dw, dc, -g);
    s.use(fm);
    s.bevel(F, u0, u0 + st, v, v + dh, back, g + 0.03, 0.005, SIDES, 0.8); s.bevel(F, u1 - st, u1, v, v + dh, back, g + 0.03, 0.005, SIDES, 0.8);
    // the rails reach into the blunt edges of the stiles, or daylight shows between them
    const e0 = u0 + st - 0.008, e1 = u1 - st + 0.008;
    s.bevel(F, e0, e1, v, v + (alu ? 0.12 : 0.28), back, g + 0.03, 0.005, F_FRONT | F_TOP, 0.75); s.bevel(F, e0, e1, v + dh - st, v + dh, back, g + 0.03, 0.005, F_FRONT | F_BOTTOM, 0.75);
    if (head - v - dh > 0.3) { pane(F, u0 + 0.03, u1 - 0.03, v + dh + 0.06, head - 0.05, g, dc, dw, dc, -g); s.use(fm); s.bevel(F, u0, u1, v + dh, v + dh + 0.06, back, g + 0.045, 0.006, ALL, 0.75);
      for (const p of [u0, u1 - 0.035]) s.bevel(F, p, p + 0.035, v + dh + 0.055, head, back, g + 0.03, 0.005, SIDES, 0.7); s.bevel(F, u0, u1, head - 0.052, head, back, g + 0.03, 0.005, F_FRONT | F_BOTTOM, 0.6); }
    s.use(r(11) < 0.5 ? STEEL : BRASS);
    const hx = r(12) < 0.5 ? u0 + st + 0.06 : u1 - st - 0.06;
    s.shaft(F.x(hx, g + 0.075), F.z(hx, g + 0.075), 0.012, 0.012, v + 0.8, v + 1.25, 10, true);
    for (const y of [0.85, 1.2]) s.bar(F.x(hx, g), v + y, F.z(hx, g), F.x(hx, g + 0.075), v + y, F.z(hx, g + 0.075), 0.014);
    s.use(fm);
    s.cap(world(F, [la, -rev, a, back, b, back, lb, -rev]), [0, 1, 2, 0, 2, 3], head, false, 0.4);
    s.use(entry);
    s.flat(F, o.u0, o.u1, -rev, 0, floor + 0.01, true, 0.8);
    ramp(s, F, Math.min(la, a), Math.max(lb, b), back, -rev, v, floor + 0.01, 0.7);
    lit([...P(la, -rev, floor + 0.022), ...P(a, back + 0.05, v + 0.012), ...P(b, back + 0.05, v + 0.012), ...P(lb, -rev, floor + 0.022)], 0.5);
    s.use(fm);
    lit([...P(a, back, head - e), ...P(la, -rev, head - e), ...P(lb, -rev, head - e), ...P(b, back, head - e)], 0.38);
  } else {
    glass(o.u0, o.u1);
    s.use(bulk); s.flat(F, o.u0, o.u1, -rev, 0, floor + 0.02, true, 0.8);
  }
  if (!o.steel) shopProbe.on?.({ F, u0: o.u0, u1: o.u1, ground: Math.min(o.g0, o.g1), head, top: o.top, door: dc, dw, recess: dc > 0 ? rev + D : 0, sign: o.sign, awning: false, floor, glass: floor + bh, kind: plan.kind, name, byte: shop, key: o.key });
  if (o.sign) {
    const { kind, col, u0, u1, v0, v1, d, mark } = boardPlan(k, o, plan), sw = u1 - u0, uc = (u0 + u1) / 2;
    if (kind === BOARD.box) s.use(fm); else s.use({ layer: L.trim, r: col[0], g: col[1], b: col[2], wear: 0.1 });
    s.bevel(F, u0, u1, v0, v1, 0, d, 0.006, ALL);
    s.use({ layer: L.trim, r: col[0], g: col[1], b: col[2], wear: 0.1 });
    signText(k, F, name, u0 + 0.006, u1 - 0.006, v0 + 0.006, v1 - 0.006, d + 0.0005, mark);
    if (r(13) < 0.6 || kind === BOARD.box) { s.use(r(14) < 0.4 ? { layer: L.trim, r: 196, g: 152, b: 62, wear: 0.1 } : fm); ring(s, F, u0, u1, v0, v1, d, [0, 0, 0, 0.014, 0.01, 0.022, 0.03, 0.012, 0.036, 0], false); }
    if (kind === BOARD.lamps) {
      // goosenecks, short enough and high enough that nobody has to read between them
      const n = Math.max(2, Math.round(sw / 1.5));
      for (let j = 0; j < n; j++) {
        const u = uc - sw / 2 + (sw * (j + 0.5)) / n, y = v1 + 0.12, pt = [[0, 0], [0.1, 0.09], [0.22, 0.12], [0.31, 0.07], [0.34, 0.02]];
        s.use(IRON);
        boss(s, F, u, y, 0, [0.04, 0, 0.04, 0.01, 0.015, 0.016], 10);
        for (let q0 = 0; q0 + 1 < pt.length; q0++) s.bar(F.x(u, pt[q0][0]), y + pt[q0][1], F.z(u, pt[q0][0]), F.x(u, pt[q0 + 1][0]), y + pt[q0 + 1][1], F.z(u, pt[q0 + 1][0]), 0.018);
        s.lathe(F.x(u, 0.35), F.z(u, 0.35), y - 0.12, [0.105, 0, 0.11, 0.004, 0.092, 0.05, 0.046, 0.09, 0.028, 0.1, 0.028, 0.15, 0, 0.152], 14);
        s.use({ layer: L.names0, r: 235, g: 230, b: 220, wear: 0 }); s.mark = mark + (BOARD.lens - BOARD.lamps) * 32;
        s.flat(F, u - 0.068, u + 0.068, 0.282, 0.418, y - 0.105, false); s.mark = -1;
      }
    }
  }
  shopSpill(k, F, o, plan, o.sign ? boardPlan(k, o, plan) : null, wall);
}

// ------------------------------------------------------------------------------------------------ entries

/** What guards the steps of this house. The coarse levels use it too, so that nothing changes shape on the way. */
export function stoopKind(seed: number, vic: boolean): RailKind {
  const a = rnd(seed, 1401);
  return vic ? (a < 0.38 ? "turned" : a < 0.5 ? "square" : a < 0.74 ? "wall" : "iron") : a < 0.12 ? "square" : a < 0.55 ? "wall" : "iron";
}

/** What a recess looks like from inside the house: plastered walls and a ceiling around it, for whoever looks through the windows of a shop. */
export function shell(k: Look, F: Frame, u0: number, u1: number, D: number, v0: number, v1: number): void {
  const { s } = k, a = u0 - 0.1, b = u1 + 0.1, w = -D - 0.12, top = v1 + 0.1;
  s.use({ layer: L.stucco, r: 214, g: 208, b: 196, wear: 0.05 });
  s.cross(F, a, v0, top, w, -0.05, -1, 0.35, 0.5);
  s.cross(F, b, v0, top, w, -0.05, 1, 0.35, 0.5);
  const G = F.sub(b, w, a, w);
  s.front(G, 0, G.len, v0, top, 0, 0.35, 0.5);
  s.flat(F, a, b, w, -0.05, top, true, 0.5);
}

/** Panelled lining of a recess between u0 and u1 of a frame: dado, rail, tall panels. */
export function lining(k: Look, F: Frame, u0: number, u1: number, v0: number, v1: number, low: Mat, high: Mat): void {
  const { s } = k, w = u1 - u0;
  if (w < 0.45 || v1 - v0 < 1.8) return;
  const n = Math.max(1, Math.round(w / 0.55)), cw = w / n;
  s.use(low);
  s.bevel(F, u0, u1, v0, v0 + 0.14, 0, 0.018, 0.005, F_FRONT | F_TOP, 0.55);
  for (let i = 0; i < n; i++) ring(s, F, u0 + i * cw + 0.06, u0 + (i + 1) * cw - 0.06, v0 + 0.2, v0 + 0.86, 0, FRAME, true, 0.62);
  s.bevel(F, u0, u1, v0 + 0.93, v0 + 0.985, 0, 0.035, 0.008, F_FRONT | F_TOP | F_BOTTOM, 0.7);
  s.use(high);
  for (let i = 0; i < n; i++) ring(s, F, u0 + i * cw + 0.06, u0 + (i + 1) * cw - 0.06, v0 + 1.06, v1 - 0.2, 0, FRAME, true, 0.62);
  s.sweep(world(F, [u0, 0, u1, 0]), false, v1 - 0.09, [0, 0, 0.012, 0.004, 0.02, 0.03, 0.05, 0.06, 0.07, 0.09], false, 0.5);
}

/** Narrow window beside a door, over a panel. */
export function sidelight(k: Look, F: Frame, u0: number, u1: number, v0: number, v1: number, w: number): void {
  const { s, c } = k, y = v0 + 0.72, uc = (u0 + u1) / 2;
  if (u1 - u0 < 0.12) return;
  s.window(F, lit(k, u1 - u0, v1 - y, 0.9, 1300), u0, u1, y, v1, w + 0.012, uc - 1.5, y - 0.9, 0.7, 0.6);
  s.use(c.trim);
  ring(s, F, u0 - 0.02, u1 + 0.02, y - 0.02, v1 + 0.02, w, [0, 0, 0, 0.034, 0.012, 0.04, 0.034, 0.034, 0.04, 0.012], false, 0.65);
  const n = Math.max(2, Math.round((v1 - y) / 0.32));
  for (let i = 1; i < n; i++) { const v = y + ((v1 - y) * i) / n; s.bevel(F, u0 + 0.02, u1 - 0.02, v - 0.011, v + 0.011, w + 0.012, w + 0.03, 0.004, F_FRONT | F_TOP | F_BOTTOM, 0.65); }
  ring(s, F, u0 - 0.01, u1 + 0.01, v0 + 0.14, y - 0.09, w, FRAME, true, 0.62);
}

/** Light over a door: plain, with bars, or a fan of them. */
export function transomF(k: Look, F: Frame, u0: number, u1: number, v0: number, v1: number, w: number, sp: WinSpec, h: number): void {
  const { s } = k, um = (u0 + u1) / 2, d = w + 0.03;
  s.window(F, { ...sp, kind: sp.kind | BARE }, u0, u1, v0, v1, w + 0.02, um - 1.5, v0 - 2.3, 0.7, 0.6);
  s.use(k.c.trim);
  ring(s, F, u0 - 0.05, u1 + 0.05, v0 - 0.03, v1 + 0.05, w, [0, 0, 0, 0.04, 0.014, 0.05, 0.04, 0.042, 0.056, 0.036, 0.062, 0.02], false, 0.62);
  if (h < 0.35) return;
  s.use(sashMat(k));
  if (h < 0.75) { const n = h < 0.55 ? 3 : 4; for (let i = 1; i < n; i++) { const u = u0 + ((u1 - u0) * i) / n; s.bevel(F, u - 0.011, u + 0.011, v0, v1, w + 0.02, d + 0.008, 0.004, SIDES, 0.65); } return; }
  const R = Math.min(v1 - v0 - 0.02, (u1 - u0) / 2), r = R * 0.3;
  for (let i = 1; i < 6; i++) { const a = (Math.PI * i) / 6, c = Math.cos(a), e = Math.sin(a), l = Math.min(R / Math.max(e, 0.2), (u1 - u0) / 2 / Math.max(Math.abs(c), 1e-3), R * 1.35); s.bar(F.x(um + c * r, d), v0 + 0.01 + e * r, F.z(um + c * r, d), F.x(um + c * l, d), v0 + 0.01 + Math.min(e * l, v1 - v0), F.z(um + c * l, d), 0.016); }
  boss(s, F, um, v0 + 0.01, w + 0.02, [r, 0, r, 0.018, r * 0.86, 0.018, r * 0.86, 0], 20, 0.65);
}

/** What stands on the pier at the foot of the steps: a ball, an urn, a low pyramid, or nothing. */
export function finial(k: Look, x: number, z: number, y: number, h: number): void {
  const { s, c } = k;
  s.use(c.trim);
  if (h < 0.3) s.lathe(x, z, y, [0.07, 0, 0.07, 0.02, 0.035, 0.035, 0.03, 0.055, 0.07, 0.08, 0.1, 0.125, 0.105, 0.17, 0.09, 0.215, 0.05, 0.25, 0, 0.262], 18);
  else if (h < 0.45) s.lathe(x, z, y, [0.075, 0, 0.075, 0.025, 0.035, 0.045, 0.028, 0.08, 0.05, 0.1, 0.11, 0.15, 0.13, 0.22, 0.125, 0.27, 0.15, 0.3, 0.155, 0.325, 0.13, 0.325, 0.12, 0.29, 0, 0.28], 18);
  else if (h < 0.6) s.lathe(x, z, y, [0.17, 0, 0.17, 0.02, 0, 0.09], 4);
}
