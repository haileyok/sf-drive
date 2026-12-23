/** Building blocks of a street front: openings, trim, bays, cornices, doors, stairs, shop fronts, fire escapes. */
import { ARCHED, BOARD, L, LOOK_OF, SASH, SHOP_ROOMS, SPILL } from "./layers";
import { type Scheme, rnd } from "./palette";
import { BELT_F, WATER_F, doorF, garageF, railF, shopF, windowF } from "./relief";
import { F_BACK, F_BOTTOM, F_FRONT, F_LEFT, F_RIGHT, F_TOP, Frame, type Mat, NEAR, SEEN, type Sink, type WinSpec } from "./sink";

export interface Look {
  s: Sink;
  c: Scheme;
  /** full relief */
  hi: boolean;
  /** joinery as geometry (relief.ts), for the fronts next to the camera */
  fine?: boolean;
  /** windows from this height on have none */
  low?: number;
  /** and from this one on they are flat */
  high?: number;
  seed: number;
  use: number;
  /** names of shops that are not left to chance (types.ts) */
  signs?: number[];
}

export type Trim = "vic" | "edw" | "flat" | "stone" | "none";

export interface Op {
  u0: number;
  u1: number;
  v0: number;
  v1: number;
  kind: number;
  trim: Trim;
  /** depth of the glass behind the wall */
  rev: number;
  use?: number;
  hood?: number;
  arch?: boolean;
  /** key for the random room */
  key: number;
  /** windows with the same number belong to one room: lit together, dressed alike */
  room?: number;
  /** counts the windows of a room, 0 to 7 and round again: no two neighbours have the same things on the sill */
  nth?: number;
  /** only an opening: whatever stands in it is drawn by the caller */
  hole?: boolean;
}

export const q = (v: number, step = 0.025) => Math.round(v / step) * step;
/** Behind the glass, this deep, a plate keeps the sun from shining through the house. */
export const BEHIND = 0.07;
const CAS: Record<Trim, number> = { vic: 0.13, edw: 0.11, flat: 0.09, stone: 0, none: 0 };
const SIDES = F_FRONT | F_LEFT | F_RIGHT;
const ALL = F_FRONT | F_TOP | F_BOTTOM | F_LEFT | F_RIGHT;

/**
 * Wall between u0..u1 and v0..v1 (one storey) with openings in it, sorted by u. A window's cell is the piece of wall around it,
 * the same at both levels of detail, so that rooms, curtains and lights stay the same when the relief goes.
 */
export function strip(k: Look, F: Frame, u0: number, u1: number, v0: number, v1: number, ops: Op[], wall: Mat, w = 0, ao0 = 1, ao1 = 1): void {
  const { s } = k;
  if (k.hi && v0 > (k.high ?? 1e9)) k = { ...k, hi: false };
  // at: how far the wall is drawn; seg: where the cell of the next window starts
  let at = u0, seg = u0;
  for (let i = 0; i < ops.length; i++) {
    const o = ops[i];
    if (o.hole) {
      s.use(wall);
      s.front(F, at, o.u0, v0, v1, w, ao0, ao1);
      s.front(F, o.u0, o.u1, v0, o.v0, w, ao0, 0.95);
      s.front(F, o.u0, o.u1, o.v1, v1, w, 0.92, ao1);
      at = seg = o.u1;
      continue;
    }
    const n = ops[i + 1], c = (o.u0 + o.u1) / 2, end = n ? (n.hole ? n.u0 : (o.u1 + n.u0) / 2) : u1, sp = spec(k, o, Math.max(c - seg, end - c), v0, v1);
    const from = seg;
    seg = end;
    const ou = c - sp.cw / 2, ov = o.v0 - sp.sill;
    if (!k.hi) {
      const a = Math.max(at, ou + 0.01), b = Math.min(end, ou + sp.cw - 0.01), lo = Math.max(v0, ov + 0.005), hi = Math.min(v1, ov + sp.ch - 0.005);
      s.use(wall);
      s.front(F, at, a, v0, v1, w, ao0, ao1);
      s.front(F, b, end, v0, v1, w, ao0, ao1);
      if (lo - v0 > 0.02) s.front(F, a, b, v0, lo, w, ao0, ao0);
      if (v1 - hi > 0.02) s.front(F, a, b, hi, v1, w, ao1, ao1);
      s.window(F, sp, a, b, lo - v0 > 0.02 ? lo : v0, v1 - hi > 0.02 ? hi : v1, w, ou, ov, ao0, ao1);
      at = end;
      continue;
    }
    s.use(wall);
    // rain runs off both ends of the sill and leaves its dirt there: the wall below is cut into strips that are dark at the top
    const m = CAS[o.trim] + 0.03, L = Math.max(at, o.u0 - m - 0.2), R = Math.min(n && n.hole ? n.u0 : end, o.u1 + m + 0.2), len = 0.7 + 1.1 * rnd(k.seed, 3300 + o.key), low = Math.max(v0, o.v0 - len), d = 0.5 + 0.35 * rnd(k.seed, 3400 + o.key);
    s.front(F, at, L, v0, v1, w, ao0, ao1);
    s.front(F, L, o.u0, o.v0, v1, w, 0.97, ao1);
    s.front(F, o.u1, R, o.v0, v1, w, 0.97, ao1);
    s.front(F, L, R, v0, low, w, ao0, 1);
    const c0 = Math.max(L + 0.01, o.u0 - m), c1 = Math.min(R - 0.01, o.u1 + m), w1 = Math.min(0.2, (o.u1 - o.u0) * 0.3);
    s.stain(F, [L, c0, o.u0 + w1, o.u1 - w1, c1, R], [1, d, 0.68, 0.7, d + 0.08, 1], low, o.v0, w, low > v0 ? 1 : ao0);
    s.front(F, o.u0, o.u1, o.v1, v1, w, 0.92, ao1);
    s.plate(F, from - (F.bay && from < 0.01 ? 0.07 : 0), end + (F.bay && end > F.len - 0.01 ? 0.07 : 0), v0, v1, w - o.rev - BEHIND);
    windowIn(k, F, o, wall, w, sp, ou, ov);
    at = R;
  }
  s.use(wall);
  s.front(F, at, u1, v0, v1, w, ao0, ao1);
}

function spec(k: Look, o: Op, half: number, v0: number, v1: number): WinSpec {
  const ww = Math.min(6.35, q(o.u1 - o.u0)), wh = Math.min(6.3, q(o.v1 - o.v0)), sill = Math.min(q(Math.max(0, o.v0 - v0)), 6.3 - wh);
  return {
    kind: o.kind | (o.arch ? ARCHED : 0), use: o.use ?? k.use, cw: Math.min(12.7, Math.ceil(Math.max(half * 2, ww + 0.1) * 20) / 20), ch: Math.min(6.35, Math.ceil(Math.max(v1 - o.v0 + sill, wh + sill) * 40) / 40), ww, wh, sill,
    casing: k.hi ? 0 : CAS[o.trim], reveal: k.hi ? 0 : o.rev, seed: Math.floor(rnd(k.seed, 3000 + (o.room ?? o.key)) * 31.99) * 8 + (o.room === undefined ? Math.floor(rnd(k.seed, 4000 + o.key) * 7.99) : (o.nth ?? o.key) & 7), trim: k.c.trimRgb, sash: k.c.sash,
  };
}

/** The window itself with real depth: glass behind the wall, reveals, casing, sill and hood. */
export function windowIn(k: Look, F: Frame, o: Op, wall: Mat, w: number, sp: WinSpec, ou: number, ov: number): void {
  const { s, c } = k;
  const { u0, u1, v0, v1, rev } = o, m = CAS[o.trim], wood = m > 0, t = o.trim === "flat" ? 0.02 : 0.035, out = wood && o.trim !== "stone" ? w + t : w;
  if (k.fine && v0 < (k.low ?? 1e9)) { windowF(k, F, o, wall, w, sp, ou, ov, m); return; }
  s.use(wall);
  const inner = wood ? c.trim : wall;
  s.only(SEEN, () => {
    s.window(F, sp, u0, u1, v0, v1, w - rev, ou, ov, 0.95, 0.75);
    s.use(inner);
    let vs = v1;
    if (o.arch) {
      // spandrels over the arch, and its curved soffit
      const r = (u1 - u0) / 2, uc = (u0 + u1) / 2, n = 8;
      vs = v1 - r;
      for (let i = 0; i < n; i++) {
        const a = Math.PI * (1 - i / n), b = Math.PI * (1 - (i + 1) / n);
        const ua = uc + r * Math.cos(a), va = vs + r * Math.sin(a), ub = uc + r * Math.cos(b), vb = vs + r * Math.sin(b);
        s.use(wall);
        s.frontSlant(F, ua, ub, va, v1, vb, v1, w, 0.92);
        s.use(inner);
        s.quad(F.x(ua, w - rev), va, F.z(ua, w - rev), F.x(ua, w), va, F.z(ua, w), F.x(ub, w), vb, F.z(ub, w), F.x(ub, w - rev), vb, F.z(ub, w - rev), 0.55, 0.85);
        if (o.trim !== "none") {
          // archivolt
          s.use(c.trim);
          const R = r + 0.14, pu = (t: number, q0: number) => uc + q0 * Math.cos(t), pv = (t: number, q0: number) => vs + q0 * Math.sin(t), t = w + 0.05;
          s.quad(F.x(pu(a, r), t), pv(a, r), F.z(pu(a, r), t), F.x(pu(a, R), t), pv(a, R), F.z(pu(a, R), t), F.x(pu(b, R), t), pv(b, R), F.z(pu(b, R), t), F.x(pu(b, r), t), pv(b, r), F.z(pu(b, r), t));
          s.quad(F.x(pu(a, R), t), pv(a, R), F.z(pu(a, R), t), F.x(pu(a, R), w), pv(a, R), F.z(pu(a, R), w), F.x(pu(b, R), w), pv(b, R), F.z(pu(b, R), w), F.x(pu(b, R), t), pv(b, R), F.z(pu(b, R), t));
        }
      }
    } else s.flat(F, u0, u1, w - rev, out, v1, false, 0.55);
    s.use(inner);
    // the casing's edges towards the opening go on into it
    s.cross(F, u0, v0, vs, w - rev, out, 1, 0.65, 0.95);
    s.cross(F, u1, v0, vs, w - rev, out, -1, 0.65, 0.95);
    s.flat(F, u0, u1, w - rev, w, v0, true, 0.9);
  });
  if (o.trim === "none") return;
  s.use(c.trim);
  if (o.trim === "stone") {
    s.box(F, u0 - 0.1, u1 + 0.1, v0 - 0.16, v0, w, w + 0.09, ALL, 0.96);
    if (!o.arch) {
      s.box(F, u0 - 0.12, u1 + 0.12, v1, v1 + 0.26, w, w + 0.035, ALL, 0.96);
      if (o.hood) s.box(F, (u0 + u1) / 2 - 0.11, (u0 + u1) / 2 + 0.11, v1 - 0.02, v1 + 0.34, w, w + 0.08, ALL, 0.96);
    }
    return;
  }
  const crowned = o.trim !== "flat" && !o.arch;
  s.box(F, u0 - m, u0, v0, v1, w, w + t, F_FRONT | F_LEFT, 0.97);
  s.box(F, u1, u1 + m, v0, v1, w, w + t, F_FRONT | F_RIGHT, 0.97);
  if (!o.arch) s.box(F, u0 - m, u1 + m, v1, v1 + m * 1.5, w, w + t + 0.01, crowned ? SIDES : SIDES | F_TOP, 0.97);
  s.box(F, u0 - m - 0.03, u1 + m + 0.03, v0 - m * 0.8, v0, w, w + 0.085, ALL, 0.97);
  const hv = v1 + m * 1.5, h = o.hood ?? 0;
  if (!crowned) return;
  s.box(F, u0 - m - 0.05, u1 + m + 0.05, hv, hv + 0.055, w, w + 0.12, ALL, 0.97);
  if (o.trim === "vic") {
    // apron and little brackets under the sill
    s.box(F, u0 - m * 0.6, u0 - m * 0.6 + 0.07, v0 - m * 0.8 - 0.16, v0 - m * 0.8, w, w + 0.06, SIDES, 0.9);
    s.box(F, u1 + m * 0.6 - 0.07, u1 + m * 0.6, v0 - m * 0.8 - 0.16, v0 - m * 0.8, w, w + 0.06, SIDES, 0.9);
    if (h === 1) pediment(s, F, u0 - m - 0.06, u1 + m + 0.06, hv + 0.055, 0.26, w, 0.12);
    else if (h === 2) {
      s.box(F, u0 - m - 0.02, u1 + m + 0.02, hv + 0.055, hv + 0.2, w, w + 0.05, SIDES, 0.95);
      s.box(F, u0 - m - 0.09, u1 + m + 0.09, hv + 0.2, hv + 0.27, w, w + 0.18, ALL, 0.97);
    }
  }
}

/** Small triangular pediment. */
export function pediment(s: Sink, F: Frame, u0: number, u1: number, v: number, h: number, w: number, d: number): void {
  const um = (u0 + u1) / 2, X = (u: number, z: number) => F.x(u, z), Z = (u: number, z: number) => F.z(u, z), t = Math.min(0.09, h * 0.35);
  // tympanum
  s.tri(X(u0, w + d * 0.4), v, Z(u0, w + d * 0.4), X(um, w + d * 0.4), v + h, Z(um, w + d * 0.4), X(u1, w + d * 0.4), v, Z(u1, w + d * 0.4), 0.85);
  for (const [a, b] of [[u0, um], [um, u1]]) {
    const va = a === um ? v + h : v, vb = b === um ? v + h : v;
    s.quad(X(a, w + d), va - (a === um ? t : 0), Z(a, w + d), X(a, w + d), va + (a === um ? 0 : t * 0.4), Z(a, w + d), X(b, w + d), vb + (b === um ? 0 : t * 0.4), Z(b, w + d), X(b, w + d), vb - (b === um ? t : 0), Z(b, w + d));
    s.quad(X(a, w + d), va + (a === um ? 0 : t * 0.4), Z(a, w + d), X(a, w), va + (a === um ? 0 : t * 0.4), Z(a, w), X(b, w), vb + (b === um ? 0 : t * 0.4), Z(b, w), X(b, w + d), vb + (b === um ? 0 : t * 0.4), Z(b, w + d));
  }
}

/** Raised rectangle of moulding on a wall. */
export function panel(s: Sink, F: Frame, u0: number, u1: number, v0: number, v1: number, w = 0, m = 0.045, t = 0.022): void {
  if (u1 - u0 < 0.25 || v1 - v0 < 0.2) return;
  s.box(F, u0, u1, v0, v0 + m, w, w + t, F_FRONT | F_TOP);
  s.box(F, u0, u1, v1 - m, v1, w, w + t, F_FRONT | F_TOP | F_BOTTOM);
  s.box(F, u0, u0 + m, v0 + m, v1 - m, w, w + t, SIDES);
  s.box(F, u1 - m, u1, v0 + m, v1 - m, w, w + t, SIDES);
}

/** String course and water table, coarse and with their real mouldings. */
export const beltOf = (k: Look) => (k.fine ? BELT_F : BELT);
export const waterOf = (k: Look) => (k.fine ? WATER_F : WATER);
export const BELT = [0, 0, 0.05, 0.03, 0.05, 0.1, 0.085, 0.13, 0.085, 0.17, 0, 0.2] as const;
export const WATER = [0, 0, 0.04, 0, 0.04, 0.16, 0.075, 0.18, 0.075, 0.22, 0, 0.27] as const;

export interface Bay {
  u0: number;
  u1: number;
  p: number;
  /** angled sides, or a box */
  angled: boolean;
}

/** Plan of a bay in the frame of the wall: (u, w) pairs from left to right. */
export function bayPlan(b: Bay): number[] {
  const sr = b.angled ? Math.min(b.p * 0.8, (b.u1 - b.u0) * 0.27) : 0;
  return [b.u0, 0, b.u0 + sr, b.p, b.u1 - sr, b.p, b.u1, 0];
}

export const world = (F: Frame, plan: number[]): number[] => {
  const o: number[] = [];
  for (let i = 0; i < plan.length; i += 2) o.push(F.x(plan[i], plan[i + 1]), F.z(plan[i], plan[i + 1]));
  return o;
};

/** Brackets under a cornice along a path of (x, z) points. */
export function brackets(s: Sink, path: number[], y: number, h: number, d: number, width: number, gap: number): void {
  const P = [d * 0.32, 0, d * 0.62, h * 0.56, d, h * 0.84, d, h];
  for (let i = 0; i + 3 < path.length; i += 2) {
    const F = Frame.between(path[i], path[i + 1], path[i + 2], path[i + 3]);
    if (F.len < width * 2.2) continue;
    const n = Math.max(1, Math.round((F.len - width * 1.6) / gap));
    for (let j = 0; j <= n; j++) { const u = width * 0.8 + ((F.len - width * 1.6) * j) / n; s.bracket(F, u - width / 2, u + width / 2, y - h, h, P); }
  }
}

/** Rows of teeth; from afar only their faces. */
export function dentils(s: Sink, path: number[], y: number, h: number, d0: number, d1: number, gap: number, fine = true): void {
  s.only(fine ? NEAR : SEEN, () => { for (let i = 0; i + 3 < path.length; i += 2) {
    const F = Frame.between(path[i], path[i + 1], path[i + 2], path[i + 3]);
    const n = Math.floor(F.len / gap);
    for (let j = 0; j < n; j++) { const u = (F.len - n * gap) / 2 + j * gap + gap * 0.22; s.box(F, u, u + gap * 0.56, y, y + h, d0, d1, fine ? F_FRONT | F_BOTTOM | F_LEFT | F_RIGHT : F_FRONT, 0.85); }
  } });
}

const DOOR_W = 0.95, DOOR_H = 2.2;
/** One leaf from the atlas, 4 x 2; next to the camera a panelled one. */
export function door(k: Look, F: Frame, u: number, v: number, w: number, kind: number, color: readonly number[], width = DOOR_W, height = DOOR_H, ao = 0.9): void {
  const { s } = k;
  if (k.fine) { doorF(k, F, u, v, w - 0.01, kind, color, width, height, ao); return; }
  s.layer = L.doors; s.r = color[0]; s.g = color[1]; s.b = color[2]; s.wear = 0.1;
  const c = kind % 4, r = kind >> 2;
  // the first row of the image is the top row of doors; textures are stored bottom up
  s.decal(F, u - width / 2, u + width / 2, v, v + height, w, c * 0.25 + 0.002, r === 0 ? 0.501 : 0.001, c * 0.25 + 0.248, r === 0 ? 0.999 : 0.499, ao);
}

/**
 * For tools that paint garage doors (engine/export/houses.ts: murals in the Mission's alleys): told of each door, its frame, edges and the plane of its face (w); true when it
 * will be painted over, and the door is then drawn flat, without the joinery of the fine finish, for the paint to lie on.
 */
export const garageArt: { on: ((F: Frame, u0: number, u1: number, v0: number, v1: number, w: number) => boolean) | null } = { on: null };

export function garageDoor(k: Look, F: Frame, u0: number, u1: number, v0: number, v1: number, rev: number, kind: number, color: readonly number[], frame: Mat): void {
  const { s } = k, art = garageArt.on?.(F, u0, u1, v0, v1, -rev) ?? false;
  if (k.fine && !art) { garageF(k, F, u0, u1, v0, v1, rev, kind, color, frame); return; }
  s.layer = L.garage; s.r = color[0]; s.g = color[1]; s.b = color[2]; s.wear = 0.35;
  const c = kind & 1, r = kind >> 1;
  s.decal(F, u0, u1, v0, v1, -rev, c * 0.5 + 0.002, r === 0 ? 0.502 : 0.002, c * 0.5 + 0.498, r === 0 ? 0.998 : 0.498, 0.88);
  s.use(frame);
  s.cross(F, u0, v0, v1, -rev, 0, 1, 0.6, 0.9);
  s.cross(F, u1, v0, v1, -rev, 0, -1, 0.6, 0.9);
  s.flat(F, u0, u1, -rev, 0, v1, false, 0.5);
  if (!k.hi) return;
  s.box(F, u0 - 0.1, u0, v0, v1 + 0.1, 0, 0.025, SIDES);
  s.box(F, u1, u1 + 0.1, v0, v1 + 0.1, 0, 0.025, SIDES);
  s.box(F, u0, u1, v1, v1 + 0.1, 0, 0.025, F_FRONT | F_BOTTOM);
}

/** Straight flight from depth w0 (bottom, outside) to w1 (top), between two elevations. Solid underneath; its sides go down to `b` (null: no sides). */
export function steps(k: Look, F: Frame, u0: number, u1: number, y0: number, y1: number, w0: number, w1: number, m: Mat, b: number | null, side: Mat = m): void {
  const { s } = k, n = Math.max(1, Math.round((y1 - y0) / 0.178)), rise = (y1 - y0) / n, run = (w0 - w1) / n;
  s.use(m);
  if (!k.hi) {
    s.quad(F.x(u0, w0), y0, F.z(u0, w0), F.x(u0, w1), y1, F.z(u0, w1), F.x(u1, w1), y1, F.z(u1, w1), F.x(u1, w0), y0, F.z(u1, w0), 0.85);
  } else
    for (let i = 0; i < n; i++) {
      const a = w0 - i * run, v = y0 + (i + 1) * rise;
      s.front(F, u0, u1, v - rise, v, a, 0.75, 0.95);
      s.flat(F, u0, u1, a - run, a, v, true, 0.95);
    }
  if (b === null) return;
  s.use(side);
  // stringers down into the ground
  s.quad(F.x(u0, w1), b, F.z(u0, w1), F.x(u0, w1), y1, F.z(u0, w1), F.x(u0, w0), y0 + rise, F.z(u0, w0), F.x(u0, w0), b, F.z(u0, w0), 0.85);
  s.quad(F.x(u1, w0), b, F.z(u1, w0), F.x(u1, w0), y0 + rise, F.z(u1, w0), F.x(u1, w1), y1, F.z(u1, w1), F.x(u1, w1), b, F.z(u1, w1), 0.85);
}

/** Handrail with balusters along a sloping or level line at offset u, from (w0, y0) to (w1, y1). */
export function rail(k: Look, F: Frame, u: number, w0: number, y0: number, w1: number, y1: number, m: Mat, h = 0.92, gap = 0.16, t = 0.03): void {
  const { s } = k, l = Math.abs(w1 - w0);
  s.use(m);
  s.bar(F.x(u, w0), y0 + h, F.z(u, w0), F.x(u, w1), y1 + h, F.z(u, w1), t * 1.9);
  if (!k.hi) return;
  const n = Math.max(1, Math.round(l / gap));
  for (let i = 0; i <= n; i++) {
    const a = i / n, w = w0 + (w1 - w0) * a, y = y0 + (y1 - y0) * a, big = i === 0 || i === n;
    const f = Frame.between(F.x(u, w), F.z(u, w), F.x(u + 1, w), F.z(u + 1, w)), e = big ? t * 1.6 : t * 0.5;
    s.box(f, -e, e, y, y + h + (big ? 0.12 : 0), -e, e, F_FRONT | F_LEFT | F_RIGHT | (big ? F_TOP : 0) | 32, 0.95);
  }
}

/** Level railing parallel to the wall. */
/** The look for what stands at height y: joinery only where somebody may come near. */
export const lookAt = (k: Look, y: number): Look => (k.fine && y >= (k.low ?? 1e9) ? { ...k, fine: false } : k);

/** Bar of a railing, 2e thick. Far from the eye two of its sides will do, set like a V so that it shows from everywhere; high up one. */
export function upright(k: Look, F: Frame, u: number, w: number, y0: number, y1: number, e: number): void {
  const { s } = k;
  if (k.fine) { s.box(F, u - e, u + e, y0, y1, w - e, w + e, SIDES | F_BACK); return; }
  if (y0 > (k.high ?? 1e9)) { s.only(SEEN, () => s.front(F, u - e, u + e, y0, y1, w)); return; }
  const Q = (a: number, b: number, v: number): [number, number, number] => [F.x(a, b), v, F.z(a, b)], d = e * 1.2;
  s.quad(...Q(u - d, w - d, y0), ...Q(u - d, w - d, y1), ...Q(u, w + d, y1), ...Q(u, w + d, y0));
  s.quad(...Q(u, w + d, y0), ...Q(u, w + d, y1), ...Q(u + d, w - d, y1), ...Q(u + d, w - d, y0));
}

export function railAlong(k: Look, F: Frame, u0: number, u1: number, w: number, y: number, m: Mat, h = 0.95, gap = 0.13, t = 0.016): void {
  const { s } = (k = lookAt(k, y));
  s.use(m);
  if (k.fine) { railF(k, new Frame(F.x(u0, w), F.z(u0, w), F.nx, F.nz, 1), 0, 0, y, u0 - u1, y, h < 0.7 ? "turned" : "iron", m, h, [false, false], h > 0.7); return; }
  // from afar two flat strips are enough
  if (!k.hi) { s.front(F, u0, u1, y + h - t * 1.6, y + h + t * 1.6, w); s.front(F, u0, u1, y + h * 0.5 - t, y + h * 0.5 + t, w); return; }
  s.bar(F.x(u0, w), y + h, F.z(u0, w), F.x(u1, w), y + h, F.z(u1, w), t * 2.4);
  s.bar(F.x(u0, w), y + 0.08, F.z(u0, w), F.x(u1, w), y + 0.08, F.z(u1, w), t * 1.8);
  const n = Math.max(1, Math.round((u1 - u0) / gap));
  for (let i = 0; i <= n; i++) { const u = u0 + ((u1 - u0) * i) / n; upright(k, F, u, w, y, y + h, t / 2); }
}

export const IRON: Mat = { layer: L.trim, r: 38, g: 38, b: 40, wear: 0.5 };

/** For tools that make houses seen only from afar but at full detail otherwise: their fire escapes plain (decks, two rails as strips and a slanting stair, as at a lower level), not bar by bar. */
export const escapeLook = { plain: false };

/** Balconies with ladders over the floors of an old apartment house. */
export function fireEscape(look: Look, F: Frame, u0: number, u1: number, floors: number[], first: number, last: number, color: Mat = IRON): void {
  if (escapeLook.plain && look.hi) look = { ...look, hi: false, fine: false };
  const { s } = look, d = 1.0;
  for (let i = first; i <= last; i++) {
    const y = floors[i] - 0.05, k = lookAt(look, y);
    s.use(color);
    if (k.fine) {
      // a grating of flat bars on bearers, held by struts
      s.box(F, u0, u1, y - 0.06, y, d - 0.012, d, ALL | 32); s.box(F, u0, u1, y - 0.06, y, 0.02, 0.032, ALL);
      const m = 15;
      for (let j = 0; j < m; j++) s.box(F, u0, u1, y - 0.02, y - 0.006, 0.05 + ((d - 0.09) * j) / m, 0.05 + ((d - 0.09) * j) / m + 0.034, ALL | 32, 0.85);
      for (let u = u0; u < u1 + 0.01; u += (u1 - u0) / 3) { s.box(F, u - 0.02, u + 0.02, y - 0.06, y - 0.02, 0.02, d, SIDES | F_BOTTOM, 0.85); s.bar(F.x(u, 0.02), y - 0.62, F.z(u, 0.02), F.x(u, d * 0.72), y - 0.05, F.z(u, d * 0.72), 0.026); }
    } else s.box(F, u0, u1, y - 0.06, y, 0.02, d, k.hi ? ALL : F_FRONT | F_BOTTOM, 0.8);
    railAlong(k, F, u0, u1, d - 0.03, y, color, 0.9, 0.16, 0.018);
    for (const u of [u0 + 0.02, u1 - 0.02]) {
      if (k.hi) s.bar(F.x(u, 0.02), y + 0.9, F.z(u, 0.02), F.x(u, d), y + 0.9, F.z(u, d), 0.035);
      if (k.hi) for (let j = 1; j < 6; j++) upright(k, F, u, (j / 6) * d, y, y + 0.9, 0.008);
      if (k.hi) s.bar(F.x(u, 0.02), y - 0.75, F.z(u, 0.02), F.x(u, d * 0.85), y - 0.06, F.z(u, d * 0.85), 0.03);
    }
    if (i === first && k.hi) {
      // the drop ladder of the lowest deck, held up in its guides over the deck until somebody lets it down; it stands in a gap of the rail at the free end
      const uL = i % 2 === 0 ? u1 - 0.62 : u0 + 0.22, wL = d + 0.05, y0 = y - 0.35, y1 = y + 2.25;
      for (const u of [uL, uL + 0.4]) s.bar(F.x(u, wL), y0, F.z(u, wL), F.x(u, wL), y1, F.z(u, wL), 0.032);
      for (let v = y0 + 0.15; v < y1 - 0.05; v += 0.3) s.bar(F.x(uL, wL), v, F.z(uL, wL), F.x(uL + 0.4, wL), v, F.z(uL + 0.4, wL), 0.02);
      for (const v of [y - 0.04, y + 0.95]) for (const u of [uL - 0.03, uL + 0.43]) s.bar(F.x(u, d - 0.03), v, F.z(u, d - 0.03), F.x(u, wL + 0.03), v, F.z(u, wL + 0.03), 0.03);
    }
    if (i < last) {
      // stair up to the next balcony
      const flip = i % 2 === 0, a = flip ? u0 + 0.5 : u1 - 0.5, b = flip ? u1 - 0.6 : u0 + 0.6, y1 = floors[i + 1] - 0.05;
      if (k.hi) for (const w of [0.42, 0.86]) s.bar(F.x(a, w), y, F.z(a, w), F.x(b, w), y1, F.z(b, w), 0.045);
      else { const l = flip ? a : b, e = flip ? b : a, yl = flip ? y : y1, ye = flip ? y1 : y; s.frontSlant(F, l, e, yl - 0.05, yl + 0.05, ye - 0.05, ye + 0.05, 0.86); }
      if (k.hi) for (let j = 1; j < 12; j++) { const t = j / 12, u = a + (b - a) * t, v = y + (y1 - y) * t; s.box(F, u - 0.09, u + 0.09, v - 0.012, v, 0.42, 0.86, F_FRONT | F_TOP | F_BOTTOM); }
    } else if (k.hi) {
      // gooseneck ladder over the parapet
      const u = u1 - 0.7;
      for (const e of [-0.2, 0.2]) s.bar(F.x(u + e, 0.25), y, F.z(u + e, 0.25), F.x(u + e, 0.25), floors[floors.length - 1] + 1.1, F.z(u + e, 0.25), 0.03);
      for (let v = y + 0.3; v < floors[floors.length - 1] + 1; v += 0.3) s.bar(F.x(u - 0.2, 0.25), v, F.z(u - 0.2, 0.25), F.x(u + 0.2, 0.25), v, F.z(u + 0.2, 0.25), 0.022);
    }
  }
}

export interface Shop {
  u0: number;
  u1: number;
  /** pavement, top of the opening */
  g0: number;
  g1: number;
  top: number;
  key: number;
  sign: boolean;
  /** the shop has its door round the corner */
  side?: boolean;
  /** one side of a glass pavilion: the colour of its frames; no awning, and nothing for tools to hang on it */
  steel?: readonly number[];
}

export const AWNINGS = [[44, 74, 60], [120, 34, 32], [36, 44, 66], [210, 200, 178], [30, 30, 32], [86, 60, 40], [146, 96, 38], [70, 88, 98]];
export const FRAMES = [[34, 34, 36], [150, 152, 150], [60, 46, 34], [30, 44, 40], [226, 222, 212], [92, 30, 28]];
export const SIGNS = [[32, 34, 38], [238, 234, 224], [120, 30, 28], [26, 58, 52], [34, 46, 78], [200, 164, 76], [70, 44, 30], [222, 214, 196], [18, 18, 20], [58, 78, 60]];

/** For tools: a function set here is told of every shop front, so that awnings, hanging signs and letters (src/buildings/dev/fixtures.ts) fit it. */
/** A shop front as made: door is the middle of the door (u, -1 without), dw its width, recess how deep its entry goes in behind the wall. */
export interface ShopSpot { F: Frame; u0: number; u1: number; ground: number; head: number; top: number; door: number; dw?: number; recess?: number; sign: boolean; awning: boolean; floor: number; glass: number; kind: number; name: number; byte: number; key: number }
export const shopProbe: { on: ((o: ShopSpot) => void) | null } = { on: null };

/** Floor in front of a shop's door: cast and smoothed, painted, or red tiles. */
const ENTRY: readonly Mat[] = [[168, 162, 150], [146, 144, 140], [186, 176, 158], [112, 110, 108], [104, 52, 44], [70, 82, 76]].map((c) => ({ layer: L.concrete, r: c[0], g: c[1], b: c[2], wear: 0.35 }));
const TILES: Mat = { layer: L.brickpaint, r: 142, g: 82, b: 62, wear: 0.4 };

/** Number of the name of a shop: chance decides, and `signs` where neighbours would have the same trade. About one shop in thirteen stands empty (the last name, FOR LEASE). */
export function shopName(seed: number, key: number, signs?: readonly number[]): number {
  if (rnd(seed, 2601 + key * 13) < 0.075) return 95;
  for (let i = 0; signs && i < signs.length; i += 2) if (signs[i] === key) return signs[i + 1];
  return (Math.floor(rnd(seed, 2600) * 96) + key * 41) % 96;
}

/** What a shop of that name sells (SHOP_ROOMS) and the byte that its room and its light hang on. */
export function shopTrade(seed: number, key: number, name: number): { kind: number; byte: number } {
  const kind = SHOP_ROOMS[name], looks = LOOK_OF[kind], what = looks ? Number(looks[name - SHOP_ROOMS.indexOf(kind)]) : 0, a = rnd(seed, key * 31 + 41);
  return { kind, byte: kind * 23 + (!looks ? Math.floor(a * 22.99) : what ? 3 + what * 5 + Math.floor(a * 4.99) : Math.floor(a * 7.99)) };
}

/** What both forms of a shop front share: name, room, frame, door and floor. On a slope the door is at the upper end, level with the pavement. */
export function shopPlan(k: Look, o: Shop) {
  const r = (i: number) => rnd(k.seed, o.key * 31 + i), w = o.u1 - o.u0, dw = 1.05, up = o.g1 - o.g0, at = Math.abs(up) > 0.1 ? (up > 0 ? 0.78 : 0.22) : r(3) < 0.5 ? 0.5 : r(3) < 0.75 ? 0.22 : 0.78;
  const dc = w > 3.2 && !o.side ? o.u0 + w * at : -1, ground = (u: number) => o.g0 + (up * (u - o.u0)) / w, floor = (dc > 0 ? Math.max(ground(Math.max(o.u0, dc - dw / 2 - 0.44)), ground(Math.min(o.u1, dc + dw / 2 + 0.44))) : Math.max(o.g0, o.g1)) + 0.02;
  const name = shopName(k.seed, o.key, k.signs), { kind, byte } = shopTrade(k.seed, o.key, name);
  return { r, w, dw, dc, floor, sill: floor + 0.055, name, kind, bh: 0.38 + 0.25 * r(2), head: Math.min(o.top - (o.sign ? 0.62 : 0), floor + 3.7), frame: o.steel ?? FRAMES[Math.floor(r(1) * FRAMES.length)], entry: r(16) < 0.2 ? TILES : ENTRY[Math.floor(r(17) * ENTRY.length)],
    /** All panes of a shop show one room: where the middle of a pane (at u) stands in it, how wide it is and what is sold there, in the bytes that shop windows don't need. */
    inside: (u: number) => ({ casing: (128 + Math.round((u - (o.u0 + o.u1) / 2) * 10)) * 0.005, reveal: Math.min(255, Math.round(w * 10)) * 0.005, seed: byte }) };
}

/** Floor of a recess that rises from the pavement (depth w1, height v1) to the door (w0, v0), as the drawn ground does behind the wall. */
export function ramp(s: Sink, F: Frame, u0: number, u1: number, w0: number, w1: number, v0: number, v1: number, ao: number): void {
  s.quad(F.x(u0, w1), v1, F.z(u0, w1), F.x(u0, w0), v0, F.z(u0, w0), F.x(u1, w0), v0, F.z(u1, w0), F.x(u1, w1), v1, F.z(u1, w1), ao);
}

/** Boards that shine from inside, and the dark ones that carry letters which do. */
const LIT = [[240, 236, 222], [244, 240, 232], [238, 196, 66], [206, 44, 36], [40, 116, 84], [38, 78, 142], [236, 224, 190]], DARK = [[20, 21, 24], [30, 28, 32], [38, 26, 24], [24, 34, 34], [22, 24, 40], [52, 44, 36]];
/** How often a board is lit in which way (BOARD), in percent: where people eat, drink and wash until late, and everywhere else. */
const LATE = [10, 16, 30, 16, 4, 24], EARLY = [18, 40, 13, 14, 10, 5];

/** The board over a shop front: where it lies, how deep it is, its colour, and the byte that says how it shines. */
export function boardPlan(k: Look, o: Shop, p: ReturnType<typeof shopPlan>) {
  const { r, w, kind: room } = p, late = room === 3 || room === 4 || room === 7 || room === 8;
  let kind = 0, at = r(15) * 100;
  for (const share of late ? LATE : EARLY) { if (at < share) break; at -= share; kind++; }
  if (room === 10 || kind > 5) kind = BOARD.plain;
  // white light behind most boards, a colour for letters; neon has every colour
  const a = r(18), tone = kind === BOARD.neon ? [0, 1, 3, 4, 5, 6, 2, 0][Math.floor(a * 8)] : kind === BOARD.letters ? [2, 7, 2, 0, 7, 1, 6, 5][Math.floor(a * 8)] : a < (kind === BOARD.box ? 0.35 : 0.62) ? 2 : 7;
  const set = kind === BOARD.box ? LIT : kind > BOARD.box ? DARK : SIGNS, col = set[Math.floor(r(5) * set.length)], sw = Math.min(w - 0.1, 5.2), uc = (o.u0 + o.u1) / 2;
  // room for the arms of the lamps above it
  return { kind, col, u0: uc - sw / 2, u1: uc + sw / 2, v0: p.head + 0.04, v1: o.top - 0.04 - (kind === BOARD.lamps ? 0.2 : 0), d: kind === BOARD.box ? 0.17 : 0.09, mark: kind * 32 + tone * 4 + Math.floor(r(19) * 4) };
}

/** What a shop throws on its surroundings when it is lit: on the pavement, on the reveals around its glass, and its board on the wall. `wall`: colour of the wall. */
export function shopSpill(k: Look, F: Frame, o: Shop, p: ReturnType<typeof shopPlan>, b: ReturnType<typeof boardPlan> | null, wall: Mat): void {
  const { s } = k, { w, floor, head, bh, inside } = p, seed = inside(0).seed, uc = (o.u0 + o.u1) / 2, P = (u: number, d: number, y: number) => [F.x(u, d), y, F.z(u, d)];
  const over = 1.6, out = 4.6, slope = (o.g1 - o.g0) / w, y = (u: number) => o.g0 + slope * (u - o.u0) + 0.035, a = o.u0 - over, e = o.u1 + over;
  s.use({ layer: 0, r: 132, g: 128, b: 122, wear: 0 });
  s.spill(SPILL.ground, [...P(a, out, y(a)), ...P(a, 0.02, y(a)), ...P(e, 0.02, y(e)), ...P(e, out, y(e))], [a - uc, out, a - uc, 0.02, e - uc, 0.02, e - uc, out], seed, 0, [w, floor + bh - Math.min(o.g0, o.g1), head - Math.min(o.g0, o.g1)]);
  if (b && b.kind > BOARD.lamps) {
    const m = 0.55, u0 = b.u0 - m, u1 = b.u1 + m, v0 = head, v1 = b.v1 + m, d = 0.014, vc = (b.v0 + b.v1) / 2;
    s.use(wall);
    s.spill(SPILL.board, [...P(u0, d, v0), ...P(u0, d, v1), ...P(u1, d, v1), ...P(u1, d, v0)], [u0 - uc, v0 - vc, u0 - uc, v1 - vc, u1 - uc, v1 - vc, u1 - uc, v0 - vc], s.seed, b.mark, [b.u1 - b.u0, b.v1 - b.v0, 0]);
  }
}

/**
 * The painted face of a sign board between u0 and u1 with a name in its middle. The layer holds 2 x 16 names in each of its colour channels; which one it is
 * stands where other walls have their wear. Texture coordinates: 0 to 1 over the letters, beyond that bare board.
 */
export function signText(k: Look, F: Frame, name: number, u0: number, u1: number, v0: number, v1: number, w: number, mark = 0): void {
  const tw = Math.min(u1 - u0 - 0.16, (v1 - v0) * 0.85 * 8), a = (u1 - u0) / tw / 2, b = ((v1 - v0) / tw) * 4;
  k.s.layer = L.names0;
  k.s.wear = (name + 0.02) / 255;
  k.s.mark = mark;
  k.s.decal(F, u0, u1, v0, v1, w, 0.5 - a, 0.5 - b, 0.5 + a, 0.5 + b);
  k.s.mark = -1;
}

/** Glazed shop front between two piers: bulkhead, display windows, recessed door, transoms, sign board, awning. */
export function shopFront(k: Look, F: Frame, o: Shop, wall: Mat, bulk: Mat): void {
  if (k.fine) { shopF(k, F, o, wall, bulk); return; }
  const plan = shopPlan(k, o), { s } = k, { r, dw, dc, floor, sill, head, bh, frame, name, kind, entry, inside } = plan, rev = 0.16, dd = 1.0;
  const fm: Mat = { layer: L.trim, r: frame[0], g: frame[1], b: frame[2], wear: 0.15 };
  // reveals and what lies under the floor on a slope
  s.use(bulk);
  s.front(F, o.u0, o.u1, Math.min(o.g0, o.g1) - 0.5, floor + 0.02, -0.02, 0.7, 0.9);
  s.use(wall);
  s.cross(F, o.u0, floor - 0.6, head, -rev, 0, 1, 0.6, 0.95);
  s.cross(F, o.u1, floor - 0.6, head, -rev, 0, -1, 0.6, 0.95);
  s.flat(F, o.u0, o.u1, -rev, 0, head, false, 0.5);
  if (o.top > head) s.front(F, o.u0, o.u1, head, o.top, 0, 0.9, 1);
  const glass = (a: number, b: number) => {
    const n = Math.max(1, Math.round((b - a) / 2.4)), pw = (b - a) / n;
    for (let i = 0; i < n; i++) {
      const sp: WinSpec = { kind: SASH.shop, use: 2, cw: Math.min(12.7, q(Math.max(pw, 0.2), 0.05)), ch: Math.min(6.35, q(head - floor + 0.4)), ww: Math.min(6.35, q(pw)), wh: Math.min(6.35, q(head - floor - bh)), sill: q(bh), ...inside(a + (i + 0.5) * pw), trim: frame, sash: frame[0] > 200 ? 0 : frame[0] > 100 ? 5 : 2 };
      s.use(fm);
      s.window(F, sp, a + i * pw, a + (i + 1) * pw, floor + bh, head, -rev, a + (i + 0.5) * pw - sp.cw / 2, floor + bh - sp.sill, 0.95, 0.7);
      if (k.hi && i) s.box(F, a + i * pw - 0.03, a + i * pw + 0.03, floor + bh, head, -rev, -rev + 0.05, SIDES);
    }
    s.use(bulk);
    s.front(F, a, b, floor, floor + bh, -rev + 0.02, 0.75, 0.95);
    if (k.hi) { s.use(fm); s.box(F, a, b, floor + bh - 0.03, floor + bh + 0.04, -rev, -rev + 0.07, F_FRONT | F_TOP | F_BOTTOM); }
  };
  if (dc > 0) {
    const a = dc - dw / 2 - 0.12, b = dc + dw / 2 + 0.12;
    glass(o.u0, a);
    glass(b, o.u1);
    // recessed doorway with splayed glass sides
    s.use(fm);
    door(k, F, dc, sill, -rev - dd, 7, frame, dw, 2.25, 0.75);
    s.use(fm);
    s.front(F, a, dc - dw / 2, floor, head, -rev - dd, 0.7, 0.6); s.front(F, dc + dw / 2, b, floor, head, -rev - dd, 0.7, 0.6);
    s.front(F, dc - dw / 2, dc + dw / 2, sill + 2.25, head, -rev - dd, 0.7, 0.5);
    // the jambs reach the face of the risers, or daylight shows in the slit beside them
    s.cross(F, a, floor, head, -rev - dd, -rev + 0.02, 1, 0.5, 0.8);
    s.cross(F, b, floor, head, -rev - dd, -rev + 0.02, -1, 0.5, 0.8);
    s.flat(F, a, b, -rev - dd, -rev, head, false, 0.45);
    s.use(entry);
    ramp(s, F, a, b, -rev - dd, 0, sill, floor + 0.01, 0.75);
    // in front of the risers: without it one looks down past their foot into nothing, a row of white specks
    s.use(bulk); s.flat(F, o.u0, a, -rev, 0, floor + 0.02, true, 0.75); s.flat(F, b, o.u1, -rev, 0, floor + 0.02, true, 0.75);
  } else {
    glass(o.u0, o.u1);
    s.use(bulk); s.flat(F, o.u0, o.u1, -rev, 0, floor + 0.02, true, 0.75);
  }
  const awning = !o.steel && r(7) < 0.38;
  if (!o.steel) shopProbe.on?.({ F, u0: o.u0, u1: o.u1, ground: Math.min(o.g0, o.g1), head, top: o.top, door: dc, dw, recess: dc > 0 ? rev + dd : 0, sign: o.sign, awning, floor, glass: floor + bh, kind, name, byte: inside(0).seed, key: o.key });
  if (!k.hi && !o.sign) return;
  if (o.sign) {
    const { col, u0, u1, v0, v1, d, mark } = boardPlan(k, o, plan);
    s.layer = L.trim; s.r = col[0]; s.g = col[1]; s.b = col[2]; s.wear = 0.1;
    s.box(F, u0, u1, v0, v1, 0, d, ALL);
    signText(k, F, name, u0, u1, v0, v1, d + 0.004, mark);
  }
  if (k.hi) shopSpill(k, F, o, plan, o.sign ? boardPlan(k, o, plan) : null, wall);
  if (awning && !k.hi) {                                   // near by it is one of the items
    const col = AWNINGS[Math.floor(r(8) * AWNINGS.length)], y1 = head + 0.02, y0 = Math.max(floor + 2.35, y1 - 0.85), p = 1.15, a = o.u0 + 0.05, b = o.u1 - 0.05;
    s.layer = L.trim; s.r = col[0]; s.g = col[1]; s.b = col[2]; s.wear = 0.4;
    const X = (u: number, d: number) => F.x(u, d), Z = (u: number, d: number) => F.z(u, d);
    s.quad(X(a, p), y0, Z(a, p), X(a, 0.02), y1, Z(a, 0.02), X(b, 0.02), y1, Z(b, 0.02), X(b, p), y0, Z(b, p));
    s.quad(X(b, p), y0, Z(b, p), X(b, 0.02), y1, Z(b, 0.02), X(a, 0.02), y1, Z(a, 0.02), X(a, p), y0, Z(a, p), 0.5);
    s.front(F, a, b, y0 - 0.22, y0, p);
    s.tri(X(a, 0.02), y0, Z(a, 0.02), X(a, 0.02), y1, Z(a, 0.02), X(a, p), y0, Z(a, p));
    s.tri(X(b, p), y0, Z(b, p), X(b, 0.02), y1, Z(b, 0.02), X(b, 0.02), y0, Z(b, 0.02));
  }
}
