/** The street floors of apartment houses: blocks cut into the plaster, a stone foot, quoins, iron in front of windows, a canopy over the door. */
import { IRON } from "./parts";
import type { Look, Op } from "./parts";
import { boss } from "./relief";
import { F_BACK, F_BOTTOM, F_FRONT, F_LEFT, F_RIGHT, F_TOP, type Frame, type Mat } from "./sink";

const ALL = F_FRONT | F_TOP | F_BOTTOM | F_LEFT | F_RIGHT, SIDES = F_FRONT | F_LEFT | F_RIGHT;

/** What an opening takes from the wall around it: sides, above, below. */
const around = (o: Op, door: number): [number, number, number] => (o.hole ? (o.v1 - o.v0 > 6 || o.v0 < -1e3 ? [door, 0.45, 9] : [0.13, 0.13, 9]) : [o.trim === "none" ? 0.02 : 0.15, o.hood ? 0.36 : 0.28, 0.2]);

/** Free stretches between u = a and b at the heights va to vb. */
function gaps(ops: Op[], a: number, b: number, va: number, vb: number, door: number): [number, number][] {
  const out: [number, number][] = [];
  let at = a;
  for (const o of ops) {
    const [m, up, down] = around(o, door);
    if (o.v1 + up <= va || o.v0 - down >= vb) continue;
    if (o.u0 - m - at > 0.12) out.push([at, o.u0 - m]);
    at = Math.max(at, o.u1 + m);
  }
  if (b - at > 0.12) out.push([at, b]);
  return out;
}

/** Courses of blocks standing a little out of the wall from v1 downwards; `ops` as in strip(), `cut`: also joints that stand upright. */
export function courses(k: Look, F: Frame, u0: number, u1: number, v0: number, v1: number, gnd: (u: number) => number, ops: Op[], m: Mat, h: number, cut: boolean): void {
  const { s } = k, d = 0.024, j = 0.032, n = Math.floor((v1 - v0) / h);
  s.use(m);
  for (let i = 0; i <= n; i++) {
    const b = v1 - i * h - j / 2, a = Math.max(v0, b - h + j);
    if (b - a < 0.06) continue;
    for (const [p, e] of gaps(ops, u0, u1, a, b, 0.24)) {
      if (Math.min(gnd(p), gnd(e)) > b) continue;
      const w = cut ? 0.92 : 1e9, c = Math.max(1, Math.round((e - p) / w)), l = (e - p) / c;
      // in every other course the upright joints stand between those of the one below
      const cuts = c < 2 ? [p, e] : i & 1 ? [p, ...Array.from({ length: c }, (_, q) => p + (q + 0.5) * l), e] : Array.from({ length: c + 1 }, (_, q) => p + q * l);
      for (let q = 0; q + 1 < cuts.length; q++) {
        const x0 = cuts[q] + (q ? j / 2 : 0), x1 = cuts[q + 1] - (q + 2 < cuts.length ? j / 2 : 0);
        if (k.fine) s.bevel(F, x0, x1, a, b, 0, d, 0.008, ALL, 0.98); else s.box(F, x0, x1, a, b, 0, d, ALL, 0.98);
      }
    }
  }
}

/** Foot of the wall in stone, in steps where the street is steep. */
export function plinth(k: Look, F: Frame, u0: number, u1: number, gnd: (u: number) => number, ops: Op[], m: Mat, h: number): void {
  const { s } = k;
  s.use(m);
  for (const [p, e] of gaps(ops.filter((o) => o.hole), u0, u1, -1e9, 1e9, 0.24)) {
    const steep = Math.abs(gnd(e) - gnd(p)) / (e - p), n = Math.max(1, Math.ceil((e - p) / (steep > 0.03 ? Math.max(1.2, 0.3 / steep) : 60))), l = (e - p) / n;
    for (let i = 0; i < n; i++) {
      const a = p + i * l, b = a + l, g0 = gnd(a), g1 = gnd(b), top = Math.max(g0, g1) + h;
      if (k.fine) s.bevel(F, a, b, Math.min(g0, g1) - 0.3, top, 0, 0.05, 0.012, SIDES | F_TOP, 0.92); else s.box(F, a, b, Math.min(g0, g1) - 0.3, top, 0, 0.05, SIDES | F_TOP, 0.92);
    }
  }
}

/** Long and short blocks up the end of a front; dir: 1 when the wall goes on towards larger u. */
export function quoins(k: Look, F: Frame, u: number, dir: 1 | -1, v0: number, v1: number, m: Mat): void {
  const { s } = k, h = 0.37, n = Math.floor((v1 - v0) / h), H = (v1 - v0) / Math.max(1, n);
  s.use(m);
  for (let i = 0; i < n; i++) {
    const w = i & 1 ? 0.3 : 0.5, a = dir > 0 ? u : u - w;
    if (k.fine) s.bevel(F, a, a + w, v0 + i * H + 0.012, v0 + (i + 1) * H - 0.012, 0, 0.032, 0.007, ALL, 0.98); else s.box(F, a, a + w, v0 + i * H + 0.012, v0 + (i + 1) * H - 0.012, 0, 0.032, ALL, 0.98);
  }
}

/** Iron bars before a window that one could climb into. */
export function guard(k: Look, F: Frame, u0: number, u1: number, v0: number, v1: number, w: number, sort: number): void {
  const { s } = k, n = Math.max(4, Math.round((u1 - u0) / 0.12)), t = 0.0065, a = u0 - 0.03, b = u1 + 0.03, H = v1 - v0, d = w + 0.05;
  s.use(IRON);
  const rails = sort === 1 ? [0.06, H * 0.74, H * 0.74 + 0.13, H - 0.05] : sort === 2 ? [0.06, H * 0.45, H - 0.05] : [0.1, H - 0.12];
  for (const y of rails) {
    s.box(F, a, b, v0 + y - 0.004, v0 + y + 0.004, d - 0.016, d + 0.016, ALL | F_BACK);
    for (const u of [a, b - 0.012]) s.box(F, u, u + 0.012, v0 + y - 0.012, v0 + y + 0.012, w - 0.02, d, F_LEFT | F_RIGHT | F_TOP | F_BOTTOM);
  }
  const top = sort === 0 ? H + 0.02 : H - 0.05;
  for (let i = 0; i <= n; i++) {
    const u = a + 0.012 + ((b - a - 0.024) * i) / n;
    s.box(F, u - t, u + t, v0 + (sort ? 0.06 : 0.02), v0 + top, d - t, d + t, SIDES | F_BACK | F_TOP);
    if (sort === 1 && i < n) boss(s, F, u + (b - a - 0.024) / n / 2, v0 + H * 0.74 + 0.065, d - 0.005, [0.034, 0.01, 0.046, 0.01, 0.046, 0], 8);
  }
}

/** Flat canopy that hangs from the wall over the door, w deep. */
export function canopy(k: Look, F: Frame, u0: number, u1: number, v: number, w: number, m: Mat, glass: boolean): void {
  const { s } = k, t = 0.16;
  s.use(m);
  s.box(F, u0, u1, v, v + t, 0, w, SIDES | F_BOTTOM, 0.95);
  s.box(F, u0 - 0.03, u1 + 0.03, v + t - 0.045, v + t, 0, w + 0.03, ALL);
  if (k.fine) {
    s.box(F, u0 - 0.018, u1 + 0.018, v, v + 0.03, 0, w + 0.018, ALL);
    if (glass) for (let i = 0, n = Math.round((u1 - u0) / 0.4); i < n; i++) s.box(F, u0 + ((u1 - u0) * (i + 0.5)) / n - 0.012, u0 + ((u1 - u0) * (i + 0.5)) / n + 0.012, v - 0.016, v, 0.05, w - 0.05, ALL);
  }
  s.use(IRON);
  for (const u of [u0 + 0.12, u1 - 0.12]) { s.bar(F.x(u, 0), v + 1.25, F.z(u, 0), F.x(u, w - 0.15), v + t, F.z(u, w - 0.15), k.fine ? 0.018 : 0.03); s.box(F, u - 0.05, u + 0.05, v + 1.2, v + 1.3, 0, 0.02, ALL); }
}
