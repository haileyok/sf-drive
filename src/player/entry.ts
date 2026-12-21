import { fingers } from "./moves";
import { chain, turn, type Rig } from "./rig";
import { HIP, type Seat } from "./seat";

/** Where she stands to open the door, in the car's axes: beside the end of the door, out of its way; looks at the car. */
export const BESIDE = [-1.27, -0.84], FACING = Math.PI / 2;
/** seconds the whole thing takes, and the moment from which nothing of her is outside any more */
export const SPAN = 3.05;
const HINGE = [-0.8, 0.735];

/**
 * Tracks of numbers: a line is a moment and the values there. Between them a curve that never goes beyond its two ends (Fritsch and Carlson), so
 * what stands still does stand still. All in the car's axes: x to the right, y up from the road, z ahead; metres and radians.
 */
type Track = number[][];
const track = (T: Track, t: number, k: number): number => {
  let i = 0; while (i < T.length - 2 && t > T[i + 1][0]) i++;
  const a = T[i], b = T[i + 1], h = b[0] - a[0], u = Math.max(0, Math.min(1, (t - a[0]) / h)), s = (b[k] - a[k]) / h;
  const slope = (p: number[] | undefined, q: number[], r: number[] | undefined) => {
    if (!p || !r) return 0;
    const l = (q[k] - p[k]) / (q[0] - p[0]), m = (r[k] - q[k]) / (r[0] - q[0]);
    return l * m <= 0 ? 0 : (2 * l * m) / (l + m);
  };
  const m0 = slope(T[i - 1], a, b), m1 = slope(a, b, T[i + 2]), v = u * u, w = v * u;
  return a[k] + h * ((w - 2 * v + u) * m0 + (w - v) * m1) + s * h * (3 * v - 2 * w);
};

const D = Math.PI / 180, UP = 0.89;
/** middle between the hip joints; turn of the hips to the right */
const BODY: Track = [
  [0, ...[BESIDE[0], UP, BESIDE[1]], 90 * D], [0.62, BESIDE[0], UP, BESIDE[1], 90 * D], [1.0, -1.2, UP - 0.01, -0.56, 62 * D], [1.36, -1.03, UP - 0.03, -0.27, 34 * D], [1.7, -1.02, 0.7, -0.26, 30 * D],
  [1.92, -0.85, 0.54, -0.24, 26 * D], [2.12, -0.62, 0.47, -0.22, 18 * D], [2.38, -0.41, 0.4, -0.16, 4 * D], [2.62, HIP[0], HIP[1], HIP[2], 0], [SPAN, HIP[0], HIP[1], HIP[2], 0],
];
/** degrees: hips forward, the spine (each of three), neck and head down, trunk to the left */
const TRUNK: Track = [
  [0, 3, 0, 4, 0], [0.4, 9, 2, 9, 3], [0.75, 7, 2, 7, 2], [1.36, 8, 3, 8, -1], [1.7, 25, 10, 14, 1], [1.95, 27, 12, 16, -12], [2.14, 20, 12, 15, -8], [2.38, -2, 9, 8, 0], [2.6, -11, 5, 2, 9], [2.84, -14, 4, 1, 7], [SPAN, -16, 3, 3, 0],
];
/** degrees the head turns to the right: a look back along the street before the door goes out into it, from beside the car and from the seat */
const GLANCE_IN: Track = [[0, 34], [0.2, 66], [0.4, 66], [0.86, 0], [SPAN, 0]], GLANCE_OUT: Track = [[0, 0], [2.28, 0], [2.6, -66], [2.94, -68], [SPAN, -56]];
/** heel on the ground: x, height above the ground outside or the floor of the car, z, turn, toe up */
const RIGHT: Track = [
  [0, -1.31, 0, -0.94, 1.5, 0], [0.92, -1.31, 0, -0.94, 1.5, 0], [1.14, -1.15, 0.1, -0.6, 1.0, -0.25], [1.36, -1.0, 0, -0.21, 0.55, 0], [1.46, -0.98, 0.02, -0.2, 0.52, -0.2], [1.72, -0.72, 0.43, 0.16, 0.3, -0.15], [1.92, -0.42, 0.33, 0.3, 0.1, 0.1],
  [2.12, -0.26, 0.17, 0.36, 0.05, 0.3], [2.6, -0.25, 0.165, 0.49, 0, 0.7], [SPAN, -0.25, 0.165, 0.5, 0, 0.72],
];
const LEFT: Track = [
  [0, -1.32, 0, -0.74, 1.4, 0], [0.6, -1.32, 0, -0.74, 1.4, 0], [0.8, -1.27, 0.09, -0.48, 1.0, -0.2], [1.0, -1.2, 0, -0.17, 0.62, 0], [1.95, -1.2, 0, -0.17, 0.62, 0], [2.14, -1.15, 0.07, -0.08, 0.5, -0.5], [2.34, -0.92, 0.41, 0.17, 0.25, -0.2],
  [2.52, -0.63, 0.34, 0.35, 0.05, 0.2], [2.7, -0.48, 0.19, 0.42, 0, 0.6], [SPAN, -0.47, 0.165, 0.5, 0, 0.62],
];
/** how far the door is open while she holds it or lets it go */
const DOOR: Track = [[0, 0], [0.34, 0], [0.62, 0.42], [0.98, 1.08], [1.9, 1.1], [2.5, 0.86], [2.86, 0.06], [2.94, 0], [SPAN, 0]];
/** share of the hold on the handle outside, on the pull inside, on the wheel; the rest hangs beside her */
const LEFT_HOLD: Track = [[0, 0, 0, 0], [0.3, 1, 0, 0], [0.7, 1, 0, 0], [0.95, 0, 0, 0], [2.24, 0, 0, 0], [2.5, 0, 1, 0], [2.88, 0, 1, 0], [SPAN, 0, 0, 1]];
const RIGHT_HOLD: Track = [[0, 0, 0, 0], [1.5, 0, 0, 0], [1.86, 0, 0, 1], [SPAN, 0, 0, 1]];

/** Opens the door, one leg in, sits down, the other leg, pulls the door shut; the other way round to get out. */
export class Entry {
  /** 0 = stands outside, SPAN = sits */
  t = 0;
  /** of the door, radians */
  door = 0;
  /** her middle in the car's axes */
  readonly hip = [0, 0, 0];
  private readonly from = new Float32Array(16);
  private readonly m = new Float32Array(16);

  constructor(private readonly rig: Rig, private readonly seat: Seat) { this.from[5] = this.from[15] = 1; }

  /** Sets her bones for the moment `t`; `ground`: height of the road beside the car in the car's axes. `leaves`: she gets out. Gives her matrix in the world. */
  pose(t: number, ground: number, car: Float32Array, wheel: number, leaves = false): Float32Array {
    const { rig, seat, from, hip } = this, q = rig.q, at = rig.at, out = Math.max(0, Math.min(1, (2.0 - t) / 0.6)), low = ground * out * out * (3 - 2 * out);
    this.t = t; this.door = track(DOOR, t, 1);
    const yaw = track(BODY, t, 4), c = Math.cos(yaw), s = Math.sin(yaw);
    for (let k = 0; k < 3; k++) hip[k] = track(BODY, t, k + 1);
    hip[1] += low;
    // her own axes in the car's: x' = c x + s z, z' = c z - s x
    const joint = rig.index("thighL") * 3, jy = at[joint + 1], jz = at[joint + 2];
    from[0] = c; from[2] = -s; from[8] = s; from[10] = c; from[12] = hip[0] - s * jz; from[13] = hip[1] - jy; from[14] = hip[2] - c * jz;
    const own = (x: number, y: number, z: number): [number, number, number] => { const a = x - from[12], b = z - from[14]; return [c * a - s * b, y - from[13], s * a + c * b]; };
    const way = (x: number, y: number, z: number): number[] => [c * x - s * z, y, s * x + c * z];
    q.fill(0); for (let i = 3; i < q.length; i += 4) q[i] = 1;
    const set = (n: string, x: number, y = 0, z = 0) => {
      const i = rig.index(n) * 4, a = x * D * 0.5, b = y * D * 0.5, d = z * D * 0.5; q[i] = Math.sin(a); q[i + 1] = Math.sin(b); q[i + 2] = Math.sin(d); q[i + 3] = Math.sqrt(Math.max(0, 1 - q[i] ** 2 - q[i + 1] ** 2 - q[i + 2] ** 2));
    };
    const [bow, bend, nod, side] = [1, 2, 3, 4].map((k) => track(TRUNK, t, k)), look = track(leaves ? GLANCE_OUT : GLANCE_IN, t, 1);
    set("hips", bow, 0, side * 0.4); set("spine1", bend * 0.8, 0, side * 0.6); set("spine2", bend, 0, side * 0.6); set("chest", bend, look * 0.12, side * 0.5); set("neck", nod * 0.6, look * 0.38, -side * 0.4); set("head", nod * 0.5, look * 0.5, -side * 0.4);
    set("tail2", Math.max(-24, 6 - Math.max(0, bow + bend * 2.8 + nod - 12) * 0.5)); set("tail3", 4);
    fingers(rig, 0.3 + 0.35 * Math.max(track(LEFT_HOLD, t, 1), track(LEFT_HOLD, t, 2), track(LEFT_HOLD, t, 3)));
    rig.shift.fill(0);
    rig.solve();
    const a = this.door, ca = Math.cos(a), sa = Math.sin(a);
    /** a point of the door: `back` behind its hinges, `outside` of its plane */
    const leaf = (back: number, y: number, outside: number) => own(HINGE[0] - sa * back - ca * outside, y, HINGE[1] - ca * back + sa * outside);
    const leafWay = (x: number, y: number, z: number) => way(ca * x + sa * z, y, ca * z - sa * x);
    for (const S of ["L", "R"] as const) {
      const sign = S === "L" ? -1 : 1, F = S === "L" ? LEFT : RIGHT, up = track(F, t, 2), turn = track(F, t, 4) - yaw, pitch = -track(F, t, 5), y = up + ground * Math.max(0, 1 - up / 0.16) * (t < 2.4 ? 1 : 0);
      const heel = own(track(F, t, 1), y, track(F, t, 3)), cp = Math.cos(pitch), sp = Math.sin(pitch), ct = Math.cos(turn), st = Math.sin(turn), foot = rig.index("foot" + S), high = at[foot * 3 + 1];
      // sole: x, up and ahead of the foot in her axes; the ankle stands over the heel
      const ux = -sp * st, uy = cp, uz = -sp * ct, fx = cp * st, fy = sp, fz = cp * ct;
      const X = [ct, 0, -st], U = [-ux, uy, -uz].map((v, i) => (i === 1 ? v : v)), A = [fx, -fy, fz];
      seat.bend("thigh" + S, "shin" + S, "foot" + S, heel[0] + U[0] * high + A[0] * 0.045, heel[1] + U[1] * high + A[1] * 0.045, heel[2] + U[2] * high + A[2] * 0.045, sign * 0.14 + st * 0.5, 0.45, 1);
      rig.limb(foot, ...seat.end, X[0], X[1], X[2], U[0], U[1], U[2], A[0], A[1], A[2]);
      seat.follow("foot" + S, "toe" + S);
      // hands
      const H = S === "L" ? LEFT_HOLD : RIGHT_HOLD, w1 = track(H, t, 1), w2 = track(H, t, 2), w3 = track(H, t, 3), w0 = Math.max(0, 1 - w1 - w2 - w3), arm = rig.index("uarm" + S), P = rig.index("chest") * 16, m = rig.m, o = arm * 3;
      const sx = at[o] * m[P] + at[o + 1] * m[P + 4] + at[o + 2] * m[P + 8] + m[P + 12], sy = at[o] * m[P + 1] + at[o + 1] * m[P + 5] + at[o + 2] * m[P + 9] + m[P + 13], sz = at[o] * m[P + 2] + at[o + 1] * m[P + 6] + at[o + 2] * m[P + 10] + m[P + 14];
      const p = [0, 0, 0], f = [0, 0, 0], h = [0, 0, 0], pole = [0, 0, 0], add = (w: number, P: number[], F: number[], T: number[], K: number[]) => { for (let k = 0; k < 3; k++) { p[k] += w * P[k]; f[k] += w * F[k]; h[k] += w * T[k]; pole[k] += w * K[k]; } };
      if (w0) add(w0, [sx + sign * 0.13, sy - 0.455, sz + 0.075], [sign * 0.05, -1, 0.25], [-sign * 0.25, 0.2, 1], [sign * 0.6, -0.2, -1]);
      if (w1) add(w1, leaf(1.16, 0.79, 0.12), leafWay(0.75, 0.05, 0.6), [0, 1, 0.1], [sign * 0.7, -1, -0.3]);
      if (w2) add(w2, leaf(0.62, 0.66, -0.12), leafWay(-0.6, 0.1, 0.8), [0, 1, 0], [sign * 0.5, -1, -0.4]);
      if (w3) {
        // where Seat has the hands: nine and three on the rim, going with the wheel
        const g = wheel * 0.62, u = (S === "L" ? Math.PI : 0) - g, r = 0.178, lean = 22 * D, cy = Math.sin(u) * r, k = Math.cos(-g), n = Math.sin(-g), roll = (x: number, y: number, z: number) => way(x * k - y * n, x * n + y * k, z);
        add(w3, own(-0.355 + Math.cos(u) * r + sign * 0.035, 0.725 + cy * Math.cos(lean), 0.12 + cy * Math.sin(lean)), roll(-sign * 0.42, 0.28, 0.86), roll(-sign * 0.1, 1, -0.35), [sign * 0.9, -1, -0.25]);
      }
      seat.bend("uarm" + S, "farm" + S, "hand" + S, p[0], p[1], p[2], pole[0], pole[1], pole[2]);
      seat.grasp(S, f, h);
    }
    chain(from, 0, car, this.m);
    return this.m;
  }
}

/** Goes over from one pose to the next one within a moment, wherever both are: her place and the way she looks turn over, the bones follow. */
export class Fade {
  private readonly old: Float32Array;
  private readonly place = new Float32Array(16);
  private left = 0; private span = 1;
  private readonly w = new Float32Array(16);
  private readonly r = new Float32Array(16);
  constructor(private readonly rig: Rig) { this.old = new Float32Array(rig.m.length); }

  /** from what she looks like now */
  keep(world: Float32Array, seconds: number): void {
    this.old.set(this.rig.m); this.place.set(world);
    this.left = this.span = seconds;
  }

  /** after a new pose has been set, before it goes to the card */
  mix(world: Float32Array, dt: number): void {
    if (this.left <= 0) return;
    this.left -= dt;
    const u = Math.max(0, this.left / this.span), k = u * u * (3 - 2 * u), m = this.rig.m, { w, r, old } = this;
    // the place of before, seen from the new one (its inverse: a turn and a place)
    for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) w[i * 4 + j] = world[j * 4 + i]; w[i * 4 + 3] = 0; }
    for (let j = 0; j < 3; j++) w[12 + j] = -(world[12] * w[j] + world[13] * w[4 + j] + world[14] * w[8 + j]);
    w[15] = 1;
    chain(this.place, 0, w, r); chain(this.place, 4, w, r, 4); chain(this.place, 8, w, r, 8); chain(this.place, 12, w, r, 12);
    const qw = Math.sqrt(Math.max(0, 1 + r[0] + r[5] + r[10])) / 2, f = qw > 0.08 ? 0.25 / qw : 0;
    let x = (r[6] - r[9]) * f * k, y = f ? (r[8] - r[2]) * f * k : k, z = (r[1] - r[4]) * f * k, v = qw * k + 1 - k; const l = Math.hypot(x, y, z, v); x /= l; y /= l; z /= l; v /= l;
    const px = r[12] * k, py = r[13] * k, pz = r[14] * k;
    turn(x, y, z, v, r, 0); r[12] = px; r[13] = py; r[14] = pz; r[15] = 1;
    for (let a = 0; a < this.rig.n * 16; a += 16) { for (let j = 0; j < 16; j++) w[j] = m[a + j] + (old[a + j] - m[a + j]) * k; chain(w, 0, r, m, a); }
  }
}
