import { fingers } from "./moves";
import { chain, type Rig } from "./rig";

/** The coupe's inside in its own axes (x to the right, y up, z ahead, metres): middle between the hip joints, the steering wheel, the pedals. */
export const HIP = [-0.355, 0.375, -0.135], WHEEL = [-0.355, 0.78, 0.205], RIM = 0.178, LEAN = (22 * Math.PI) / 180, HEEL = [0.165, 0.5];

/** Sits at the wheel: the back against the rest, feet at the pedals, hands on the rim. The arms and legs are bent to where hands and feet have to be. */
export class Seat {
  private readonly m = new Float32Array(16);
  private readonly from = new Float32Array(16);
  private turn = 0; private gas = 0; private time = 0;

  constructor(private readonly rig: Rig) { this.from.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]); this.from[15] = 1; }

  /** her matrix in the world for the car's */
  place(car: Float32Array): Float32Array {
    const at = this.rig.at, t = this.rig.index("thighL") * 3;
    this.from[12] = HIP[0]; this.from[13] = HIP[1] - at[t + 1]; this.from[14] = HIP[2] - at[t + 2];
    chain(this.from, 0, car, this.m);
    return this.m;
  }

  pose(wheel: number, speed: number, dt: number): void {
    const { rig } = this, q = rig.q, D = Math.PI / 180;
    this.time += dt;
    this.turn += (wheel - this.turn) * (1 - Math.exp(-dt * 18));
    this.gas += ((speed > 1 ? 1 : 0) - this.gas) * (1 - Math.exp(-dt * 4));
    q.fill(0); for (let i = 3; i < q.length; i += 4) q[i] = 1;
    const set = (n: string, x: number, y = 0, z = 0) => { const i = rig.index(n) * 4, a = x * D * 0.5, b = y * D * 0.5, c = z * D * 0.5; q[i] = Math.sin(a); q[i + 1] = Math.sin(b); q[i + 2] = Math.sin(c); q[i + 3] = Math.sqrt(Math.max(0, 1 - q[i] ** 2 - q[i + 1] ** 2 - q[i + 2] ** 2)); };
    const breath = Math.sin(this.time * 1.5) * 0.5;
    set("hips", -16); set("spine1", 1); set("spine2", 4 + breath); set("chest", 4 - breath); set("neck", 5); set("head", 2, this.turn * 8);
    set("tail2", 6); set("tail3", 4);
    fingers(rig, 0.55);
    rig.shift.fill(0);
    rig.solve();
    const at = rig.at, t = rig.index("thighL") * 3, ox = HIP[0], oy = HIP[1] - at[t + 1], oz = HIP[2] - at[t + 2];
    for (const s of [-1, 1]) {
      const S = s < 0 ? "L" : "R", press = s > 0 ? 0.03 * this.gas : 0;
      const x = s < 0 ? -0.115 : 0.105, pitch = -0.72 + (s > 0 ? 0.2 * this.gas : -0.1);
      // the foot leans on the pedal: heel down, sole towards the front
      const c = Math.cos(pitch), n = Math.sin(pitch), a = at[rig.index("foot" + S) * 3 + 1];
      const kx = x, ky = HEEL[0] - oy + a * c - 0.045 * n, kz = HEEL[1] - oz + press + a * n + 0.045 * c;
      this.bend("thigh" + S, "shin" + S, "foot" + S, kx, ky, kz, s * 0.18, 0.6, 1);
      rig.limb(rig.index("foot" + S), ...this.end, 1, 0, 0, 0, c, n, 0, -n, c);
      this.follow("foot" + S, "toe" + S);
      // hands at nine and three, going with the wheel as far as an arm does
      const g = this.turn * 0.62, w = s < 0 ? Math.PI : 0, u = w - g, cx = Math.cos(u) * RIM, cy = Math.sin(u) * RIM, wx = WHEEL[0] + cx - ox, wy = WHEEL[1] + cy * Math.cos(LEAN) - oy, wz = WHEEL[2] - oz + cy * Math.sin(LEAN);
      // the wrist lies behind the rim, a little outside
      this.bend("uarm" + S, "farm" + S, "hand" + S, wx + s * 0.035, wy - 0.055, wz - 0.085, s * 0.9, -1, -0.25);
      this.hand(S, s, g);
    }
  }

  readonly end: [number, number, number] = [0, 0, 0];

  /** two bones from their joint to x, y, z; the middle joint goes towards kx, ky, kz */
  bend(a: string, b: string, c: string, x: number, y: number, z: number, kx: number, ky: number, kz: number): void {
    const { rig } = this, at = rig.at, i = rig.index(a), j = rig.index(b), k = rig.index(c), P = rig.parent[i] * 16, m = rig.m, v = (n: number) => [at[n * 3], at[n * 3 + 1], at[n * 3 + 2]], A = v(i), B = v(j), C = v(k);
    const h = [0, 1, 2].map((r) => A[0] * m[P + r] + A[1] * m[P + 4 + r] + A[2] * m[P + 8 + r] + m[P + 12 + r]);
    const l1 = Math.hypot(...sub(B, A)), l2 = Math.hypot(...sub(C, B)), d = sub([x, y, z], h), far = Math.hypot(...d), l = Math.min(far, (l1 + l2) * 0.998), e = d.map((q) => q / far);
    const kd = kx * e[0] + ky * e[1] + kz * e[2], o = unit([kx - e[0] * kd, ky - e[1] * kd, kz - e[2] * kd]), along = (l1 * l1 - l2 * l2 + l * l) / (2 * l), out = Math.sqrt(Math.max(0, l1 * l1 - along * along));
    const mid = h.map((q, r) => q + e[r] * along + o[r] * out), end = h.map((q, r) => q + e[r] * l);
    // the same three directions in the model
    const E = unit(sub(C, A)), K0 = sub(B, A), kk = K0[0] * E[0] + K0[1] * E[1] + K0[2] * E[2], n0 = unit(cross(E, unit(K0.map((q, r) => q - E[r] * kk)))), n1 = unit(cross(e, o));
    this.shaft(i, h, unit(sub(B, A)), n0, unit(sub(mid, h)), n1);
    this.shaft(j, mid, unit(sub(C, B)), n0, unit(sub(end, mid)), n1);
    this.end[0] = end[0]; this.end[1] = end[1]; this.end[2] = end[2];
    if (a.startsWith("uarm")) { this.follow(a, "utw" + a.slice(-1)); this.follow(b, "ftw" + b.slice(-1)); }
  }

  shaft(i: number, p: number[], u0: number[], n0: number[], u: number[], n: number[]): void {
    const w0 = cross(n0, u0), w = cross(n, u), r = [0, 1, 2].map((k) => [0, 1, 2].map((c) => n0[k] * n[c] + u0[k] * u[c] + w0[k] * w[c]));
    this.rig.limb(i, p[0], p[1], p[2], r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]);
  }

  /** the hand round the rim: fingers over the top, palm to the middle */
  private hand(S: string, s: number, g: number): void {
    const c = Math.cos(-g), n = Math.sin(-g), roll = (q: number[]) => [q[0] * c - q[1] * n, q[0] * n + q[1] * c, q[2]];
    this.grasp(S, roll([-s * 0.42, 0.28, 0.86]), roll([-s * 0.1, 1, -0.35]));
  }

  /** the hand at `end`: `f` the way the fingers go, `t` the side of the thumb */
  grasp(S: string, f: number[], t: number[]): void {
    const { rig } = this, at = rig.at, i = rig.index("hand" + S), k = rig.index("middle1" + S), a = rig.index("index1" + S), b = rig.index("pinky1" + S), v = (n: number) => [at[n * 3], at[n * 3 + 1], at[n * 3 + 2]];
    const f0 = unit(sub(v(k), v(i))), t0 = sub(v(a), v(b)), d = t0[0] * f0[0] + t0[1] * f0[1] + t0[2] * f0[2], u0 = unit(t0.map((q, r) => q - f0[r] * d));
    f = unit(f); const e = t[0] * f[0] + t[1] * f[1] + t[2] * f[2], u = unit(t.map((q, r) => q - f[r] * e));
    this.shaft(i, this.end, f0, u0, f, u);
  }

  /** a bone that goes with another one */
  follow(a: string, b: string): void {
    const m = this.rig.m, i = this.rig.index(a) * 16;
    m.copyWithin(this.rig.index(b) * 16, i, i + 16);
  }
}

const sub = (a: number[], b: number[]) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: number[]) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
