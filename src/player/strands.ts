import { spin, type Rig } from "./rig";

/**
 * A plait of points that swings: the ponytail. The points live in the world, so walking, stopping and turning move them by themselves; they are drawn
 * back to where they hang when nothing moves, keep their distances and stay out of the back.
 */
export class Tail {
  private readonly bones: Int16Array;
  private readonly n: number;
  /** now and a step ago, in the world */
  private readonly p: Float32Array;
  private readonly was: Float32Array;
  private readonly long: Float32Array;
  /** from joint to joint in the model */
  private readonly d: Float32Array;
  private readonly head: number; private readonly chest: number;
  private readonly v = new Float32Array(3);
  private left = 0;
  private fresh = true;

  /** `end`: where the last bone ends in the model */
  constructor(private readonly rig: Rig, names: string[], end: [number, number, number], private readonly pull: number[]) {
    const n = (this.n = names.length), b = names.map((s) => rig.index(s)), at = (i: number) => (i < n ? [...rig.at.subarray(b[i] * 3, b[i] * 3 + 3)] : end);
    this.bones = Int16Array.from(b);
    this.p = new Float32Array((n + 1) * 3); this.was = new Float32Array((n + 1) * 3);
    this.d = Float32Array.from(b.flatMap((_, i) => at(i + 1).map((v, k) => v - at(i)[k])));
    this.long = Float32Array.from(b, (_, i) => Math.hypot(this.d[i * 3], this.d[i * 3 + 1], this.d[i * 3 + 2]));
    this.head = rig.parent[b[0]]; this.chest = rig.index("chest");
  }

  reset(): void { this.fresh = true; }

  /** after the trunk is worked out; w: the person's matrix, a turn about y and a place */
  step(dt: number, w: Float32Array): void {
    const { rig, p, was, d, long, n, bones, v, pull } = this, h = this.head * 4, c = w[0], s = w[8], X = w[12], Y = w[13], Z = w[14], g = rig.g;
    // the first point hangs on the head
    const at = rig.at, b0 = bones[0] * 3, ph = this.head * 3;
    spin(g, h, at[b0] - at[ph], at[b0 + 1] - at[ph + 1], at[b0 + 2] - at[ph + 2], v);
    const x0 = rig.p[ph] + v[0], y0 = rig.p[ph + 1] + v[1], z0 = rig.p[ph + 2] + v[2], wx = x0 * c + z0 * s + X, wy = y0 + Y, wz = z0 * c - x0 * s + Z;
    if (this.fresh) {
      this.fresh = false; this.left = 0;
      p[0] = wx; p[1] = wy; p[2] = wz;
      for (let i = 0; i < n; i++) { const o = i * 3; p[o + 3] = p[o]; p[o + 4] = p[o + 1] - long[i]; p[o + 5] = p[o + 2]; }
      was.set(p);
    }
    // the back of the neck and the hood, a ball each, in the world
    const m = rig.m, k = this.chest * 16;
    const ball = (y: number, z: number, o: number) => { const a = y * m[k + 4] + z * m[k + 8] + m[k + 12], b = y * m[k + 5] + z * m[k + 9] + m[k + 13], e = y * m[k + 6] + z * m[k + 10] + m[k + 14]; BALL[o] = a * c + e * s + X; BALL[o + 1] = b + Y; BALL[o + 2] = e * c - a * s + Z; };
    ball(1.45, -0.012, 0); ball(1.32, -0.02, 4); BALL[3] = 0.082; BALL[7] = 0.122;
    this.left = Math.min(0.05, this.left + dt);
    const T = 1 / 60, steps = Math.max(1, Math.floor(this.left / T + 1e-6)), go = this.left >= T;
    if (go) for (let q = 0; q < steps; q++) {
      this.left -= T;
      const share = (q + 1) / steps;
      const bx = p[0] + (wx - p[0]) * share, by = p[1] + (wy - p[1]) * share, bz = p[2] + (wz - p[2]) * share;
      p[0] = bx; p[1] = by; p[2] = bz;
      for (let i = 1; i <= n; i++) {
        const o = i * 3;
        // where it would hang by the head alone
        spin(g, h, d[o - 3], d[o - 2], d[o - 1], v);
        const rx = p[o - 3] + v[0] * c + v[2] * s, ry = p[o - 2] + v[1], rz = p[o - 1] + v[2] * c - v[0] * s, a = pull[i - 1];
        const x = p[o], y = p[o + 1], z = p[o + 2], air = 0.94;
        p[o] = x + (x - was[o]) * air + (rx - x) * a; p[o + 1] = y + (y - was[o + 1]) * air + (ry - y) * a - 9.81 * T * T; p[o + 2] = z + (z - was[o + 2]) * air + (rz - z) * a;
        was[o] = x; was[o + 1] = y; was[o + 2] = z;
      }
      for (let round = 0; round < 2; round++) for (let i = 1; i <= n; i++) {
        const o = i * 3;
        for (let e = 0; e < 8; e += 4) { const ex = p[o] - BALL[e], ey = p[o + 1] - BALL[e + 1], ez = p[o + 2] - BALL[e + 2], r = BALL[e + 3], l = ex * ex + ey * ey + ez * ez; if (l < r * r) { const u = r / Math.sqrt(l); p[o] = BALL[e] + ex * u; p[o + 1] = BALL[e + 1] + ey * u; p[o + 2] = BALL[e + 2] + ez * u; } }
        // It swings behind the head: it doesn't come round the neck to the front, and to the side only so far.
        const fx = p[o] - p[0], fz = p[o + 2] - p[2], on = fx * s + fz * c, by = fx * c - fz * s, far = 0.05 * i, over = Math.max(0, on + 0.022 * i - 0.008), wide = by > far ? by - far : by < -far ? by + far : 0;
        p[o] -= (s * over + c * wide) * 0.6; p[o + 2] -= (c * over - s * wide) * 0.6;
        const ex = p[o] - p[o - 3], ey = p[o + 1] - p[o - 2], ez = p[o + 2] - p[o - 1], u = long[i - 1] / Math.sqrt(ex * ex + ey * ey + ez * ez + 1e-9);
        p[o] = p[o - 3] + ex * u; p[o + 1] = p[o - 2] + ey * u; p[o + 2] = p[o - 1] + ez * u;
      }
    }
    // the bones along the points, moved with the head by what is left between two steps
    const mx = wx - p[0], my = wy - p[1], mz = wz - p[2];
    let last = h;
    for (let i = 0; i < n; i++) {
      const o = i * 3, j = bones[i], a = j * 4, r = j * 3;
      spin(g, last, d[o], d[o + 1], d[o + 2], v);
      const l = long[i], ax = v[0] / l, ay = v[1] / l, az = v[2] / l, ex = (p[o + 3] - p[o]) / l, ey = (p[o + 4] - p[o + 1]) / l, ez = (p[o + 5] - p[o + 2]) / l, bx = ex * c - ez * s, by = ey, bz = ex * s + ez * c;
      let qx = ay * bz - az * by, qy = az * bx - ax * bz, qz = ax * by - ay * bx, qw = 1 + ax * bx + ay * by + az * bz;
      const u = 1 / Math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw + 1e-9); qx *= u; qy *= u; qz *= u; qw *= u;
      const x = g[last], y = g[last + 1], z = g[last + 2], w4 = g[last + 3];
      g[a] = qw * x + qx * w4 + qy * z - qz * y; g[a + 1] = qw * y - qx * z + qy * w4 + qz * x; g[a + 2] = qw * z + qx * y - qy * x + qz * w4; g[a + 3] = qw * w4 - qx * x - qy * y - qz * z;
      const lx = p[o] + mx - X, ly = p[o + 1] + my - Y, lz = p[o + 2] + mz - Z;
      rig.p[r] = lx * c - lz * s; rig.p[r + 1] = ly; rig.p[r + 2] = lx * s + lz * c;
      rig.lay(j);
      last = a;
    }
  }
}
const BALL = new Float32Array(8);

/** The bottom of jacket and shirt: a few flaps, each a damped pendulum about its bone, pushed by what the waist does; they swing away from the body more easily than into it. */
export class Hem {
  private readonly flaps: { bone: number; out: [number, number]; x: number; z: number; vx: number; vz: number }[];
  private readonly last = new Float32Array(6);
  private readonly pull = new Float32Array(3);
  private readonly from: number;
  private readonly spine: number;
  private fresh = true;

  constructor(private readonly rig: Rig) {
    this.flaps = ([["hemL", -0.5, 0.85], ["hemR", 0.5, 0.85], ["hemB", 0, -1]] as const).map(([n, x, z]) => ({ bone: rig.index(n), out: [x, z], x: 0, z: 0, vx: 0, vz: 0 }));
    this.from = rig.place("hemL"); this.spine = rig.index("spine2");
  }

  reset(): void { this.fresh = true; }

  step(dt: number, w: Float32Array): void {
    const { rig, last, pull } = this, o = this.spine * 3, c = w[0], s = w[8], px = rig.p[o], py = rig.p[o + 1], pz = rig.p[o + 2], x = px * c + pz * s + w[12], y = py + w[13], z = pz * c - px * s + w[14], T = Math.max(dt, 0.004);
    if (this.fresh) { this.fresh = false; last[0] = x; last[1] = y; last[2] = z; last[3] = last[4] = last[5] = 0; for (const f of this.flaps) f.x = f.z = f.vx = f.vz = 0; }
    const vx = (x - last[0]) / T, vy = (y - last[1]) / T, vz = (z - last[2]) / T, k = 1 - Math.exp(-dt * 30);
    // what the flaps feel: the waist's acceleration turned round, and the wind of walking
    const ax = -(vx - last[3]) / T, ay = -(vy - last[4]) / T, az = -(vz - last[5]) / T;
    pull[0] += (Math.max(-14, Math.min(14, ax)) - pull[0]) * k; pull[1] += (Math.max(-14, Math.min(14, ay)) - pull[1]) * k; pull[2] += (Math.max(-14, Math.min(14, az)) - pull[2]) * k;
    last[0] = x; last[1] = y; last[2] = z; last[3] = vx; last[4] = vy; last[5] = vz;
    const wx = (pull[0] - vx * 0.55) * c - (pull[2] - vz * 0.55) * s, wz = (pull[0] - vx * 0.55) * s + (pull[2] - vz * 0.55) * c, up = Math.max(0, pull[1]) * 0.35, n = Math.max(1, Math.ceil(dt / 0.02)), h = dt / n;
    for (const f of this.flaps) {
      for (let i = 0; i < n; i++) {
        f.vx += ((wx + f.out[0] * up) * 1.15 - 85 * f.x - 7.5 * f.vx) * h; f.vz += ((wz + f.out[1] * up) * 1.15 - 85 * f.z - 7.5 * f.vz) * h;
        f.x += f.vx * h; f.z += f.vz * h;
        const d = f.x * f.out[0] + f.z * f.out[1], room = -0.035;
        if (d < room) { f.x += (room - d) * f.out[0] * 0.8; f.z += (room - d) * f.out[1] * 0.8; const v = f.vx * f.out[0] + f.vz * f.out[1]; if (v < 0) { f.vx -= v * f.out[0]; f.vz -= v * f.out[1]; } }
      }
      const a = Math.max(-0.4, Math.min(0.4, -f.z)) * 0.5, b = Math.max(-0.4, Math.min(0.4, f.x)) * 0.5, j = f.bone * 4;
      rig.q[j] = a; rig.q[j + 1] = 0; rig.q[j + 2] = b; rig.q[j + 3] = Math.sqrt(1 - a * a - b * b);
    }
    rig.solve(this.from);
  }
}
