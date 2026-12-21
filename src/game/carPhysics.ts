/** A rear-engined sports coupe on San Francisco's hills: tyres, springs, slopes, collisions. No Babylon in here, so it runs in Node for tests. */
export interface Ground {
  /** Height of the smooth surface, and what a kerb adds to it. */
  height(x: number, z: number): number;
  kerb(x: number, z: number): number;
  /** Is there a wall? */
  solid(x: number, z: number): boolean;
  /** Grip of the surface, 1 = dry asphalt. */
  grip(x: number, z: number): number;
}
export interface Box { x: number; z: number; heading: number; length: number; width: number; v: number }

/** Do two boxes seen from above touch? */
export function touch(a: Omit<Box, "v">, b: Omit<Box, "v">): boolean {
  const dx = b.x - a.x, dz = b.z - a.z;
  if (Math.hypot(dx, dz) > (a.length + a.width + b.length + b.width) / 2) return false;
  for (const [t, o] of [[a, b], [b, a]]) {
    const s = Math.sin(t.heading), k = Math.cos(t.heading), c = Math.abs(Math.cos(o.heading - t.heading)), e = Math.abs(Math.sin(o.heading - t.heading));
    if (Math.abs(dx * s + dz * k) > (t.length + o.length * c + o.width * e) / 2 || Math.abs(dx * k - dz * s) > (t.width + o.width * c + o.length * e) / 2) return false;
  }
  return true;
}
export interface Input { gas: number; brake: number; steer: number; hand: boolean }

const M = 1450, IZ = 2150, IP = 2100, IR = 620, A = 1.36, B = 1.09, L = A + B, T = 0.77, H = 0.46, G = 9.81;
const SPRING = 46000, DAMP = 4300, SAG = (M * G) / 4 / SPRING, MU = 1.12, POWER = 285e3, PULL = 9200;
const RATIOS = [3.91, 2.29, 1.65, 1.3, 1.08, 0.88, 0.71], FINAL = 3.44;
export const HALF_LENGTH = 2.26, HALF_WIDTH = 0.92;

/** Sideways force of a tyre by slip angle: rises, peaks near 7 degrees, falls off a little. */
const tyre = (a: number) => Math.sin(1.45 * Math.atan(11.5 * a));

export class CarPhysics {
  x = 0; y = 0; z = 0; yaw = 0;
  /** Speed forwards and to the right, turning speed (clockwise). */
  u = 0; w = 0; r = 0;
  /** Slope of the body along and across, as height per metre. */
  along = 0; across = 0;
  steer = 0; rpm = 900; gear = 1; spin = [0, 0];
  /** How hard the rear tyres slide (0..1), for smoke and noise; force of the last crash in m/s. */
  slide = 0; crash = 0; air = false;
  readonly wheels = [0, 0, 0, 0];                                       // how far each wheel stands above (+) its place at rest: fl fr rl rr
  private vy = 0; private va = 0; private vc = 0; private ax = 0; private gas = 0; private shift = 0;
  private readonly bump = [0, 0, 0, 0];
  private readonly last = [NaN, NaN, NaN, NaN];

  constructor(private readonly ground: Ground) {}

  place(x: number, z: number, yaw: number): void {
    this.x = x; this.z = z; this.yaw = yaw; this.u = this.w = this.r = this.vy = this.va = this.vc = this.ax = 0;
    const h = this.corners().map(([px, pz]) => this.ground.height(px, pz));
    this.y = (h[0] + h[1] + h[2] + h[3]) / 4;
    this.along = (h[0] + h[1] - h[2] - h[3]) / 2 / L; this.across = (h[1] + h[3] - h[0] - h[2]) / 2 / (2 * T);
    this.last.fill(NaN); this.bump.fill(0);
  }

  get speed(): number { return Math.hypot(this.u, this.w); }

  private corners(): [number, number][] {
    const s = Math.sin(this.yaw), c = Math.cos(this.yaw), at = (f: number, r: number): [number, number] => [this.x + s * f + c * r, this.z + c * f - s * r];
    return [at(A, -T), at(A, T), at(-B, -T), at(-B, T)];
  }

  step(dt: number, i: Input, others: Iterable<Box> = []): void {
    this.crash = 0;
    if (!(dt > 0)) return;     // some browsers round their clock: two frames can carry the same time, and the springs divide by it
    const n = Math.max(1, Math.ceil(dt * 240));
    for (let k = 0; k < n; k++) this.sub(dt / n, i);
    this.walls();
    for (const o of others) this.hit(o);
  }

  private sub(dt: number, i: Input): void {
    const s = Math.sin(this.yaw), c = Math.cos(this.yaw), g = this.ground, P = this.corners();
    // wheels: springs carry the body; in the air nothing pushes
    const F = [0, 0, 0, 0], arm = [[A, -T], [A, T], [-B, -T], [-B, T]];
    let up = 0, tp = 0, tr = 0, mu = 0;
    for (let k = 0; k < 4; k++) {
      const [px, pz] = P[k], h0 = g.height(px, pz), edge = g.kerb(px, pz);
      this.bump[k] += (edge - this.bump[k]) * Math.min(1, dt * 26);       // the tyre rolls over a kerb, it doesn't jump
      const h = h0 + this.bump[k], dh = Number.isNaN(this.last[k]) ? 0 : (h - this.last[k]) / dt;
      this.last[k] = h;
      const y = this.y + this.along * arm[k][0] + this.across * arm[k][1], vy = this.vy + this.va * arm[k][0] + this.vc * arm[k][1];
      const press = SAG + h - y;
      let f = press > 0 ? SPRING * press + DAMP * (dh - vy) : 0;
      if (press > 0.17) f += 260000 * (press - 0.17);                     // bump stop
      F[k] = Math.max(0, Math.min(60000, f));
      this.wheels[k] = Math.max(-0.1, Math.min(0.09, h - y));
      up += F[k]; tp += F[k] * arm[k][0]; tr += F[k] * arm[k][1];
      mu += g.grip(px, pz) / 4;
    }
    this.air = up < 200;
    const stand = Math.min(1.6, up / (M * G));
    // weight shifts under braking, power and in bends
    const roll = 0.55 * M * this.u * this.r * H;
    this.vy += (up / M - G) * dt; this.va += ((tp + M * this.ax * 0.32) / IP) * dt; this.vc += ((tr + roll) / IR) * dt;
    this.y += this.vy * dt; this.along += this.va * dt; this.across += this.vc * dt;
    if (this.air) { this.va *= 1 - dt * 0.6; this.vc *= 1 - dt * 0.6; }

    // steering: less angle the faster, and a little help against a slide
    const v = Math.abs(this.u), most = Math.min(0.6, Math.atan((L * 11.5) / Math.max(1, v * v)) + 0.05), drift = v > 5 ? Math.atan2(this.w, v) : 0;
    const want = Math.max(-0.62, Math.min(0.62, i.steer * most + (this.u > 0 ? drift * 0.75 : 0))), rate = i.steer === 0 ? 4.2 : 2.6;
    this.steer += Math.max(-rate * dt, Math.min(rate * dt, want - this.steer));
    this.gas += (i.gas - this.gas) * Math.min(1, dt * (i.gas > this.gas ? 7 : 14));

    const back = i.brake > 0 && i.gas === 0 && this.u < 0.6;                // brake held at a standstill: reverse
    const zf = Math.max(0, stand * M * ((G * B) / L) - (M * this.ax * H) / L), zr = Math.max(0, stand * M * ((G * A) / L) + (M * this.ax * H) / L);
    let xr = 0, xf = 0;
    this.shift = Math.max(0, this.shift - dt);
    if (this.u < -0.2 && i.gas > 0) { xr = zr * mu * 0.8 * i.gas; xf = zf * mu * 0.5 * i.gas; }
    else xr = this.shift > 0 ? 0 : this.gas * Math.min(PULL, POWER / Math.max(6, v));
    if (back) xr = this.u > -9 ? -3800 * i.brake : 0;
    else if (i.brake > 0) { const d = Math.sign(this.u) || 0; xf -= d * i.brake * zf * mu * 1.03; xr -= d * i.brake * zr * mu * 0.95; }
    const limit = zr * mu * MU;
    let locked = 0;
    if (i.hand && v > 0.3) { xr = -Math.sign(this.u) * limit * 0.62; locked = 1; }
    const over = Math.abs(xr) / Math.max(1, limit);
    if (over > 1) xr /= over;                                               // traction control, with some wheel spin left
    const af = Math.atan2(this.w + A * this.r, Math.max(1.5, v)) - this.steer * Math.sign(this.u || 1), ar = Math.atan2(this.w - B * this.r, Math.max(1.5, v));
    const yf = -MU * mu * zf * tyre(af) * Math.sqrt(Math.max(0.1, 1 - (xf / Math.max(1, zf * mu * MU)) ** 2));
    const yr = -MU * mu * zr * tyre(ar) * (locked ? 0.42 : Math.sqrt(Math.max(0.12, 1 - Math.min(1, over) ** 2 * 0.9)));
    this.slide = Math.max(0, Math.min(1, Math.max((Math.abs(ar) - 0.12) * 5, locked * Math.min(1, v / 6), (over - 1.05) * 2))) * Math.min(1, stand);
    // hills pull; air and rolling slow down
    const e = 0.8, hx = (g.height(this.x + e, this.z) - g.height(this.x - e, this.z)) / (2 * e), hz = (g.height(this.x, this.z + e) - g.height(this.x, this.z - e)) / (2 * e), q = (G * Math.min(1, stand)) / (1 + hx * hx + hz * hz);
    const pu = -q * (hx * s + hz * c), pw = -q * (hx * c - hz * s);
    const drag = 0.36 * this.u * v + Math.sign(this.u) * Math.min(1, v) * 190 * stand;
    let du = (xr + xf * Math.cos(this.steer) - yf * Math.sin(this.steer) - drag) / M + pu + this.w * this.r, dw = (yf * Math.cos(this.steer) + yr) / M + pw - this.u * this.r;
    let dr = (A * yf * Math.cos(this.steer) - B * yr) / IZ;
    this.ax += ((xr + xf) / M - this.ax) * Math.min(1, dt * 12);
    // parked, or rolling slowly: tyres hold it, no equations of sliding
    const idle = i.gas === 0 && !back && v < 0.6 && (i.brake > 0 || i.hand || v < 0.15) && Math.hypot(pu, pw) < G * 0.7;
    if (idle) { this.u *= Math.max(0, 1 - dt * 14); this.w *= Math.max(0, 1 - dt * 14); this.r *= Math.max(0, 1 - dt * 14); du = dw = dr = 0; if (this.speed < 0.02) this.u = this.w = this.r = 0; }
    const before = this.u;
    this.u += du * dt; this.w += dw * dt; this.r += dr * dt;
    if (!back && i.gas === 0 && i.brake > 0 && before * this.u < 0) this.u = 0;
    const slow = Math.max(0, 1 - v / 3.5) * Math.min(1, stand);             // at walking pace it simply goes where the wheels point
    if (slow > 0 && !idle) { const k = Math.min(1, slow * dt * 30); this.r += ((this.u * Math.tan(this.steer)) / L - this.r) * k; this.w += (this.r * B - this.w) * k; }
    this.yaw += this.r * dt;
    const s2 = Math.sin(this.yaw), c2 = Math.cos(this.yaw);
    this.x += (this.u * s2 + this.w * c2) * dt; this.z += (this.u * c2 - this.w * s2) * dt;
    this.spin[0] = (this.spin[0] + (this.u / 0.335) * dt) % 6.283185;
    this.spin[1] = (this.spin[1] + ((locked ? 0 : this.u + (over > 1 ? (over - 1) * 6 : 0)) / 0.345) * dt) % 6.283185;
    // gearbox: only heard and read, the pull comes from the power curve
    const turns = (gear: number) => (v / 0.345) * RATIOS[gear - 1] * FINAL * 9.549;
    if (this.shift <= 0) {
      if (turns(this.gear) > 7300 && this.gear < 7) { this.gear++; this.shift = 0.09; }
      else if (this.gear > 1 && turns(this.gear - 1) < (this.gas > 0.6 ? 6200 : 3000)) { this.gear--; }
    }
    this.rpm += (Math.max(900 + 2200 * this.gas * (v < 3 ? 1 : 0), turns(this.gear)) - this.rpm) * Math.min(1, dt * 14);
  }

  /** Pushes the car out of something along n (pointing away from it) and takes the speed into it. px, pz = where it touched. */
  private bounce(nx: number, nz: number, deep: number, px: number, pz: number, theirs = 0): void {
    this.x += nx * deep; this.z += nz * deep;
    const s = Math.sin(this.yaw), c = Math.cos(this.yaw), ax = px - this.x, az = pz - this.z;
    let vx = this.u * s + this.w * c, vz = this.u * c - this.w * s;
    // velocity of the touching point; clockwise turning moves a point at (ax, az) by r * (az, -ax)
    const tx = vx + this.r * az, tz = vz - this.r * ax, into = tx * nx + tz * nz - theirs;
    if (into >= 0) return;
    const lever = az * nx - ax * nz, k = 1 / M + (lever * lever) / IZ, j = (-1.18 * into) / k, along = tx * -nz + tz * nx, rub = Math.max(-0.35 * j, Math.min(0.35 * j, -along / k));
    vx += (j * nx + rub * -nz) / M; vz += (j * nz + rub * nx) / M;
    this.r += (j * lever + rub * (az * -nz - ax * nx)) / IZ;
    this.u = vx * s + vz * c; this.w = vx * c - vz * s;
    this.crash = Math.max(this.crash, -into);
  }

  private walls(): void {
    const g = this.ground;
    for (let pass = 0; pass < 2; pass++) {
      const s = Math.sin(this.yaw), c = Math.cos(this.yaw);
      for (const [f, r] of [[1, -1], [1, 0], [1, 1], [0.4, -1], [0.4, 1], [-0.4, -1], [-0.4, 1], [-1, -1], [-1, 0], [-1, 1]]) {
        const px = this.x + s * f * HALF_LENGTH + c * r * HALF_WIDTH, pz = this.z + c * f * HALF_LENGTH - s * r * HALF_WIDTH;
        if (!g.solid(px, pz)) continue;
        let nx = 0, nz = 0;
        for (let a = 0; a < 16; a++) for (const d of [0.7, 1.5]) { const ex = Math.cos(a * 0.3927), ez = Math.sin(a * 0.3927); if (!g.solid(px + ex * d, pz + ez * d)) { nx += ex; nz += ez; } }
        let l = Math.hypot(nx, nz);
        if (l < 0.5) { nx = this.x - px; nz = this.z - pz; l = Math.hypot(nx, nz) || 1; }
        this.bounce(nx / l, nz / l, 0.22, px, pz);
      }
    }
  }

  /** Two boxes seen from above: push out along the axis where they overlap least. */
  private hit(o: Box): void {
    const dx = o.x - this.x, dz = o.z - this.z, ol = o.length / 2, ow = o.width / 2;
    if (dx * dx + dz * dz > (HALF_LENGTH + ol + 1.4) ** 2) return;
    const s = Math.sin(this.yaw), c = Math.cos(this.yaw), os = Math.sin(o.heading), oc = Math.cos(o.heading);
    let best = 1e9, nx = 0, nz = 0;
    for (const [x, z] of [[s, c], [c, -s], [os, oc], [oc, -os]]) {
      const mine = HALF_LENGTH * Math.abs(s * x + c * z) + HALF_WIDTH * Math.abs(c * x - s * z), other = ol * Math.abs(os * x + oc * z) + ow * Math.abs(oc * x - os * z);
      const d = dx * x + dz * z, deep = mine + other - Math.abs(d);
      if (deep <= 0) return;
      if (deep < best) { best = deep; const k = d > 0 ? -1 : 1; nx = x * k; nz = z * k; }
    }
    // touching point: the corner of either car that is deepest in the other
    let px = this.x + dx / 2, pz = this.z + dz / 2, far = -1e9;
    for (const [bx, bz, bs, bc, bl, bw, k] of [[this.x, this.z, s, c, HALF_LENGTH, HALF_WIDTH, -1], [o.x, o.z, os, oc, ol, ow, 1]])
      for (const f of [-1, 1]) for (const r of [-1, 1]) {
        const qx = bx + bs * f * bl + bc * r * bw, qz = bz + bc * f * bl - bs * r * bw, other = k < 0 ? [o.x, o.z, os, oc, ol, ow] : [this.x, this.z, s, c, HALF_LENGTH, HALF_WIDTH];
        const ex = qx - other[0], ez = qz - other[1], a = Math.abs(ex * other[2] + ez * other[3]), b = Math.abs(ex * other[3] - ez * other[2]), inside = Math.min(other[4] - a, other[5] - b);
        if (inside > far) { far = inside; px = qx; pz = qz; }
      }
    this.bounce(nx, nz, best, px, pz, o.v * (os * nx + oc * nz));
  }
}
