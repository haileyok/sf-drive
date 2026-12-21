import { FEET, FH, FX, FZ, HIPS, KNEE, PITCH, ROLL, ROW, TOE, UPPER, YAW, fingers, standing, type Gait, type Moves } from "./moves";
import type { Rig } from "./rig";

export interface Ground {
  /** height of what one stands on, kerbs and steps included */
  level(x: number, z: number): number;
  /** rise per metre to +x and to +z, without kerbs and steps */
  slope(x: number, z: number, out: Float32Array): void;
}

const smooth = (a: number, b: number, v: number) => { const t = v <= a ? 0 : v >= b ? 1 : (v - a) / (b - a); return t * t * (3 - 2 * t); };
const near = (a: number) => { a %= 6.283185307; return a > Math.PI ? a - 6.283185307 : a < -Math.PI ? a + 6.283185307 : a; };
const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);

export const WALK = 1.45, JOG = 3.1, RUN = 4.5;

const PLANTED = 0, SWINGS = 1, STEPS = 2;
/** no leg is quite straight */
const STRAIGHT = 0.9985;

/** A foot in the world: where it stands or how it's carried on. */
class Foot {
  state = PLANTED;
  /** where it is now: the point under the flat ankle, on the ground */
  x = 0; z = 0; yaw = 0; y = 0;
  /** the ground's rise under it */
  sx = 0; sz = 0;
  /** height of the sole over that */
  h = 0; pitch = 0; roll = 0; toe = 0; knee = 0;
  /** at the lift: how far from where the recorded walk has it, its place, the ground there, the highest thing on the way */
  dx = 0; dz = 0; dyaw = 0; x0 = 0; z0 = 0; y0 = 0; sx0 = 0; sz0 = 0; yaw0 = 0; over = 0; y1 = 0;
  sx1 = 0; sz1 = 0; asked = false;
  t = 0; secs = 0.35;
  /** how much further the heel is up than recorded, because the leg is at its end */
  heel = 0;
  /** how straight the leg may get, as a share of its length, and over what share of it a bent leg comes to that */
  most = STRAIGHT; soft = 0.004;
  /** share of its cycle after which it leaves the ground: settled for the whole step when it does. Slowing down she keeps her feet on the ground longer, and one in the air would swing back. */
  off = 0.5;
}

/**
 * Moves a person over the ground. Recorded walking, jogging and running are mixed by speed; the feet are then held where they came down, each step is led to
 * the real ground, the legs are worked out from there. Standing is made by hand: weight on one leg, now on the other, breath, looks round.
 */
export class Walker {
  x = 0; y = 0; z = 0; yaw = 0;
  /** metres a second along her way */
  speed = 0;
  /** where she looks, against her body; the caller sets it, NaN = where she likes */
  look = NaN; lookUp = 0;
  /** 0 … 1: eyelids */
  blink = 0;
  /** something pushes her: metres a second it throws her, dying away while she catches herself in a few steps */
  private hx = 0; private hz = 0; private reel = 0; private reeling = 0;
  /** changes the place she is about to take; returns nothing, moves x and z */
  block: ((w: Walker, fromX: number, fromZ: number) => void) | null = null;
  readonly feet = [new Foot(), new Foot()];
  phase = 0;
  time = 0;
  private readonly row = new Float32Array(ROW);
  private readonly rest: [Float32Array, Float32Array];
  private readonly out = new Float32Array(2);
  private readonly walk: Gait; private readonly jog: Gait; private readonly fast: Gait;
  private readonly bone: Int16Array;
  private readonly spine1: number; private readonly chest: number; private readonly neck: number; private readonly head: number; private readonly armL: number; private readonly armR: number;
  private readonly legs: { thigh: number; shin: number; foot: number; toe: number; hx: number; hy: number; hz: number; l1: number; l2: number; frame: Float32Array; ball: number; side: number; ankle: number; tx: number; ty: number; tz: number }[];
  private readonly twists: { from: number; to: number; share: number; x: number; y: number; z: number }[];
  private readonly free: number;
  private readonly offs = [0.5, 0.5];
  private turning = 0; private lean = 0; private push = 0; private grade = 0; private drop = 0;
  private side = -1; private wants = -1; private change = 9; private standing = true; private breath = 0; private effort = 0;
  private lookNow = 0; private upNow = 0; private glance = 0; private glanceUp = 0; private nextGlance = 2; private nextBlink = 2; private closing = -1; private closed = 0; private still = 0;
  private seed = 7;

  constructor(private readonly rig: Rig, private readonly moves: Moves, private readonly ground: Ground) {
    this.rest = standing(moves.up);
    this.walk = moves.gait.walk; this.jog = moves.gait.jog; this.fast = moves.gait.run;
    this.bone = Int16Array.from(moves.up, (n) => rig.index(n) * 4);
    const i = (n: string) => rig.index(n), at = (n: string) => rig.at.subarray(i(n) * 3, i(n) * 3 + 3), slot = (n: string) => moves.up.indexOf(n) * 4;
    this.spine1 = slot("spine1"); this.chest = slot("chest"); this.neck = slot("neck"); this.head = slot("head"); this.armL = slot("uarmL"); this.armR = slot("uarmR");
    const h = at("hips");
    this.legs = ["L", "R"].map((s) => {
      const T = at("thigh" + s), S = at("shin" + s), F = at("foot" + s), O = at("toe" + s), l1 = Math.hypot(S[0] - T[0], S[1] - T[1], S[2] - T[2]), l2 = Math.hypot(F[0] - S[0], F[1] - S[1], F[2] - S[2]);
      // axes of the leg as modelled: across the knee, down the bone, the third of them; for thigh and shin
      const e = [F[0] - T[0], F[1] - T[1], F[2] - T[2]], k = [S[0] - T[0], S[1] - T[1], S[2] - T[2]], n = cross(e, k), l = Math.hypot(...n), frame = new Float32Array(18);
      for (const [at0, a, b] of [[0, T, S], [9, S, F]] as const) {
        const m = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]), u = [(b[0] - a[0]) / m, (b[1] - a[1]) / m, (b[2] - a[2]) / m], w = cross(n.map((v) => v / l), u);
        frame.set([n[0] / l, n[1] / l, n[2] / l, ...u, ...w], at0);
      }
      return { thigh: i("thigh" + s), shin: i("shin" + s), foot: i("foot" + s), toe: i("toe" + s), hx: T[0] - h[0], hy: T[1] - h[1], hz: T[2] - h[2], l1, l2, frame, ball: O[2] - F[2], side: O[0] - F[0], ankle: F[1], tx: O[0] - F[0], ty: O[1] - F[1], tz: O[2] - F[2] };
    });
    this.twists = (["utwL uarmL farmL -0.92", "utwR uarmR farmR -0.92", "ftwL handL middle1L 0.6", "ftwR handR middle1R 0.6"] as const).map((t) => {
      const [to, from, next, share] = t.split(" "), a = at(from === "handL" ? "farmL" : from === "handR" ? "farmR" : from), b = at(from.startsWith("hand") ? from : next), l = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      return { from: i(from) * 4, to: i(to) * 4, share: +share, x: (b[0] - a[0]) / l, y: (b[1] - a[1]) / l, z: (b[2] - a[2]) / l };
    });
    this.free = rig.place("tail2");
    fingers(rig, 0);
    this.reset(0, 0, 0);
  }

  private random(): number { this.seed = (this.seed * 16807) % 2147483647; return this.seed / 2147483647; }

  /** A car hits her: she is thrown that way, with arms out and quick steps, and comes to a stand. */
  shove(vx: number, vz: number): void {
    const now = Math.hypot(this.hx, this.hz), v = Math.hypot(vx, vz);
    if (v < 0.6 || v < now * 0.9) return;
    this.hx = vx; this.hz = vz; this.reel = Math.max(this.reel, Math.min(1, v / 3.2));
  }
  get reels(): boolean { return this.reel > 0.05; }

  /** puts her there, standing */
  reset(x: number, z: number, yaw: number): void {
    this.x = x; this.z = z; this.yaw = yaw; this.speed = this.turning = this.lean = this.push = this.drop = this.hx = this.hz = this.reel = 0; this.standing = true; this.y = this.ground.level(x, z);
    const s = Math.sin(yaw), c = Math.cos(yaw), r = this.rest[this.wants < 0 ? 0 : 1];
    this.side = this.wants;
    let y = 0;
    this.feet.forEach((f, k) => { const o = FEET + k * 8; f.state = PLANTED; f.x = x + r[o] * c + r[o + 1] * s; f.z = z - r[o] * s + r[o + 1] * c; f.yaw = yaw + r[o + YAW]; f.y = this.ground.level(f.x, f.z); this.ground.slope(f.x, f.z, this.out); f.sx = this.out[0]; f.sz = this.out[1]; f.h = f.pitch = f.roll = 0; y += f.y / 2; });
    this.y = y;
  }

  /** wx, wz: where to, 0 … 1 long; pace: WALK, JOG or RUN */
  step(dt: number, wx: number, wz: number, pace: number): void {
    const { row, feet, ground, rig } = this;
    this.time += dt;
    // ---- thrown off her feet: for a second it isn't she who chooses
    let thrown = Math.hypot(this.hx, this.hz);
    if (thrown > 0) {
      const k = Math.exp(-dt * 1.7); this.hx *= k; this.hz *= k; thrown *= k;
      if (thrown < 0.55) thrown = this.hx = this.hz = 0; else { wx = this.hx / thrown; wz = this.hz / thrown; pace = thrown; this.speed = Math.max(this.speed, thrown); }
    }
    this.reel = thrown > 0 ? this.reel : Math.max(0, this.reel - dt * 1.5);
    this.reeling += (this.reel - this.reeling) * (1 - Math.exp(-dt * (this.reel > this.reeling ? 16 : 6)));
    // ---- her way
    const wish = Math.min(1, Math.hypot(wx, wz)), before = this.speed;
    let off = 0, way = 1;
    if (wish > 0.05) {
      let to = Math.atan2(wx, wz);
      if (this.block && !thrown) {
        // a hand's breadth ahead: a wall aslant turns her along it, one straight ahead stops her
        const x = this.x, z = this.z, e = 0.05;
        this.x = x + (wx / wish) * e; this.z = z + (wz / wish) * e; this.block(this, x, z);
        const mx = (this.x - x) / e, mz = (this.z - z) / e, m = Math.hypot(mx, mz);
        this.x = x; this.z = z;
        if (m < 0.97) { if (m > 0.24 && mx * wx + mz * wz > 0) { to = Math.atan2(mx, mz); way = Math.min(1, 0.45 + m * 0.6); } else way = 0; }
      }
      off = near(to - this.yaw);
    }
    const steep = this.grade, tired = 1 - 0.9 * Math.max(0, steep) - 0.45 * Math.max(0, -steep);
    // she turns before she walks: the more she has to turn the slower she goes on
    const target = wish > 0.05 ? wish * pace * clamp(tired, 0.55, 1) * clamp(1.25 - Math.abs(off) * 0.62, this.speed > 1.7 ? 0.45 : 0, 1) * way : 0;
    const rate = target > this.speed ? (this.speed < 1.4 ? 2.6 : 3.4) : this.speed > 2 ? 5.5 : 3.6;
    this.speed += clamp(target - this.speed, -rate * dt, rate * dt);
    if (this.speed < 0.02 && target === 0) this.speed = 0;
    const most = this.speed > 2 ? 3.6 : 4.4, turn = wish > 0.05 ? clamp(off * (this.speed > 2 ? 5.5 : 6.5), -most, most) : 0;
    this.turning += (turn - this.turning) * (1 - Math.exp(-dt * 11));
    if (wish <= 0.05 && Math.abs(this.turning) < 0.02) this.turning = 0;
    this.yaw = near(this.yaw + this.turning * dt);
    const s = Math.sin(this.yaw), c = Math.cos(this.yaw), fromX = this.x, fromZ = this.z;
    if (thrown > 0) { this.x += this.hx * dt; this.z += this.hz * dt; } else { this.x += s * this.speed * dt; this.z += c * this.speed * dt; }
    if (this.block) {                                                    // standing too: a car may come
      this.block(this, fromX, fromZ);
      const real = thrown > 0 ? this.speed : Math.max(0, (this.x - fromX) * s + (this.z - fromZ) * c) / Math.max(dt, 1e-4);
      if (real < this.speed) this.speed += (real - this.speed) * Math.min(1, dt * 14);
    }
    const v = this.speed;
    this.push += (clamp((v - before) / Math.max(dt, 1e-4), -5, 5) - this.push) * (1 - Math.exp(-dt * 7));
    this.lean += (clamp(v * this.turning * 0.062, -0.2, 0.2) - this.lean) * (1 - Math.exp(-dt * 6));

    // ---- which gait, how fast, how long the steps
    const { walk, jog, fast } = this;
    const a = smooth(0, 0.95, v), b = smooth(1.85, 2.5, v), e = smooth(3.35, 4.1, v);
    let beat = (0.62 + 0.38 * Math.sqrt(Math.min(v, 2.2) / walk.speed)) / walk.period;
    beat += (Math.pow(Math.max(v, 1.8) / jog.speed, 0.28) / jog.period - beat) * b;
    beat += (Math.pow(Math.max(v, 3) / fast.speed, 0.4) / fast.period - beat) * e;
    beat *= 1 + 0.18 * Math.abs(steep);
    const stride = v / beat, own = walk.speed * walk.period * (1 - b) + (jog.speed * jog.period * (1 - e) + fast.speed * fast.period * e) * b, longer = 1 + (Math.max(1, stride / own) - 1) * b;
    // who runs faster than the recording flies further, but no foot stays on the ground for a longer way than a leg reaches
    const offAt = (walk.off + (jog.off - walk.off) * b + (fast.off - jog.off) * e) / longer;
    const goes = v > 0.32 || (v > 0.05 && target > 0.3);
    if (goes && this.standing) {
      this.standing = false;
      // the foot that carries nothing goes first, or the one that is already on its way
      const first = feet[0].state !== PLANTED ? 0 : feet[1].state !== PLANTED ? 1 : Math.abs(this.turning) > 1.2 ? (this.turning < 0 ? 0 : 1) : this.side < 0 ? 1 : 0;
      this.phase = Math.floor(this.phase) + 1 + offAt - 0.03 + (first ? 0.5 : 0);
      for (const f of feet) if (f.state === STEPS) f.state = PLANTED;
    }
    if (!goes && !this.standing && v < 0.25 && target < 0.3) {
      this.standing = true; this.still = 0;
      for (const f of feet) if (f.state === SWINGS) this.begin(f, 0.3);
      this.wants = feet[0].state === PLANTED && feet[1].state !== PLANTED ? -1 : feet[1].state === PLANTED && feet[0].state !== PLANTED ? 1 : this.wants;
      this.change = 5 + this.random() * 6;
    }
    if (!this.standing) this.phase += beat * dt;

    const ph = this.phase - Math.floor(this.phase);
    for (let k = 0; k < 2; k++) { const f = feet[k], p = k ? (ph + 0.5) % 1 : ph; if (this.standing || f.state !== SWINGS || p < f.off) f.off = p > offAt && p < offAt + 0.35 ? p : offAt; this.offs[k] = f.off; }

    // ---- the recorded pose
    row.fill(0);
    if (a < 1) {
      const k = (1 - a) * (this.side + 1) * 0.5, l = 1 - a - k, L = this.rest[0], R = this.rest[1];
      for (let i = 0; i < ROW; i++) row[i] = L[i] * l + R[i] * k;
    }
    if (a > 0) {
      const m = this.moves;
      if (b < 1) m.add(walk, this.phase, a * (1 - b), stride / (walk.speed * walk.period), offAt, this.offs, row);
      if (b > 0 && e < 1) m.add(jog, this.phase, a * b * (1 - e), Math.min(1, stride / (jog.speed * jog.period)), offAt, this.offs, row);
      if (e > 0) m.add(fast, this.phase, a * b * e, Math.min(1, stride / (fast.speed * fast.period)), offAt, this.offs, row);
    }

    // ---- the feet in the world
    let busy = false;
    for (let k = 0; k < 2; k++) {
      const f = feet[k], o = FEET + k * 8, sign = k ? 1 : -1, fx = sign * Math.max(sign * row[o + FX], 0.026), fz = row[o + FZ], ax = this.x + fx * c + fz * s, az = this.z - fx * s + fz * c, ay = this.yaw + row[o + YAW];
      f.most = STRAIGHT; f.soft = 0.004;
      f.pitch = row[o + PITCH]; f.roll = row[o + ROLL]; f.toe = row[o + TOE]; f.knee = row[o + KNEE];
      if (this.standing) {
        f.pitch *= a; f.roll *= a; f.toe *= a;
        const dx = ax - f.x, dz = az - f.z, dy = near(ay - f.yaw), far = Math.hypot(dx, dz) + Math.abs(dy) * 0.22;
        if (f.state === STEPS) {
          busy = true;
          f.t += dt / f.secs;
          const t = Math.min(1, f.t), u = t * t * (3 - 2 * t), g = ground.level(ax, az);
          f.x = f.x0 + (ax - f.x0) * u; f.z = f.z0 + (az - f.z0) * u; f.yaw = f.yaw0 + near(ay - f.yaw0) * u; f.y = f.y0 + (g - f.y0) * (g > f.y0 ? Math.sqrt(u) : u * u);
          const w = Math.sin(Math.PI * t); f.h = f.over * w; f.pitch = 0.35 * w * (1 - t) - 0.1 * w * t;
          if (f.t >= 1) { f.state = PLANTED; f.h = f.pitch = 0; f.y = g; ground.slope(f.x, f.z, this.out); f.sx = this.out[0]; f.sz = this.out[1]; busy = false; this.still = 0; }
        } else {
          f.h = 0;
          const other = feet[1 - k];
          if (!busy && other.state === PLANTED && far > (this.still > 0.7 && Math.abs(this.turning) < 0.1 ? 0.075 : 0.14) && (k === 1 || far >= this.far(1 - k, s, c) * 0.8)) this.begin(f, clamp(0.5 - Math.abs(this.turning) * 0.07 - far * 0.2, 0.28, 0.42));
        }
      } else {
        const p = k ? (ph + 0.5) % 1 : ph, off = f.off, down = p < off;
        // Whoever runs lands on a bent knee, pushes off with a leg nearly straight and lets the knee go at once.
        const w0 = down ? p / off : (p - off) / (1 - off), most = down ? 0.968 + 0.027 * smooth(0.1, 0.9, w0) : 0.995 - 0.075 * smooth(0, 0.3, w0) + 0.048 * smooth(0.6, 1, w0);
        f.most += (most - f.most) * b; f.soft += ((down ? 0.03 - 0.024 * smooth(0, 0.3, w0) : 0.006 + 0.024 * smooth(0, 0.2, w0)) - f.soft) * b;
        if (down) {
          if (f.state !== PLANTED) {
            f.state = PLANTED; f.h = 0; f.y = ground.level(f.x, f.z);
            ground.slope(f.x, f.z, this.out); f.sx = this.out[0]; f.sz = this.out[1];
          }
          // a planted foot turns on its ball only so far
          const w = near(ay - f.yaw); if (Math.abs(w) > 0.5) f.yaw += w - Math.sign(w) * 0.5;
          const dx = ax - f.x, dz = az - f.z, d = Math.hypot(dx, dz); if (d > 0.24) { f.x += dx * (1 - 0.24 / d); f.z += dz * (1 - 0.24 / d); f.y = ground.level(f.x, f.z); }
        } else {
          const t = (p - off) / (1 - off), wait = (1 - p) / beat, reach = (walk.reach + (jog.reach - walk.reach) * b + (fast.reach - jog.reach) * e) * (stride / own) / longer;
          const lx = this.x + s * (v * wait + reach) + fx * c, lz = this.z + c * (v * wait + reach) - fx * s;
          if (f.state !== SWINGS) {
            f.dx = f.x - ax; f.dz = f.z - az; f.dyaw = near(f.yaw - ay); f.x0 = f.x; f.z0 = f.z; f.y0 = f.y; f.sx0 = f.sx; f.sz0 = f.sz; f.state = SWINGS; f.over = 0; f.asked = false;
          }
          f.y1 = ground.level(lx, lz);
          if (!f.asked && t > 0.12) {
            // kerbs and steps on the way: the foot is lifted over them
            f.asked = true; f.over = 0;
            for (let i = 1; i < 4; i++) f.over = Math.max(f.over, ground.level(f.x0 + (lx - f.x0) * i * 0.25, f.z0 + (lz - f.z0) * i * 0.25) - f.y0 - (f.y1 - f.y0) * i * 0.25);
            ground.slope(lx, lz, this.out); f.sx1 = this.out[0]; f.sz1 = this.out[1];
          }
          const keep = 1 - smooth(0, 0.85 - 0.3 * b, t), u = f.y1 > f.y0 ? 1 - (1 - t) * (1 - t) : t * t;
          f.x = ax + f.dx * keep; f.z = az + f.dz * keep; f.yaw = ay + f.dyaw * keep;
          f.y = f.y0 + (f.y1 - f.y0) * u;
          f.h = row[o + FH] * (0.55 + 0.45 * Math.min(1, stride / 1.4)) + Math.max(0, f.over - 0.03) * Math.sin(Math.PI * Math.min(1, t * 1.05));
          if (f.asked) { f.sx = f.sx0 + (f.sx1 - f.sx0) * t; f.sz = f.sz0 + (f.sz1 - f.sz0) * t; }
        }
      }
    }
    const L = feet[0], R = feet[1];
    if (this.standing) {
      this.still += dt;
      this.change -= dt;
      if (this.change < 0) { this.wants = -this.wants; this.change = 8 + this.random() * 9; }
      const to = L.state === STEPS ? 1 : R.state === STEPS ? -1 : this.wants;
      this.side += (to - this.side) * (1 - Math.exp(-dt * (busy ? 9 : 2.1)));
    } else this.side += ((ph < 0.5 ? -1 : 1) - this.side) * (1 - Math.exp(-dt * 4));

    // ---- height of the ground she is carried by, rise of her way
    const under = (L.y + R.y) * 0.5;
    this.y += (under - this.y) * (1 - Math.exp(-dt * (v > 2 ? 16 : 12)));
    ground.slope(this.x, this.z, this.out);
    this.grade += (clamp(this.out[0] * s + this.out[1] * c, -0.45, 0.45) - this.grade) * (1 - Math.exp(-dt * 5));

    // ---- the trunk
    const { bone, spine1, chest, neck, head } = this, q = rig.q, still = 1 - a, t = this.time;
    this.effort += ((v > 2.4 ? 1 : 0) - this.effort) * (1 - Math.exp(-dt * (v > 2.4 ? 0.12 : 0.05)));
    this.breath += dt * (1.45 + 2.2 * this.effort);
    const air = Math.sin(this.breath), tip = clamp(this.push * 0.018, -0.07, 0.09) + this.grade * (this.grade > 0 ? 0.36 : 0.22);
    lean(row, spine1, tip * 0.6 - air * 0.003, 0, -this.lean * 0.5);
    lean(row, chest, tip * 0.4 - air * (0.007 + 0.012 * this.effort), Math.sin(t * 0.31) * 0.012 * still, 0);
    if (this.reeling > 0.01) {
      // bent over, arms thrown out to keep the balance
      const k = this.reeling, w = Math.sin(t * 9);
      lean(row, spine1, 0.24 * k, 0, 0.07 * k * w); lean(row, chest, 0.16 * k, 0.12 * k * w, 0);
      lean(row, this.armL, -0.35 * k * (1 + 0.4 * w), 0, -0.75 * k); lean(row, this.armR, -0.35 * k * (1 - 0.4 * w), 0, 0.75 * k);
    }
    this.glances(dt, still);
    const ln = this.lookNow, up = this.upNow;
    lean(row, neck, up * 0.4 - tip * 0.4, ln * 0.38, this.lean * 0.3);
    lean(row, head, up * 0.6 - tip * 0.45, ln * 0.62, this.lean * 0.4 + ln * 0.05);
    for (let i = 0; i < UPPER; i++) {
      const j = i * 4, k = bone[i], x = row[j], y = row[j + 1], z = row[j + 2], w = row[j + 3], n = 1 / Math.sqrt(x * x + y * y + z * z + w * w);
      q[k] = x * n; q[k + 1] = y * n; q[k + 2] = z * n; q[k + 3] = w * n;
    }
    // the turning of upper arm and hand is spread along the arm
    for (let i = 0; i < 4; i++) {
      const w = this.twists[i], f = w.from, d = (q[f] * w.x + q[f + 1] * w.y + q[f + 2] * w.z) * w.share, k = w.to, r = 1 + (Math.abs(q[f + 3]) - 1) * Math.abs(w.share), n = (q[f + 3] < 0 ? -1 : 1) / Math.sqrt(d * d + r * r);
      q[k] = w.x * d * n; q[k + 1] = w.y * d * n; q[k + 2] = w.z * d * n; q[k + 3] = r / Math.sqrt(d * d + r * r);
    }

    // ---- hips: over the feet, no higher than the legs reach
    const sway = still * (Math.sin(t * 0.83) * 0.0035 + Math.sin(t * 0.37 + 1) * 0.005), shift = rig.shift;
    shift[0] = row[HIPS] + sway + this.lean * 0.55;
    shift[2] = row[HIPS + 2] + still * Math.sin(t * 0.59 + 2) * 0.004 + tip * 0.05 - this.grade * 0.03;
    shift[1] = row[HIPS + 1] - 0.012 * Math.abs(this.grade) * a;
    let low = 0;
    for (let k = 0; k < 2; k++) {
      const f = feet[k], g = this.legs[k], dx = f.x - this.x, dz = f.z - this.z, x = dx * c - dz * s - (shift[0] + g.hx), z0 = dx * s + dz * c - (shift[2] + g.hz), top = rig.at[1] + shift[1] + g.hy, full = ((g.l1 + g.l2) * (f.most - 0.0025)) ** 2;
      // How far the hips would have to come down for the leg to reach the foot, whose heel is up by p: it turns on its ball, the ankle goes up and ahead.
      const over = (p: number) => { const u = Math.max(0, p), z = z0 + g.ball * (1 - Math.cos(u)) + g.ankle * Math.sin(u); return f.y - this.y + f.h + g.ankle * Math.cos(u) + g.ball * Math.sin(u) + Math.sqrt(Math.max(0.01, full - x * x - z * z)) - top; };
      if (f.state === SWINGS) {
        // A foot in the air follows the hips, not they it: a runner is highest when both feet are off the ground, and the one behind pulled her down there ("really ragdolly").
        f.heel *= Math.exp(-dt * 9);
        f.pitch += f.heel;
        const need = over(f.pitch) * (1 - b); if (need < low) low = need;
        continue;
      }
      let need = over(f.pitch);
      // behind her the heel comes up before the hips go down
      let up = 0;
      if (a > 0.5 && z0 < 0 && need < 0) { while (up < 0.9 && f.pitch + up < 1.3 && (need = over(f.pitch + up)) < 0) up += 0.05; }
      f.heel += (up * a - f.heel) * (1 - Math.exp(-dt * 40)); f.pitch += f.heel; f.toe += f.heel;
      if (need < low) low = need;
    }
    // running the hips are springs: what is missing is made up within a stride, not from one frame to the next
    this.drop += (Math.max(low, low + (Math.max(low, -0.035) - low) * b) - this.drop) * (1 - Math.exp(-dt * (low < this.drop ? 30 - 16 * b : 7)));
    shift[1] += this.drop;
    rig.solve(0, this.free);
    this.stand(0, s, c); this.stand(1, s, c);

    const closed = smooth(2, 3, v) * 0.8;
    if (Math.abs(closed - this.closed) > 0.07 || (closed === 0) !== (this.closed === 0)) { this.closed = closed; fingers(rig, closed); }
  }

  private far(k: number, s: number, c: number): number {
    const f = this.feet[k], o = FEET + k * 8, r = this.row, ax = this.x + r[o] * c + r[o + 1] * s, az = this.z - r[o] * s + r[o + 1] * c;
    return Math.hypot(ax - f.x, az - f.z) + Math.abs(near(this.yaw + r[o + YAW] - f.yaw)) * 0.22;
  }

  private begin(f: Foot, secs: number): void {
    f.state = STEPS; f.t = 0; f.secs = secs; f.x0 = f.x; f.z0 = f.z; f.yaw0 = f.yaw; f.y0 = f.y + f.h; f.over = 0.045;
  }

  /** Looks round now and then while she stands, or where she is told to; blinks. */
  private glances(dt: number, still: number): void {
    this.nextGlance -= dt;
    if (this.nextGlance < 0) { this.nextGlance = 1.8 + this.random() * 4.5; const r = this.random(); this.glance = r < 0.45 ? 0 : (this.random() - 0.5) * 1.3; this.glanceUp = (this.random() - 0.55) * 0.22; }
    let yaw = this.glance * (0.25 + 0.75 * still), up = this.glanceUp * still;
    if (!Number.isNaN(this.look)) { const k = Math.abs(this.look) < 1.9 ? 1 : 0; yaw = yaw * 0.35 + clamp(this.look, -1.05, 1.05) * k * (0.5 + 0.35 * still); up += clamp(this.lookUp, -0.35, 0.3) * 0.5 * k; }
    yaw += this.turning * 0.12;
    this.lookNow += (clamp(yaw, -1.1, 1.1) - this.lookNow) * (1 - Math.exp(-dt * 4.2));
    this.upNow += (up - this.upNow) * (1 - Math.exp(-dt * 4));
    this.nextBlink -= dt;
    if (this.nextBlink < 0) { this.closing = 0; this.nextBlink = 1.6 + this.random() * 4.6; }
    if (this.closing >= 0) { this.closing += dt / 0.19; this.blink = this.closing >= 1 ? 0 : Math.sin(Math.PI * Math.pow(this.closing, 0.7)); if (this.closing >= 1) this.closing = -1; }
  }

  /** The leg from the hip to where the foot stands. */
  private stand(k: number, s: number, c: number): void {
    const f = this.feet[k], g = this.legs[k], rig = this.rig, G = rig.m, fr = g.frame;
    // the ground's axes under the foot, in her space
    const yaw = f.yaw - this.yaw, sf = Math.sin(yaw), cf = Math.cos(yaw), rx = f.sx * c - f.sz * s, rz = f.sx * s + f.sz * c;
    let nl = 1 / Math.sqrt(1 + rx * rx + rz * rz);
    const nx = -rx * nl, ny = nl, nz = -rz * nl, d = nx * sf + nz * cf;
    let ax = sf - nx * d, ay = -ny * d, az = cf - nz * d; nl = 1 / Math.sqrt(ax * ax + ay * ay + az * az); ax *= nl; ay *= nl; az *= nl;                  // ahead
    const bx = ny * az - nz * ay, by = nz * ax - nx * az, bz = nx * ay - ny * ax;                                                                                    // to the right
    // the sole's point under the ankle; the foot tips over its ball or its heel
    const wx = f.x - this.x, wz = f.z - this.z, px = wx * c - wz * s, py = f.y - this.y + f.h, pz = wx * s + wz * c, ball = f.pitch > 0 ? g.ball : -0.045, side = f.pitch > 0 ? g.side : 0;
    const sp = Math.sin(f.pitch), cp = Math.cos(f.pitch), qx = ax * cp - nx * sp, qy = ay * cp - ny * sp, qz = az * cp - nz * sp;
    let ux = nx * cp + ax * sp, uy = ny * cp + ay * sp, uz = nz * cp + az * sp, vx = bx, vy = by, vz = bz;
    if (f.roll) { const o = Math.cos(f.roll), r = Math.sin(f.roll); vx = bx * o + ux * r; vy = by * o + uy * r; vz = bz * o + uz * r; ux = ux * o - bx * r; uy = uy * o - by * r; uz = uz * o - bz * r; }
    let kx = px + bx * side + ax * ball - vx * side - qx * ball + ux * g.ankle, ky = py + by * side + ay * ball - vy * side - qy * ball + uy * g.ankle, kz = pz + bz * side + az * ball - vz * side - qz * ball + uz * g.ankle;
    // hip joint
    const hx = G[0] * g.hx + G[4] * g.hy + G[8] * g.hz + rig.p[0], hy = G[1] * g.hx + G[5] * g.hy + G[9] * g.hz + rig.p[1], hz = G[2] * g.hx + G[6] * g.hy + G[10] * g.hz + rig.p[2];
    let ex = kx - hx, ey = ky - hy, ez = kz - hz, l = Math.sqrt(ex * ex + ey * ey + ez * ez);
    // a leg that comes to its end does so gently: the knee would snap otherwise
    const soft = (g.l1 + g.l2) * f.soft, from = (g.l1 + g.l2) * f.most - soft;
    if (l > from) { const to = from + soft * (1 - Math.exp((from - l) / soft)), m = to / l; ex *= m; ey *= m; ez *= m; kx = hx + ex; ky = hy + ey; kz = hz + ez; l = to; }
    ex /= l; ey /= l; ez /= l;
    const kn = f.knee + near(yaw - this.row[FEET + k * 8 + YAW]) * 0.5;
    let ox = Math.sin(kn), oy = 0, oz = Math.cos(kn); const r = ox * ex + oz * ez; ox -= ex * r; oy -= ey * r; oz -= ez * r;
    nl = 1 / Math.sqrt(ox * ox + oy * oy + oz * oz); ox *= nl; oy *= nl; oz *= nl;
    const along = (g.l1 * g.l1 - g.l2 * g.l2 + l * l) / (2 * l), out = Math.sqrt(Math.max(0, g.l1 * g.l1 - along * along));
    const mx = hx + ex * along + ox * out, my = hy + ey * along + oy * out, mz = hz + ez * along + oz * out;
    // across the knee
    const tx = ey * oz - ez * oy, ty = ez * ox - ex * oz, tz = ex * oy - ey * ox;
    this.shaft(g.thigh, hx, hy, hz, (mx - hx) / g.l1, (my - hy) / g.l1, (mz - hz) / g.l1, tx, ty, tz, fr, 0);
    this.shaft(g.shin, mx, my, mz, (kx - mx) / g.l2, (ky - my) / g.l2, (kz - mz) / g.l2, tx, ty, tz, fr, 9);
    rig.limb(g.foot, kx, ky, kz, vx, vy, vz, ux, uy, uz, qx, qy, qz);
    // the toes stay flat while the heel lifts
    const jx = kx + vx * g.tx + ux * g.ty + qx * g.tz, jy = ky + vy * g.tx + uy * g.ty + qy * g.tz, jz = kz + vz * g.tx + uz * g.ty + qz * g.tz, st = Math.sin(f.toe), ct = Math.cos(f.toe);
    rig.limb(g.toe, jx, jy, jz, vx, vy, vz, ux * ct - qx * st, uy * ct - qy * st, uz * ct - qz * st, qx * ct + ux * st, qy * ct + uy * st, qz * ct + uz * st);
  }

  /** a bone of the leg: u down the bone, n across the knee; F holds the same axes in the model */
  private shaft(i: number, x: number, y: number, z: number, ux: number, uy: number, uz: number, nx: number, ny: number, nz: number, F: Float32Array, o: number): void {
    const wx = ny * uz - nz * uy, wy = nz * ux - nx * uz, wz = nx * uy - ny * ux;
    const n0 = F[o], n1 = F[o + 1], n2 = F[o + 2], u0 = F[o + 3], u1 = F[o + 4], u2 = F[o + 5], w0 = F[o + 6], w1 = F[o + 7], w2 = F[o + 8];
    this.rig.limb(i, x, y, z,
      n0 * nx + u0 * ux + w0 * wx, n0 * ny + u0 * uy + w0 * wy, n0 * nz + u0 * uz + w0 * wz,
      n1 * nx + u1 * ux + w1 * wx, n1 * ny + u1 * uy + w1 * wy, n1 * nz + u1 * uz + w1 * wz,
      n2 * nx + u2 * ux + w2 * wx, n2 * ny + u2 * uy + w2 * wy, n2 * nz + u2 * uz + w2 * wz);
  }
}

function cross(a: ArrayLike<number>, b: ArrayLike<number>): [number, number, number] { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }

/** turns a bone of the row a little more: x forward down, y to the right, z left side down (small angles) */
function lean(r: Float32Array, k: number, x: number, y: number, z: number): void {
  const a = r[k], b = r[k + 1], c = r[k + 2], d = r[k + 3], n = Math.sqrt(a * a + b * b + c * c + d * d), X = Math.sin(x * 0.5), Y = Math.sin(y * 0.5), Z = Math.sin(z * 0.5), W = Math.sqrt(1 - X * X - Y * Y - Z * Z);
  r[k] = (W * a + X * d + Y * c - Z * b) / n;
  r[k + 1] = (W * b - X * c + Y * d + Z * a) / n;
  r[k + 2] = (W * c + X * b - Y * a + Z * d) / n;
  r[k + 3] = (W * d - X * a - Y * b - Z * c) / n;
}
