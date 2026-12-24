/**
 * The coupe one drives (part `coupe`): a rear-engined car of 1450 kg on four wheels, on the ground of the scene. Plain TypeScript, no library, no allocation in the step.
 *
 * The body is one rigid body (position, turn as a quaternion, speed, spin). Each wheel hangs on a spring and a damper along the body's up, with a bar against roll on
 * each axle; it finds the ground below it, and its tyre pushes the body where it touches: a slip curve (sin of atan) that saturates with load, on slips that build up
 * over a relaxation length (so the tyres also hold a car that stands on a hill, without creeping or trembling). Each wheel turns on its own axle: engine torque through
 * seven gears and an automatic box to the rear wheels, brakes with ABS that let off and bite again, a handbrake on the rear. The steering lock gets smaller and the
 * steering slower with speed. Simulated in steps of at most 2.5 ms (n equal steps per frame, so the picture does not judder).
 *
 * Axes: scene coordinates (world minus 830, 0, 2135), x east, z north, y up, left-handed: right = up x forward; heading clockwise from north. The car's own axes as the
 * model's: x right, y up, z ahead, origin on the ground between the axles. Lengths in metres, angles in radians unless a name says degrees.
 *
 *   const car = new Drive(ground, solid); car.place(x, z, yaw);
 *   each frame: car.step(dt, { gas, brake, steer, hand }); car.put(put, firstSlot); car.lights(add); view = car.camera('behind', dt);
 */
import type { Solid } from "./solid";

/** heights on a regular grid: h[k * nx + i] * scale + base at (x0 + i * step, z0 + k * step), scene coordinates; `none` where it has no height */
/** `low`: a second floor under it, where a street runs through a tunnel (the same samples and scale over its own base; `none` where there is no tunnel) */
export interface Grid { x0: number; z0: number; step: number; nx: number; nz: number; base: number; scale: number; h: Float32Array | Uint16Array; none?: number; low?: { base: number; h: Uint16Array; /** a tunnel, not just a bridge over it */ long?: boolean; /** (where_tiles.ts) */ axis?: number[] } }
/** who stands less than so much over a tunnel's floor is in the tunnel (its vault is 5 m high, and what lies on it higher) */
export const UNDER = 3.2;
/**
 * The ground: a function of (x, z), or grids tried in turn (the finest first) and a function beyond them. Grids are read here, inline: a function that is not
 * inlined costs numbers on the heap at every call (its arguments and what it gives back), and the wheels ask for the ground some 170 times a frame.
 */
export type Ground = ((x: number, z: number) => number) | { grids: Grid[]; beyond?: (x: number, z: number) => number };
export interface Put { (slot: number, mesh: string, m: ArrayLike<number>, x?: number, tint?: number): void }
/** gas, brake, hand 0..1; steer -1 (left) .. 1 (right) */
export interface Controls { gas: number; brake: number; steer: number; hand: number }
/** near: within so many metres of the lamp its beam is not yet formed, so that its middle is less hot (movers.ts and light.wgsl, where they take it) */
export interface Lamp { pos: number[]; dir: number[]; lumens: number; color: number[]; angle: [number, number]; near?: number }
export type View = "behind" | "bonnet" | "inside";
/** what camera() gives: an eye, where it looks (yaw clockwise from north, pitch up, both in degrees) and the vertical field of view in degrees */
export interface Shot { x: number; y: number; z: number; yaw: number; pitch: number; fov: number; /** what is nearer than this isn't drawn, metres */ near?: number }

/** The model's layout (moves_coupe.json can bring its own, as engine/export/coupe.mjs measured it). */
export interface Layout {
  hubs: number[][]; radius: number; helm: number[]; doors: number[][]; dials: number[][]; lamps: number[]; size: number[]; centre: number;
  /** the little lamp under the dash in the passenger's footwell (x, y, z; the driver's mirrored) */
  foot?: number[];
  meshes: { body: string; wheel: string; brakeL: string; brakeR: string; steer: string; doorL: string; doorR: string; speed: string; revs: string; driver: string };
}
export const LAYOUT: Layout = {
  hubs: [[-0.7672, 0.337, 1.225], [0.7672, 0.337, 1.225], [-0.8019, 0.337, -1.225], [0.8019, 0.337, -1.225]],  // fl fr rl rr
  radius: 0.343,
  helm: [-0.355, 0.78, 0.205, 0.384],                                     // middle of the steering wheel, how far it leans forward
  doors: [[-0.8, 0, 0.735], [0.8, 0, 0.735]],                             // hinges, left and right
  dials: [[-0.492, 0.83, 0.39, 0.029], [-0.431, 0.83, 0.39, 0.033], [-0.355, 0.83, 0.39, 0.041], [-0.279, 0.83, 0.39, 0.033], [-0.218, 0.83, 0.39, 0.029]],  // they face the driver (-z)
  lamps: [0.655, 0.645, 1.93],                                            // middle of the right head lamp's glass (the left one mirrored)
  size: [0.946, 1.291, 2.254], centre: -0.021,                            // half width, height, half length; the middle of the length
  foot: [0.36, 0.49, 0.44],
  meshes: { body: "coupe body", wheel: "coupe wheel", brakeL: "coupe brake l", brakeR: "coupe brake r", steer: "coupe steer", doorL: "coupe door l", doorR: "coupe door r", speed: "coupe needle speed", revs: "coupe needle revs", driver: "coupe driver" },
};
/** places it fills: body, 4 wheels, 4 brakes, steering wheel, 2 doors, 2 needles, the driver */
export const SLOTS = 15;

const G = 9.81;
// ---- body
const MASS = 1450, IX = 2050, IY = 2250, IZ = 560;                       // kg; kg m2 about the right (pitch), up (yaw) and forward (roll) axes through the centre of mass
const CG = [0, 0.47, -0.135];                                             // the centre of mass in the model's axes: 44.5 % on the front wheels, 55.5 % on the rear
const DRAG = 0.36, LIFT = 0.03;                                          // 0.5 rho Cd A; a little lift that grows with speed
/** the share of its speed the car loses to a light thing it goes through: a small one, a big one (solid.ts) */
const LIGHT_LOSS = [0.05, 0.1];
// ---- suspension, per wheel: wheel rate, damping in bump and in rebound; bars against roll per axle (front, rear); travel up and down from rest
const SPRING = [32000, 32000, 50000, 50000], BUMP = [2300, 2300, 3100, 3100], REBOUND = [3900, 3900, 5300, 5300], BAR = [14000, 8000];
const UP = 0.075, DOWN = 0.1, STOP = 0.055, SINK = 0.06;
/** forces of the tyres act this high above the ground (the axles' roll centres): less roll and pitch than if they pulled at the road */
const ROLL_CENTRE = [0.06, 0.06, 0.1, 0.1];
// ---- tyres: grip (across; along it is ALONG of that), its loss with load, slip at the peak (sideways, rad; along), relaxation lengths, the curve sin(C atan(B s)) with its peak at s = 1
const MU = [1.07, 1.07, 1.11, 1.11], ALONG = 0.89, LOAD_LOSS = 0.11, LOAD_N = 3600, ALPHA = [0.12, 0.12, 0.11, 0.11], KAPPA = 0.11, SIGMA_X = 0.2, SIGMA_Y = 0.42, SHAPE_C = 1.3, SHAPE_B = 2.62;
/** damping of the tyres' slip when slow (N s/m), gone at FADE m/s */
const DAMP_X = 2600, DAMP_Y = 6000, FADE = 5;
const ROLLING = 0.013, WHEEL_I = [1.0, 1.0, 1.25, 1.25];
// ---- brakes: torque per wheel at full pedal; handbrake on the rear; ABS lets off below KAPPA_LOCK and bites again above KAPPA_GRIP
const BRAKE = [2500, 2500, 1500, 1500], HAND = 2600, HOLD = 0.6, KAPPA_LOCK = -0.15, KAPPA_GRIP = -0.08;
// ---- engine and gears
const RPM = [800, 1500, 2500, 3500, 4500, 5500, 6500, 7400, 7800], TORQUE = [210, 300, 370, 420, 440, 440, 420, 370, 0];
const IDLE = 850, LIMIT = 7500, ENGINE_I = 0.2, RATIO = [3.91, 2.29, 1.65, 1.3, 1.08, 0.88, 0.71], REVERSE = 3.55, FINAL = 3.44, EFFICIENCY = 0.9, SHIFT = 0.13;
// ---- steering: most lock at a standstill, how fast the wheels turn (rad/s at 0 and halved at HALF m/s), wheelbase, tracks, steering ratio
const LOCK = 0.56, RATE = 2.4, HALF = 12, WHEELBASE = 2.45, RACK = 14.5;
const TAU = Math.PI * 2;

/** a rotation as rows of a 3x4 matrix times another (only the 3x3), into out */
function mul(a: Float64Array, b: Float64Array, out: Float64Array): void {
  for (let r = 0; r < 3; r++) {
    const a0 = a[r * 4], a1 = a[r * 4 + 1], a2 = a[r * 4 + 2];
    out[r * 4] = a0 * b[0] + a1 * b[4] + a2 * b[8]; out[r * 4 + 1] = a0 * b[1] + a1 * b[5] + a2 * b[9]; out[r * 4 + 2] = a0 * b[2] + a1 * b[6] + a2 * b[10];
    out[r * 4 + 3] = a0 * b[3] + a1 * b[7] + a2 * b[11] + a[r * 4 + 3];
  }
}
/** rows of a 3x4 matrix: turned by angle a about x, y or z (standard sense; here a positive turn about y is clockwise seen from above), then moved by (x, y, z) */
function rot(m: Float64Array, axis: number, a: number, x = 0, y = 0, z = 0): Float64Array {
  const c = Math.cos(a), s = Math.sin(a);
  m.fill(0); m[3] = x; m[7] = y; m[11] = z;
  if (axis === 0) { m[0] = 1; m[5] = c; m[6] = -s; m[9] = s; m[10] = c; }
  else if (axis === 1) { m[5] = 1; m[0] = c; m[2] = s; m[8] = -s; m[10] = c; }
  else { m[10] = 1; m[0] = c; m[1] = -s; m[4] = s; m[5] = c; }
  return m;
}

export class Drive {
  // ---- state of the body: centre of mass, turn (quaternion w, x, y, z: from the car's axes to the scene's), speed, spin (scene axes)
  px = 0; py = 0; pz = 0; qw = 1; qx = 0; qy = 0; qz = 0; vx = 0; vy = 0; vz = 0; wx = 0; wy = 0; wz = 0;
  // ---- wheels: fl fr rl rr
  /** how far each wheel is pushed up from rest (m), its spin (rad/s), the angle it has turned to (rad), its slips built up along and across (m), load (N) */
  readonly travel = new Float64Array(4); readonly spin = new Float64Array(4); readonly roll = new Float64Array(4); readonly ux = new Float64Array(4); readonly uy = new Float64Array(4); readonly load = new Float64Array(4);
  /** steering angle of each wheel (rad, + to the right), the ABS's share of the pedal for each wheel */
  readonly angle = new Float64Array(4); private readonly abs = new Float64Array([1, 1, 1, 1]);
  /** slip of each tyre for sound and smoke: along (-1 locked .. +1 spinning) and sideways (rad) */
  readonly slipX = new Float64Array(4); readonly slipY = new Float64Array(4);
  private readonly last = new Float64Array(4); private readonly touching = new Uint8Array(4);
  // ---- what the driver does, as the car takes it
  /** the road wheels' mean angle (rad, + right), the pedals after the gearbox's logic */
  steer = 0; throttle = 0; braking = 0; handbrake = 0;
  /** engine speed, gear (-1 reverse, 1..7), seconds left of a shift */
  rpm = IDLE; gear = 1; shifting = 0;
  /** the lamps: head lamps on (night, or switched), braking, blinking left (-1) or right (1), reversing */
  lampsOn = false; braked = false; blink = 0; reversing = false;
  /** the hardest knock of the last step (m/s into what was hit), for sound */
  crash = 0;
  /** a light thing knocked aside in the last step (a café chair, a board, a bike: solid.ts), as hard as a knock of this many m/s; 0 if none */
  knock = 0;
  /** the light things touched in the last step (their ids in the collision map), so that each costs speed once as the car goes through it */
  private readonly knocked = new Int32Array(16); private knockedCount = 0;
  /** the lamps' and dials' state for put(): seconds, for the blinkers */
  private time = 0; private backFor = 0;
  // ---- scratch, so that nothing is allocated while it drives
  private readonly R = new Float64Array(12); private readonly M = new Float64Array(12); private readonly A = new Float64Array(12); private readonly B = new Float64Array(12); private readonly C = new Float64Array(12);
  private readonly out = new Float32Array(12);
  readonly shot: Shot = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, fov: 60 };
  private readonly beams: Lamp[] = [{ pos: [0, 0, 0], dir: [0, 0, 1], lumens: 1400, color: [1, 0.94, 0.86], angle: [11, 34], near: 3 }, { pos: [0, 0, 0], dir: [0, 0, 1], lumens: 1400, color: [1, 0.94, 0.86], angle: [11, 34], near: 3 }];
  /** a warm glow in each footwell at night, a few lumens, down onto the mats and pedals */
  private readonly feet: Lamp[] = [{ pos: [0, 0, 0], dir: [0, -1, 0], lumens: 5, color: [1, 0.86, 0.68], angle: [45, 80] }, { pos: [0, 0, 0], dir: [0, -1, 0], lumens: 5, color: [1, 0.86, 0.68], angle: [45, 80] }];
  // ---- camera
  private camYaw = 0; private camX = NaN; private camY = 0; private camZ = 0; private camBack = 5; private camPitch = 0;
  readonly layout: Layout;
  private readonly grids: Grid[]; private readonly beyond: ((x: number, z: number) => number) | null; private readonly solid: Solid | null;
  /** the question to the ground and its answer (fields, not arguments: see Ground) */
  private gx = 0; private gz = 0; private gy = 0;
  /** this frame's time and that of a sub-step, what drives each rear wheel and the engine's inertia as they feel it (fields, not arguments, for the same reason) */
  private dt = 0; private h = 0; private wheelDrive = 0; private reflected = 0;
  /** how far the ground came into the car beyond the springs in this sub-step; the last place where all was well (x, z, yaw), and how long ago */
  private deep = 0; private safeX = 0; private safeZ = 0; private safeYaw = 0; private safeY = 1e6; private safeFor = 0;
  /** hub at rest relative to the centre of mass, in the car's axes */
  private readonly hub = new Float64Array(12);
  private readonly rest = new Float64Array(4);

  constructor(ground: Ground, solid: Solid | null, layout: Layout = LAYOUT) {
    if (typeof ground === "function") { this.grids = []; this.beyond = ground; } else { this.grids = ground.grids; this.beyond = ground.beyond ?? null; }
    this.solid = solid; this.layout = layout;
    for (let i = 0; i < 4; i++) {
      const h = layout.hubs[i];
      this.hub[i * 3] = h[0] - CG[0]; this.hub[i * 3 + 1] = h[1] - CG[1]; this.hub[i * 3 + 2] = h[2] - CG[2];
    }
    // the load on each wheel at rest, from where the centre of mass lies between the axles
    const a = layout.hubs[0][2] - CG[2], b = CG[2] - layout.hubs[2][2];
    this.rest[0] = this.rest[1] = (MASS * G * b) / (a + b) / 2; this.rest[2] = this.rest[3] = (MASS * G * a) / (a + b) / 2;
    // every number field that will hold fractions holds one from the start: a field that has only seen whole numbers changes its kind (and the object's shape)
    // at its first fraction, and all the code compiled for that shape is thrown away, mid-drive (the first kerb taken fast, the first knock)
    const self = this as unknown as Record<string, unknown>;
    for (const k of Object.keys(self)) if (typeof self[k] === "number" && k !== "gear" && k !== "blink") { const v = self[k]; self[k] = 0.5; self[k] = v; }
  }

  // ------------------------------------------------------------------------------------------------ where it is

  /** Stands the car still at (x, z), heading yaw (radians clockwise from north), on its wheels. */
  place(x: number, z: number, yaw: number, high = 1e6): void {
    this.up = high; this.safeX = x; this.safeZ = z; this.safeYaw = yaw; this.safeY = high; this.safeFor = 0;
    const s = Math.sin(yaw / 2), c = Math.cos(yaw / 2);
    this.qw = c; this.qx = 0; this.qy = s; this.qz = 0;
    // pitch and roll of the plane through the four contact points
    this.matrix();
    const R = this.R, H = this.layout.hubs;
    let y = 0, along = 0, across = 0;
    for (let i = 0; i < 4; i++) {
      const hx = H[i][0], hz = H[i][2], wx = x + R[0] * hx + R[2] * hz, wz = z + R[8] * hx + R[10] * hz, g = (this.gx = wx, this.gz = wz, this.look(), this.gy);
      y += g / 4; along += (i < 2 ? g : -g) / 2; across += (i & 1 ? g : -g) / 2;
    }
    // turn: yaw about y, then pitch about the car's x (a positive turn about x puts the nose down), then roll about its z (positive: the right side up)
    const p = -Math.atan(along / (H[0][2] - H[2][2])), r = Math.atan(across / (H[1][0] - H[0][0]));
    const cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2), cp = Math.cos(p / 2), sp = Math.sin(p / 2), cr = Math.cos(r / 2), sr = Math.sin(r / 2);
    // (cy, 0, sy, 0) * (cp, sp, 0, 0) = (cy cp, cy sp, sy cp, -sy sp); then * (cr, 0, 0, sr)
    const aw = cy * cp, ax = cy * sp, ay = sy * cp, az = -sy * sp;
    this.qw = aw * cr - az * sr; this.qx = ax * cr + ay * sr; this.qy = ay * cr - ax * sr; this.qz = az * cr + aw * sr;
    this.matrix();
    this.px = x + R[1] * CG[1] + R[2] * CG[2]; this.py = y + R[5] * CG[1] + R[6] * CG[2]; this.pz = z + R[9] * CG[1] + R[10] * CG[2];
    this.vx = this.vy = this.vz = this.wx = this.wy = this.wz = 0;
    this.travel.fill(0); this.spin.fill(0); this.ux.fill(0); this.uy.fill(0); this.last.fill(NaN); this.abs.fill(1);
    for (let i = 0; i < 4; i++) this.load[i] = this.rest[i];
    this.gear = 1; this.rpm = IDLE; this.shifting = 0; this.steer = 0; this.angle.fill(0); this.camX = NaN;
    // and nothing of before carries on: pedals, slips, the wheels' turn, timers
    this.throttle = this.braking = this.handbrake = this.backFor = this.upset = this.crash = this.deep = 0;
    this.roll.fill(0); this.slipX.fill(0); this.slipY.fill(0); this.touching.fill(0);
  }

  /** where the car stands and how: heading, pitch and roll (rad), speed along its heading (m/s), km/h for the dial */
  readonly pose = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0, speed: 0, kmh: 0, rpm: IDLE, gear: 1, slide: 0 };

  /** how high the car is, for look(): in a tunnel or on the hill over it; and whether look() found a tunnel's floor */
  private up = 0.5; private gl = false;
  /** in a tunnel the houses over it don't count */
  private below(): void { if (this.solid) { this.height(this.px, this.pz); this.solid.under = this.gl; } }
  /** the ground's height at (gx, gz) into gy: the first grid that has all four corners round it, else the function beyond */
  private look(): void {
    const x = this.gx, z = this.gz, G = this.grids, me = this.up;
    for (let n = 0; n < G.length; n++) {
      const g = G[n], a = (x - g.x0) / g.step, b = (z - g.z0) / g.step, i = Math.floor(a), k = Math.floor(b);
      if (i < 0 || k < 0 || i >= g.nx - 1 || k >= g.nz - 1) continue;
      const o = k * g.nx + i, none = g.none ?? -1, u = a - i, w = b - k, L = g.low;
      if (L) {
        const H = L.h, p = H[o], q = H[o + 1], r = H[o + g.nx], s = H[o + g.nx + 1];
        if (p !== none && q !== none && r !== none && s !== none) { const y = L.base + ((p * (1 - u) + q * u) * (1 - w) + (r * (1 - u) + s * u) * w) * g.scale; if (me < y + UNDER) { this.gy = y; this.gl = true; return; } }
      }
      const H = g.h, p = H[o], q = H[o + 1], r = H[o + g.nx], s = H[o + g.nx + 1];
      if (p === none || q === none || r === none || s === none) continue;
      this.gy = g.base + ((p * (1 - u) + q * u) * (1 - w) + (r * (1 - u) + s * u) * w) * g.scale; this.gl = false;
      return;
    }
    this.gy = this.beyond ? this.beyond(x, z) : 0;
  }
  /** the ground's height at (x, z), for what is not done in every step */
  height(x: number, z: number): number { this.gx = x; this.gz = z; this.look(); return this.gy; }

  /** rotation matrix (rows of 3x4, no move) from the quaternion */
  private matrix(): void {
    const { qw: w, qx: x, qy: y, qz: z } = this, R = this.R;
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z); R[2] = 2 * (x * z + w * y);
    R[4] = 2 * (x * y + w * z); R[5] = 1 - 2 * (x * x + z * z); R[6] = 2 * (y * z - w * x);
    R[8] = 2 * (x * z - w * y); R[9] = 2 * (y * z + w * x); R[10] = 1 - 2 * (x * x + y * y);
    R[3] = R[7] = R[11] = 0;
  }

  // ------------------------------------------------------------------------------------------------ driving

  step(dt: number, input: Controls): void {
    this.crash = 0; this.knock = 0;
    if (!(dt > 0)) return;                                                // a frame of no time: browsers that round their clock
    dt = Math.min(dt, 0.1);
    this.time += dt;
    this.dt = dt; this.up = this.py; this.below();
    this.drive(input);
    const n = Math.max(1, Math.ceil(dt / 0.0025)), h = dt / n;
    this.h = h;
    for (let k = 0; k < n; k++) this.sub();
    this.floor();
    if (this.solid) this.bump(this.solid);
    // numbers gone wrong (they should not, but a car that vanishes is worse than one put back): where it last was well, standing
    const sum = this.px + this.py + this.pz + this.qw + this.qx + this.qy + this.qz + this.vx + this.vy + this.vz + this.wx + this.wy + this.wz;
    if (sum - sum !== 0) { this.place(this.safeX, this.safeZ, this.safeYaw, this.safeY); this.posed(); return; }
    this.shifts();
    this.posed();
    if ((this.safeFor += dt) > 0.5) { this.safeFor = 0; this.safeX = this.pose.x; this.safeZ = this.pose.z; this.safeYaw = this.pose.yaw; this.safeY = this.py; }
  }

  /** what the pedals and the wheel mean: forward or reverse, the steering's lock and speed */
  private drive(i: Controls): void {
    const dt = this.dt;
    this.matrix();
    const R = this.R, fwd = this.vx * R[2] + this.vy * R[6] + this.vz * R[10], side = this.vx * R[0] + this.vy * R[4] + this.vz * R[8], v = Math.abs(fwd);
    const gas = i.gas > 0 ? Math.min(1, i.gas) : 0, brake = i.brake > 0 ? Math.min(1, i.brake) : 0;
    // brake held at a standstill puts it into reverse; gas at a standstill back into first
    if (this.gear > 0) {
      this.backFor = brake > 0.1 && gas === 0 && v < 0.6 ? this.backFor + dt : 0;
      if (this.backFor > 0.3) { this.gear = -1; this.backFor = 0; }
    } else if (gas > 0.1 && fwd > -0.6) this.gear = 1;
    const back = this.gear < 0;
    this.throttle = back ? brake : gas;
    // the brakes' pressure follows the pedal in about a tenth of a second
    const pedal = back ? gas : brake;
    this.braking += (pedal - this.braking) * Math.min(1, dt * (pedal > this.braking ? 11 : 20));
    this.handbrake = i.hand > 0 ? Math.min(1, i.hand) : 0;
    this.reversing = back;
    this.braked = this.braking > 0.05 || (this.throttle === 0 && v < 0.3);
    // steering: less lock the faster, slower the faster, and a little against a slide (what the hands do by themselves)
    const most = Math.min(LOCK, Math.atan((WHEELBASE * 11) / Math.max(1, v * v)) + 0.07);
    const slide = fwd > 4 ? Math.atan2(side - this.wy * (CG[2] - this.layout.hubs[2][2]), fwd) : 0;
    const want = Math.max(-LOCK, Math.min(LOCK, i.steer * most + slide * 0.35));
    const rate = (RATE * (i.steer === 0 ? 1.6 : 1)) / (1 + v / HALF);
    this.steer += Math.max(-rate * dt, Math.min(rate * dt, want - this.steer));
    // the inner wheel turns more (Ackermann)
    const t = this.steer, track = this.layout.hubs[1][0] - this.layout.hubs[0][0];
    if (Math.abs(t) < 1e-4) { this.angle[0] = this.angle[1] = t; }
    else {
      const r = WHEELBASE / Math.tan(Math.abs(t)), inner = Math.atan(WHEELBASE / (r - track / 2)), outer = Math.atan(WHEELBASE / (r + track / 2)), g = t > 0 ? 1 : -1;
      this.angle[0] = g * (t > 0 ? outer : inner); this.angle[1] = g * (t > 0 ? inner : outer);
    }
    this.angle[2] = this.angle[3] = 0;
  }

  /** one step of h seconds */
  private sub(): void {
    const h = this.h;
    this.deep = 0;
    this.matrix();
    const R = this.R, L = this.layout;
    const rx = R[0], ry = R[4], rz = R[8], ux = R[1], uy = R[5], uz = R[9], fx_ = R[2], fy_ = R[6], fz_ = R[10];   // the car's right, up and forward in the scene
    let Fx = 0, Fy = -MASS * G, Fz = 0, Tx = 0, Ty = 0, Tz = 0;
    const speed = Math.sqrt(this.vx * this.vx + this.vy * this.vy + this.vz * this.vz);
    // air
    const fwd = this.vx * fx_ + this.vy * fy_ + this.vz * fz_;
    Fx -= DRAG * speed * this.vx; Fy -= DRAG * speed * this.vy; Fz -= DRAG * speed * this.vz;
    Fx += LIFT * fwd * fwd * ux; Fy += LIFT * fwd * fwd * uy; Fz += LIFT * fwd * fwd * uz;
    // engine: wheel speed of the rear axle, through the gear, gives the engine's speed if the clutch is in
    const ratio = this.gear < 0 ? -REVERSE * FINAL : RATIO[this.gear - 1] * FINAL, axle = (this.spin[2] + this.spin[3]) / 2, wheelRpm = (axle * ratio * 60) / TAU;
    const engaged = wheelRpm > 1150 || (this.throttle === 0 && wheelRpm > IDLE * 0.8);
    let gas = this.shifting > 0 ? 0 : this.throttle;
    if (wheelRpm > LIMIT) gas = 0;
    // traction control: when the rear tyres spin, less gas
    const spinning = Math.max(this.slipX[2], this.slipX[3]);
    if (spinning > 0.12) gas *= Math.max(0.15, 1 - (spinning - 0.12) * 7);
    if (engaged) this.rpm = Math.max(IDLE, wheelRpm);
    else {
      // the clutch slips: the engine runs up and passes what it makes
      const target = IDLE + (gas > 0 ? 400 + 2400 * gas : 0);
      this.rpm += (Math.max(target, wheelRpm) - this.rpm) * Math.min(1, h * 8);
    }
    // the torque curve, read here (a function that gives back a fraction would cost a number on the heap in every step)
    const rpm = this.rpm;
    let peak = 0;
    if (rpm <= RPM[0]) peak = TORQUE[0];
    else for (let k = 1; k < RPM.length; k++) if (rpm < RPM[k]) { peak = TORQUE[k - 1] + ((TORQUE[k] - TORQUE[k - 1]) * (rpm - RPM[k - 1])) / (RPM[k] - RPM[k - 1]); break; }
    const drive = gas > 0 ? peak * gas : engaged ? -(16 + rpm * 0.0045) * (this.shifting > 0 ? 0 : 1) : 0;   // off the gas the engine brakes
    const wheelDrive = (drive * ratio * EFFICIENCY) / 2;                  // per rear wheel, through an open differential
    const reflected = engaged ? (ENGINE_I * ratio * ratio) / 2 : 0;
    const R0 = L.radius - 0.006;
    for (let i = 0; i < 4; i++) {
      const hx = this.hub[i * 3], hy = this.hub[i * 3 + 1], hz = this.hub[i * 3 + 2];
      // the top of the wheel's travel, in the scene, and down along the car's up to where its tyre meets the ground
      const ax = this.px + rx * hx + ux * (hy + UP) + fx_ * hz, ay = this.py + ry * hx + uy * (hy + UP) + fy_ * hz, az = this.pz + rz * hx + uz * (hy + UP) + fz_ * hz;
      let t = 0, cx = ax, cz = az, gy = 0;
      for (let k = 0; k < 2; k++) {
        cx = ax - ux * (t + R0); cz = az - uz * (t + R0); this.gx = cx; this.gz = cz; this.look(); gy = this.gy;
        t = (ay - R0 * uy - gy) / Math.max(0.3, uy);
      }
      // pushed up from rest; the ground may come further into the car than tyre and bump stop take (a kerb taken fast, a step): the body is lifted by the rest (below)
      const raw = UP - t, x = raw > UP + SINK ? UP + SINK : raw;
      if (raw - x > this.deep && uy > 0.5) this.deep = raw - x;
      const air = x < -DOWN || uy < 0.35;                                   // on its side or its roof the wheels touch nothing
      this.travel[i] = air ? -DOWN : x > UP ? UP : x;
      if (air) { this.load[i] = 0; this.touching[i] = 0; this.last[i] = NaN; this.wheelDrive = wheelDrive; this.reflected = reflected; this.free(i); continue; }
      const rate = Number.isNaN(this.last[i]) ? 0 : (x - this.last[i]) / h;
      this.last[i] = x;
      let f = this.rest[i] + SPRING[i] * x + (rate > 0 ? BUMP[i] : REBOUND[i]) * rate;
      if (x > STOP) f += 150000 * (x - STOP) + 4e6 * (x - STOP) * (x - STOP);  // bump stop
      // bar against roll: the other wheel of the axle
      const o = i ^ 1, xo = this.travel[o];
      f += BAR[i >> 1] * (x - xo);
      f = f < 0 ? 0 : f > 40000 ? 40000 : f;
      this.load[i] = f;
      this.touching[i] = 1;
      // the ground's slope where the tyre stands
      const e = 0.25;
      this.gx = cx + e; this.look(); let gx = this.gy; this.gx = cx - e; this.look(); gx = (gx - this.gy) / (2 * e);
      this.gx = cx; this.gz = cz + e; this.look(); let gz = this.gy; this.gz = cz - e; this.look(); gz = (gz - this.gy) / (2 * e);
      const nl = Math.sqrt(1 + gx * gx + gz * gz);
      const nx = -gx / nl, ny = 1 / nl, nz = -gz / nl;
      const cy = gy;
      // the wheel's forward along the ground: the car's forward turned by the steering about its up, without the part along the normal
      const sa = Math.sin(this.angle[i]), ca = Math.cos(this.angle[i]);
      let wfx = fx_ * ca + rx * sa, wfy = fy_ * ca + ry * sa, wfz = fz_ * ca + rz * sa;
      const dn = wfx * nx + wfy * ny + wfz * nz;
      wfx -= nx * dn; wfy -= ny * dn; wfz -= nz * dn;
      const wl = Math.sqrt(wfx * wfx + wfy * wfy + wfz * wfz) || 1; wfx /= wl; wfy /= wl; wfz /= wl;
      const wsx = ny * wfz - nz * wfy, wsy = nz * wfx - nx * wfz, wsz = nx * wfy - ny * wfx;   // right = normal x forward
      // where the forces act: the contact point, raised to the roll centre; and how fast that point moves
      const lx = cx - this.px, ly = cy + ROLL_CENTRE[i] - this.py, lz = cz - this.pz;
      const pvx = this.vx + this.wy * lz - this.wz * ly, pvy = this.vy + this.wz * lx - this.wx * lz, pvz = this.vz + this.wx * ly - this.wy * lx;
      const vxl = pvx * wfx + pvy * wfy + pvz * wfz, vyl = pvx * wsx + pvy * wsy + pvz * wsz, av = Math.abs(vxl);
      // the tyre: slips built up over the relaxation length, the curve on their combined size, the grip that the load allows
      const Fn = f * Math.max(0, ux * nx + uy * ny + uz * nz);
      const mu = MU[i] * Math.max(0.6, 1 - LOAD_LOSS * (Fn / LOAD_N - 1)), most = mu * Fn;
      const sx = this.ux[i] / SIGMA_X / KAPPA, sy = this.uy[i] / SIGMA_Y / ALPHA[i], sn = Math.sqrt(sx * sx + sy * sy);
      const curve = sn > 1e-9 ? (most * Math.sin(SHAPE_C * Math.atan(SHAPE_B * sn))) / sn : most * SHAPE_C * SHAPE_B;
      let tx = curve * sx * ALONG, ty = curve * sy;                       // the tyre grips a little less along than across (a friction ellipse)
      const fade = av < FADE ? 1 - av / FADE : 0, dx_ = DAMP_X * fade, dy_ = DAMP_Y * fade;
      // the wheel's own turning, with the damping taken implicitly: drive, brakes, rolling, the tyre's pull
      const I = WHEEL_I[i] + (i >= 2 ? reflected : 0), Rw = R0;
      const Td = i >= 2 ? wheelDrive : 0;
      let w = this.spin[i];
      const denom = 1 + (h * dx_ * Rw * Rw) / I;
      let wf = (w + (h / I) * (Td - Rw * tx + Rw * dx_ * vxl - Math.sign(w) * ROLLING * Fn * Rw * (Math.abs(w) > 0.5 ? 1 : Math.abs(w) * 2))) / denom;
      // brakes (pedal with ABS, the handbrake, holding at a standstill) can stop a wheel but never turn it back
      let Tb = this.braking * BRAKE[i] * this.abs[i];
      if (i >= 2) Tb += this.handbrake * HAND;
      if (this.throttle === 0 && speed < 0.3) Tb = Math.max(Tb, HOLD * BRAKE[i]);
      const stop = (h * Tb) / (I * denom);
      wf = Math.abs(wf) <= stop ? 0 : wf - Math.sign(wf) * stop;
      w = wf;
      this.spin[i] = w;
      this.roll[i] = (this.roll[i] + w * h) % TAU;
      // the slip along and across that the next step's force comes from
      const svx = w * Rw - vxl, svy = -vyl;
      this.ux[i] = (this.ux[i] + h * svx) / (1 + (h * av) / SIGMA_X);
      this.uy[i] = (this.uy[i] + h * svy) / (1 + (h * av) / SIGMA_Y);
      // damping when slow, then no more than the grip allows
      tx += dx_ * svx; ty += dy_ * svy;
      const tt = Math.sqrt((tx / ALONG) * (tx / ALONG) + ty * ty);
      if (tt > most && tt > 0) { tx *= most / tt; ty *= most / tt; }
      this.slipX[i] = svx / Math.max(3, av);
      this.slipY[i] = Math.atan2(-vyl, Math.max(3, av));
      // ABS: a wheel that locks gets less pedal, one that grips again more
      if (this.braking > 0 && av > 2) {
        const kap = (w * Rw - vxl) / av * Math.sign(vxl || 1);
        this.abs[i] = kap < KAPPA_LOCK ? Math.max(0.25, this.abs[i] - h * 40) : kap > KAPPA_GRIP ? Math.min(1, this.abs[i] + h * 9) : this.abs[i];
      } else this.abs[i] = 1;
      // forces on the body: the spring along the car's up at the hub, the tyre along the ground at the roll centre
      const sx_ = rx * hx + ux * (hy + x) + fx_ * hz, sy_ = ry * hx + uy * (hy + x) + fy_ * hz, sz_ = rz * hx + uz * (hy + x) + fz_ * hz;
      const Sx = ux * f, Sy = uy * f, Sz = uz * f;
      Fx += Sx; Fy += Sy; Fz += Sz;
      Tx += sy_ * Sz - sz_ * Sy; Ty += sz_ * Sx - sx_ * Sz; Tz += sx_ * Sy - sy_ * Sx;
      const Px = wfx * tx + wsx * ty, Py = wfy * tx + wsy * ty, Pz = wfz * tx + wsz * ty;
      Fx += Px; Fy += Py; Fz += Pz;
      Tx += ly * Pz - lz * Py; Ty += lz * Px - lx * Pz; Tz += lx * Py - ly * Px;
    }
    // the body moves: speed, then spin in the car's own axes (Euler's equations), then place and turn
    this.vx += (Fx / MASS) * h; this.vy += (Fy / MASS) * h; this.vz += (Fz / MASS) * h;
    const bx = rx * Tx + ry * Ty + rz * Tz, by = ux * Tx + uy * Ty + uz * Tz, bz = fx_ * Tx + fy_ * Ty + fz_ * Tz;          // torque in the car's axes
    let ox = rx * this.wx + ry * this.wy + rz * this.wz, oy = ux * this.wx + uy * this.wy + uz * this.wz, oz = fx_ * this.wx + fy_ * this.wy + fz_ * this.wz;
    const dox = (bx - (IZ - IY) * oy * oz) / IX, doy = (by - (IX - IZ) * oz * ox) / IY, doz = (bz - (IY - IX) * ox * oy) / IZ;
    ox += dox * h; oy += doy * h; oz += doz * h;
    this.wx = rx * ox + ux * oy + fx_ * oz; this.wy = ry * ox + uy * oy + fy_ * oz; this.wz = rz * ox + uz * oy + fz_ * oz;
    this.px += this.vx * h; this.py += this.vy * h; this.pz += this.vz * h;
    // what the springs could not take: the body out of the ground along its up, and no more speed into it
    if (this.deep > 0) {
      const d = this.deep, vn = this.vx * ux + this.vy * uy + this.vz * uz;
      this.px += ux * d; this.py += uy * d; this.pz += uz * d;
      if (vn < 0) { this.vx -= ux * vn; this.vy -= uy * vn; this.vz -= uz * vn; }
    }
    // q += h/2 (0, w) q
    const { qw, qx, qy, qz } = this, wx = this.wx, wy = this.wy, wz = this.wz, k = h / 2;
    let nw = qw - k * (wx * qx + wy * qy + wz * qz), nx = qx + k * (wx * qw + wy * qz - wz * qy), ny = qy + k * (wy * qw + wz * qx - wx * qz), nz = qz + k * (wz * qw + wx * qy - wy * qx);
    const ql = Math.sqrt(nw * nw + nx * nx + ny * ny + nz * nz); nw /= ql; nx /= ql; ny /= ql; nz /= ql;
    this.qw = nw; this.qx = nx; this.qy = ny; this.qz = nz;
  }

  /**
   * The body against the ground, where the wheels do not hold it (a roll, a landing nose first): eight corners of its box kept above the ground, the speed
   * into it taken away, the rest rubbed off; on its roof or side and standing for a while, it is put back on its wheels. And no speed beyond what a car has.
   */
  private floor(): void {
    const dt = this.dt;
    this.matrix();
    const R = this.R, L = this.layout, S = L.size;
    let lift = 0;
    for (let c = 0; c < 8; c++) {
      const sx = c & 1 ? S[0] * 0.92 : -S[0] * 0.92, sy = c & 2 ? S[1] * 0.92 : 0.16, sz = L.centre + (c & 4 ? S[2] * 0.95 : -S[2] * 0.95);
      const lx = R[0] * sx + R[1] * (sy - CG[1]) + R[2] * (sz - CG[2]), ly = R[4] * sx + R[5] * (sy - CG[1]) + R[6] * (sz - CG[2]), lz = R[8] * sx + R[9] * (sy - CG[1]) + R[10] * (sz - CG[2]);
      this.gx = this.px + lx; this.gz = this.pz + lz; this.look();
      const d = this.gy - (this.py + ly);
      if (d <= 0) continue;
      if (d > lift) lift = d;
      const pvx = this.vx + this.wy * lz - this.wz * ly, pvy = this.vy + this.wz * lx - this.wx * lz, pvz = this.vz + this.wx * ly - this.wy * lx;
      if (pvy >= 0) continue;
      this.lx = lx; this.ly = ly; this.lz = lz; this.dx = 0; this.dy = 1; this.dz = 0; this.mass();
      const j = (-1.1 * pvy) / this.km;
      this.dy = j; this.impulse();
      const qx = pvx, qz = pvz, q = Math.sqrt(qx * qx + qz * qz);
      if (q > 1e-3) { const ex = qx / q, ez = qz / q; this.dx = ex; this.dy = 0; this.dz = ez; this.mass(); const jt = Math.min(0.6 * j, q / this.km); this.dx = -ex * jt; this.dz = -ez * jt; this.impulse(); }
    }
    if (lift > 0) this.py += Math.min(lift, 1);
    const v2 = this.vx * this.vx + this.vy * this.vy + this.vz * this.vz, w2 = this.wx * this.wx + this.wy * this.wy + this.wz * this.wz;
    if (v2 > 100 * 100) { const k = 100 / Math.sqrt(v2); this.vx *= k; this.vy *= k; this.vz *= k; }
    if (w2 > 15 * 15) { const k = 15 / Math.sqrt(w2); this.wx *= k; this.wy *= k; this.wz *= k; }
    this.upset = R[5] < 0.3 && v2 < 2 ? this.upset + dt : 0;
    if (this.upset > 2.5) { this.upset = 0; const yaw = Math.atan2(R[2], R[10]); this.place(this.px, this.pz, yaw, this.py); }
  }
  private upset = 0;

  /** a wheel in the air turns by what drives and brakes it */
  private free(i: number): void {
    const h = this.h, wheelDrive = this.wheelDrive, reflected = this.reflected;
    const I = WHEEL_I[i] + (i >= 2 ? reflected : 0);
    let w = this.spin[i] + (h / I) * (i >= 2 ? wheelDrive : 0);
    let Tb = this.braking * BRAKE[i];
    if (i >= 2) Tb += this.handbrake * HAND;
    const stop = (h * Tb) / I;
    w = Math.abs(w) <= stop ? 0 : w - Math.sign(w) * stop;
    this.spin[i] = w; this.roll[i] = (this.roll[i] + w * h) % TAU;
    this.ux[i] *= 0.9; this.uy[i] *= 0.9; this.slipX[i] = 0; this.slipY[i] = 0;
  }

  /** the automatic box: up near the top of the revs (sooner with little gas), down when they fall low */
  private shifts(): void {
    const dt = this.dt;
    if (this.shifting > 0) { this.shifting = Math.max(0, this.shifting - dt); return; }
    if (this.gear < 1) return;
    const rpm = ((this.spin[2] + this.spin[3]) / 2) * FINAL * 60 / TAU, now = rpm * RATIO[this.gear - 1], below = this.gear > 1 ? rpm * RATIO[this.gear - 2] : 0;
    const up = this.throttle > 0.8 ? 7150 : 2300 + 4600 * this.throttle, down = this.throttle > 0.8 ? 3300 : 1350 + 1700 * this.throttle;
    const slipping = Math.max(this.slipX[2], this.slipX[3]) > 0.2;
    if (this.gear < 7 && now > up && !slipping) { this.gear++; this.shifting = SHIFT; }
    else if (this.gear > 1 && now < down && below < up * 0.86) { this.gear--; this.shifting = SHIFT * 0.7; }
  }

  // ------------------------------------------------------------------------------------------------ knocks

  /** what it ran into: pushed out, the speed into it taken away with a little bounce, the rest rubbed off, and the spin that comes from where it was hit */
  private bump(solid: Solid): void {
    for (let pass = 0; pass < 3; pass++) {
      this.matrix();
      const R = this.R, Ls = this.layout.size, s = R[2], c = R[10], l = Math.sqrt(s * s + c * c) || 1, sh = s / l, ch = c / l;
      const mx = this.px + R[2] * (this.layout.centre - CG[2]) - R[1] * CG[1], mz = this.pz + R[10] * (this.layout.centre - CG[2]) - R[9] * CG[1];
      const floor = this.py - CG[1] + 0.12, top = this.py - CG[1] + Ls[1] * 0.85;
      solid.qx = mx; solid.qz = mz; solid.qs = sh; solid.qc = ch; solid.qhl = Ls[2]; solid.qhw = Ls[0]; solid.qlo = floor; solid.qhi = top; solid.qlight = pass === 0 ? 2 : 0;
      let n = solid.ask();
      if (pass === 0) this.through(solid);
      if (pass === 0 && this.bank(mx, mz, sh, ch, Ls[2], Ls[0], floor)) n = Math.max(n, 1) | 64;
      if (!n) return;
      for (let j = n & 64 ? -1 : 0; j < (n & 63); j++) {
        if (j >= solid.count) break;
        const t = j < 0 ? this.wall : solid.touches[j];
        const push = Math.min(t.depth, 0.5) / (pass + 1);
        this.px += t.nx * push; this.pz += t.nz * push;
        // the touching point, at the height of the bumpers
        const lx = t.px - this.px, ly = -CG[1] + 0.45, lz = t.pz - this.pz;
        const pvx = this.vx + this.wy * lz - this.wz * ly - t.vx, pvz = this.vz + this.wx * ly - this.wy * lx - t.vz;
        const into = pvx * t.nx + pvz * t.nz;
        if (into >= 0) continue;
        this.crash = Math.max(this.crash, -into);
        this.lx = lx; this.ly = ly; this.lz = lz; this.dx = t.nx; this.dy = 0; this.dz = t.nz; this.mass();
        const j1 = (-(1 + (-into > 2 ? 0.15 : 0.05)) * into) / this.km;
        this.dx = t.nx * j1; this.dz = t.nz * j1; this.impulse();
        // rubbing along the surface
        const ex = -t.nz, ez = t.nx, qvx = this.vx + this.wy * lz - this.wz * ly - t.vx, qvz = this.vz + this.wx * ly - this.wy * lx - t.vz, along = qvx * ex + qvz * ez;
        this.dx = ex; this.dy = 0; this.dz = ez; this.mass();
        const jt = Math.max(-0.4 * j1, Math.min(0.4 * j1, -along / this.km));
        this.dx = ex * jt; this.dz = ez * jt; this.impulse();
      }
    }
  }

  /** the touch with a wall of the ground's own that bank() found */
  private readonly wall = { px: 0, pz: 0, nx: 0, nz: 0, depth: 0, vx: 0, vz: 0 };
  /**
   * Whether the car's outline stands in a wall that is part of the ground (a yard held up above the street, the end of a cutting): ground that rises steeper than CLIFF there
   * and stands higher than the car's floor. The deepest such place into `wall`. Without this the wheels were lifted onto whatever it drove against.
   */
  private bank(mx: number, mz: number, s: number, c: number, hl: number, hw: number, floor: number): boolean {
    const W = this.wall, E = 0.25; W.depth = 0;
    for (let k = 0; k < OUTLINE.length; k += 2) {
      const a = OUTLINE[k] * hl, b = OUTLINE[k + 1] * hw, x = mx + s * a + c * b, z = mz + c * a - s * b, h = this.height(x, z), over = h - floor;
      if (over < 0.35) continue;
      const gx = (this.height(x + E, z) - this.height(x - E, z)) / (2 * E), gz = (this.height(x, z + E) - this.height(x, z - E)) / (2 * E), g = Math.sqrt(gx * gx + gz * gz);
      if (g < CLIFF) continue;
      const depth = Math.min(0.3, (over - 0.3) / g);
      if (depth > W.depth) { W.depth = depth; W.px = x; W.pz = z; W.nx = -gx / g; W.nz = -gz / g; }
    }
    return W.depth > 0;
  }

  /**
   * Light things it goes through (solid.lights after a query with qlight 2): each one newly met takes LIGHT_LOSS of the speed, more for a big one (a table, a
   * person) than for a small one (a cone, a crate), and knocks.
   */
  private through(solid: Solid): void {
    const K = this.knocked, was = this.knockedCount;
    for (let i = 0; i < solid.lightCount; i++) {
      const id = solid.lights[i];
      let seen = false;
      for (let j = 0; j < was; j++) if (K[j] === id) { seen = true; break; }
      if (seen) continue;
      const big = Math.min(1, Math.max(0, (solid.size(id) - 0.2) / 0.5)), loss = LIGHT_LOSS[0] + (LIGHT_LOSS[1] - LIGHT_LOSS[0]) * big, v = Math.sqrt(this.vx * this.vx + this.vz * this.vz);
      this.vx *= 1 - loss; this.vz *= 1 - loss;
      if (v > 1) this.knock = Math.max(this.knock, Math.min(6, 1.6 + 3 * v * loss));
    }
    for (let i = 0; i < solid.lightCount; i++) K[i] = solid.lights[i];
    this.knockedCount = solid.lightCount;
  }

  /** a push on the body: where (l, from the centre of mass), along or how much (d); km: 1 / how heavy the car seems there along d. By fields, so nothing is made new. */
  private lx = 0; private ly = 0; private lz = 0; private dx = 0; private dy = 0; private dz = 0; private km = 0;
  /** km = 1/m + d . ((I^-1 (l x d)) x l) */
  private mass(): void {
    const lx = this.lx, ly = this.ly, lz = this.lz, dx = this.dx, dy = this.dy, dz = this.dz;
    this.ix = ly * dz - lz * dy; this.iy = lz * dx - lx * dz; this.iz = lx * dy - ly * dx;
    this.inverse();
    const ix = this.ix, iy = this.iy, iz = this.iz, kx = iy * lz - iz * ly, ky = iz * lx - ix * lz, kz = ix * ly - iy * lx;
    this.km = 1 / MASS + dx * kx + dy * ky + dz * kz;
  }
  private ix = 0; private iy = 0; private iz = 0;
  /** (ix, iy, iz) = I^-1 (ix, iy, iz), in the scene's axes */
  private inverse(): void {
    const R = this.R, x = this.ix, y = this.iy, z = this.iz, a = (R[0] * x + R[4] * y + R[8] * z) / IX, b = (R[1] * x + R[5] * y + R[9] * z) / IY, c = (R[2] * x + R[6] * y + R[10] * z) / IZ;
    this.ix = R[0] * a + R[1] * b + R[2] * c; this.iy = R[4] * a + R[5] * b + R[6] * c; this.iz = R[8] * a + R[9] * b + R[10] * c;
  }
  /** the impulse d at l */
  private impulse(): void {
    const lx = this.lx, ly = this.ly, lz = this.lz, jx = this.dx, jy = this.dy, jz = this.dz;
    this.vx += jx / MASS; this.vy += jy / MASS; this.vz += jz / MASS;
    this.ix = ly * jz - lz * jy; this.iy = lz * jx - lx * jz; this.iz = lx * jy - ly * jx;
    this.inverse();
    this.wx += this.ix; this.wy += this.iy; this.wz += this.iz;
  }

  private posed(): void {
    this.matrix();
    const R = this.R, p = this.pose;
    p.x = this.px - R[1] * CG[1] - R[2] * CG[2]; p.y = this.py - R[5] * CG[1] - R[6] * CG[2]; p.z = this.pz - R[9] * CG[1] - R[10] * CG[2];
    p.yaw = Math.atan2(R[2], R[10]); p.pitch = Math.asin(Math.max(-1, Math.min(1, R[6]))); p.roll = Math.atan2(R[4], R[5]);
    p.speed = this.vx * R[2] + this.vy * R[6] + this.vz * R[10]; p.kmh = Math.abs(p.speed) * 3.6;
    p.rpm = this.rpm; p.gear = this.gear;
    p.slide = Math.max(Math.abs(this.slipY[2]), Math.abs(this.slipY[3]));
  }

  // ------------------------------------------------------------------------------------------------ what is drawn

  /** the body's matrix: the model's origin and axes in the scene */
  private body(): Float64Array {
    this.matrix();
    const R = this.R, M = this.M;
    for (let r = 0; r < 3; r++) { M[r * 4] = R[r * 4]; M[r * 4 + 1] = R[r * 4 + 1]; M[r * 4 + 2] = R[r * 4 + 2]; }
    M[3] = this.px - R[1] * CG[1] - R[2] * CG[2]; M[7] = this.py - R[5] * CG[1] - R[6] * CG[2]; M[11] = this.pz - R[9] * CG[1] - R[10] * CG[2];
    return M;
  }
  private emit(put: Put, slot: number, name: string, m: Float64Array, word: number): void {
    const o = this.out;
    for (let k = 0; k < 12; k++) o[k] = m[k];
    put(slot, name, o, word);
  }

  /** The body and its moving parts into slots first .. first + SLOTS - 1. driver: whether somebody sits at the wheel (not when the camera is inside). */
  put(put: Put, first: number, driver = true): void {
    const L = this.layout, N = L.meshes, M = this.body(), A = this.A, B = this.B, C = this.C;
    // the instance word: paint is the material's own, so bits 0-23 are free: 0 reversing; dirt 24-27; braking 28; blinkers 29, 30; lamps 31 (car_lamp.wgsl)
    const on = this.blink !== 0 && this.time % 0.8 < 0.4;
    const word = ((this.reversing ? 1 : 0) | (2 << 24) | (this.braked ? 1 << 28 : 0) | (on && this.blink < 0 ? 1 << 29 : 0) | (on && this.blink > 0 ? 1 << 30 : 0) | (this.lampsOn ? 1 << 31 : 0)) >>> 0;
    this.emit(put, first, N.body, M, word);
    for (let i = 0; i < 4; i++) {
      const h = L.hubs[i], left = h[0] < 0;
      // hub: where it is pushed up to, turned by the steering
      rot(A, 1, this.angle[i], h[0], h[1] + this.travel[i], h[2]);
      mul(M, A, B);
      this.emit(put, first + 5 + i, left ? N.brakeL : N.brakeR, B, word);
      // the wheel rolls about its axle; built for the right side, the left ones are turned half round about the upright
      rot(A, 0, this.roll[i]);
      mul(B, A, C);
      if (left) { rot(A, 1, Math.PI); mul(C, A, B); this.emit(put, first + 1 + i, N.wheel, B, word); }
      else this.emit(put, first + 1 + i, N.wheel, C, word);
    }
    // the steering wheel: at its place, leaning forward, turned about its column as far as the rack asks (clockwise seen from the seat for a right turn)
    const hl = L.helm;
    rot(A, 0, hl[3], hl[0], hl[1], hl[2]); mul(M, A, B);
    rot(A, 2, -this.steer * RACK); mul(B, A, C);
    this.emit(put, first + 9, N.steer, C, word);
    rot(A, 0, 0, L.doors[0][0], L.doors[0][1], L.doors[0][2]); mul(M, A, B); this.emit(put, first + 10, N.doorL, B, word);
    rot(A, 0, 0, L.doors[1][0], L.doors[1][1], L.doors[1][2]); mul(M, A, B); this.emit(put, first + 11, N.doorR, B, word);
    // needles: 0 at 225 degrees on the dial (seen from the seat, counterclockwise from the right), the top of the scale at -45; the speed to 320 km/h, the revs to 9000
    this.needle(put, first + 12, N.speed, L.dials[1], this.pose.kmh / 320, word);
    this.needle(put, first + 13, N.revs, L.dials[2], this.rpm / 9000, word);
    if (driver) this.emit(put, first + 14, N.driver, M, word);
  }

  private needle(put: Put, slot: number, name: string, d: number[], share: number, word: number): void {
    const a = ((225 - 270 * Math.max(0, Math.min(1.02, share))) * Math.PI) / 180, A = this.A, B = this.B;
    rot(A, 2, a - Math.PI / 2, d[0], d[1], d[2]); mul(this.M, A, B); this.emit(put, slot, name, B, word);
  }

  /** the head lamps' beams and the footwells' glow, when the lamps are on */
  lights(add: (l: Lamp) => void): void {
    if (!this.lampsOn) return;
    const M = this.body(), p = this.layout.lamps, f = this.layout.foot ?? LAYOUT.foot!;
    for (let k = 0; k < 2; k++) {
      const l = this.beams[k], x = k ? p[0] : -p[0], o = l.pos, d = l.dir;
      o[0] = M[0] * x + M[1] * p[1] + M[2] * p[2] + M[3]; o[1] = M[4] * x + M[5] * p[1] + M[6] * p[2] + M[7]; o[2] = M[8] * x + M[9] * p[1] + M[10] * p[2] + M[11];
      d[0] = M[2] - M[1] * 0.035; d[1] = M[6] - M[5] * 0.035; d[2] = M[10] - M[9] * 0.035;   // a little down
      add(l);
    }
    for (let k = 0; k < 2; k++) {
      const l = this.feet[k], x = k ? f[0] : -f[0], o = l.pos, d = l.dir;
      o[0] = M[0] * x + M[1] * f[1] + M[2] * f[2] + M[3]; o[1] = M[4] * x + M[5] * f[1] + M[6] * f[2] + M[7]; o[2] = M[8] * x + M[9] * f[1] + M[10] * f[2] + M[11];
      d[0] = -M[1] * 0.85 - M[2] * 0.53; d[1] = -M[5] * 0.85 - M[6] * 0.53; d[2] = -M[9] * 0.85 - M[10] * 0.53;   // down and back, onto the floor
      add(l);
    }
  }

  // ------------------------------------------------------------------------------------------------ the camera

  /**
   * behind: on a soft arm 5 m behind and above, swinging round after the car's course and leaning into it, kept out of houses and above the ground;
   * bonnet: low on the bonnet before the windscreen; inside: the driver's eyes. Degrees, as the engine's view takes them.
   */
  camera(mode: View, dt: number): Shot {
    this.below();
    const M = this.body(), o = this.shot, p = this.pose, v = Math.abs(p.speed), D = 180 / Math.PI;
    dt = Math.min(Math.max(dt, 0), 0.1);
    if (mode !== "behind") {
      const at = mode === "inside" ? EYE : BONNET;
      o.x = M[0] * at[0] + M[1] * at[1] + M[2] * at[2] + M[3]; o.y = M[4] * at[0] + M[5] * at[1] + M[6] * at[2] + M[7]; o.z = M[8] * at[0] + M[9] * at[1] + M[10] * at[2] + M[11];
      o.yaw = Math.atan2(M[2], M[10]) * D; o.pitch = Math.asin(Math.max(-1, Math.min(1, M[6]))) * D - (mode === "inside" ? 4 : 2.5);
      o.fov = (mode === "inside" ? 66 : 58) + Math.min(8, v * 0.12);
      this.camX = NaN; o.near = 0.05;
      return o;
    }
    // where it heads: its course when it moves, half way between that and its nose, else its nose
    const course = Math.atan2(this.vx, this.vz), nose = p.yaw, k = v > 3 && p.speed > 0 ? Math.min(1, (v - 3) / 6) * 0.55 : 0;
    let turn = course - nose; turn -= Math.round(turn / TAU) * TAU;
    let want = nose + turn * k, d = want - this.camYaw; d -= Math.round(d / TAU) * TAU;
    if (Number.isNaN(this.camX)) { this.camYaw = want; d = 0; }
    this.camYaw += d * (1 - Math.exp(-dt * (2.6 + v * 0.1)));
    want = this.camYaw;
    const far = 5.0 + Math.min(1.4, v * 0.025), lift = 1.55 + Math.min(0.3, v * 0.006);
    const tx = p.x, ty = p.y + 0.95, tz = p.z, sy = Math.sin(want), cy = Math.cos(want);
    // the arm is shortened where a house stands in the way
    let room = far;
    if (this.solid) for (let r = 0.8; r <= far; r += 0.35) if (this.solid.inside(tx - sy * r, tz - cy * r, ty) || (r > 2.9 && this.solid.over(tx - sy * r, tz - cy * r, ty, this.height(tx - sy * r, tz - cy * r)) === Infinity)) { room = Math.max(1.4, r - 0.5); break; }
    this.camBack += (room - this.camBack) * (1 - Math.exp(-dt * (room < this.camBack ? 20 : 2.5)));
    const ex = tx - sy * this.camBack, ez = tz - cy * this.camBack, eg = this.height(ex, ez), e0 = Math.max(ty + lift - 0.95, eg + 0.5), over = this.solid?.over(ex, ez, e0, eg) ?? e0, ey = over < Infinity ? over : e0;
    if (Number.isNaN(this.camX)) { this.camX = ex; this.camY = ey; this.camZ = ez; this.camBack = room; this.camPitch = 0; }
    this.camX = ex; this.camZ = ez; this.camY += (ey - this.camY) * (1 - Math.exp(-dt * 9));
    o.x = this.camX; o.y = this.camY; o.z = this.camZ; o.near = Math.max(0.05, Math.min(1.2, this.camBack - 3.6));
    o.yaw = want * D;
    const pitch = Math.atan2(ty + 0.15 - this.camY, this.camBack) * D;
    this.camPitch += (pitch - this.camPitch) * (1 - Math.exp(-dt * 10));
    o.pitch = this.camPitch;
    o.fov = 56 + Math.min(12, v * 0.16);
    return o;
  }
}

/** places on the car's outline where bank() feels for walls of the ground (along and across, in halves), and how steep ground must be to be one (rise over run) */
const OUTLINE = [1, 1, 1, 0, 1, -1, -1, 1, -1, 0, -1, -1, 0.4, 1, 0.4, -1, -0.4, 1, -0.4, -1], CLIFF = 1.45;
/** the driver's eyes and the bonnet camera, in the model's axes */
const EYE = [-0.356, 1.02, -0.15], BONNET = [0, 0.93, 1.0];
