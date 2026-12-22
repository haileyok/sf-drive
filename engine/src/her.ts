/**
 * Her on foot: the player as a figure of part walkers ("her body", "her head", "her tail"), bent on the card by the clips her_stand, her_walk,
 * her_jog and her_sprint of moves_walkers.json. Plain TypeScript, no allocation in the step.
 *
 * WASD moves her where the camera looks (W ahead, S towards the camera, A and D to the sides), Shift runs, `jog` (a key of the caller's) keeps a
 * jog; the mouse turns the camera about her. She turns towards where she goes, faster the slower she is; she gathers speed and loses it as a
 * person does. Walk, jog and run are one cycle that goes on (they all begin where the left heel comes down), mixed by her speed: between two of
 * them both are shown, each at the same point of its cycle, and the cycle goes round as fast as the mixed strides say, so that the feet do not
 * slide. Standing is a slow clip of its own, mixed in below a walk. She leans into a turn and forward as she gathers speed, and looks a little
 * where the camera looks.
 *
 * Axes as drive.ts: scene coordinates (world minus 830, 0, 2135), x east, z north, y up, heading clockwise from north (radians).
 *
 *   const her = new Her(ground, solid, moves); her.place(x, z, yaw);
 *   each frame: her.look(dx, dy); her.step(dt, { ahead, side, run, jog }); her.put(put, slot); view = her.camera(dt);
 *   her.near(car.pose, car.layout): close enough to the driver's door for F to get in (main.ts does the change, and place() when she gets out)
 */
import type { Ground, Grid, Layout, Shot } from "./drive";
import type { Solid } from "./solid";
import type { Pose, Put } from "./moves/walkers";

/** ahead, side: -1 .. 1 (W/S, D/A); run: Shift held; jog: a jog kept */
export interface Steps { ahead: number; side: number; run: boolean; jog?: boolean }
interface ClipJ { name: string; first: number; frames: number; loop: boolean; metres: number; seconds: number }
interface Moves { people: { name: string; hip: number }[]; clips: ClipJ[] }

const TAU = Math.PI * 2, D = 180 / Math.PI, G = 9.81;
/** how fast she goes at most, m/s (the run's own speed is about this; walking and jogging go at their clips' own speeds) */
const RUN = 4.3;
/** m/s per second she gathers speed and loses it; radians a second she turns, standing and at a run */
const SPEED_UP = 3.2, SLOW_DOWN = 6.5, TURN_STILL = 7.0, TURN_RUN = 3.2;
/** below this speed she stands (the stand clip all), above the walk clip's share is full */
const STILL = 0.15, WALKING = 0.9;
/** the camera: how far behind, how high its target on her, its height over her feet, field of view, and how far it looks past her right shoulder */
const ARM = 2.5, AIM = 1.42, CAM_UP = 1.6, FOV = 50, PAST = 0.42;
/** her size round the middle, to keep out of walls and poles */
const RADIUS = 0.25;

export class Her {
  /** where she stands (feet), heading, speed along it */
  x = 0; y = 0; z = 0; yaw = 0; speed = 0;
  /** how hard a foot came down in the last step (0: none), for the sound */
  foot = 0;
  /** the camera's turn about her (heading, pitch: radians) */
  camYaw = 0; camPitch = -0.06;
  /** where the figure is in its cycle (0 .. 1) and in the stand clip (frames) */
  private phase = 0; private still = 0; private spin = 0; private leanF = 0; private leanS = 0; private lastSpeed = 0;
  private readonly clips: number[]; private readonly c: ClipJ[]; private readonly hip: number; private readonly cycle: number[]; private readonly natural: number[];
  private readonly m = new Float64Array(12);
  readonly pose: Pose = { clip: [0, 0, 0], at: [0, 0, 0], share: [1, 0, 0], lean: [0, 0], look: [0, 0] };
  private readonly shot: Shot = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, fov: FOV };
  private camX = NaN; private camY = 0; private camZ = 0; private camBack = ARM;
  private readonly grids: Grid[]; private readonly beyond: ((x: number, z: number) => number) | null;
  private gx = 0; private gz = 0; private gy = 0;

  constructor(ground: Ground, private readonly solid: Solid | null, moves: Moves, readonly person = "her") {
    if (typeof ground === "function") { this.grids = []; this.beyond = ground; } else { this.grids = ground.grids; this.beyond = ground.beyond ?? null; }
    const find = (n: string) => Math.max(0, moves.clips.findIndex((c) => c.name === n));
    // stand, walk, jog, run
    this.clips = ["her_stand", "her_walk", "her_jog", "her_sprint"].map(find); this.c = moves.clips;
    this.hip = moves.people.find((p) => p.name === person)?.hip ?? 0.95;
    this.cycle = this.clips.map((k) => (this.c[k].metres ?? 0) * this.hip);                          // metres a cycle
    this.natural = this.clips.map((k, i) => (i ? this.cycle[i] / this.c[k].seconds : 0));          // the speed each clip was made for
    const self = this as unknown as Record<string, unknown>;                                          // number fields hold fractions from the start (drive.ts)
    for (const k of Object.keys(self)) if (typeof self[k] === "number") { const v = self[k]; self[k] = 0.5; self[k] = v; }
  }

  /** Stands her at (x, z) facing yaw, the camera behind her. */
  place(x: number, z: number, yaw: number): void {
    this.x = x; this.z = z; this.yaw = yaw; this.speed = 0; this.y = this.height(x, z); this.camYaw = yaw; this.camX = NaN; this.phase = 0; this.spin = 0;
  }

  /** The mouse: radians to turn the camera about her (right, up). */
  look(dx: number, dy: number): void {
    this.camYaw += dx; this.camPitch = Math.max(-1.2, Math.min(0.6, this.camPitch + dy));
  }

  step(dt: number, s: Steps): void {
    dt = Math.min(Math.max(dt, 0), 0.1);
    // where she wants to go: the keys turned by the camera's heading
    const len = Math.hypot(s.ahead, s.side), going = len > 0.05;
    const n = this.natural, want = !going ? 0 : s.run ? n[3] : s.jog ? n[2] : n[1];
    const a = (want > this.speed ? SPEED_UP * (s.run ? 1.3 : 1) : SLOW_DOWN) * dt;
    this.speed += Math.max(-a, Math.min(a, want - this.speed));
    let spin = 0;
    if (going) {
      const head = this.camYaw + Math.atan2(s.side, s.ahead);
      let d = head - this.yaw; d -= Math.round(d / TAU) * TAU;
      const most = (TURN_STILL + (TURN_RUN - TURN_STILL) * Math.min(1, this.speed / RUN)) * dt;
      spin = Math.max(-most, Math.min(most, d * Math.min(1, dt * 10)));
      this.yaw += spin;
      if (Math.abs(d) > 2.2 && this.speed > n[1]) this.speed -= SLOW_DOWN * 0.5 * dt;                   // a sharp turn round takes speed off
    }
    this.spin += (spin / Math.max(dt, 1e-4) - this.spin) * Math.min(1, dt * 8);
    // a step, kept out of walls and poles
    const sy = Math.sin(this.yaw), cy = Math.cos(this.yaw), nx = this.x + sy * this.speed * dt, nz = this.z + cy * this.speed * dt;
    if (!this.blocked(nx, nz)) { this.x = nx; this.z = nz; }
    else if (!this.blocked(nx, this.z)) this.x = nx;
    else if (!this.blocked(this.x, nz)) this.z = nz;
    else this.speed *= 0.5;
    this.push();
    const g = this.height(this.x, this.z);
    this.y = Math.abs(g - this.y) > 0.6 ? g : this.y + (g - this.y) * Math.min(1, dt * 14);              // up and down kerbs softly, a jump at once
    // the cycle: two neighbouring clips by speed, each at the same point of the cycle
    const v = this.speed, P = this.pose;
    let lo = 1, hi = 2, t = 0;
    if (v <= n[2]) { lo = 1; hi = 2; t = Math.max(0, (v - n[1]) / (n[2] - n[1])); } else { lo = 2; hi = 3; t = Math.min(1, (v - n[2]) / (n[3] - n[2])); }
    const stride = this.cycle[lo] * (1 - t) + this.cycle[hi] * t;
    const before = Math.floor(this.phase * 2); this.phase = (this.phase + (v * dt) / Math.max(stride, 0.1)) % 1; this.foot = v > STILL * 2 && Math.floor(this.phase * 2) !== before ? Math.min(1, 0.12 + v * 0.2) : 0;      // the clips begin where the left heel comes down
    // standing: its own slow clip, below a walk; turning on the spot steps a little
    const turning = Math.min(1, Math.abs(this.spin) / 3);
    const walkShare = Math.max(Math.min(1, (v - STILL) / (WALKING - STILL)), v < STILL ? turning * 0.45 : 0);
    if (v < STILL && turning > 0) this.phase = (this.phase + Math.abs(this.spin) * dt * 0.18) % 1;
    this.still = (this.still + dt * 30) % this.c[this.clips[0]].frames;
    P.clip[0] = this.clips[0]; P.at[0] = this.still; P.share[0] = 1 - walkShare;
    P.clip[1] = this.clips[lo]; P.at[1] = this.phase * this.c[this.clips[lo]].frames; P.share[1] = walkShare * (1 - t);
    P.clip[2] = this.clips[hi]; P.at[2] = this.phase * this.c[this.clips[hi]].frames; P.share[2] = walkShare * t;
    // leaning: forward as she gathers speed (and a little with it), into a turn as a bicycle does; looking a little where the camera looks
    const acc = (v - this.lastSpeed) / Math.max(dt, 1e-4); this.lastSpeed = v;
    this.leanF += (Math.max(-0.12, Math.min(0.16, acc * 0.025 + v * 0.012)) - this.leanF) * Math.min(1, dt * 6);
    // (turns as wgsl/figure.wgsl makes them: lean[0] about her right (+x), forward; lean[1] about where she looks (+z), her left side down, so a turn
    // to the right (spin > 0) leans her by minus; look[0] about the up, towards her right; look[1] up)
    this.leanS += (Math.max(-0.3, Math.min(0.3, -Math.atan((v * this.spin) / G) * 0.8)) - this.leanS) * Math.min(1, dt * 6);
    P.lean[0] = this.leanF; P.lean[1] = this.leanS;
    let look = this.camYaw - this.yaw; look -= Math.round(look / TAU) * TAU;
    P.look[0] = Math.abs(look) < 1.9 ? Math.max(-0.7, Math.min(0.7, look * 0.5)) : 0; P.look[1] = Math.max(-0.35, Math.min(0.3, this.camPitch * 0.4));
  }

  /** Her figure into slot `slot` of the figures (figures.ts counts them by themselves). */
  put(put: Put, slot: number, tint = 0xffffffff): void {
    const sy = Math.sin(this.yaw), cy = Math.cos(this.yaw), m = this.m;
    // model x (her right) -> (cy, 0, -sy), y up, z (where she looks) -> (sy, 0, cy)
    m[0] = cy; m[1] = 0; m[2] = sy; m[3] = this.x; m[4] = 0; m[5] = 1; m[6] = 0; m[7] = this.y; m[8] = -sy; m[9] = 0; m[10] = cy; m[11] = this.z;
    put.figure(slot, this.person, m, tint, this.pose);
  }

  /** Whether she is near enough to the driver's door of a car standing at pose (x, z, yaw) to get in. */
  near(car: { x: number; z: number; yaw: number }, layout: Layout): boolean {
    const d = layout.doors[0], sy = Math.sin(car.yaw), cy = Math.cos(car.yaw);
    const dx = car.x + cy * (d[0] - 0.45) + sy * (d[2] - 0.5), dz = car.z - sy * (d[0] - 0.45) + cy * (d[2] - 0.5);  // beside the door, a little out
    return Math.hypot(this.x - dx, this.z - dz) < 1.6;
  }

  /** Behind her on a soft arm, turned by the mouse, kept out of houses and above the ground. */
  camera(dt: number): Shot {
    dt = Math.min(Math.max(dt, 0), 0.1);
    const o = this.shot, sy = Math.sin(this.camYaw), cy = Math.cos(this.camYaw), past = this.solid?.inside(this.x + cy * (PAST + 0.2), this.z - sy * (PAST + 0.2), this.y + AIM) ? 0 : PAST, tx = this.x + cy * past, ty = this.y + AIM, tz = this.z - sy * past;
    const cp = Math.cos(this.camPitch), sp = Math.sin(this.camPitch), far = ARM + Math.min(0.8, this.speed * 0.15);
    let room = far;
    if (this.solid) for (let r = 0.6; r <= far; r += 0.25) if (this.solid.inside(tx - sy * cp * r, tz - cy * cp * r, ty - sp * r)) { room = Math.max(0.9, r - 0.35); break; }
    this.camBack += (room - this.camBack) * (1 - Math.exp(-dt * (room < this.camBack ? 25 : 3)));
    const r = this.camBack, ex = tx - sy * cp * r, ez = tz - cy * cp * r;
    const ey = Math.max(ty - sp * r + (CAM_UP - AIM) * 0.4, this.height(ex, ez) + 0.35);
    if (Number.isNaN(this.camX)) { this.camX = ex; this.camY = ey; this.camZ = ez; }
    const k = 1 - Math.exp(-dt * 16);
    this.camX += (ex - this.camX) * k; this.camZ += (ez - this.camZ) * k; this.camY += (ey - this.camY) * (1 - Math.exp(-dt * 10));
    o.x = this.camX; o.y = this.camY; o.z = this.camZ;
    o.yaw = Math.atan2(tx - this.camX, tz - this.camZ) * D;
    o.pitch = Math.atan2(ty - this.camY, Math.hypot(tx - this.camX, tz - this.camZ)) * D;
    o.fov = FOV + Math.min(8, this.speed * 1.5);
    return o;
  }

  /** whether a step to (x, z) runs into a house (at knee height and at the chest) */
  private blocked(x: number, z: number): boolean {
    if (!this.solid) return false;
    const sy = Math.sin(this.yaw) * RADIUS, cy = Math.cos(this.yaw) * RADIUS;
    return this.solid.inside(x + sy, z + cy, this.y + 0.4) || this.solid.inside(x + sy, z + cy, this.y + 1.3);
  }

  /** out of poles, trees, benches and parked cars she has walked into */
  private push(): void {
    const S = this.solid; if (!S) return;
    S.qx = this.x; S.qz = this.z; S.qs = 0; S.qc = 1; S.qhl = RADIUS; S.qhw = RADIUS; S.qlo = this.y + 0.1; S.qhi = this.y + 1.6;
    const n = S.ask();
    for (let i = 0; i < n; i++) { const t = S.touches[i]; this.x += t.nx * t.depth; this.z += t.nz * t.depth; }
  }

  /** the ground's height at (x, z): the first grid round it, else the function beyond (drive.ts) */
  height(x: number, z: number): number {
    this.gx = x; this.gz = z; this.look_();
    return this.gy;
  }
  private look_(): void {
    const x = this.gx, z = this.gz, G_ = this.grids;
    for (let k = 0; k < G_.length; k++) {
      const g = G_[k], a = (x - g.x0) / g.step, b = (z - g.z0) / g.step, i = Math.floor(a), j = Math.floor(b);
      if (i < 0 || j < 0 || i >= g.nx - 1 || j >= g.nz - 1) continue;
      const H = g.h, o = j * g.nx + i, p = H[o], q = H[o + 1], r = H[o + g.nx], s = H[o + g.nx + 1], none = g.none ?? -1;
      if (p === none || q === none || r === none || s === none) continue;
      const u = a - i, w = b - j;
      this.gy = g.base + ((p * (1 - u) + q * u) * (1 - w) + (r * (1 - u) + s * u) * w) * g.scale;
      return;
    }
    this.gy = this.beyond ? this.beyond(x, z) : 0;
  }
}
