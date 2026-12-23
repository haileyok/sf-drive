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
 * At a walk, the one-shots: clips that go somewhere and end, whose `root` says per frame how far the figure has gone (across, ahead, by the hips'
 * height) and turned. Standing, asked to go more than about 45 degrees round, she turns on the spot (her_turn_l90, r90, l180, r180, the turn
 * scaled to what is asked) and, asked to go ahead, sets off (her_start; after a turn as soon as it ends, the turn going over into the start's
 * first frame); let go of at a walk she walks on to where a stop begins (the left foot down a little ahead and the right one coming past, or the
 * other way round) and stops (her_stop, her_stop_r). Turns and start begin, turns and stops end, with her feet where her_stand has them, so that
 * standing comes in and goes without a foot sliding. Each comes in over 0.2 s and goes over 0.3 s; while one leads, she goes and turns as its root
 * says, and the walk's cycle is set to meet it where it ends. Running or jogging she does without them, and so she does with moves that have none.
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
interface ClipJ { name: string; first: number; frames: number; loop: boolean; metres: number; seconds: number; root?: number[] }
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
/** the one-shots: how fast a quarter turn, a turn round and the start are played; the start's first frame (its still moment left out); the least
 * turn (radians) that takes a turn on the spot, and the least that takes a turn round */
const TURN_RATE = 1.6, ROUND_RATE = 1.9, START_RATE = 1.15, START_FROM = 2, TURN_LEAST = 0.8, ROUND_LEAST = 2.35;
/** the start's frame where it hands over to the walk (its right foot down, the left one just off the ground), and where that is in the walk's
 * cycle; where her_stop begins (its left foot down where the walk's is) and her_stop_r (the right one, which the walk puts down at 0.485 of its
 * cycle); her_stop's own speed as it begins (m/s) */
const START_HAND = 50, START_MEETS = 0.667, STOP_AT = 0.195, STOP_AT_R = 0.68, STOP_SPEED = 0.85;
/** seconds a one-shot takes to come in and to go, and the start to go (while her left foot swings through, before it comes down) */
const FADE_IN = 0.2, FADE_OUT = 0.3, START_OUT = 0.2;
const TURN = 1, START = 2, STOP = 3;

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
  /** the one-shots by number in moves (-1: moves has it not): quarter turn left, right, turn round left, right; start; stop, stop the other foot */
  private readonly once: number[];
  /** the one-shot on (its clip, -1: none), what it is, its frame, rate (as begun, and now), how much of its own turn she takes, its share, whether it
   * leads (else it goes) and whether it fades while it leads (its last moments), and seconds before another may begin */
  private act = -1; private kind = 0; private actAt = 0; private actRate = 1; private rateNow = 1; private actScale = 1; private actK = 0;
  private leads = false; private out = false; private calm = 0; private fade = FADE_OUT;
  /** what shows under a fading turn instead of standing: the start (at its first frame) when she is to set off as the turn ends (-1: standing) */
  private then = -1;
  /** its root (across, ahead: metres; turn) as it was at the last step and as it is now */
  private pa = 0; private ph = 0; private pt = 0; private ra = 0; private rh = 0; private rt = 0;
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
    const once = (n: string) => moves.clips.findIndex((c) => c.name === n && Array.isArray(c.root) && c.frames > 1);
    this.once = ["her_turn_l90", "her_turn_r90", "her_turn_l180", "her_turn_r180", "her_start", "her_stop", "her_stop_r"].map(once);
    if (this.once.slice(0, 4).some((k) => k < 0)) this.once[0] = this.once[1] = this.once[2] = this.once[3] = -1;
    if (this.once[5] < 0 || this.once[6] < 0) this.once[5] = this.once[6] = -1;
    const self = this as unknown as Record<string, unknown>;                                          // number fields hold fractions from the start (drive.ts)
    for (const k of Object.keys(self)) if (typeof self[k] === "number") { const v = self[k]; self[k] = 0.5; self[k] = v; }
  }

  /** Stands her at (x, z) facing yaw, the camera behind her. */
  place(x: number, z: number, yaw: number): void {
    this.x = x; this.z = z; this.yaw = yaw; this.speed = 0; this.y = this.height(x, z); this.camYaw = yaw; this.camX = NaN; this.phase = 0; this.spin = 0;
    this.act = -1; this.actK = 0; this.leads = false; this.out = false; this.calm = 0; this.then = -1;
  }

  /** The mouse: radians to turn the camera about her (right, up). */
  look(dx: number, dy: number): void {
    this.camYaw += dx; this.camPitch = Math.max(-1.2, Math.min(0.6, this.camPitch + dy));
  }

  step(dt: number, s: Steps): void {
    dt = Math.min(Math.max(dt, 0), 0.1);
    // where she wants to go: the keys turned by the camera's heading
    const len = Math.hypot(s.ahead, s.side), going = len > 0.05, n = this.natural, O = this.once, walking = !s.run && !s.jog;
    let d = this.camYaw + Math.atan2(s.side, s.ahead) - this.yaw; d -= Math.round(d / TAU) * TAU;
    this.calm = Math.max(0, this.calm - dt);
    // standing and asked to go at a walk: a turn on the spot towards it, or setting off
    if (this.act < 0 && this.calm === 0 && going && walking && this.speed < STILL) {
      const ad = Math.abs(d);
      if (ad >= TURN_LEAST && O[0] >= 0) { const round = ad >= ROUND_LEAST, k = O[(round ? 2 : 0) + (d > 0 ? 1 : 0)]; this.begin(k, TURN, 3, round ? ROUND_RATE : TURN_RATE, d / this.turnOf(k)); }
      else if (ad < TURN_LEAST && O[4] >= 0) this.begin(O[4], START, START_FROM, START_RATE, 0);
    }
    const ledIt = this.act >= 0 && this.leads, spin = ledIt ? this.led(dt, going, d, walking) : this.free(dt, s, going, d);
    this.spin += (spin / Math.max(dt, 1e-4) - this.spin) * Math.min(1, dt * 8);
    this.push();
    const g = this.height(this.x, this.z);
    this.y = Math.abs(g - this.y) > 0.6 ? g : this.y + (g - this.y) * Math.min(1, dt * 14);              // up and down kerbs softly, a jump at once
    // the cycle: two neighbouring clips by speed, each at the same point of the cycle
    const v = this.speed, P = this.pose;
    let lo = 1, hi = 2, t = 0;
    if (v <= n[2]) { lo = 1; hi = 2; t = Math.max(0, (v - n[1]) / (n[2] - n[1])); } else { lo = 2; hi = 3; t = Math.min(1, (v - n[2]) / (n[3] - n[2])); }
    const stride = this.cycle[lo] * (1 - t) + this.cycle[hi] * t, was = this.phase;
    this.phase = (this.phase + (v * dt) / Math.max(stride, 0.1)) % 1;
    this.foot = v > STILL * 2 && Math.floor(this.phase * 2) !== Math.floor(was * 2) ? Math.min(1, 0.12 + v * 0.2) : 0;      // the clips begin where the left heel comes down
    // let go of at a walk: a stop where its foot comes (the left one down ahead and the right passing it, or the other way round)
    if (this.act < 0 && this.calm === 0 && !going && O[5] >= 0 && v > 0.5 && v <= n[1] * 1.15) {
      const k = crossed(was, this.phase, STOP_AT) ? O[5] : crossed(was, this.phase, STOP_AT_R) ? O[6] : -1;
      if (k >= 0) this.begin(k, STOP, 0, Math.max(0.8, Math.min(1.6, v / STOP_SPEED)), 0);
    }
    // standing: its own slow clip, below a walk; turning on the spot steps a little (when there are no turns to take)
    const turning = O[0] < 0 ? Math.min(1, Math.abs(this.spin) / 3) : 0;
    // (under a turn, and under a stop's last moments, she stands)
    const walkShare = this.act >= 0 && (this.kind === TURN || this.out) ? 0 : Math.max(Math.min(1, (v - STILL) / (WALKING - STILL)), v < STILL ? turning * 0.45 : 0);
    if (v < STILL && turning > 0) this.phase = (this.phase + Math.abs(this.spin) * dt * 0.18) % 1;
    this.still = (this.still + dt * 30) % this.c[this.clips[0]].frames;
    // a one-shot comes in while it leads and goes when it has handed over; its clip goes on as it goes
    if (this.act >= 0) {
      if (!this.leads && !ledIt) this.actAt = Math.min(this.c[this.act].frames - 1, this.actAt + dt * 30 * this.rateNow);   // (led() moved it on already)
      this.actK = this.leads && !this.out ? Math.min(1, this.actK + dt / FADE_IN) : Math.max(0, this.actK - dt / this.fade);
      if (!this.leads && this.actK === 0) this.act = -1;
    }
    const K = this.act >= 0 ? this.actK : 0, then = this.act >= 0 && this.then >= 0;
    P.clip[0] = then ? this.then : this.clips[0]; P.at[0] = then ? START_FROM : this.still; P.share[0] = (then ? 1 : 1 - walkShare) * (1 - K);
    P.clip[1] = this.clips[lo]; P.at[1] = this.phase * this.c[this.clips[lo]].frames; P.share[1] = then ? 0 : walkShare * (this.act >= 0 ? 1 : 1 - t) * (1 - K);
    if (this.act >= 0) { P.clip[2] = this.act; P.at[2] = this.actAt; P.share[2] = K; }
    else { P.clip[2] = this.clips[hi]; P.at[2] = this.phase * this.c[this.clips[hi]].frames; P.share[2] = walkShare * t; }
    // leaning: forward as she gathers speed (and a little with it), into a turn as a bicycle does; looking a little where the camera looks
    // (a one-shot leans as it was made)
    const acc = (v - this.lastSpeed) / Math.max(dt, 1e-4); this.lastSpeed = v;
    this.leanF += (Math.max(-0.12, Math.min(0.16, acc * 0.025 + v * 0.012)) - this.leanF) * Math.min(1, dt * 6);
    // (turns as wgsl/figure.wgsl makes them: lean[0] about her right (+x), forward; lean[1] about where she looks (+z), her left side down, so a turn
    // to the right (spin > 0) leans her by minus; look[0] about the up, towards her right; look[1] up)
    this.leanS += (Math.max(-0.3, Math.min(0.3, -Math.atan((v * this.spin) / G) * 0.8)) - this.leanS) * Math.min(1, dt * 6);
    P.lean[0] = this.leanF * (1 - K); P.lean[1] = this.leanS * (1 - K);
    let look = this.camYaw - this.yaw; look -= Math.round(look / TAU) * TAU;
    P.look[0] = Math.abs(look) < 1.9 ? Math.max(-0.7, Math.min(0.7, look * 0.5)) : 0; P.look[1] = Math.max(-0.35, Math.min(0.3, this.camPitch * 0.4));
  }

  /** She goes as the keys say: gathers speed, turns towards where she is to go. Let go of at a walk (or slowed to one), she walks on until a
   * stop can begin. Returns the radians she turned. */
  private free(dt: number, s: Steps, going: boolean, d: number): number {
    const n = this.natural, stopping = !going && this.once[5] >= 0 && this.speed > 0.5;
    const want = going ? (s.run ? n[3] : s.jog ? n[2] : n[1]) : stopping ? Math.min(this.speed, n[1]) : 0;
    const a = (want > this.speed ? SPEED_UP * (s.run ? 1.3 : 1) : SLOW_DOWN) * dt;
    this.speed += Math.max(-a, Math.min(a, want - this.speed));
    let spin = 0;
    if (going) {
      const most = (TURN_STILL + (TURN_RUN - TURN_STILL) * Math.min(1, this.speed / RUN)) * dt * (this.calm > 0 ? 0.4 : 1);   // the rest of a turn on the spot gently
      spin = Math.max(-most, Math.min(most, d * Math.min(1, dt * 10)));
      this.yaw += spin;
      if (Math.abs(d) > 2.2 && this.speed > n[1]) this.speed -= SLOW_DOWN * 0.5 * dt;                   // a sharp turn round takes speed off
    }
    // a step, kept out of walls and poles
    if (!this.move(Math.sin(this.yaw) * this.speed * dt, Math.cos(this.yaw) * this.speed * dt)) this.speed *= 0.5;
    return spin;
  }

  /** A one-shot leads: she goes and turns as its root says (a turn by its share of what was asked; setting off she turns a little towards where
   * she is to go). A turn or a stop fades in its last moments and hands over at its end (a turn, if she is to go on at a walk, into the start,
   * which has been coming in under it at its first frame); a stop hands over early when she goes again; a start hands over at its frame
   * START_HAND, the walk's cycle set to meet it there, or when let go of early. */
  private led(dt: number, going: boolean, d: number, walking: boolean): number {
    const k = this.act, c = this.c[k], end = c.frames - 1, kind = this.kind;
    const rate = kind === STOP ? 1 + (this.actRate - 1) * Math.max(0, 1 - this.actAt / 15) : this.actRate;     // a stop eases to its own pace in half a second
    this.rateNow = rate;
    this.actAt = Math.min(end, this.actAt + dt * 30 * rate);
    this.rootAt(k, this.actAt);
    const da = this.ra - this.pa, dh = this.rh - this.ph, turned = this.rt - this.pt;
    this.pa = this.ra; this.ph = this.rh; this.pt = this.rt;
    let spin = 0;
    if (kind === TURN) spin = turned * this.actScale;
    else if (kind === START && going) { const most = TURN_STILL * 0.3 * dt; spin = Math.max(-most, Math.min(most, d * Math.min(1, dt * 10))); }
    this.yaw += spin;
    // the root's step, from the clip's ground to hers: the clip's heading now onto hers
    const ang = this.yaw - this.rt * (kind === TURN ? this.actScale : 1), sa = Math.sin(ang), ca = Math.cos(ang), dx = ca * da + sa * dh, dz = -sa * da + ca * dh;
    this.move(dx, dz);
    this.speed += (Math.hypot(dx, dz) / Math.max(dt, 1e-4) - this.speed) * Math.min(1, dt * 10);
    const left = (end - this.actAt) / (30 * rate);                                                        // seconds of it left
    if (kind === START) {
      if (this.actAt >= Math.min(START_HAND, end)) { this.speed = Math.max(this.speed, WALKING); this.leave(START_MEETS, 0, START_OUT); }
      else if (!going && this.actAt < 0.45 * end) this.leave(0, 0.4);
      return spin;
    }
    if (kind === STOP && going && this.actAt < 0.6 * end) this.leave((k === this.once[5] ? STOP_AT : STOP_AT_R) + this.actAt / this.c[this.clips[1]].frames, 0.4);
    else if (this.actAt >= end) {                                                                          // where it ends she stands, or sets off
      this.speed = 0;
      if (this.then >= 0) { this.begin(this.then, START, START_FROM, START_RATE, 0); this.actK = 1; } else this.leave(0, 0);
    } else if (left <= FADE_OUT + dt && !this.out) { this.out = true; this.then = kind === TURN && going && walking && this.once[4] >= 0 ? this.once[4] : -1; }
    return spin;
  }

  /** a one-shot begins: clip k, what it is, from frame `at`, played at `rate`, taking `scale` of its turn */
  private begin(k: number, kind: number, at: number, rate: number, scale: number): void {
    this.act = k; this.kind = kind; this.actAt = at; this.actRate = this.rateNow = rate; this.actScale = scale; this.leads = true; this.out = false; this.then = -1;
    this.rootAt(k, at); this.pa = this.ra; this.ph = this.rh; this.pt = this.rt;
  }

  /** the one-shot hands over (and goes in `fade` seconds): the walk's cycle at `phase`, no other one-shot for `calm` seconds */
  private leave(phase: number, calm: number, fade = FADE_OUT): void {
    this.leads = false; this.phase = phase % 1; this.calm = calm; this.spin = 0; this.then = -1; this.fade = fade;
  }

  /** the turn a one-shot ends with (radians, to her right) */
  private turnOf(k: number): number {
    const c = this.c[k]; return (c.root as number[])[(c.frames - 1) * 3 + 2] || 1e-3;
  }

  /** clip k's root at frame `at` (with fraction) into ra, rh (metres across and ahead) and rt (radians turned) */
  private rootAt(k: number, at: number): void {
    const c = this.c[k], r = c.root as number[], last = c.frames - 1, a = Math.max(0, Math.min(last, at)), i = Math.min(last - 1, Math.floor(a)), f = a - i, o = i * 3;
    this.ra = (r[o] + (r[o + 3] - r[o]) * f) * this.hip; this.rh = (r[o + 1] + (r[o + 4] - r[o + 1]) * f) * this.hip; this.rt = r[o + 2] + (r[o + 5] - r[o + 2]) * f;
  }

  /** a step of (dx, dz), kept out of walls and poles (sliding along them); false if it went nowhere */
  private move(dx: number, dz: number): boolean {
    const nx = this.x + dx, nz = this.z + dz;
    if (!this.blocked(nx, nz)) { this.x = nx; this.z = nz; }
    else if (!this.blocked(nx, this.z)) this.x = nx;
    else if (!this.blocked(this.x, nz)) this.z = nz;
    else return false;
    return true;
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

  /** out of poles, trees, benches, parked cars, café tables and chairs, boards, bikes and people she has walked into (the light things too: solid.ts) */
  private push(): void {
    const S = this.solid; if (!S) return;
    S.qx = this.x; S.qz = this.z; S.qs = 0; S.qc = 1; S.qhl = RADIUS; S.qhw = RADIUS; S.qlo = this.y + 0.1; S.qhi = this.y + 1.6; S.qlight = 1;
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

/** whether a cycle's phase went past `at` (0 .. 1, round) going from `a` to `b` */
function crossed(a: number, b: number, at: number): boolean {
  at %= 1;
  return b >= a ? a < at && at <= b : at > a || at <= b;
}
