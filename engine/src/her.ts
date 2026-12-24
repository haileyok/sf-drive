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
 * She answers at once: where she goes and how fast follow the keys directly (she gathers 10 cm in the first 0.2 s, a walk's speed in about a
 * quarter of a second, and stands within a third of a second when let go of at a walk), and turns towards where she goes, quickly when slow; for a
 * moment after a change of mind she steps a little sideways or backwards while she turns, her head leading. The clips dress what she does and
 * never hold her: setting off at a walk, her_start comes in where its first foot leaves the ground, its frame set by the way she has come (so its
 * planted foot stays where it is however fast it plays), and hands over to the walk where its cycle meets it; let go of at a walk, her_stop or
 * her_stop_r (the one whose planted foot is the walk's) comes in where it meets the walk and plays its last step over what is left of her way,
 * ending as she stands. A change of mind sends either away within 0.1 s. Running or jogging she does without them, and so she does with moves
 * that have none. Her turns on the spot (her_turn_*) are for the crowd, where nobody holds a key.
 *
 * Axes as drive.ts: scene coordinates (world minus 830, 0, 2135), x east, z north, y up, heading clockwise from north (radians).
 *
 *   const her = new Her(ground, solid, moves); her.place(x, z, yaw);
 *   each frame: her.look(dx, dy); her.step(dt, { ahead, side, run, jog }); her.put(put, slot); view = her.camera(dt);
 *   her.near(car.pose, car.layout): close enough to the driver's door for F to get in (main.ts does the change, and place() when she gets out)
 */
import { UNDER, type Ground, type Grid, type Layout, type Shot } from "./drive";
import type { Solid } from "./solid";
import type { Pose, Put } from "./moves/walkers";
import { road } from "./road";

/** ahead, side: -1 .. 1 (W/S, D/A); run: Shift held; jog: a jog kept */
export interface Steps { ahead: number; side: number; run: boolean; jog?: boolean }
interface ClipJ { name: string; first: number; frames: number; loop: boolean; metres: number; seconds: number; root?: number[]; /** per frame: where in the walk's cycle the planted foot is as far ahead (-1: none) */ meets?: number[] }
interface Moves { people: { name: string; hip: number }[]; clips: ClipJ[] }

const TAU = Math.PI * 2, D = 180 / Math.PI, G = 9.81;
/** how fast she goes at most, m/s (the run's own speed is about this; walking and jogging go at their clips' own speeds) */
const RUN = 4.3;
/** m/s per second she gathers speed from standing (less as she nears what she wants), and loses it from a walk and from a run; radians a second
 * she turns, standing and at a run */
const SPEED_UP = 13, SLOW_WALK = 4.2, SLOW_RUN = 7.5, TURN_STILL = 13.0, TURN_RUN = 3.4;
/** the least share of her speed she goes with in a way she does not yet face (backwards, while she turns round) */
const ASIDE = 0.75;
/** below this speed she stands (the stand clip all), above the walk clip's share is full */
const STILL = 0.15, WALKING = 0.9;
/** the camera: how far behind, how high its target on her, its height over her feet, field of view, and how far it looks past her right shoulder */
/** nothing nearer to it than NEAR is drawn, while she is far enough: what is thinner than a house (a parking meter, a pole) doesn't push it aside */
export const NEAR = 0.9;
const ARM = 2.5, AIM = 1.42, CAM_UP = 1.6, FOV = 50, PAST = 0.42;
/** her size round the middle, to keep out of walls and poles */
const RADIUS = 0.25;
/** how near the middle of one of the crowd (road.folk) she comes, and the camera: the camera's arm is shorter while somebody stands where it would be */
const FOLK = 0.5, FOLK_LENS = 0.5;
/** her_start: the frame where its first foot leaves the ground, the one where it hands over to the walk (its right foot down, the left one just
 * off the ground), and where that is in the walk's cycle. her_stop: where it begins against the walk's cycle (its left foot down where the walk's
 * is; her_stop_r with the right one, which the walk puts down at 0.485 of its cycle), the frame where it stands, frames of the walk's cycle */
const START_FIRST = 10, START_HAND = 50, START_MEETS = 0.667, STOP_AT = 0.195, STOP_AT_R = 0.68, STOP_STANDS = 30, WALK_FRAMES = 33;
/** seconds a dressing takes to come in (a stop: its planted foot is seldom quite where the walk's is), to go when it is done, and to go when she
 * changes her mind */
const FADE_IN = 0.1, FADE_STOP = 0.18, FADE_OUT = 0.25, FADE_QUICK = 0.1;
const START = 2, STOP = 3;
/** her feet on sloping ground (slope()): metres each way the slope is taken over, the slope from which it fades to none, and how far the middle may lie off the
 * four points round it from which it does (metres) */
/** how far ahead she feels for ground too steep to walk up, and how steep that is (rise over run) */
const PROBE = 0.35, CLIFF = 1.45;
const FEET = 0.25, STEEP = [0.38, 0.5], STEP = [0.012, 0.03];

export class Her {
  /** where she stands (feet), heading, speed */
  x = 0; y = 0; z = 0; yaw = 0; speed = 0;
  /** how hard a foot came down in the last step (0: none), for the sound */
  foot = 0;
  /** the camera's turn about her (heading, pitch: radians) */
  camYaw = 0; camPitch = -0.06;
  /** how fast she goes east and north (m/s) */
  vx = 0; vz = 0;
  /** how hard she slows when let go of (m/s per second) */
  private brake = SLOW_WALK;
  /** where the figure is in its cycle (0 .. 1) and in the stand clip (frames); how fast she turns (radians a second), her lean, her head's turn */
  private phase = 0; private still = 0; private spin = 0; private leanF = 0; private leanS = 0; private lastSpeed = 0; private lookNow = 0;
  private readonly clips: number[]; private readonly c: ClipJ[]; private readonly hip: number; private readonly cycle: number[]; private readonly natural: number[];
  private readonly m = new Float64Array(12);
  readonly pose: Pose = { clip: [0, 0, 0], at: [0, 0, 0], share: [1, 0, 0], lean: [0, 0], look: [0, 0], ground: [0, 0, 0, 0] };
  readonly shot: Shot = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0, fov: FOV };
  private camX = NaN; private camY = 0; private camZ = 0; private camBack = ARM;
  /** the dressings by number in moves (-1: moves has it not): start; stop, stop with the other foot planted */
  private readonly once: number[];
  /** the dressing on (its clip, -1: none), what it is, its frame, its share, whether it is still wanted (else it goes, in `fade` seconds) */
  private act = -1; private kind = 0; private actAt = 0; private actK = 0; private wanted = false; private fade = FADE_OUT;
  /** the way she has come since it began, the way it has to dress (a stop: what is left of hers), its first frame and the one it dresses up to */
  private dist = 0; private span = 1; private from = 0; private to = 0;
  /** where she was to go as a start began; the way of a stop's own from where it begins to where it stands */
  private aim = 0; private clipSpan = 1;
  /** whether she was asked to go in the step before */
  private going = false;
  private readonly grids: Grid[]; private readonly beyond: ((x: number, z: number) => number) | null;
  private gx = 0; private gz = 0; private gy = 0; /** whether a grid had it, and whether it is a tunnel's floor */ private gin = false; private gl = false;

  constructor(ground: Ground, private readonly solid: Solid | null, moves: Moves, readonly person = "her") {
    if (typeof ground === "function") { this.grids = []; this.beyond = ground; } else { this.grids = ground.grids; this.beyond = ground.beyond ?? null; }
    const find = (n: string) => Math.max(0, moves.clips.findIndex((c) => c.name === n));
    // stand, walk, jog, run
    this.clips = ["her_stand", "her_walk", "her_jog", "her_sprint"].map(find); this.c = moves.clips;
    this.hip = moves.people.find((p) => p.name === person)?.hip ?? 0.95;
    this.cycle = this.clips.map((k) => (this.c[k].metres ?? 0) * this.hip);                          // metres a cycle
    this.natural = this.clips.map((k, i) => (i ? this.cycle[i] / this.c[k].seconds : 0));          // the speed each clip was made for
    const once = (n: string, least: number) => moves.clips.findIndex((c) => c.name === n && Array.isArray(c.root) && c.frames > least);
    this.once = [once("her_start", START_HAND), once("her_stop", STOP_STANDS), once("her_stop_r", STOP_STANDS)];
    if (this.once[1] < 0 || this.once[2] < 0) this.once[1] = this.once[2] = -1;
    const self = this as unknown as Record<string, unknown>;                                          // number fields hold fractions from the start (drive.ts)
    for (const k of Object.keys(self)) if (typeof self[k] === "number") { const v = self[k]; self[k] = 0.5; self[k] = v; }
  }

  /** Stands her at (x, z) facing yaw, the camera behind her; `y`: about how high, where a tunnel runs under the street (none: on top). */
  place(x: number, z: number, yaw: number, y = 1e6): void {
    this.y = y; this.x = x; this.z = z; this.yaw = yaw; this.speed = this.vx = this.vz = 0; this.y = this.height(x, z); this.slope(this.y, 1); this.camYaw = yaw; this.camX = NaN; this.phase = 0; this.spin = 0;
    this.act = -1; this.actK = 0; this.wanted = false; this.going = false;
  }

  /** The mouse: radians to turn the camera about her (right, up). */
  look(dx: number, dy: number): void {
    this.camYaw += dx; this.camPitch = Math.max(-1.2, Math.min(0.6, this.camPitch + dy));
  }

  /** in a tunnel the houses over it don't count */
  private below(): void { if (this.solid) { this.height(this.x, this.z); this.solid.under = this.gl; } }

  step(dt: number, s: Steps): void {
    this.below();
    dt = Math.min(Math.max(dt, 0), 0.1);
    // where she wants to go: the keys turned by the camera's heading
    const len = Math.hypot(s.ahead, s.side), going = len > 0.05, n = this.natural, O = this.once, walking = !s.run && !s.jog;
    const wish = this.camYaw + Math.atan2(s.side, s.ahead);
    let d = wish - this.yaw; d -= Math.round(d / TAU) * TAU;
    const was = this.speed, x0 = this.x, z0 = this.z;
    // standing and asked to go at a walk: she sets off
    if (going && walking && was < STILL && O[0] >= 0 && !(this.act >= 0 && this.kind === START)) { this.dress(O[0], START, START_FIRST, START_HAND, 0); this.aim = wish; }
    // her speed: towards where she is to go, less of it in a way she does not yet face
    const want = going ? (s.run ? n[3] : s.jog ? n[2] : n[1]) * Math.min(1, len) : 0, facing = Math.max(ASIDE, 0.7 + 0.3 * Math.cos(d)), w = want * facing;
    const tx = going ? Math.sin(wish) * w : 0, tz = going ? Math.cos(wish) * w : 0, ex = tx - this.vx, ez = tz - this.vz, e = Math.hypot(ex, ez);
    if (going) this.brake = SLOW_WALK + (SLOW_RUN - SLOW_WALK) * Math.max(0, Math.min(1, (was - n[1]) / (n[3] - n[1])));     // let go of, she slows as hard as her speed then asks
    // (stopping with a stop on, she slows so as to stand where its last step ends)
    const braking = !going && this.act >= 0 && this.wanted && this.kind === STOP, rest = this.span - this.dist;
    const a = (braking ? Math.min(14, (was * was) / (2 * Math.max(rest, 0.004))) : w >= was ? SPEED_UP * (1 - 0.65 * Math.min(1, was / Math.max(w, 0.1))) : this.brake) * dt;
    if (braking && rest < 0.004) { this.vx = this.vz = 0; } else if (e > a) { this.vx += (ex / e) * a; this.vz += (ez / e) * a; } else { this.vx = tx; this.vz = tz; }
    let v = Math.hypot(this.vx, this.vz);
    // she turns towards where she is to go, quickly when slow
    let spin = 0;
    if (going) {
      const most = (TURN_STILL + (TURN_RUN - TURN_STILL) * Math.min(1, v / RUN)) * dt;
      spin = Math.max(-most, Math.min(most, d * Math.min(1, dt * 14)));
      this.yaw += spin;
    }
    this.spin += (spin / Math.max(dt, 1e-4) - this.spin) * Math.min(1, dt * 8);
    // a step, kept out of walls and poles
    this.cliff = false;
    if (!this.move(this.vx * dt, this.vz * dt)) { this.vx *= 0.5; this.vz *= 0.5; }
    this.pressed = this.cliff && going ? this.pressed + dt : Math.max(0, this.pressed - dt * 2);
    this.push();
    const g = this.height(this.x, this.z);
    this.y = Math.abs(g - this.y) > 0.6 ? g : this.y + (g - this.y) * Math.min(1, dt * 14);              // up and down kerbs softly, a jump at once
    this.slope(g, dt);
    v = this.speed = Math.hypot(this.vx, this.vz);
    const came = Math.hypot(this.x - x0, this.z - z0);
    // let go of at a walk: her last step
    if (!going && this.going && O[1] >= 0 && was > 0.5 && was <= n[1] * 1.2) this.stop(v);
    this.going = going;
    // a change of mind sends a dressing away at once: a start when she is let go of, runs or turns away from where she set off to; a stop when she goes again
    let swung = wish - this.aim; swung -= Math.round(swung / TAU) * TAU;
    if (this.act >= 0 && this.wanted && (this.kind === START ? !going || !walking || Math.abs(swung) > 1.0 : going)) { this.wanted = false; this.fade = FADE_QUICK; }
    // the cycle: two neighbouring clips by speed, each at the same point of the cycle
    const P = this.pose;
    let lo = 1, hi = 2, t = 0;
    if (v <= n[2]) { lo = 1; hi = 2; t = Math.max(0, (v - n[1]) / (n[2] - n[1])); } else { lo = 2; hi = 3; t = Math.min(1, (v - n[2]) / (n[3] - n[2])); }
    const stride = this.cycle[lo] * (1 - t) + this.cycle[hi] * t, ph = this.phase;
    this.phase = (this.phase + came / Math.max(stride, 0.1)) % 1;
    // a dressing's frame goes with the way she has come; the walk under a start keeps step with it
    if (this.act >= 0) {
      const c = this.c[this.act], end = c.frames - 1;
      if (this.wanted) {
        this.dist += came;
        const f = this.frameAt(this.act, this.from, this.kind === START ? this.dist : (Math.min(1, this.dist / this.span) * this.clipSpan));
        this.actAt = Math.min(end, Math.max(this.actAt, f));
        if (this.kind === START) {
          this.phase = this.met(this.act, this.actAt, (START_MEETS + (this.actAt - START_HAND) / WALK_FRAMES + 2) % 1);
          if (this.actAt >= this.to) { this.wanted = false; this.fade = FADE_OUT; }
        } else if (v < 0.02) this.actAt = Math.min(end, Math.max(this.actAt, this.to - 1) + dt * 30);   // standing: the clip settles as it was made
        if (this.kind === STOP && this.actAt >= end) { this.wanted = false; this.fade = FADE_OUT; }
      } else if (this.kind === STOP) this.actAt = Math.min(end, this.actAt + dt * 30);
      else { this.dist += came; this.actAt = Math.min(end, Math.max(this.actAt, this.frameAt(this.act, this.from, this.dist))); }      // a start goes on with her way as it goes
      this.actK = this.wanted ? Math.min(1, this.actK + dt / (this.kind === STOP ? FADE_STOP : FADE_IN)) : Math.max(0, this.actK - dt / this.fade);
      if (!this.wanted && this.actK === 0) this.act = -1;
    }
    this.foot = v > STILL * 2 && Math.floor(this.phase * 2) !== Math.floor(ph * 2) ? Math.min(1, 0.12 + v * 0.2) : 0;      // the clips begin where the left heel comes down
    // standing: its own slow clip, below a walk; turning on the spot steps a little
    const turning = Math.min(1, Math.abs(this.spin) / 3);
    // (under a start that is still wanted she stands: it begins as she stands, and its steps are not the walk's)
    const walkShare = this.act >= 0 && this.kind === START && this.wanted ? 0 : Math.max(Math.min(1, (v - STILL) / (WALKING - STILL)), v < STILL ? turning * 0.45 : 0);
    if (v < STILL && turning > 0) this.phase = (this.phase + Math.abs(this.spin) * dt * 0.18) % 1;
    this.still = (this.still + dt * 30) % this.c[this.clips[0]].frames;
    const K = this.act >= 0 ? this.actK : 0;
    P.clip[0] = this.clips[0]; P.at[0] = this.still; P.share[0] = (1 - walkShare) * (1 - K);
    P.clip[1] = this.clips[lo]; P.at[1] = this.phase * this.c[this.clips[lo]].frames; P.share[1] = walkShare * (this.act >= 0 ? 1 : 1 - t) * (1 - K);
    if (this.act >= 0) { P.clip[2] = this.act; P.at[2] = this.actAt; P.share[2] = K; }
    else { P.clip[2] = this.clips[hi]; P.at[2] = this.phase * this.c[this.clips[hi]].frames; P.share[2] = walkShare * t; }
    // leaning: forward as she gathers speed (and a little with it), into a turn as a bicycle does; her head leads a turn, else looks a little where
    // the camera looks (a dressing leans as it was made)
    const acc = (v - this.lastSpeed) / Math.max(dt, 1e-4); this.lastSpeed = v;
    this.leanF += (Math.max(-0.12, Math.min(0.16, acc * 0.02 + v * 0.012)) - this.leanF) * Math.min(1, dt * 6);
    // (turns as wgsl/figure.wgsl makes them: lean[0] about her right (+x), forward; lean[1] about where she looks (+z), her left side down, so a turn
    // to the right (spin > 0) leans her by minus; look[0] about the up, towards her right; look[1] up)
    this.leanS += (Math.max(-0.3, Math.min(0.3, -Math.atan((v * this.spin) / G) * 0.8)) - this.leanS) * Math.min(1, dt * 6);
    P.lean[0] = this.leanF * (1 - K); P.lean[1] = this.leanS * (1 - K);
    let look = this.camYaw - this.yaw; look -= Math.round(look / TAU) * TAU;
    const toward = going && Math.abs(d) > 0.25 ? Math.max(-0.75, Math.min(0.75, d * 0.8)) : Math.abs(look) < 1.9 ? Math.max(-0.7, Math.min(0.7, look * 0.5)) : 0;
    this.lookNow += (toward - this.lookNow) * Math.min(1, dt * 18);
    P.look[0] = this.lookNow; P.look[1] = Math.max(-0.35, Math.min(0.3, this.camPitch * 0.4));
  }

  /** a dressing begins: clip k, what it is, from frame `from` up to frame `to` over `span` metres of her way */
  private dress(k: number, kind: number, from: number, to: number, span: number): void {
    if (this.act !== k || this.actK === 0) this.actK = 0;
    this.act = k; this.kind = kind; this.actAt = from; this.from = from; this.to = to; this.span = span; this.dist = 0; this.wanted = true; this.fade = FADE_OUT;
  }

  /** let go of at speed v: of the two stops, each from where it meets the walk's cycle (its planted foot the walk's), the one whose way from there
   * to where it stands fits best what she may still go (within 0.24 m and 0.36 s); she stands where its last step ends */
  private stop(v: number): void {
    const O = this.once, p = this.phase, most = Math.min(0.24, v * 0.18), least = Math.min(0.12, most), ahead = (k: number, f: number) => { const r = this.c[k].root as number[], i = Math.min(this.c[k].frames - 1, Math.floor(f)); return r[i * 3 + 1] * this.hip; };
    let k = -1, from = 0, best = Infinity, span = 0;
    for (let i = 1; i <= 2; i++) {
      // where its planted foot meets hers, else where it would be had it begun as the walk's foot came down (a little slide as it comes in)
      const met = this.meeting(O[i], p), f = met >= 0 ? met : (((p - (i === 1 ? STOP_AT : STOP_AT_R)) * WALK_FRAMES) % WALK_FRAMES + WALK_FRAMES) % WALK_FRAMES;
      if (f > STOP_STANDS - 2) continue;                                                                  // its last step is behind it
      const left = ahead(O[i], STOP_STANDS) - ahead(O[i], f), off = (left > most ? left - most : left < least ? least - left : 0) + (met >= 0 ? 0 : 0.08);
      if (off < best) { best = off; k = O[i]; from = f; span = left; }
    }
    if (k < 0) return;
    this.dress(k, STOP, from, STOP_STANDS, Math.max(least, Math.min(most, span))); this.clipSpan = Math.max(0.01, span);
  }

  /** where in the walk's cycle clip k's planted foot is at frame f, as far ahead as the walk has it (its `meets`; between planted feet, from the
   * nearest frame that has one, going on as the walk does); `other` where it has none near */
  private met(k: number, f: number, other: number): number {
    const M = this.c[k].meets, i = Math.floor(f), t = f - i;
    if (!M || i + 1 >= M.length) return other;
    if (M[i] >= 0 && M[i + 1] >= 0) { let d = M[i + 1] - M[i]; d -= Math.round(d); return (M[i] + d * t + 1) % 1; }
    for (let r = 0; r <= 5; r++) for (const j of [i - r, i + 1 + r]) if (j >= 0 && j < M.length && M[j] >= 0) return ((M[j] + (f - j) / WALK_FRAMES) % 1 + 1) % 1;
    return other;
  }

  /** the frame of stop k where its planted foot stands as the walk's does at point p of its cycle (its `meets`); -1: none */
  private meeting(k: number, p: number): number {
    const M = this.c[k].meets;
    if (!M) return -1;
    let best = 0.06, f = -1;
    const off = (m: number) => { let d = m - p; d -= Math.round(d); return d; };
    for (let i = 0; i + 1 < M.length && i < STOP_STANDS - 2; i++) {
      if (M[i] < 0) continue;
      const a = off(M[i]), b = M[i + 1] >= 0 ? off(M[i + 1]) : NaN;
      if (a <= 0 && b >= 0 && b - a < 0.1) return i + (b > a ? -a / (b - a) : 0);                         // between two frames
      if (Math.abs(a) < best) { best = Math.abs(a); f = i; }
    }
    return f;
  }

  /** the frame of clip k (going ahead, its root) at which it has gone `dist` metres more than at frame `from` */
  private frameAt(k: number, from: number, dist: number): number {
    const c = this.c[k], r = c.root as number[], last = c.frames - 1, f0 = Math.max(0, Math.min(last, Math.floor(from))), want = r[f0 * 3 + 1] * this.hip + dist;
    let i = f0;
    while (i < last && r[(i + 1) * 3 + 1] * this.hip < want) i++;
    if (i >= last) return last;
    const a = r[i * 3 + 1] * this.hip, b = r[(i + 1) * 3 + 1] * this.hip;
    return Math.max(from, i + (b > a ? Math.min(1, (want - a) / (b - a)) : 0));
  }

  /** a step of (dx, dz), kept out of walls and poles (sliding along them); false if it went nowhere */
  private move(dx: number, dz: number): boolean {
    const nx = this.x + dx, nz = this.z + dz, l = Math.hypot(dx, dz);
    if (l < 1e-9) return true;
    this.ux = dx / l; this.uz = dz / l;
    if (!this.blocked(nx, nz)) { this.x = nx; this.z = nz; }
    else if (!this.blocked(nx, this.z)) this.x = nx;
    else if (!this.blocked(this.x, nz)) this.z = nz;
    else return false;
    return true;
  }
  /** whether a wall of the ground was in her way in this step, and for how many seconds she has pressed on against it */
  private cliff = false; private pressed = 0;
  /** which way the last step went */
  private ux = 0; private uz = 1;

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
    this.below();
    dt = Math.min(Math.max(dt, 0), 0.1);
    const o = this.shot, sy = Math.sin(this.camYaw), cy = Math.cos(this.camYaw), past = this.solid?.inside(this.x + cy * (PAST + 0.2), this.z - sy * (PAST + 0.2), this.y + AIM) ? 0 : PAST, tx = this.x + cy * past, ty = this.y + AIM, tz = this.z - sy * past;
    const cp = Math.cos(this.camPitch), sp = Math.sin(this.camPitch), far = ARM + Math.min(0.8, this.speed * 0.15);
    let room = far;
    if (this.solid) for (let r = 0.6; r <= far; r += 0.25) {
      const ax = tx - sy * cp * r, az = tz - cy * cp * r, ay = ty - sp * r;
      if (this.solid.inside(ax, az, ay) || this.solid.over(ax, az, ay, this.height(ax, az)) === Infinity) { room = Math.max(0.9, r - 0.35); break; }
    }
    // and not in one of the crowd: they keep out of where it is (crowd/sim.ts), but one may walk backwards into them
    const F = road.folk;
    for (let r = 1.0; r <= room; r += 0.2) {
      const ax = tx - sy * cp * r, az = tz - cy * cp * r; let hit = false;
      for (let i = 0; i < F.n && !hit; i++) { const dx = F.data[i * 4] - ax, dz = F.data[i * 4 + 1] - az; hit = dx * dx + dz * dz < FOLK_LENS * FOLK_LENS; }
      if (hit) { room = Math.max(0.9, r - 0.3); break; }
    }
    this.camBack += (room - this.camBack) * (1 - Math.exp(-dt * (room < this.camBack ? 25 : 3)));
    const r = this.camBack, ex = tx - sy * cp * r, ez = tz - cy * cp * r;
    // over parked cars and the traffic's, never through them
    const eg = this.height(ex, ez), e0 = Math.max(ty - sp * r + (CAM_UP - AIM) * 0.4, eg + 0.35), over = this.solid?.over(ex, ez, e0, eg) ?? e0, ey = over < Infinity ? over : e0;
    if (Number.isNaN(this.camX)) { this.camX = ex; this.camY = ey; this.camZ = ez; }
    const k = 1 - Math.exp(-dt * 16);
    this.camX += (ex - this.camX) * k; this.camZ += (ez - this.camZ) * k; this.camY += (ey - this.camY) * (1 - Math.exp(-dt * 10));
    o.x = this.camX; o.y = this.camY; o.z = this.camZ; road.lens.on = true; road.lens.x = this.camX; road.lens.z = this.camZ;
    o.yaw = Math.atan2(tx - this.camX, tz - this.camZ) * D; o.near = Math.max(0.05, Math.min(NEAR, r - 1.5));
    // (raised over a car it still looks up where one wants to look up: most of the rise is its target's too)
    o.pitch = Math.atan2(ty + Math.max(0, Math.min(ey, this.camY) - e0) * 0.7 - this.camY, Math.hypot(tx - this.camX, tz - this.camZ)) * D;
    o.fov = FOV + Math.min(8, this.speed * 1.5);
    return o;
  }

  /**
   * The spot nearest to (x, z) where she can stand: ground there that `may` allows, in no house, nothing in the way, within `most` metres; null if there is none.
   */
  free(x: number, z: number, most = 60, may?: (x: number, z: number) => boolean): [number, number] | null {
    const S = this.solid, ok = (x: number, z: number): boolean => {
      const g = this.height(x, z);
      if (!this.gin || (may && !may(x, z))) return false;
      if (!S) return true;
      if (S.inside(x, z, g + 0.4) || S.inside(x, z, g + 1.3)) return false;
      return S.query(x, z, 0, 1, RADIUS + 0.05, RADIUS + 0.05, g + 0.1, g + 1.6, 1) === 0;
    };
    if (ok(x, z)) return [x, z];
    for (let r = 0.4; r <= most; r += 0.4) for (let k = 0, n = Math.ceil((TAU * r) / 0.6); k < n; k++) {
      const a = (k / n) * TAU, px = x + Math.sin(a) * r, pz = z + Math.cos(a) * r;
      if (ok(px, pz)) return [px, pz];
    }
    return null;
  }

  /** whether a step to (x, z) runs into a house (at knee height and at the chest) */
  private blocked(x: number, z: number): boolean {
    if (!this.solid) return false;
    const sy = this.ux * RADIUS, cy = this.uz * RADIUS;                                                  // ahead of her, the way she goes
    // a bank or a wall of the ground itself (a yard above the street): she doesn't walk up it. Stairs and the steepest streets are half as steep as this
    if (this.height(x + this.ux * PROBE, z + this.uz * PROBE) - this.height(x, z) > PROBE * CLIFF) {
      this.cliff = true;
      // but nobody stays shut in a yard for good: pressing on she climbs what is chest high after half a second, anything after three
      const up = this.height(x + this.ux * 1.1, z + this.uz * 1.1) - this.height(x, z);
      if (this.pressed < (up < 1.35 ? 0.5 : 3)) return true;
    }
    return this.solid.inside(x + sy, z + cy, this.y + 0.4) || this.solid.inside(x + sy, z + cy, this.y + 1.3);
  }

  /** out of poles, trees, benches, parked cars, café tables and chairs, boards, bikes and people she has walked into (the light things too: solid.ts) */
  private push(): void {
    const S = this.solid; if (!S) return;
    S.qx = this.x; S.qz = this.z; S.qs = 0; S.qc = 1; S.qhl = RADIUS; S.qhw = RADIUS; S.qlo = this.y + 0.1; S.qhi = this.y + 1.6; S.qlight = 1;
    const n = S.ask();
    for (let i = 0; i < n; i++) { const t = S.touches[i]; this.x += t.nx * t.depth; this.z += t.nz * t.depth; }
    // the crowd's people: half the way out of each (they step out of her way the rest)
    const F = road.folk;
    for (let i = 0; i < F.n; i++) {
      const dx = this.x - F.data[i * 4], dz = this.z - F.data[i * 4 + 1], d = Math.hypot(dx, dz);
      if (d >= FOLK || d < 1e-4 || (S && S.inside(this.x + (dx / d) * (FOLK - d) * 0.5, this.z + (dz / d) * (FOLK - d) * 0.5, this.y + 0.4))) continue;
      const k = ((FOLK - d) * 0.5) / d; this.x += dx * k; this.z += dz * k;
    }
  }

  /**
   * The ground's slope under her for her feet (pose.ground, wgsl/figure.wgsl legs()): over FEET metres each way; it fades out where it is steeper than STEEP or the
   * four points disagree with the middle by more than STEP (a kerb, stairs: a plane under the feet cannot follow them), softly in time.
   */
  private slope(g: number, dt: number): void {
    const r = FEET, x = this.x, z = this.z, e = this.height(x + r, z), w = this.height(x - r, z), n = this.height(x, z + r), s = this.height(x, z - r);
    const sx = (e - w) / (2 * r), sz = (n - s) / (2 * r), steep = Math.hypot(sx, sz), off = Math.abs((e + w + n + s) / 4 - g), G = this.pose.ground!, k = Math.min(1, dt * 10);
    const on = Math.max(0, Math.min(1, (STEEP[1] - steep) / (STEEP[1] - STEEP[0]), (STEP[1] - off) / (STEP[1] - STEP[0])));
    G[0] += (sx - G[0]) * k; G[1] += (sz - G[1]) * k; G[2] = 0; G[3] += (on - G[3]) * k;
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
      const o = j * g.nx + i, none = g.none ?? -1, u = a - i, w = b - j, L = g.low;
      if (L) {                                                                                          // in a tunnel
        const H = L.h, p = H[o], q = H[o + 1], r = H[o + g.nx], s = H[o + g.nx + 1];
        if (p !== none && q !== none && r !== none && s !== none) { const y = L.base + ((p * (1 - u) + q * u) * (1 - w) + (r * (1 - u) + s * u) * w) * g.scale; if (this.y < y + UNDER) { this.gy = y; this.gin = true; this.gl = true; return; } }
      }
      const H = g.h, p = H[o], q = H[o + 1], r = H[o + g.nx], s = H[o + g.nx + 1];
      if (p === none || q === none || r === none || s === none) continue;
      this.gy = g.base + ((p * (1 - u) + q * u) * (1 - w) + (r * (1 - u) + s * u) * w) * g.scale;
      this.gin = true; this.gl = false; return;
    }
    this.gin = false; this.gl = false; this.gy = this.beyond ? this.beyond(x, z) : 0;
  }
}
