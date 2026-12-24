/**
 * Part walkers (engine/export/walkers.py, walkers.mjs): the crowd round the eye. Each person is one figure: a body that the card bends and a head that rides on its head bone,
 * both worked out on the card from the clips in moves_walkers.bin; script only says which clips, how far into them, where the figure stands and in which of the person's colour
 * sets (the tint, figures.ts). What they do is crowd/sim.ts on the lines of moves_walkers.walks.bin (export/walkers_net.mjs): along the kerbs, keeping right, out of each
 * other's way and hers, waiting at the lights of part traffic (the same clock) and at the kerb, at bus stops, at shop windows, talking.
 *
 * moves_walkers.json: { bones, head, tail, people: [{ name, hip, offsets, clips: { walk, stands, talk, rests, jog, ride }, bike, tall, pace, share, kind, sets, height }], clips: [{ name,
 * first, frames, loop, metres, seconds }], bike }. A clip's `metres` is per cycle and divided by the hips' height, so a figure covers metres * hip * scale per cycle.
 * The traffic's cyclists (road.riders) get riders of the crowd's (Riders): each fitted to its bicycle (export/walkers_ride.py BIKE, as `bike` here), its
 * ride clip turning once a turn of the cranks, a helmet (`<name> helmet`, another head) on some.
 *
 * Every frame: who is due steps (ten times a second each), and everybody is drawn between their last two steps, the nearest first (they get the finest bodies while there is
 * room on the card). No allocation per frame. ?crowd=N: at most N people (0: none).
 * Over the whole city (crowd/index.json beside the scene: cells.ts ships walk@i_j/crowd.bin as crowd/<i>_<j>.bin, export/crowd_tile.mjs) the lines come by tile as the eye
 * comes near (Tiles), in place of moves_walkers.walks.bin.
 */
import { road } from "../road.ts";
import { fetchPacked } from "../packed.ts";
import { Net, SIDEWALK, LAWN, type City } from "../crowd/net.ts";
import { Crowd, type Look, type Clip, type World, GAZE, CAR } from "../crowd/sim.ts";

/** figures.ts Pose: `ground` is the ground under the figure for its feet (how it rises to x and to z, its height under the figure's place less that place's, how much the legs follow) */
export interface Pose { clip: number[]; at: number[]; share: number[]; lean: number[]; look: number[]; ground?: number[] }
export interface Put {
  (slot: number, mesh: string, m: ArrayLike<number>, x?: number, tint?: number): void;
  /** the card's own: body and head of `person` placed by m (rows of 3x4, scene) and bent by the pose; `slot` counts figures by themselves (below figures.ts MOST) and
   * stays with the same one from frame to frame */
  figure(slot: number, person: string, m: ArrayLike<number>, tint: number, pose: Pose, /** another head of theirs (a helmet on) */ head?: string): void;
}
export interface Mover { slots: number; step(time: number, dt: number, eye: [number, number, number], put: Put): void }

interface PersonJ { name: string; hip: number; offsets: number[]; clips?: { walk: string; stands: string[]; talk: string[]; rests?: string[]; jog?: string | null; ride?: string | null }; bike?: number; helmet?: boolean; tall?: [number, number]; pace?: number; share?: number; kind?: string[]; sets?: number[]; height?: number }
interface ClipJ { name: string; first: number; frames: number; loop: boolean; metres: number; seconds: number }
/** export/walkers_ride.py bike(): the bicycle the ride clips are for, at size 1 (metres; x right, y up, z forward, the ground under the wheels, z 0 midway
 * between the axles): wheels, the cranks' axle (y, z), crank, pedals, the saddle's top under the sitting bones (y, z), a grip's middle (x, y, z), metres a turn
 * of the cranks; frames of a ride clip (a turn, the right crank straight up in the first, turning forward) and the feet's tilt over it (degrees toes down:
 * toes[0] + toes[1] cos t + toes[2] sin t, t the crank's angle from straight up) */
export interface Bike { wheel_r: number; axles: number[]; bb: number[]; crank: number; pedal_x: number; pedal_top: number; sit: number[]; grip: number[]; metres: number; frames: number; toes: number[] }
export interface Data { bones: { name: string; parent: number }[]; head: number; people: PersonJ[]; clips: ClipJ[]; bike?: Bike }

/** At most so many people (figures.ts MOST less her and the riders). */
const MOST_PEOPLE = 110;
/** Riders on the traffic's bicycles in figures from MOST_PEOPLE on (figures.ts MOST 176 less her, in the last); the share of them in helmets */
const RIDER_SLOTS = 30, HELMETS = 0.85;
/** Metres from the eye within which their feet follow sloping ground (all of it to the first, none beyond the second), and the slope (metres a metre) from which it
 * fades out to none at the second: steps and stairs, which a plane under the feet cannot follow, stay as the clips have them. */
const FEET = [12, 16], STEEP = [0.38, 0.5];
/** the seat's height the clips at rest were made for (export/walkers_life.py SEAT), at the figure's own scale */
const SEAT_Y = 0.45;

/** The people of moves_walkers.json who can be in the crowd, as crowd/sim.ts knows them. */
export function looksOf(data: Data): Look[] {
  const byName = new Map(data.clips.map((c, i) => [c.name, i])), clip = (name: string): Clip | null => {
    const i = byName.get(name); if (i === undefined) return null; const c = data.clips[i];
    return { id: i, frames: c.frames, seconds: c.seconds, still: /phone|talk|listen/.test(name) };
  };
  const looks: Look[] = [];
  for (const p of data.people) {
    if (p.name === "her" || !p.clips || !p.height) continue;
    const walk = clip(p.clips.walk), stands = p.clips.stands.map(clip).filter((c): c is Clip => !!c), talk = p.clips.talk.map(clip).filter((c): c is Clip => !!c);
    if (!walk || !stands.length) continue;
    const w = data.clips[walk.id], stride = w.metres * p.hip, rests = (p.clips.rests ?? []).map(clip).filter((c): c is Clip => !!c), jog = p.clips.jog ? clip(p.clips.jog) : null;
    const j = jog ? data.clips[jog.id] : null, jogStride = j ? j.metres * p.hip : 0;
    looks.push({ name: p.name, share: p.share ?? 1, tall: p.tall ?? [1.6, 1.85], kind: p.kind ?? ["street"], pace: p.pace ?? 1.3, height: p.height, stride, natural: stride / w.seconds,
      walk, stands: talk.length === 2 ? [...stands, ...talk] : stands, talk: talk.length === 2 ? stands.length : 0, sets: Math.floor((p.sets?.length ?? 0) / 12),
      rests: rests.length === 4 ? rests : [], jog, jogStride, jogNatural: j ? jogStride / j.seconds : 0 });
  }
  return looks;
}

/** One of the crowd who rides: its clip, the bicycle's size it was made for (BIKE times it at the figure's own scale), its height as built and the heights it
 * is shown at, how many colour sets, and its head with a helmet on (empty: none). */
export interface RiderLook { name: string; clip: number; frames: number; bike: number; height: number; tall: [number, number]; sets: number; helmet: string }

/** The people of moves_walkers.json who ride. */
export function ridersOf(data: Data): RiderLook[] {
  const out: RiderLook[] = [];
  for (const p of data.people) {
    const ride = p.clips?.ride, i = ride ? data.clips.findIndex((c) => c.name === ride) : -1;
    if (i < 0 || !p.bike || !p.height) continue;
    out.push({ name: p.name, clip: i, frames: data.clips[i].frames, bike: p.bike, height: p.height, tall: p.tall ?? [1.6, 1.85], sets: Math.floor((p.sets?.length ?? 0) / 12), helmet: p.helmet ? `${p.name} helmet` : "" });
  }
  return out;
}

const hash = (a: number, b: number): number => { let h = Math.imul(a ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(b + 0x632be5ab, 0xc2b2ae35); h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d); h ^= h >>> 12; return (h >>> 0) / 4294967296; };

/**
 * road.riders as figures: for each cyclist (by its id, the same from frame to frame) one of the riders whose height on that bicycle is one of theirs
 * (the figure's scale is the bicycle's size over the size the clip was made for), a colour set and a helmet or not; a figure of its own among RIDER_SLOTS,
 * the nearest first. The pedals go round with the way ridden: a turn of the cranks in `metres` times the bicycle's size. No allocation per frame but
 * for a cyclist first seen.
 */
export class Riders {
  /** per cyclist ever seen (forgotten past 4096): look + 256 * set + 65536 * helmet */
  private readonly who = new Map<number, number>();
  /** whose figure each of RIDER_SLOTS is (NaN: nobody's), and the nearest this frame (indices into road.riders) */
  private readonly ids = new Float64Array(RIDER_SLOTS).fill(NaN); private readonly order = new Int32Array(RIDER_SLOTS); private readonly d2 = new Float64Array(64);
  constructor(readonly looks: RiderLook[], private readonly metres: number) {}
  /** a rider for a cyclist on a bicycle of `size`: by its id among those it fits (else the nearest to fitting), a set, a helmet on some */
  private choose(id: number, size: number): number {
    const L = this.looks, off = (k: number) => { const t = (size / L[k].bike) * L[k].height; return t < L[k].tall[0] ? L[k].tall[0] - t : t > L[k].tall[1] ? t - L[k].tall[1] : 0; };
    let fit = 0; for (let k = 0; k < L.length; k++) if (off(k) === 0) fit++;
    let pick = Math.floor(hash(id, 1) * fit), best = 0, gap = 1e9;
    for (let k = 0; k < L.length; k++) { const o = off(k); if (fit ? o === 0 && pick-- === 0 : o < gap) { best = k; gap = o; if (fit) break; } }
    const l = L[best], set = l.sets ? Math.floor(hash(id, 2) * l.sets) : 0, helmet = l.helmet && hash(id, 3) < HELMETS ? 1 : 0;
    return best + 256 * set + 65536 * helmet;
  }
  draw(put: Put, eye: ArrayLike<number>, m: Float64Array, pose: Pose): void {
    const R = road.riders, L = this.looks, n = Math.min(R.n, this.d2.length), d2 = this.d2, order = this.order, ids = this.ids;
    if (!L.length) return;
    // the nearest RIDER_SLOTS of them
    let k = 0;
    for (let i = 0; i < n; i++) {
      const r = R.list[i], d = (r.x - eye[0]) ** 2 + (r.z - eye[2]) ** 2; d2[i] = d;
      if (k === RIDER_SLOTS && d >= d2[order[k - 1]]) continue;
      let j = k < RIDER_SLOTS ? k++ : k - 1;
      while (j > 0 && d2[order[j - 1]] > d) { order[j] = order[j - 1]; j--; }
      order[j] = i;
    }
    // figures of those gone free again
    for (let f = 0; f < RIDER_SLOTS; f++) { if (Number.isNaN(ids[f])) continue; let on = false; for (let i = 0; i < k && !on; i++) on = R.list[order[i]].id === ids[f]; if (!on) ids[f] = NaN; }
    if (this.who.size > 4096) this.who.clear();
    const clip = pose.clip, at = pose.at, share = pose.share, g = (pose.ground ??= [0, 0, 0, 0]);
    pose.lean[0] = pose.lean[1] = pose.look[0] = pose.look[1] = 0; share[0] = 1; share[1] = share[2] = 0; g[0] = g[1] = g[2] = g[3] = 0;
    for (let i = 0; i < k; i++) {
      const r = R.list[order[i]];
      let w = this.who.get(r.id); if (w === undefined) { w = this.choose(r.id, r.size); this.who.set(r.id, w); }
      let slot = -1; for (let f = 0; f < RIDER_SLOTS; f++) if (ids[f] === r.id) { slot = f; break; }
      if (slot < 0) { for (let f = 0; f < RIDER_SLOTS; f++) if (Number.isNaN(ids[f])) { slot = f; ids[f] = r.id; break; } if (slot < 0) continue; }
      const l = L[w & 0xff], s = r.size / l.bike, hl = Math.hypot(r.hx, r.hz) || 1, fx = r.hx / hl, fz = r.hz / hl, c = Math.cos(r.lean), sn = Math.sin(r.lean);
      // model x (their right) -> (fz, 0, -fx) leaning down by `lean`, y up leaning toward it, z (ahead) -> (fx, 0, fz), all of it with its front down by `pitch`; at the bicycle's origin
      const cp = Math.cos(r.pitch), sp = Math.sin(r.pitch);
      m[0] = (c * fz - sn * sp * fx) * s; m[4] = -sn * cp * s; m[8] = -(c * fx + sn * sp * fz) * s; m[1] = (sn * fz + c * sp * fx) * s; m[5] = c * cp * s; m[9] = (c * sp * fz - sn * fx) * s; m[2] = cp * fx * s; m[6] = -sp * s; m[10] = cp * fz * s;
      m[3] = r.x; m[7] = r.y; m[11] = r.z;
      const turn = r.ridden / (this.metres * r.size);
      clip[0] = clip[1] = clip[2] = l.clip; at[0] = (turn - Math.floor(turn)) * l.frames; at[1] = at[2] = 0;
      put.figure(MOST_PEOPLE + slot, l.name, m, (w >> 8) & 0xff, pose, w >> 16 ? l.helmet : undefined);
    }
  }
}

/** What the crowd sees of the world, filled in every frame from the eye, road.ts and the clock. */
export class Seen {
  readonly cars = new Float32Array((road.cars.length / 8 + 1) * CAR);
  readonly w: World = { hour: 12, lights: 0, x: 0, y: 0, z: 0, dx: 0, dz: 1, wide: 0.5, cars: { n: 0, data: this.cars }, other: { on: false, x: 0, z: 0, vx: 0, vz: 0 }, lens: { on: false, x: 0, z: 0 } };
  /** the hour, the lights' clock, the eye and where it looks, the cars near her and the coupe, and her */
  fill(net: Net, time: number, hour: number, eye: ArrayLike<number>): World {
    const w = this.w, cars = this.cars;
    w.hour = hour; w.lights = net.start + time; w.x = eye[0]; w.y = eye[1]; w.z = eye[2]; w.dx = road.view.dx; w.dz = road.view.dz;
    let n = 0;
    for (let i = 0; i < road.count; i++) {
      const o = i * 8, k = n++ * CAR, C = road.cars;
      cars[k] = C[o]; cars[k + 1] = C[o + 1]; cars[k + 2] = C[o + 6]; cars[k + 3] = C[o + 7]; cars[k + 4] = C[o + 2]; cars[k + 5] = C[o + 3]; cars[k + 6] = C[o + 5]; cars[k + 7] = C[o + 4];
    }
    const me = road.me; if (me.on) { const k = n++ * CAR; cars[k] = me.x; cars[k + 1] = me.z; cars[k + 2] = me.vx; cars[k + 3] = me.vz; cars[k + 4] = me.hl; cars[k + 5] = me.hw; cars[k + 6] = me.hx; cars[k + 7] = me.hz; }
    w.cars.n = n;
    const her = road.her; w.other.on = her.on; w.other.x = her.x; w.other.z = her.z; w.other.vx = her.vx; w.other.vz = her.vz;
    w.lens.on = her.on && road.lens.on; w.lens.x = road.lens.x; w.lens.z = road.lens.z;
    return w;
  }
}

/** draw(): the order of the last frame (by slot, `lastN` of them) and a mark per slot */
const mark = new Int32Array(1024); let lastN = 0, stamp = 0;

/** Everybody of the crowd as a figure, the nearest first: `order` is scratch of MOST_PEOPLE slots (kept from frame to frame), `m` and `pose` too. */
export function draw(c: Crowd, eye: ArrayLike<number>, put: Put, order: Int32Array, m: Float64Array, pose: Pose): void {
  const P = c.pool, L = c.live, N = c.count, ex = eye[0], ez = eye[2], T = c.time;
  // the last frame's order with those still out, then whoever is new: nearly in order already, so that sorting it takes little
  const now = ++stamp;
  for (let i = 0; i < N; i++) { const s = L[i], p = P[s], dx = p.x - ex, dz = p.z - ez; p.d2 = dx * dx + dz * dz; mark[s] = now; }
  let n = 0;
  for (let i = 0; i < lastN; i++) { const s = order[i]; if (mark[s] === now) { order[n++] = s; mark[s] = -now; } }
  for (let i = 0; i < N; i++) { const s = L[i]; if (mark[s] === now) order[n++] = s; }
  lastN = N;
  for (let i = 1; i < N; i++) { const s = order[i], d = P[s].d2; let j = i - 1; while (j >= 0 && P[order[j]].d2 > d) { order[j + 1] = order[j]; j--; } order[j + 1] = s; }
  const F = road.folk, FD = F.data, most = FD.length / 4, looks = c.looks, clip = pose.clip, at = pose.at, share = pose.share, lean = pose.lean, look = pose.look, ground = (pose.ground ??= [0, 0, 0, 0]);
  // what is the same for everybody (put.figure only reads them): no third clip; model x (their right) -> (cy, 0, -sy), y up, z (where they look) -> (sy, 0, cy), but on a slope
  at[2] = 0; share[2] = 0; look[1] = 0;
  let folk = 0;
  for (let i = 0; i < N; i++) {
    const p = P[order[i]], l = looks[p.look], r = p.rest, wk = p.jog && l.jog ? l.jog : l.walk, st = r ? l.rests[p.rclip] : l.stands[p.clip];
    if (p.veiled) continue;                                                              // coming, near by in view: not yet (Crowd.begin)
    // whoever stands right before the lens would be cut open by the near plane (0.9 m, main.ts): for that moment they aren't there
    if (road.lens.on && p.d2 < 2.6) { const f = (p.x - ex) * road.view.dx + (p.z - ez) * road.view.dz; if (f > -0.4 && f < 1.3) continue; }
    let k = (T - p.t1) / p.span; k = k < 0 ? 0 : k > 1 ? 1 : k;
    let turn = p.yaw - p.yaw0;
    if (turn > 3.141592654 || turn < -3.141592654) { turn %= 6.283185307; turn = turn > 3.141592654 ? turn - 6.283185307 : turn < -3.141592654 ? turn + 6.283185307 : turn; }
    const x = p.x0 + (p.x - p.x0) * k, y = p.y0 + (p.y - p.y0) * k, z = p.z0 + (p.z - p.z0) * k, yaw = p.yaw0 + turn * k, mix = p.mix0 + (p.mix - p.mix0) * k;
    const walk = p.walk0 + (p.walk - p.walk0) * k, stand = p.stand0 + (p.stand - p.stand0) * k, gaze = p.gaze0 + (p.gaze - p.gaze0) * k, v = p.v;
    const sy = Math.sin(yaw), cy = Math.cos(yaw), s = p.tall / l.height, a = cy * s, b = sy * s;
    m[0] = a; m[1] = 0; m[2] = b; m[3] = x; m[4] = 0; m[5] = s; m[6] = 0; m[7] = y; m[8] = -b; m[9] = 0; m[10] = a; m[11] = z;
    if (r && r.kind !== LAWN) m[7] = y - SEAT_Y * s;                                      // on a seat: the clip's seat on its top
    else if (r && (p.gx || p.gz)) {
      // on a sloping lawn: along the ground, forward and to the right rising as it does
      const fy = p.gx * sy + p.gz * cy, fl = Math.hypot(1, fy), fx = sy / fl, fY = fy / fl, fz = cy / fl;
      let rx = cy, ry = p.gx * cy - p.gz * sy, rz = -sy; const d = rx * fx + ry * fY + rz * fz; rx -= d * fx; ry -= d * fY; rz -= d * fz;
      const rl = Math.hypot(rx, ry, rz); rx /= rl; ry /= rl; rz /= rl;
      const ux = fY * rz - fz * ry, uy = fz * rx - fx * rz, uz = fx * ry - fY * rx;
      m[0] = rx * s; m[1] = ux * s; m[2] = fx * s; m[4] = ry * s; m[5] = uy * s; m[6] = fY * s; m[8] = rz * s; m[9] = uz * s; m[10] = fz * s;
    }
    clip[0] = wk.id; at[0] = walk % wk.frames; share[0] = mix;
    clip[1] = clip[2] = st.id; at[1] = stand % st.frames; share[1] = 1 - mix;
    // a little forward as they walk and more up a slope, into a bend; the head where they look
    const bend = -turn * v * 0.2;
    lean[0] = mix * (0.03 + 0.3 * p.grade); lean[1] = bend < -0.1 ? -0.1 : bend > 0.1 ? 0.1 : bend;
    look[0] = gaze < -GAZE ? -GAZE : gaze > GAZE ? GAZE : gaze;
    // their feet on the slope, near by
    const d = Math.sqrt(p.d2), g = Math.hypot(p.gx, p.gz), near = d <= FEET[0] ? 1 : d >= FEET[1] ? 0 : (FEET[1] - d) / (FEET[1] - FEET[0]);
    ground[0] = p.gx; ground[1] = p.gz; ground[2] = 0; ground[3] = r ? 0 : near * (g <= STEEP[0] ? 1 : g >= STEEP[1] ? 0 : (STEEP[1] - g) / (STEEP[1] - STEEP[0]));
    put.figure(p.slot, l.name, m, p.set, pose);
    // the nearest of them, as drawn, for her and the camera behind her (her.ts)
    if (folk < most) { const o = folk++ * 4; FD[o] = x; FD[o + 1] = z; FD[o + 2] = sy * v; FD[o + 3] = cy * v; }
  }
  F.n = folk;
}

/** Those of the crowd who are on a roadway or step on it now, for the cars (road.feet): as the game's sim.ts onRoad(). */
export function onRoad(c: Crowd): void {
  const n = c.net, P = c.pool, L = c.live, F = road.feet, most = F.list.length;
  let k = 0;
  for (let i = 0; i < c.count && k < most; i++) {
    const p = P[L[i]];
    if (n.kind[p.e] === SIDEWALK || p.does !== 0 || !(p.next === -2 || p.friend)) continue;
    const done = p.dir > 0 ? p.s : n.len[p.e] - p.s, far = n.len[p.e] - (p.dir > 0 ? n.desks[p.e] : n.shops[p.e]) / 10;
    if (done - 1 >= far) continue;
    const f = F.list[k++], hx = Math.sin(p.yaw), hz = Math.cos(p.yaw);
    f.x = p.x; f.z = p.z; f.hx = hx; f.hz = hz; f.v = p.v; f.vx = hx * p.v; f.vz = hz * p.v;
  }
  F.n = k;
}

/** metres from the eye within which a tile's lines must be there (the crowd's reach, FAR, and some), and beyond which they go out of the way */
const LOAD = 175, HIDE = 240, TILE = 256;

/**
 * The crowd's tiles round the eye over the whole city: fetched as the eye comes within LOAD of a tile (`get` gives a tile's file), shown again when it comes back, hidden
 * beyond HIDE (net.ts). Looks again when the eye has gone 8 m.
 */
export class Tiles {
  private readonly asked = new Set<string>(); private lastX = 1e9; private lastZ = 1e9;
  constructor(readonly net: Net, private readonly index: Set<string>, private readonly get: (name: string) => Promise<ArrayBuffer>) {}
  /** how far (x, z) is from tile (i, j) */
  private gap(x: number, z: number, i: number, j: number): number { return Math.hypot(Math.max(0, Math.abs(x - TILE * i) - TILE / 2), Math.max(0, Math.abs(z - TILE * j) - TILE / 2)); }
  follow(x: number, z: number): void {
    if (Math.abs(x - this.lastX) < 8 && Math.abs(z - this.lastZ) < 8) return;
    this.lastX = x; this.lastZ = z;
    const n = this.net;
    for (const [k, on] of n.shown()) { const [i, j] = k.split("_").map(Number), g = this.gap(x, z, i, j); if (on && g > HIDE) n.hide(k); else if (!on && g <= LOAD) n.show(k, true); }
    for (let j = Math.floor((z - LOAD) / TILE + 0.5); j <= Math.floor((z + LOAD) / TILE + 0.5); j++) for (let i = Math.floor((x - LOAD) / TILE + 0.5); i <= Math.floor((x + LOAD) / TILE + 0.5); i++) {
      const k = `${i}_${j}`; if (this.asked.has(k) || !this.index.has(k) || this.gap(x, z, i, j) > LOAD) continue;
      this.asked.add(k);
      void this.get(k).then((b) => { n.add(b, k); if (this.gap(this.lastX, this.lastZ, i, j) > HIDE) n.hide(k); }, (e) => console.warn(`the crowd's tile ${k} didn't come: ${e}`));
    }
  }
  /** whether the tile of (x, z) is there, or has no lines */
  here(x: number, z: number): boolean { const k = `${Math.floor(x / TILE + 0.5)}_${Math.floor(z / TILE + 0.5)}`; return !this.index.has(k) || this.net.shown().some(([t, on]) => t === k && on); }
}

export default function start(raw: unknown, clock: () => number, files = ""): Mover {
  const data = (raw ?? { bones: [], head: 0, people: [], clips: [] }) as Data, looks = looksOf(data);
  const q = typeof location === "undefined" ? null : new URLSearchParams(location.search), most = Math.min(MOST_PEOPLE, Math.max(0, Number(q?.get("crowd") ?? MOST_PEOPLE) || 0));
  let crowd: Crowd | null = null, tiles: Tiles | null = null, first = true, hour = 12, lastHour = -1e9, waiting = true, lastEye = [1e9, 1e9];
  if (looks.length && most > 0 && files) {
    // the whole city by tiles where the scene has them, else the lines of the block
    const base = files.slice(0, files.lastIndexOf("/") + 1);
    void fetch(`${base}crowd/index.json`).then((r) => (r.ok && !(r.headers.get("content-type") ?? "").includes("html") ? (r.json() as Promise<City & { tiles: [number, number, number][] }>) : null)).catch(() => null).then(async (ix) => {
      if (ix?.tiles?.length) {
        const net = Net.city(ix);
        tiles = new Tiles(net, new Set(ix.tiles.map(([i, j]) => `${i}_${j}`)), async (k) => (await fetchPacked(`${base}crowd/${k}.bin`)).arrayBuffer());
        crowd = new Crowd(net, looks, most);
      } else crowd = new Crowd(new Net(await (await fetchPacked(`${files}.walks.bin`)).arrayBuffer()), looks, most); (globalThis as { __crowd?: Crowd }).__crowd = crowd;      // for tools/, which look somebody in the face
    }).catch((e) => console.warn(`the crowd has nowhere to walk: ${e}`));
  }
  const seen = new Seen(), order = new Int32Array(MOST_PEOPLE), m = new Float64Array(12), pose: Pose = { clip: [0, 0, 0], at: [0, 0, 0], share: [1, 0, 0], lean: [0, 0], look: [0, 0], ground: [0, 0, 0, 0] };
  const riders = new Riders(ridersOf(data), data.bike?.metres ?? 5.2);
  return {
    slots: 0,                                                                            // figures have numbers of their own
    step(time, dt, eye, put) {
      riders.draw(put, eye, m, pose);                                                    // on the traffic's bicycles
      const c = crowd; if (!c) return;
      if (Math.abs(time - lastHour) > 1) { hour = clock(); lastHour = time; }
      if (tiles) {
        // after a jump across the city (places.ts) the crowd is made anew round the eye, as at first, once the lines there have come
        if (Math.hypot(eye[0] - lastEye[0], eye[2] - lastEye[1]) > 150) waiting = true;
        lastEye[0] = eye[0]; lastEye[1] = eye[2];
        tiles.follow(eye[0], eye[2]);
        if (waiting) { if (!tiles.here(eye[0], eye[2])) { road.feet.n = 0; road.folk.n = 0; return; } waiting = false; first = true; }
      }
      // at first, and after a jump, the crowd comes over some pictures (Crowd.begin), the last of those near by in view all at once
      const w = seen.fill(c.net, time, hour, eye); if (first) c.begin(); first = false;
      c.step(dt, w);
      onRoad(c);
      draw(c, eye, put, order, m, pose);
    },
  };
}
