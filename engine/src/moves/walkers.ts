/**
 * Part walkers (engine/export/walkers.py, walkers.mjs): the crowd round the eye. Each person is one figure: a body that the card bends and a head that rides on its head bone,
 * both worked out on the card from the clips in moves_walkers.bin; script only says which clips, how far into them, where the figure stands and in which of the person's colour
 * sets (the tint, figures.ts). What they do is crowd/sim.ts on the lines of moves_walkers.walks.bin (export/walkers_net.mjs): along the kerbs, keeping right, out of each
 * other's way and hers, waiting at the lights of part traffic (the same clock) and at the kerb, at bus stops, at shop windows, talking.
 *
 * moves_walkers.json: { bones, head, tail, people: [{ name, hip, offsets, clips: { walk, stands, talk }, tall, pace, share, kind, sets, height }], clips: [{ name, first, frames,
 * loop, metres, seconds }] }. A clip's `metres` is per cycle and divided by the hips' height, so a figure covers metres * hip * scale per cycle.
 *
 * Every frame: who is due steps (ten times a second each), and everybody is drawn between their last two steps, the nearest first (they get the finest bodies while there is
 * room on the card). No allocation per frame. ?crowd=N: at most N people (0: none).
 */
import { road } from "../road.ts";
import { fetchPacked } from "../packed.ts";
import { Net, SIDEWALK } from "../crowd/net.ts";
import { Crowd, type Look, type Clip, type World, GAZE, CAR } from "../crowd/sim.ts";

export interface Pose { clip: number[]; at: number[]; share: number[]; lean: number[]; look: number[] }
export interface Put {
  (slot: number, mesh: string, m: ArrayLike<number>, x?: number, tint?: number): void;
  /** the card's own: body and head of `person` placed by m (rows of 3x4, scene) and bent by the pose; `slot` counts figures by themselves (below figures.ts MOST) and
   * stays with the same one from frame to frame */
  figure(slot: number, person: string, m: ArrayLike<number>, tint: number, pose: Pose): void;
}
export interface Mover { slots: number; step(time: number, dt: number, eye: [number, number, number], put: Put): void }

interface PersonJ { name: string; hip: number; offsets: number[]; clips?: { walk: string; stands: string[]; talk: string[] }; tall?: [number, number]; pace?: number; share?: number; kind?: string[]; sets?: number[]; height?: number }
interface ClipJ { name: string; first: number; frames: number; loop: boolean; metres: number; seconds: number }
export interface Data { bones: { name: string; parent: number }[]; head: number; people: PersonJ[]; clips: ClipJ[] }

/** At most so many people (figures.ts MOST less her). */
const MOST_PEOPLE = 140;
const near = (a: number) => { a %= 6.283185307; return a > Math.PI ? a - 6.283185307 : a < -Math.PI ? a + 6.283185307 : a; };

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
    const w = data.clips[walk.id], stride = w.metres * p.hip;
    looks.push({ name: p.name, share: p.share ?? 1, tall: p.tall ?? [1.6, 1.85], kind: p.kind ?? ["street"], pace: p.pace ?? 1.3, height: p.height, stride, natural: stride / w.seconds,
      walk, stands: talk.length === 2 ? [...stands, ...talk] : stands, talk: talk.length === 2 ? stands.length : 0, sets: Math.floor((p.sets?.length ?? 0) / 12) });
  }
  return looks;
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

/** Everybody of the crowd as a figure, the nearest first: `order` is scratch of MOST_PEOPLE slots, `m` and `pose` too. */
export function draw(c: Crowd, eye: ArrayLike<number>, put: Put, order: Int32Array, m: Float64Array, pose: Pose): void {
  const P = c.pool, L = c.live, N = c.count;
  for (let i = 0; i < N; i++) { const p = P[L[i]]; p.d2 = (p.x - eye[0]) ** 2 + (p.z - eye[2]) ** 2; order[i] = L[i]; }
  for (let i = 1; i < N; i++) { const s = order[i], d = P[s].d2; let j = i - 1; while (j >= 0 && P[order[j]].d2 > d) { order[j + 1] = order[j]; j--; } order[j + 1] = s; }
  const F = road.folk, most = F.data.length / 4; F.n = 0;
  for (let i = 0; i < N; i++) {
    const p = P[order[i]], l = c.looks[p.look], k = c.k(p);
    const x = p.x0 + (p.x - p.x0) * k, y = p.y0 + (p.y - p.y0) * k, z = p.z0 + (p.z - p.z0) * k, turn = near(p.yaw - p.yaw0), yaw = p.yaw0 + turn * k, mix = p.mix0 + (p.mix - p.mix0) * k;
    const walk = p.walk0 + (p.walk - p.walk0) * k, stand = p.stand0 + (p.stand - p.stand0) * k, gaze = p.gaze0 + (p.gaze - p.gaze0) * k, st = l.stands[p.clip];
    const sy = Math.sin(yaw), cy = Math.cos(yaw), s = p.tall / l.height;
    // model x (their right) -> (cy, 0, -sy), y up, z (where they look) -> (sy, 0, cy)
    m[0] = cy * s; m[1] = 0; m[2] = sy * s; m[3] = x; m[4] = 0; m[5] = s; m[6] = 0; m[7] = y; m[8] = -sy * s; m[9] = 0; m[10] = cy * s; m[11] = z;
    pose.clip[0] = l.walk.id; pose.at[0] = walk % l.walk.frames; pose.share[0] = mix;
    pose.clip[1] = st.id; pose.at[1] = stand % st.frames; pose.share[1] = 1 - mix;
    pose.clip[2] = st.id; pose.at[2] = 0; pose.share[2] = 0;
    // a little forward as they walk and more up a slope, into a bend; the head where they look
    pose.lean[0] = mix * (0.03 + 0.3 * p.grade); pose.lean[1] = Math.max(-0.1, Math.min(0.1, (-turn / 0.1) * p.v * 0.02));
    pose.look[0] = Math.max(-GAZE, Math.min(GAZE, gaze)); pose.look[1] = 0;
    put.figure(p.slot, l.name, m, p.set, pose);
    // the nearest of them, as drawn, for her and the camera behind her (her.ts)
    if (F.n < most) { const o = F.n++ * 4; F.data[o] = x; F.data[o + 1] = z; F.data[o + 2] = Math.sin(p.yaw) * p.v; F.data[o + 3] = Math.cos(p.yaw) * p.v; }
  }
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

export default function start(raw: unknown, clock: () => number, files = ""): Mover {
  const data = (raw ?? { bones: [], head: 0, people: [], clips: [] }) as Data, looks = looksOf(data);
  const q = typeof location === "undefined" ? null : new URLSearchParams(location.search), most = Math.min(MOST_PEOPLE, Math.max(0, Number(q?.get("crowd") ?? MOST_PEOPLE) || 0));
  let crowd: Crowd | null = null, first = true, hour = 12, lastHour = -1e9;
  if (looks.length && most > 0 && files) void fetchPacked(`${files}.walks.bin`).then((r) => r.arrayBuffer()).then((b) => { crowd = new Crowd(new Net(b), looks, most); }, (e) => console.warn(`the crowd has nowhere to walk: ${e}`));
  const seen = new Seen(), order = new Int32Array(MOST_PEOPLE), m = new Float64Array(12), pose: Pose = { clip: [0, 0, 0], at: [0, 0, 0], share: [1, 0, 0], lean: [0, 0], look: [0, 0] };
  return {
    slots: 0,                                                                            // figures have numbers of their own
    step(time, dt, eye, put) {
      const c = crowd; if (!c) return;
      if (Math.abs(time - lastHour) > 1) { hour = clock(); lastHour = time; }
      c.step(dt, seen.fill(c.net, time, hour, eye), first); first = false;
      onRoad(c);
      draw(c, eye, put, order, m, pose);
    },
  };
}
