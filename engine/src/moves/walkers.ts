/**
 * Part walkers (engine/export/walkers.py): people who walk. Each is one figure: a body that the card bends and a head that rides on its head bone,
 * both worked out on the card from the clips in moves_walkers.bin; script only says which clips, how far into them, and where the figure stands.
 *
 * moves_walkers.json: { bones: [{ name, parent }], head, people: [{ name, hip, offsets }], clips: [{ name, first, frames, loop, metres, seconds, feet }],
 * walks: [{ pts: [x, z, ...] every half metre (scene), y: [world height there] }] }. A clip's `metres` is per cycle and divided by the hips' height, so a
 * figure covers metres * hip * scale per cycle: its speed and the rate of its clip go together and no foot slides.
 *
 * For now: one walker who goes up and down a line on the pavement and turns round at its ends. The crowd, the signals and talking come next.
 * No allocation per frame.
 */
export interface Pose { clip: number[]; at: number[]; share: number[]; lean: number[]; look: number[] }
export interface Put {
  (slot: number, mesh: string, m: ArrayLike<number>, x?: number, tint?: number): void;
  /** the card's own: body and head of `person` placed by m (rows of 3x4, scene) and bent by the pose */
  figure?: (slot: number, person: string, m: ArrayLike<number>, tint: number, pose: Pose) => void;
}
export interface Mover { slots: number; step(time: number, dt: number, eye: [number, number, number], put: Put): void }

interface PersonJ { name: string; hip: number; offsets: number[] }
interface ClipJ { name: string; first: number; frames: number; loop: boolean; metres: number; seconds: number; feet: number[] }
interface WalkJ { pts: number[]; y: number[] }
interface Data { bones: { name: string; parent: number }[]; head: number; people: PersonJ[]; clips: ClipJ[]; walks: WalkJ[] }

const FPS = 30;
/** seconds to turn round at the end of a line */
const TURN = 0.9;

interface Walker { person: PersonJ; name: string; clip: number; walk: WalkJ; len: number; s: number; way: number; speed: number; rate: number; frame: number; scale: number; tint: number;
  turning: number; yaw: number; m: Float64Array; pose: Pose }

export default function start(raw: unknown, _clock: () => number, _files = ""): Mover {
  const data = (raw ?? { bones: [], head: 0, people: [], clips: [], walks: [] }) as Data;
  const walkers: Walker[] = [];
  const walk = data.walks[0], person = data.people[0], clip = data.clips.findIndex((c) => c.loop && c.metres > 0);
  if (walk && person && clip >= 0) {
    const c = data.clips[clip], scale = 1, speed = 1.25, cycle = c.metres * person.hip * scale;   // metres a cycle
    walkers.push({ person, name: person.name, clip, walk, len: (walk.y.length - 1) * 0.5, s: 1, way: 1, speed, rate: speed / cycle * c.seconds, frame: 0, scale, tint: 0xffffffff,
      turning: 0, yaw: 0, m: new Float64Array(12), pose: { clip: [clip, clip, clip], at: [0, 0, 0], share: [1, 0, 0], lean: [0, 0], look: [0, 0] } });
  }
  const bodyName = walkers.map((w) => `${w.name} body`), headName = walkers.map((w) => `${w.name} head`);
  return {
    slots: walkers.length * 2,
    step(_time, dt, _eye, put) {
      for (let i = 0; i < walkers.length; i++) {
        const w = walkers[i], c = data.clips[w.clip], P = w.walk.pts;
        // along the line, and round at its ends (the clip goes on, slower, while the figure turns on the spot)
        if (w.turning > 0) {
          w.turning = Math.max(0, w.turning - dt);
          w.frame = (w.frame + dt * FPS * w.rate * 0.6) % c.frames;
        } else {
          w.s += w.way * w.speed * dt;
          if (w.s > w.len - 1 || w.s < 1) { w.s = Math.min(w.len - 1, Math.max(1, w.s)); w.way = -w.way; w.turning = TURN; }
          w.frame = (w.frame + dt * FPS * w.rate) % c.frames;
        }
        const k = Math.min(P.length / 2 - 2, Math.floor(w.s / 0.5)), t = w.s / 0.5 - k;
        const x = P[k * 2] + (P[k * 2 + 2] - P[k * 2]) * t, z = P[k * 2 + 1] + (P[k * 2 + 3] - P[k * 2 + 1]) * t, y = w.walk.y[k] + (w.walk.y[k + 1] - w.walk.y[k]) * t;
        let fx = (P[k * 2 + 2] - P[k * 2]) * w.way, fz = (P[k * 2 + 3] - P[k * 2 + 1]) * w.way;
        const l = Math.hypot(fx, fz) || 1; fx /= l; fz /= l;
        const want = Math.atan2(fx, fz);
        if (w.turning > 0) { let d = want - w.yaw; d -= Math.round(d / (2 * Math.PI)) * 2 * Math.PI; w.yaw += d * Math.min(1, dt / Math.max(w.turning, dt)); } else w.yaw = want;
        const sy = Math.sin(w.yaw), cy = Math.cos(w.yaw), s = w.scale, m = w.m;
        // model x (their right) -> (cy, 0, -sy), y up, z (where they look) -> (sy, 0, cy)
        m[0] = cy * s; m[1] = 0; m[2] = sy * s; m[3] = x; m[4] = 0; m[5] = s; m[6] = 0; m[7] = y; m[8] = -sy * s; m[9] = 0; m[10] = cy * s; m[11] = z;
        w.pose.at[0] = w.frame;
        if (put.figure) put.figure(i * 2, w.name, m, w.tint, w.pose);
        else { put(i * 2, bodyName[i], m); put(i * 2 + 1, headName[i], m); }      // until the card bends them: standing at rest
      }
    },
  };
}
