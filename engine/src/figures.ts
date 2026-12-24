/** People whose bodies bend: which clips each of them is in is decided here, the rest is done on the card (wgsl/figure.wgsl). */
import code from "../wgsl/figure.wgsl?raw";
import { pipeline } from "./renderer";
import type { Scene } from "./scene";

/** What a figure is doing: up to three clips at once with their shares (sum 1), the frame each is at, how it leans (forward; sideways, to its left) and looks (right, up), in radians;
 * `ground`: the ground under it, to set its feet on (wgsl/figure.wgsl legs()): how it rises to scene x and to z (metres a metre), its height under the figure's place
 * less that place's, how much the legs follow it (0 .. 1; none: as the clips have them). */
export interface Pose { clip: number[]; at: number[]; share: number[]; lean: number[]; look: number[]; ground?: number[] }
export interface Clip { name: string; first: number; frames: number; loop: boolean; metres?: number; feet?: number[][] }
/** moves_<name>.json of a mover with figures */
export interface People { bones: { name: string; parent: number; /** share of the leaning (below 1) or, from 1 on, 1 + share of the looking */ bend?: number }[]; head: number; /** three bones on which long hair hangs */ tail?: number[]; people: { name: string; hip: number; offsets: number[]; /** colour sets: per set four garments' colours (rgb, sRGB as a corner's colour), multiplying theirs (wgsl/figure.wgsl skin) */ sets?: number[] }[]; clips: Clip[] }
/** A unit on the card: its first corner, triangle and node, how many it has, and the first node of each tier of its tree. */
export interface Body { at: [number, number, number]; n: [number, number, number]; tiers: number[] }

export const MOST: number = 176, BONES: number = 64;
export const /** room for the bent copies: corners, triangles, nodes */ ROOM: [number, number, number] = [520000, 560000, 170000];
const WORDS = 88, /** tiers a body's tree may have: her long hair has thirteen, and with room for twelve no ray ever met it */ ROUNDS = 16;
export class Figures {
  readonly names = new Map<string, number>(); private data = new Float32Array(MOST * WORDS); private u = new Uint32Array(this.data.buffer); private n = 0; private used = [0, 0, 0]; private frame = 1; private how: GPUBuffer; private figs: GPUBuffer; private groups_!: GPUBindGroup[]; private pipes!: GPUComputePipeline[];
  private first = [0, 0, 0]; private clip: Uint32Array; private bones: number; /** thighs and the cloth between the legs for legs() in wgsl/figure.wgsl, by eights of bits */ private legs = 0xffffffff; private head = new Uint32Array(64 * (ROUNDS + 1)); private groups = new Uint32Array(2 + ROUNDS);

  private constructor(private readonly d: GPUDevice, readonly json: People, private readonly back: number, /** number of the first of our own places among the moving meshes */ private readonly mesh: number) {
    json.people.forEach((p, i) => this.names.set(p.name, i)); this.bones = json.bones.length;
    const B = json.bones, at = (n: string) => B.findIndex((b) => b.name === n), leg = (t: number) => t > 0 && B[t + 3]?.parent === t + 2 && B[t + 2].parent === t + 1 && B[t + 1].parent === t;
    const tl = at("thighL"), tr = at("thighR"), sp = at("spare"); if (leg(tl) && leg(tr)) this.legs = tl | (tr << 8) | ((sp < 0 ? 255 : sp) << 16); this.clip = Uint32Array.from(json.clips.flatMap((c) => [c.first, c.frames, c.loop ? 1 : 0]));
    this.how = d.createBuffer({ label: "figures how", size: 256 * (ROUNDS + 1), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); this.figs = d.createBuffer({ label: "figures", size: MOST * WORDS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  }
  /** `back`: what moves, one frame ago; `slots`: how many rigid things stand in it first. Null: the city has no room for bent copies. */
  static async open(d: GPUDevice, s: Scene, json: People, clips: ArrayBuffer, buffers: { back: GPUBuffer; meshes: GPUBuffer; now: GPUBuffer }, slots: number, mesh: number): Promise<Figures | null> {
    const at = s.stream?.reserve(ROOM); if (!at || json.bones.length > BONES) { console.warn("no room for people who move"); return null; } const f = new Figures(d, json, slots, mesh); f.first = at;
    const S = GPUBufferUsage.STORAGE, D = GPUBufferUsage.COPY_DST, buf = (label: string, size: number, usage: number = S) => d.createBuffer({ label, size, usage }), people = new Float32Array(json.people.length * BONES * 2 * 4);
    json.people.forEach((p, i) => { const rest = [[0, p.hip, 0]]; json.bones.forEach((b, k) => { const o = (i * 2 * BONES + k) * 4, q = o + BONES * 4, own = [p.offsets[k * 3], p.offsets[k * 3 + 1], p.offsets[k * 3 + 2]], up = rest[b.parent]; if (k) rest[k] = [up[0] + own[0], up[1] + own[1], up[2] + own[2]]; people.set([...own, Math.max(0, b.parent)], o); people.set([...rest[k], k ? b.bend ?? 0 : p.hip], q); }); const sets = p.sets ?? [], B0 = json.bones.length; const room = BONES - B0; for (let r = 0; r * 3 + 2 < sets.length && r < room * 2; r++) people.set([sets[r * 3], sets[r * 3 + 1], sets[r * 3 + 2], 1], (i * 2 * BONES + B0 + r + (r >= room ? B0 : 0)) * 4); });      // behind the bones, first in the one half, then in the other
    const table = buf("people", people.byteLength, S | D), motion = buf("clips", clips.byteLength & ~3, S | D); d.queue.writeBuffer(table, 0, people); d.queue.writeBuffer(motion, 0, clips, 0, clips.byteLength & ~3);
    // each step has a layout of its own with only what it uses: Apple's cards allow ten lists at a time
    const all: Record<number, GPUBuffer> = { 0: f.how, 1: f.figs, 2: motion, 3: table, 4: buf("bones", MOST * BONES * 48), 5: buf("bones before", MOST * 193 * 16), 6: buffers.back, 7: s.verts, 8: s.tris, 9: s.btris, 10: s.nodes, 11: buf("boxes of bodies", ROOM[2] * 32), 12: buffers.meshes, 13: buffers.now };
    const steps: [string, number[]][] = [["pose", [0, 1, 2, 3, 4, 5, 6]], ["skin", [0, 1, 3, 4, 7]], ["faces", [0, 1, 7, 8, 9]], ["fit", [0, 1, 9, 10, 11]], ["stand", [0, 1, 4, 11, 12, 13]]];
    const made = await Promise.all(steps.map(async ([e, uses]) => {
      const layout = d.createBindGroupLayout({ entries: uses.map((binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: (binding ? (binding < 4 ? "read-only-storage" : "storage") : "uniform") as GPUBufferBindingType, hasDynamicOffset: !binding } })) });
      return { pipe: await pipeline(d, e, code, e, d.createPipelineLayout({ bindGroupLayouts: [layout] })), group: d.createBindGroup({ layout, entries: uses.map((binding) => ({ binding, resource: binding ? { buffer: all[binding] } : { buffer: all[0], size: 32 } })) }) };
    }));
    f.pipes = made.map((m) => m.pipe); f.groups_ = made.map((m) => m.group);
    return f;
  }
  begin() { this.n = 0; this.used[0] = this.used[1] = this.used[2] = 0; this.groups.fill(0); }
  /** Is there still room for a copy of this body? */
  fits(b: Body): boolean { return this.n < MOST && b.tiers.length <= ROUNDS && this.used[0] + b.n[0] <= ROOM[0] && this.used[1] + b.n[1] <= ROOM[1] && this.used[2] + b.n[2] <= ROOM[2]; }
  /** One figure of this frame (`tint`: its colour set, a number below 16; the person's sets beyond theirs leave its colours as they are). `slot`: its number, the same from frame to frame; `places`: of body and head among what moves; `head`: the head's mesh + 1, 0: none. */
  add(slot: number, person: number, m: ArrayLike<number>, tint: number, p: Pose, b: Body, places: number, head: number, /** entry of the figure whose tail this is */ of = -1): number {
    const i = this.n++, o = i * WORDS, { data, u, clip, groups, used, first } = this; for (let k = 0; k < 12; k++) data[o + k] = m[k]; let round = 0;
    for (let k = 0; k < 3; k++) { const c = (p.clip[k] ?? 0) * 3, s = p.share[k] ?? 0; u[o + 12 + k] = clip[c]; u[o + 16 + k] = clip[c + 1]; if (clip[c + 2]) round |= 1 << k; data[o + 20 + k] = p.at[k] ?? 0; data[o + 24 + k] = s; } u[o + 15] = round; u[o + 19] = person; data[o + 28] = p.lean[0]; data[o + 29] = p.lean[1]; data[o + 30] = p.look[0]; data[o + 31] = p.look[1];
    for (let k = 0; k < 3; k++) { u[o + 32 + k] = b.at[k]; u[o + 36 + k] = b.n[k]; u[o + 40 + k] = first[k] + used[k]; used[k] += b.n[k]; } const t = b.tiers, T = t.length; u[o + 35] = tint; u[o + 39] = T; u[o + 43] = this.mesh + i; u[o + 44] = places; u[o + 45] = places + 1; u[o + 46] = head; u[o + 47] = slot;
    const g = p.ground; if (g && g[3] > 0) { const s = Math.hypot(m[0], m[4], m[8]) || 1, ux = m[0] / s, uz = m[8] / s, wx = m[2] / s, wz = m[10] / s; data[o + 84] = g[0] * ux + g[1] * uz; data[o + 85] = g[0] * wx + g[1] * wz; data[o + 86] = g[2] / s; data[o + 87] = Math.min(1, g[3]); } else data[o + 84] = data[o + 85] = data[o + 86] = data[o + 87] = 0;
    const q = this.json.tail; u[o + 50] = of < 0 ? i : of; u[o + 51] = of < 0 || !q ? 0 : 1 + (q[0] | (q[1] << 8) | (q[2] << 16)); u[o + 48] = groups[0]; u[o + 49] = groups[1]; groups[0] += (b.n[0] + 63) >> 6; groups[1] += (b.n[1] + 63) >> 6; for (let k = 0; k < ROUNDS; k++) { u[o + 52 + k] = k < T ? t[k] : 0; u[o + 68 + k] = groups[2 + k]; if (k < T) { const q = T - 1 - k; groups[2 + k] += ((q + 1 < T ? t[q + 1] : b.n[2]) - t[q] + 31) >> 5; } }
    return i;
  }
  /** Bends them all; to be sent before what moves gets its places. */
  draw(e: GPUComputePassEncoder) {
    this.frame++; if (!this.n) return; const { head, groups, d } = this; let rounds = 0; while (rounds < ROUNDS && groups[2 + rounds]) rounds++; for (let k = 0; k < rounds; k++) head.set([this.bones, this.frame, this.n, this.json.head, k, this.first[2], this.back, this.legs], k * 64);
    d.queue.writeBuffer(this.how, 0, head, 0, rounds * 64); d.queue.writeBuffer(this.figs, 0, this.data, 0, this.n * WORDS); const go = (p: number, k: number, n: number) => { e.setPipeline(this.pipes[p]); e.setBindGroup(0, this.groups_[p], [k * 256]); e.dispatchWorkgroups(n); };
    go(0, 0, this.n); go(1, 0, groups[0]); go(2, 0, groups[1]); for (let k = 0; k < rounds; k++) go(3, k, groups[2 + k]); go(4, 0, (this.n + 15) >> 4);
  }
  /** how many bent this frame, with how many triangles, for the reports */ get now(): [number, number] { return [this.n, this.used[1]]; }
}
