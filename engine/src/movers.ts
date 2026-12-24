/** Things that move: asks the programs in src/moves for this frame's places and has the card put them there (wgsl/place.wgsl). */
import placeCode from "../wgsl/place.wgsl?raw";
import { fetchPacked } from "./packed";
import { pipeline, type Renderer } from "./renderer";
import { MOST_LIGHTS, MOVING_LIGHTS } from "./scene";
import { BACKS } from "./most";
import { BONES, Figures, MOST, type Body, type People, type Pose } from "./figures";

export interface Put { (slot: number, mesh: string, m: ArrayLike<number>, x?: number, tint?: number): void; /** somebody whose body bends; `slot` counts figures by themselves, below figures.ts MOST */ figure(slot: number, person: string, m: ArrayLike<number>, tint: number, pose: Pose, /** another head of theirs (a mesh's name; a helmet on) */ head?: string): void }
export interface Mover { slots: number; step(time: number, dt: number, eye: [number, number, number], put: Put): void; lights?(add: (l: { pos: number[]; dir: number[]; lumens: number; color: number[]; angle: [number, number]; /** nearer than so many metres the light lies evenly over the cone */ near?: number }) => void): void }
/** data: moves_<name>.json; files: where further files of it lie, that name without ".json" */
type Start = (data: unknown, clock: () => number, files: string) => Mover;
const programs = import.meta.glob("./moves/*.ts", { import: "default" }) as Record<string, () => Promise<Start>>;

export const SLOTS = 1024, LEVELS = 3;
/** the last places are for people: body and head of each, then the tails */ const TAILS = 8, FIGURES = SLOTS - MOST * 2 - TAILS;
/** From how many metres on the coarser levels do for what moves. */
const FROM = [16, 40];
export class Movers {
  /** the way back for the picture's memory */ back!: GPUBuffer; any = false;
  private list: { m: Mover; first: number; meshes: Map<string, number> }[] = []; private data = new Float32Array(SLOTS * 16); private u = new Uint32Array(this.data.buffer); private meshes = new Map<string, number>(); private now!: GPUBuffer; private group!: GPUBindGroup; private put!: GPUComputePipeline; private tree!: GPUComputePipeline; private time = 0;
  constructor(private readonly r: Renderer) {}

  async start(base: string, clock: () => number) {
    const r = this.r, d = r.device, s = r.scene, json = s.json, S = GPUBufferUsage.STORAGE, D = GPUBufferUsage.COPY_DST;
    if (BACKS !== (SLOTS + MOST * BONES) * 48) throw new Error("most.ts and wgsl/live.wgsl don't know how many things can move");
    this.back = d.createBuffer({ label: "back", size: BACKS, usage: S | GPUBufferUsage.COPY_SRC }); if (!json.movers?.length || new URLSearchParams(location.search).has("nomove")) return;
    const goes = json.moving ?? [], at = new Uint32Array((goes.length * LEVELS + MOST) * 12), f = new Float32Array(at.buffer); this.ready = new Uint8Array(Math.max(1, goes.length) * LEVELS);
    const set = (i: number, l: number, node: number, tri: number, box: number[], count = 0) => { const o = (i * LEVELS + l) * 12; at[o] = node; at[o + 1] = tri; at[o + 2] = count; f.set(box.slice(0, 3), o + 4); f.set(box.slice(3, 6), o + 8); this.ready[i * LEVELS + l] = 1; };
    goes.forEach((g, i) => { this.meshes.set(g.name, i); if (!s.stream) set(i, 0, g.node, g.tri, g.box); });
    let first = 0;
    const datas = json.movers.map((name) => fetchPacked(`${base}/moves_${name}.json`).then((f) => f.json()).catch(() => null));   // all at once
    for (const [k, name] of json.movers.entries()) {
      const p = programs[`./moves/${name}.ts`]; if (!p) { console.warn(`nothing moves "${name}": src/moves/${name}.ts is missing`); continue; }
      const m = (await p())(await datas[k], clock, `${base}/moves_${name}`); if (first + m.slots > FIGURES) { console.warn(`no room for "${name}": ${m.slots} places`); continue; }
      const mine = new Map<string, number>(); for (const [k, n] of this.meshes) if (k.startsWith(`${name}/`)) mine.set(k.slice(name.length + 1), n); this.list.push({ m, first, meshes: mine }); first += m.slots;
    }
    if (!this.list.length) return; this.any = true;
    const buf = (label: string, size: number, usage: number) => d.createBuffer({ label, size, usage }), how = buf("how", 32, GPUBufferUsage.UNIFORM | D), meshes = buf("moving meshes", at.byteLength, S | D); this.now = buf("places", SLOTS * 64, S | D);
    d.queue.writeBuffer(meshes, 0, at); if (s.stream) s.stream.watch((name, l, node, tri, box, body, count) => { const i = this.meshes.get(name); if (i === undefined || l >= LEVELS) return; if (body) this.bodies[i * LEVELS + l] = body; set(i, l, node, tri, box, count); d.queue.writeBuffer(meshes, (i * LEVELS + l) * 48, at, (i * LEVELS + l) * 12, 12); });
    d.queue.writeBuffer(how, 0, new Uint32Array([SLOTS, s.at.inst + json.instances * 8, s.moves, json.instances, s.top, s.at.tlas, 0, 0])); r.begin = [s.top, json.instances, 0, MOST_LIGHTS - MOVING_LIGHTS];
    const code = placeCode, C = GPUShaderStage.COMPUTE, type = (t: GPUBufferBindingType, binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: C, buffer: { type: t } });
    const layout = d.createBindGroupLayout({ entries: [type("uniform", 0), type("read-only-storage", 1), type("storage", 2), type("read-only-storage", 3), type("storage", 4), type("storage", 5), type("storage", 6), type("storage", 7)] }), pl = d.createPipelineLayout({ bindGroupLayouts: [layout] });
    [this.put, this.tree] = await Promise.all(["put", "tree"].map((e) => pipeline(d, e, code, e, pl)));
    const found = (await Promise.all(datas)) as (People | null)[], folk = found.findIndex((x) => !!x?.people?.length); if (folk >= 0) { this.folk = found[folk]; this.arriving = (async () => { const clips = await fetchPacked(`${base}/moves_${json.movers![folk]}.bin`).then((f) => f.arrayBuffer()).catch(() => null); if (clips) this.figures = await Figures.open(d, s, found[folk]!, clips, { back: this.back, meshes, now: this.now }, SLOTS, goes.length * LEVELS).catch((e: Error) => { console.error("nobody walks here:", e.message); this.trouble = e.message; return null; }); })(); }      // a city without people is better than none
    this.group = d.createBindGroup({ layout, entries: [how, this.now, buf("places before", SLOTS * 64, S), meshes, s.words, this.back, buf("boxes", (SLOTS * 2 + SLOTS * 4) * 16, S), s.nodes].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  }
  private ready!: Uint8Array; private bodies: Body[] = []; figures: Figures | null = null; /** who walks here, known before they can: their clips come after the first picture */ folk: People | null = null; arriving: Promise<void> | null = null; /** why there are no people, for the reports */ trouble = ""; private kin = new Map<string, [number, number, number, number]>(); private tails = 0;
  /** Which level of moving mesh `n` does from so far away, of those that are here; -1: none. */
  private level(n: number, far: number): number { const best = far < FROM[0] ? 0 : far < FROM[1] ? 1 : 2, R = this.ready, k = n * LEVELS; let l = best; while (l < LEVELS && !R[k + l]) l++; if (l === LEVELS) { l = best - 1; while (l >= 0 && !R[k + l]) l--; } return l; }
  /** Is everything of one of them on the card, at least coarsely? */
  here(name: string): boolean { for (const [k, i] of this.meshes) if (k.startsWith(`${name}/`) && !this.ready.subarray(i * LEVELS, i * LEVELS + LEVELS).some((r) => r)) return false; return this.any; }
  private lamps = new Float32Array(MOVING_LIGHTS * 16);

  /** somebody who isn't in any program's hands, e.g. her whom one plays: called once in every step with what puts figures */ guest: ((put: Put, dt: number) => void) | null = null;
  /** Is this moving mesh on the card, at least coarsely? */
  has(name: string): boolean { const i = this.meshes.get(name); return i !== undefined && this.ready.subarray(i * LEVELS, i * LEVELS + LEVELS).some((r) => r > 0); }
  private eye: [number, number, number] = [0, 0, 0]; private of!: { m: Mover; first: number; meshes: Map<string, number> };
  private put_ = ((slot: number, mesh: string, a: ArrayLike<number>, x = 0, tint = 0xffffffff) => {
    const { eye, data, u } = this, { m, first, meshes } = this.of, n = meshes.get(mesh); if (n === undefined || slot >= m.slots) return; const l = this.level(n, Math.hypot(a[3] - eye[0], a[7] - eye[1], a[11] - eye[2])); if (l < 0) return; const o = (first + slot) * 16;
    for (let k = 0; k < 12; k++) data[o + k] = a[k]; u[o + 12] = n * LEVELS + l + 1; u[o + 13] = x; u[o + 14] = tint;
  }) as Put;
  private figure = (slot: number, person: string, a: ArrayLike<number>, tint: number, pose: Pose, head?: string) => {
    const F = this.figures, eye = this.eye; if (!F || slot >= MOST) return; const key = head ?? person; let k = this.kin.get(key); if (!k) { const { meshes } = this.of; k = [F.names.get(person) ?? -1, meshes.get(`${person} body`) ?? -1, meshes.get(head ?? `${person} head`) ?? -1, F.json.tail ? meshes.get(`${person} tail`) ?? -1 : -1]; this.kin.set(key, k); } if (k[0] < 0 || k[1] < 0) return;
    const far = Math.hypot(a[3] - eye[0], a[7] - eye[1], a[11] - eye[2]); let l = this.level(k[1], far); if (l < 0) return; while (l < LEVELS && !(this.ready[k[1] * LEVELS + l] && F.fits(this.bodies[k[1] * LEVELS + l]))) l++; if (l >= LEVELS) return;
    const h = k[2] < 0 ? -1 : this.level(k[2], far); const mine = F.add(slot, k[0], a, tint, pose, this.bodies[k[1] * LEVELS + l], FIGURES + slot * 2, h < 0 ? 0 : k[2] * LEVELS + h + 1);
    if (k[3] >= 0 && this.tails < TAILS) { const t = this.level(k[3], far), b = this.bodies[k[3] * LEVELS + t]; if (t >= 0 && b && F.fits(b)) F.add(slot, k[0], a, 0xffffffff, pose, b, SLOTS - TAILS + this.tails++, 0, mine); }
  };

  /** One step in time; to be called before the frame is drawn. */
  step(dt: number, eye: [number, number, number]) {
    if (!this.any) return; this.time += dt; this.r.clock = this.time; const { u, data } = this; for (let i = 0; i < SLOTS; i++) u[i * 16 + 12] = 0;
    const F = this.figures; F?.begin(); this.tails = 0; this.eye = eye; this.put_.figure = this.figure;
    // she comes first: her figure gets its room on the card before the crowd's, and the others see where she is now
    if (this.guest) { const g = this.list.find((q) => q.meshes.has("her body")); if (g) { this.of = g; this.guest(this.put_, dt); } }
    for (const g of this.list) { this.of = g; g.m.step(this.time, dt, eye, this.put_); }
    const d = this.r.device, L = this.lamps; let n = 0;
    for (const { m } of this.list) m.lights?.((l) => {
      if (n >= MOVING_LIGHTS) return; const c = l.color, sum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2], a = Math.cos((l.angle[0] * Math.PI) / 180), b = Math.cos((l.angle[1] * Math.PI) / 180), k = l.lumens / (2 * Math.PI * (1 - (a + b) / 2)) / sum, o = n++ * 16, q = Math.hypot(l.dir[0], l.dir[1], l.dir[2]) || 1;
      L[o] = l.pos[0]; L[o + 1] = l.pos[1]; L[o + 2] = l.pos[2]; L[o + 3] = 1; L[o + 4] = l.dir[0] / q; L[o + 5] = l.dir[1] / q; L[o + 6] = l.dir[2] / q; L[o + 7] = 0.05; L[o + 8] = c[0] * k; L[o + 9] = c[1] * k; L[o + 10] = c[2] * k; L[o + 11] = a; L[o + 12] = l.near ?? 0; L[o + 13] = 0; L[o + 14] = 0; L[o + 15] = b;
    });
    this.r.begin[2] = n; if (n) d.queue.writeBuffer(this.r.scene.words, (this.r.scene.at.lights + (MOST_LIGHTS - MOVING_LIGHTS) * 4) * 16, L, 0, n * 16);
    d.queue.writeBuffer(this.now, 0, data); const g = this.r.scene.stream?.gauge, e = d.createCommandEncoder(), p = e.beginComputePass(g?.watch("moving", 1)); this.figures?.draw(p); p.setBindGroup(0, this.group); p.setPipeline(this.put); p.dispatchWorkgroups(SLOTS / 64); p.setPipeline(this.tree); p.dispatchWorkgroups(1); p.end(); if (g) g.send(e); else d.queue.submit([e.finish()]);
  }
}
