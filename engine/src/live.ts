/** The live picture: a few rays per pixel each frame, cleaned up over time and space, gathered into the full size. The WGSL says what each step does. */
import liveCode from "../wgsl/live.wgsl?raw";
import drawnCode from "../wgsl/drawn.wgsl?raw";
import cleanCode from "../wgsl/clean.wgsl?raw";
import smoothCode from "../wgsl/smooth.wgsl?raw";
import type { Glow } from "./glow";
import meansCode from "../wgsl/means.wgsl?raw";
import hairCode from "../wgsl/hair.wgsl?raw";
import { MOST_PICTURES, SLOTS } from "./pictures";
import { timed } from "./gauge";
import { shared } from "./programs";
import type { Movers } from "./movers";
import { pipeline, type Renderer } from "./renderer";
import { Raster } from "./raster";

export const CELLS = 1 << 21, LISTS = CELLS * 32 + SLOTS * 4;
const halton = (i: number, b: number) => { let f = 1, r = 0; for (let k = i; k > 0; k = Math.floor(k / b)) { f /= b; r += f * (k % b); } return r; };

export class Live {
  /** nothing nearer to the eye than this is drawn, metres: a camera that follows somebody would else stand in a pole or a parking meter now and then */ near = 0.05;
  w = 0; h = 0; frame = 0; /** leaves out parts of the work, to see what they cost */ cut = 0; /** share of the finished picture's width and height that is traced */ share = 0.667; /** 1: light from everywhere is looked for by one ray for four pixels in every frame, 2 or 4: in every second or fourth */ thrift = 1;
  /** milliseconds of the card per step, when measured */ times: Record<string, number> = {};
  private see!: GPUComputePipeline; private lit!: GPUComputePipeline; private send!: GPUComputePipeline; private tally!: GPUComputePipeline; private todo!: GPUBuffer; private share_!: GPUComputePipeline; private clean: Record<string, GPUComputePipeline> = {}; private lClean!: GPUBindGroupLayout; private lSmooth!: GPUBindGroupLayout; private lNote!: GPUBindGroupLayout; private round: Record<string, GPUComputePipeline> = {}; /** what the smoothing reads and writes: twice matt and mirrored light, how rough it is, distance and normal; and small ones for places that are not in use */ private packed: GPUTexture[] = []; private idle: GPUTexture[] = []; private l2!: GPUBindGroupLayout;
  private seen!: GPUBuffer; private lampHour = NaN; private hist: GPUBuffer[] = []; private tmp: GPUBuffer[] = []; private noisy!: GPUBuffer; /** which pixels send rays */ private turns!: GPUBuffer; /** the world's memory of light, and behind it in what sizes pictures were needed */ cells!: GPUBuffer; private none: GPUBuffer[] = []; private colour!: GPUTexture; private kept: GPUTexture[] = [];
  private steps: GPUBuffer[] = []; private anew = 1; private shift = [0, 0]; private was = new Float32Array(16); private smp!: GPUSampler; private key = "";
  private query: GPUQuerySet | null = null; private qBuf!: GPUBuffer; private qRead!: GPUBuffer; private reading = false; private names: string[] = [];
  movers!: Movers;
  /** the city's lamps from afar */ glow: Glow | null = null; readonly raster: Raster; /** draw every pixel of the finished picture, and trace only for light */ whole = true; /** why it isn't, for the reports */ trouble = "";
  constructor(private readonly r: Renderer) { this.raster = new Raster(r); }

  async start() {
    const drawing = this.raster.start().catch((e: Error) => { this.whole = false; this.trouble = e.message; console.error("drawing doesn't work here, so every pixel is traced:", e.message); });
    const d = this.r.device, C = GPUShaderStage.COMPUTE, buf = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({ binding, visibility: C, buffer: { type } });
    this.l2 = d.createBindGroupLayout({ entries: [buf(0, "storage"), buf(1, "storage"), buf(2, "storage"), { binding: 3, visibility: C, texture: { sampleType: "uint" } }, { binding: 4, visibility: C, texture: { sampleType: "uint" } }, buf(5, "read-only-storage"), buf(6, "storage")] }); this.todo = d.createBuffer({ size: 12, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST, mappedAtCreation: true }); new Uint32Array(this.todo.getMappedRange()).set([0, 1, 1]); this.todo.unmap();
    const layout = d.createPipelineLayout({ bindGroupLayouts: [this.r.l0, this.r.l1, this.l2] }), tail = "\n" + drawnCode + liveCode, code = shared(this.r.families) + tail, few = shared(this.r.families, true) + tail;
    // on a browser's first visit the two large ones take some 20 seconds to compile; until they are ready, simple ones do (programs.ts), which take four
    const first = Promise.all([["send", few], ["see", few], ["lit", code], ["share", code], ["tally", code]].map(([e, c]) => pipeline(d, e, c, e, layout))).then((p) => { [this.send, this.see, this.lit, this.share_, this.tally] = p; });
    const later = (e: string, put: (p: GPUComputePipeline) => void) => pipeline(d, `${e} in full`, code, e, layout).then(put);      // each is put in its place as soon as it is there
    this.full = first.then(() => Promise.all([later("see", (p) => { this.see = p; }), later("send", (p) => { if (!this.changed) this.send = p; })])).then(async () => { await drawing; await this.raster.evening(); }).catch((e: Error) => console.error("the whole ray programs:", e.message));
    this.lClean = d.createBindGroupLayout({ entries: [buf(0, "uniform"), buf(1, "uniform"), buf(2, "read-only-storage"), buf(3, "read-only-storage"), buf(4, "read-only-storage"), buf(5, "read-only-storage"), buf(6, "storage"), { binding: 7, visibility: C, texture: {} }, { binding: 8, visibility: C, texture: {} }, { binding: 9, visibility: C, storageTexture: { format: "rgba16float" } }, { binding: 10, visibility: C, sampler: {} }, buf(11, "storage"), buf(12, "read-only-storage"), ...[13, 14, 15].map((binding) => ({ binding, visibility: C, texture: {} }))] });
    const cl = d.createPipelineLayout({ bindGroupLayouts: [this.lClean] }), clean = Promise.all(["settle", "compose", "gather", "join"].map(async (e) => { this.clean[e] = await pipeline(d, e, cleanCode + hairCode, e, cl); }));
    const tx = (binding: number, sampleType: GPUTextureSampleType): GPUBindGroupLayoutEntry => ({ binding, visibility: C, texture: { sampleType } }), st = (binding: number, format: GPUTextureFormat): GPUBindGroupLayoutEntry => ({ binding, visibility: C, storageTexture: { format } });
    this.lSmooth = d.createBindGroupLayout({ entries: [buf(0, "uniform"), buf(1, "uniform"), buf(2, "read-only-storage"), buf(3, "read-only-storage"), buf(4, "storage"), tx(5, "uint"), ...[6, 7, 8, 9, 10].map((k) => tx(k, "float")), ...[11, 12, 13, 14].map((k) => st(k, "rgba16float"))] }); this.lNote = d.createBindGroupLayout({ entries: [buf(0, "uniform"), buf(1, "uniform"), buf(2, "read-only-storage"), buf(3, "read-only-storage"), st(11, "rgba16float"), st(15, "rg32uint")] }); const nl = d.createPipelineLayout({ bindGroupLayouts: [this.lNote] }); const sl = d.createPipelineLayout({ bindGroupLayouts: [this.lSmooth] }), smooth = Promise.all(["tight", "note", "first", "next_"].map(async (e) => { this.round[e] = await pipeline(d, e, smoothCode, e, e === "note" ? nl : sl); }));
    this.idle = (["rgba16float", "rgba16float", "rgba16float", "rg32uint", "rg32uint", "rgba16float"] as GPUTextureFormat[]).map((format) => d.createTexture({ size: [1, 1], format, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING }));
    this.cells = d.createBuffer({ label: "cells", size: CELLS * 32 + SLOTS * 4 + 64 + MOST_PICTURES * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC }); this.smp = d.createSampler({ magFilter: "linear", minFilter: "linear" });
    this.none = [0, 1, 2, 3, 4, 5].map(() => d.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE }));
    await Promise.all([drawing, first, clean, smooth]); if (d.features.has("timestamp-query")) { this.query = d.createQuerySet({ type: "timestamp", count: 64 }); this.qBuf = d.createBuffer({ size: 512, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }); this.qRead = d.createBuffer({ size: 512, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); }
  }
  /** The program that follows rays, with some of its lines changed; for src/bench.ts. */
  /** resolves when the programs that follow rays are the whole ones */ full: Promise<void> = Promise.resolve(); private changed = false;
  async rays(change: [string, string][]) { this.changed = true; let code = shared(this.r.families) + "\n" + drawnCode + liveCode; for (const [a, b] of change) { if (!code.includes(a)) throw new Error(`no line "${a}"`); code = code.replace(a, b); } this.send = await pipeline(this.r.device, "send", code, "send", this.r.device.createPipelineLayout({ bindGroupLayouts: [this.r.l0, this.r.l1, this.l2] })); }
  private mean: { pipe: GPUComputePipeline; layout: GPUBindGroupLayout; from: GPUBuffer; at: number } | null = null;
  /** Works the materials' colours out here (`all`), or only where the city's list has none (tools/top.ts puts them in): the program for it is compiled when there is something to do. */
  async findMeans(all = false) {
    const M = this.r.scene.stream?.mats; if (!all && M) { let none = false; for (let i = 19; i < M.length && !none; i += 32) none = M[i] === 0; if (!none) return; }
    const d = this.r.device, layout = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } }] });
    this.mean = { pipe: await pipeline(d, "means", shared(this.r.families).replace("var<storage, read> words", "var<storage, read_write> words") + "\n" + meansCode, "main", d.createPipelineLayout({ bindGroupLayouts: [this.r.l0b, this.r.l1, layout] })), layout, from: d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), at: 0 };
  }
  /** Some hundred materials in every frame: what colour each has on the whole. Begins anew when it has been through, for pictures come in. */
  private means(enc: GPUCommandEncoder) {
    const r = this.r, d = r.device, n = r.scene.json.materials?.length ?? 0, M = this.mean!, some = Math.min(512, n - M.at); if (some <= 0) { if (this.frame % 600 === 0) M.at = 0; return; } d.queue.writeBuffer(M.from, 0, new Uint32Array([M.at, some, 0, 0])); M.at += some;
    const p = enc.beginComputePass(); p.setPipeline(M.pipe); p.setBindGroup(0, r.g0b); p.setBindGroup(1, r.g1); p.setBindGroup(2, d.createBindGroup({ layout: M.layout, entries: [{ binding: 0, resource: { buffer: M.from } }] })); p.dispatchWorkgroups(Math.ceil(some / 64)); p.end();
  }
  /** Forgets everything, for a jump to another place or hour. */
  private hourAt = [NaN, 0];
  /** How much of what the world remembers of light the next look replaces at least (wgsl/live.wgsl learn): at sunset, when the day goes by in minutes, the light outside halves every few seconds, and what is
   *  remembered would keep the houses in daylight far into the night. Goes where the path tracer has the number of its bounces. */
  private haste(): number {
    const h = this.r.hourNow, now = performance.now(), dt = (now - this.hourAt[1]) / 1000; if (Number.isNaN(this.hourAt[0]) || dt > 2 || dt <= 0) { this.hourAt = [h, now]; return 0; }
    const rate = Math.abs(((h - this.hourAt[0] + 36) % 24) - 12) / dt; this.hourAt = [h, now]; const e = this.r.sun?.[1] ?? 1, dusk = Math.max(0, Math.min(1, (0.16 - e) / 0.08, (e + 0.32) / 0.08)); this.hurry += (Math.min(1, rate * 60) * (0.03 + 0.27 * dusk) - this.hurry) * 0.05; return Math.min(0.6, this.hurry);
  }
  private hurry = 0;
  forget() { this.anew = 1; const e = this.r.device.createCommandEncoder(); e.clearBuffer(this.cells); this.r.device.queue.submit([e.finish()]); }

  private size() {
    const d = this.r.device, W = this.r.width, H = this.r.height, w = Math.round((W * this.share) / 8) * 8, h = Math.round((H * this.share) / 2) * 2, key = `${W} ${H} ${w} ${h}`; if (key === this.key) return; this.key = key; this.w = w; this.h = h; this.anew = 1;
    for (const b of [this.seen, ...this.hist, ...this.tmp, this.noisy, this.turns]) b?.destroy(); for (const t of [this.colour, ...this.kept, ...this.packed]) t?.destroy();
    const b = (label: string, places = 3) => d.createBuffer({ label, size: w * h * 16 * places, usage: GPUBufferUsage.STORAGE }), t = (a: number, c: number) => d.createTexture({ size: [a, c], format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    this.seen = b("seen", 6); this.hist = [b("memory 0", 5), b("memory 1", 5)]; this.tmp = [b("work", 5)]; this.packed = [...Array.from({ length: 9 }, () => t(w, h)), d.createTexture({ size: [w, h], format: "rg32uint", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING })]; this.noisy = b("noisy", 11); this.turns = b("turns", 1); this.colour = t(w, h); this.kept = [t(W, H), t(W, H)];
  }

  /** Draws one frame and leaves its light where the reference would, ready for `develop`. */
  draw(time = false) {
    const r = this.r, d = r.device; this.size(); const e = r.env, u = r.envU, cur = this.frame & 1, old = 1 - cur, n = 1 + (this.frame % Math.max(32, Math.min(96, Math.round((8 * r.width * r.height) / (this.w * this.h))))), shift = [halton(n, 2) - 0.5, halton(n, 3) - 0.5];
    const mine = Float32Array.from(e), mu = new Uint32Array(mine.buffer); const bulbs = this.whole && this.raster.on && !r.part && this.raster.byLamps && r.dark > 0.1; mu.set([this.w, this.h, bulbs ? 1 : 0, this.h], 24); mine[11] = (e[11] * r.height) / this.h; mine[43] = r.clock; mine[48] = r.clampAt(); mine[49] = this.haste(); mine[50] = this.thrift;  mine[51] = this.frame + 1;
    mine.set(this.anew ? e.subarray(0, 16) : this.was, 52); mine.set([...shift, ...(this.anew ? shift : this.shift), 48, this.anew, r.part, CELLS - 1, Math.min(1, this.h / r.height), this.lampHour === r.hourOfLamps ? 0 : 1, cur * this.w * this.h * 3], 68); const drawn = this.whole && this.raster.on && !r.part, m = 1 + (this.frame % 16); mine.set(drawn ? [r.width, r.height, halton(m, 2) - 0.5, halton(m, 3) - 0.5] : [0, 0, 0, 0], 96); this.lampHour = r.hourOfLamps; mine[79] = this.near; mu.set(r.begin, 80); d.queue.writeBuffer(r.envBuf, 0, mine); this.was = e.slice(0, 16); this.shift = shift; void u;
    const enc = d.createCommandEncoder(); this.names = []; let k = 0; const { words } = r.scene, { back } = this.movers; if (back) enc.copyBufferToBuffer(back, 0, words, words.size - back.size, back.size);
    const pass = (label: string) => { const i = this.names.length; this.names.push(label); return enc.beginComputePass({ label, ...(time && this.query && i < 32 ? { timestampWrites: { querySet: this.query, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } } : {}) }); };
    const marks = (label: string) => { const i = this.names.length; this.names.push(label); return time && this.query && i < 32 ? { timestampWrites: { querySet: this.query, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } } : {}; };
    if (r.g0b && this.mean) this.means(enc); if (drawn) this.raster.draw(enc, pass, marks);
    const gx = Math.ceil(this.w / 8), gy = Math.ceil(this.h / 8), scene = d.createBindGroup({ layout: this.l2, entries: [...[this.seen, this.cells, this.noisy].map((b, binding) => ({ binding, resource: { buffer: b } })), { binding: 3, resource: (drawn ? this.raster.vis : this.idle[4]).createView() }, { binding: 4, resource: (drawn ? this.raster.pane : this.idle[4]).createView() }, { binding: 5, resource: { buffer: this.raster.lists } }, { binding: 6, resource: { buffer: this.turns } }] });
    enc.clearBuffer(this.cells, LISTS, 48);
    for (const [name, pipe] of [["see", this.see], ["light", this.lit], ["rays", this.send], ["share", this.share_]] as const) {
      const all = pipe === this.send; if (all) enc.copyBufferToBuffer(this.cells, LISTS + 32, this.todo, 0, 4); const p = pass(name); p.setBindGroup(0, r.g0); p.setBindGroup(1, r.g1); p.setBindGroup(2, scene); p.setPipeline(pipe); if (all) p.dispatchWorkgroupsIndirect(this.todo, 0); else p.dispatchWorkgroups(gx, gy); if (pipe === this.lit) { p.setPipeline(this.tally); p.dispatchWorkgroups(1); } p.end();
    }
    const N = this.none, half = this.w * this.h * 48, guess = Math.max(1e-5, Math.min(2, 0.2 / (r.sunLight[1] * Math.max(r.sun[1], 0.03) * 0.08 + 0.4))), ex = r.exposure || guess * 0.25;
    const step = (name: string, label: string, a: GPUBuffer, o: GPUBuffer, no: number, x: { was?: GPUBuffer; from?: GPUTexture; old?: GPUTexture; to?: GPUTexture; out?: GPUBuffer; full?: [GPUTexture, GPUTexture, GPUTexture] } = {}, gw = gx, gh = gy) => {
      let b = this.steps[k]; if (!b) this.steps[k] = b = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); k++; const s = new Uint32Array([no, r.width, r.height, 0]); new Float32Array(s.buffer)[3] = ex * 0.12; d.queue.writeBuffer(b, 0, s);
      const p = pass(label); p.setPipeline(this.clean[name]); p.setBindGroup(0, d.createBindGroup({ layout: this.lClean, entries: [r.envBuf, b, this.seen, this.seen, a, x.was ?? N[0], o].map((q, binding): GPUBindGroupEntry => ({ binding, resource: binding === 2 || binding === 3 ? { buffer: q, offset: (binding === 2 ? cur : old) * half, size: half } : { buffer: q } })).concat([{ binding: 7, resource: (x.from ?? r.blank).createView() }, { binding: 8, resource: (x.old ?? r.blank).createView() }, { binding: 9, resource: (x.to ?? r.blank2).createView() }, { binding: 10, resource: this.smp }, { binding: 11, resource: { buffer: x.out ?? N[1] } }, { binding: 12, resource: { buffer: this.movers.back } }, ...[0, 1, 2].map((k) => ({ binding: 13 + k, resource: (x.full?.[k] ?? r.blank).createView() }))]) })); p.dispatchWorkgroups(gw, gh); p.end();
    };
    const [A] = this.tmp, X = this.packed.slice(0, 4), Y = this.packed.slice(4, 8), rough = this.packed[8], guide = this.packed[9], I = this.idle, ahead = cur * half, v = (t: GPUTexture) => t.createView();
    const number = (no: number) => { let b = this.steps[k]; if (!b) this.steps[k] = b = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); k++; const q = new Uint32Array([no, r.width, r.height, 0]); new Float32Array(q.buffer)[3] = ex * 0.12; d.queue.writeBuffer(b, 0, q); return b; };
    const round = (name: string, no: number, from: GPUTexture[] | null, to: GPUTexture[], out?: GPUBuffer) => {
      const b = number(no), p = pass("smooth"), all = name === "tight", F = from ?? [I[0], I[1], I[2], I[5]]; p.setPipeline(this.round[name]); p.setBindGroup(0, d.createBindGroup({ layout: this.lSmooth, entries: [{ buffer: r.envBuf, size: 400 }, { buffer: b }, { buffer: this.seen, offset: ahead, size: half }, { buffer: A }, { buffer: out ?? N[2] }, v(all ? I[4] : guide), ...F.map(v), v(all ? I[5] : rough), ...to.map(v)].map((resource, binding) => ({ binding, resource })) })); p.dispatchWorkgroups(gx, gy);
      if (all) { p.setPipeline(this.round.note); p.setBindGroup(0, d.createBindGroup({ layout: this.lNote, entries: [[0, { buffer: r.envBuf, size: 400 }], [1, { buffer: b }], [2, { buffer: this.seen, offset: ahead, size: half }], [3, { buffer: A }], [11, v(rough)], [15, v(guide)]].map(([binding, resource]) => ({ binding, resource }) as GPUBindGroupEntry) })); p.dispatchWorkgroups(gx, gy); } p.end();
    };
    step("settle", "remember", this.noisy, A, 0, { was: this.hist[old] }); round("tight", 0, null, X); round("first", 0, X, Y, this.hist[cur]); round("next_", 1, Y, X); round("next_", 2, X, Y); round("next_", 3, Y, X); round("next_", 4, X, Y);
    if (!drawn) step("compose", "compose", this.hist[cur], N[2], 0, { to: this.colour }); const R = this.raster; if (drawn) R.fill(pass, cur, { seen: this.seen, noisy: this.noisy, matt: Y.slice(0, 3), mirrored: Y[3], back: this.movers.back, dim: ex * 0.12, bulbs }); r.way = drawn ? R.way[cur] : null; if (drawn) this.glow?.draw(enc, R.full, R.depth, marks("points"));
    step(drawn ? "join" : "gather", "gather", N[3], N[2], 0, { from: this.colour, old: this.kept[old], to: this.kept[cur], out: r.sum, ...(drawn ? { full: [R.full, R.way[cur], R.way[old]] as [GPUTexture, GPUTexture, GPUTexture] } : {}) }, Math.ceil(r.width / 8), Math.ceil(r.height / 8));
    if (time && this.query && !this.reading) { enc.resolveQuerySet(this.query, 0, this.names.length * 2, this.qBuf, 0); enc.copyBufferToBuffer(this.qBuf, 0, this.qRead, 0, 512); }
    d.queue.submit([enc.finish()]); this.frame++; this.anew = 0; timed("pics", () => r.scene.pictures?.update(this.cells, CELLS * 32));
    if (time && this.query && !this.reading) { this.reading = true; const names = this.names; void this.qRead.mapAsync(GPUMapMode.READ).then(() => { const q = new BigInt64Array(this.qRead.getMappedRange()), t: Record<string, number> = {}; let all = 0; names.forEach((m, i) => { const ms = Number(q[i * 2 + 1] - q[i * 2]) / 1e6; if (!(ms >= 0 && ms < 5000)) return; t[m] = (t[m] ?? 0) + ms; all += ms; }); if (all > 0) t.all = all;      /* the sum, for not every browser counts from one pass to the next */ for (const m in t) this.times[m] = this.times[m] === undefined ? t[m] : this.times[m] * 0.9 + t[m] * 0.1; this.qRead.unmap(); this.reading = false; }); }
  }
}
