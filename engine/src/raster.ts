/**
 * Finds what every pixel of the finished picture shows, by drawing: blocks of 128 triangles, without those outside the picture or behind others (wgsl/cull.wgsl, draw.wgsl), then gives each pixel its own
 * surface in the light that the traced pixels found (wgsl/fill.wgsl). Rays are only there for light.
 */
import cullCode from "../wgsl/cull.wgsl?raw";
import farCode from "../wgsl/far.wgsl?raw";
import drawCode from "../wgsl/draw.wgsl?raw";
import fillCode from "../wgsl/fill.wgsl?raw";
import drawnCode from "../wgsl/drawn.wgsl?raw";
import lib from "../wgsl/lib.wgsl?raw";
import { shared } from "./programs";
import { pipeline, type Renderer } from "./renderer";

const STILL = 524288, MOVE = 131072, EACH = 262144, THINGS = 16384;
type Pass = (label: string) => GPUComputePassEncoder;
type Marks = (label: string) => { timestampWrites?: GPURenderPassTimestampWrites };
export class Raster {
  /** which triangle each pixel shows; whether glass stands before it */ vis!: GPUTexture; pane!: GPUTexture; full!: GPUTexture; way: GPUTexture[] = []; ready = false;
  depth!: GPUTexture; private far!: GPUTexture; private farGroups: GPUBindGroup[] = []; private key = ""; private edition = -1; private things = 0;
  private lCull!: GPUBindGroupLayout; private lFar!: GPUBindGroupLayout; private lDraw!: GPUBindGroupLayout; private lFill!: GPUBindGroupLayout; private p: Record<string, GPUComputePipeline> = {}; private r_: Record<string, GPURenderPipeline> = {};
  private how!: GPUBuffer; private pairs!: GPUBuffer; private tally!: GPUBuffer; private jobs!: GPUBuffer; lists!: GPUBuffer; private counts!: GPUBuffer; private which!: GPUBuffer; private dim!: GPUBuffer; private cullGroup: GPUBindGroup | null = null; private blank!: GPUTexture; private drawGroup!: GPUBindGroup;
  constructor(private readonly r: Renderer) {}

  async start() {
    const d = this.r.device, C = GPUShaderStage.COMPUTE, V = GPUShaderStage.VERTEX, S = GPUBufferUsage.STORAGE, D = GPUBufferUsage.COPY_DST, U = GPUBufferUsage.UNIFORM, buf = (binding: number, type: GPUBufferBindingType, hasDynamicOffset = false, visibility: number = C): GPUBindGroupLayoutEntry => ({ binding, visibility, buffer: { type, hasDynamicOffset } });
    const make = (label: string, size: number, usage: number) => d.createBuffer({ label, size, usage }), raw: GPUTextureBindingLayout = { sampleType: "unfilterable-float" };
    this.lCull = d.createBindGroupLayout({ entries: [buf(0, "uniform", true), buf(1, "storage"), buf(2, "storage"), buf(3, "storage"), buf(4, "read-only-storage"), buf(5, "read-only-storage"), { binding: 6, visibility: C, texture: raw }] });
    this.lFar = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, texture: { sampleType: "depth" } }, { binding: 1, visibility: C, texture: raw }, { binding: 2, visibility: C, storageTexture: { format: "r32float" } }] });
    this.lDraw = d.createBindGroupLayout({ entries: [buf(0, "uniform", true, V), buf(1, "read-only-storage", false, V)] });
    const tex = (binding: number, sampleType: GPUTextureSampleType = "float"): GPUBindGroupLayoutEntry => ({ binding, visibility: C, texture: { sampleType } }), out = (binding: number): GPUBindGroupLayoutEntry => ({ binding, visibility: C, storageTexture: { format: "rgba16float" } });
    this.lFill = d.createBindGroupLayout({ entries: [tex(0, "uint"), tex(1, "uint"), buf(2, "read-only-storage"), buf(3, "read-only-storage"), buf(4, "read-only-storage"), tex(5), tex(6), tex(7, "depth"), out(8), out(9), buf(10, "read-only-storage"), buf(11, "uniform"), tex(12), tex(13)] });
    this.how = make("cull how", 256 * 8, U | D); this.pairs = make("blocks", (STILL + MOVE) * 8, S); this.tally = make("tally", 256, S | D | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC); this.jobs = make("cull jobs", 48, GPUBufferUsage.INDIRECT | D); this.lists = make("drawn blocks", EACH * 7 * 8, S); this.counts = make("triangles of things", THINGS * 4, S | D); this.dim = make("dim", 16, U | D);
    this.which = make("which", 256 * 6, U | D); for (let k = 0; k < 6; k++) d.queue.writeBuffer(this.which, k * 256, new Uint32Array([k * EACH, k % 3, 0, 0])); this.blank = d.createTexture({ size: [1, 1], format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
    const cl = d.createPipelineLayout({ bindGroupLayouts: [this.r.l0, this.r.l1, this.lCull] }), fl = d.createPipelineLayout({ bindGroupLayouts: [this.lFar] }), dl = d.createPipelineLayout({ bindGroupLayouts: [this.r.l0, this.r.l1, this.lDraw] }), code = lib + "\n" + cullCode;
    const module = d.createShaderModule({ label: "draw", code: lib + "\n" + drawCode }), info = await module.getCompilationInfo(), bad = info.messages.filter((m) => m.type === "error"); if (bad.length) throw new Error(`draw: ${bad.map((m) => `${m.lineNum}: ${m.message}`).join("; ")}`);
    const draw = (label: string, vs: string, fs: string, glass = false) => d.createRenderPipelineAsync({ label, layout: dl, vertex: { module, entryPoint: vs }, fragment: { module, entryPoint: fs, targets: [{ format: "r32uint", writeMask: glass ? 0 : 0xf }, { format: "r32uint", writeMask: glass ? 0xf : 0 }] }, primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: { format: "depth32float", depthCompare: "greater", depthWriteEnabled: true } });
    const names = ["spread_", "jobs", "cull"], pipes = await Promise.all([...names.map((e) => pipeline(d, `cull ${e}`, code, e, cl)), pipeline(d, "far", farCode, "first", fl), pipeline(d, "farther", farCode, "next_", fl), ...[1, 2].map((part) => this.filler(part, false))]);
    [this.p.spread, this.p.jobs, this.p.cull, this.p.first, this.p.next, this.p.ground, this.p.fill] = pipes; [this.r_.solid, this.r_.cut, this.r_.glass] = await Promise.all([draw("solid", "solid", "mark"), draw("cut out", "cut", "trim"), draw("glass", "solid", "pane", true)]); this.ready = true;
  }
  private filler(part: number, bulbs: boolean) { const f = this.r.families, d = this.r.device, old = "const PART = 0u; const GROUND = 1u; const BULBS = false;"; return pipeline(d, `fill ${part}${bulbs ? " by lamps" : ""}`, shared(f, false, (g) => (g === "ground") === (part === 1)) + "\n" + drawnCode + fillCode.replace(old, `const PART = ${part}u; const GROUND = ${f.indexOf("ground") >>> 0}u; const BULBS = ${bulbs};`), "fill", d.createPipelineLayout({ bindGroupLayouts: [this.r.l0, this.r.l1, this.lFill] })); }
  /** The same with lamps right beside what they light, for the evening: made when the page has settled, for a first visit has enough to compile. */
  async evening() { if (this.r.families.length && !this.p.groundBy) { const a = await this.filler(1, true), b = await this.filler(2, true); this.p.fillBy = b; this.p.groundBy = a; } } get byLamps() { return !!this.p.groundBy; }
  /** Is there anything to draw with? Only a city that comes in cells has boxes round its blocks. */
  get on() { return this.ready && !!this.r.scene?.stream; }

  private size() {
    const W = this.r.width, H = this.r.height, key = `${W} ${H}`; if (key === this.key) return; this.key = key; this.cullGroup = null; const d = this.r.device, T = GPUTextureUsage; for (const t of [this.vis, this.pane, this.depth, this.far, this.full, ...this.way]) t?.destroy();
    const t = (label: string, format: GPUTextureFormat, usage: number, size = [W, H], mipLevelCount = 1) => d.createTexture({ label, size, format, usage, mipLevelCount }); this.vis = t("which triangle", "r32uint", T.RENDER_ATTACHMENT | T.TEXTURE_BINDING); this.pane = t("panes", "r32uint", T.RENDER_ATTACHMENT | T.TEXTURE_BINDING); this.depth = t("depth", "depth32float", T.RENDER_ATTACHMENT | T.TEXTURE_BINDING);
    this.full = t("full", "rgba16float", T.STORAGE_BINDING | T.TEXTURE_BINDING | T.RENDER_ATTACHMENT); this.way = [0, 1].map((k) => t(`way ${k}`, "rgba16float", T.STORAGE_BINDING | T.TEXTURE_BINDING));
    const two = (n: number) => 2 ** Math.ceil(Math.log2(n / 2)), w = two(W), h = two(H), steps = Math.log2(Math.max(w, h)) + 1; this.far = t("farthest", "r32float", T.STORAGE_BINDING | T.TEXTURE_BINDING, [w, h], steps); const v = (m: number) => this.far.createView({ baseMipLevel: m, mipLevelCount: 1 });
    this.farGroups = Array.from({ length: steps }, (_, m) => d.createBindGroup({ layout: this.lFar, entries: [{ binding: 0, resource: this.depth.createView() }, { binding: 1, resource: m ? v(m - 1) : this.blank.createView() }, { binding: 2, resource: v(m) }] }));
  }

  /** Draws which triangle each pixel shows. The numbers of this frame lie in the renderer's own buffer already. */
  draw(enc: GPUCommandEncoder, pass: Pass, marks: Marks) {
    this.size(); const r = this.r, d = r.device, s = r.scene.stream!, q = d.queue, p = this.p, levels = this.far.mipLevelCount;
    if (!this.cullGroup) { this.cullGroup = d.createBindGroup({ layout: this.lCull, entries: [{ binding: 0, resource: { buffer: this.how, size: 16 } }, ...[this.pairs, this.tally, this.lists, s.clusters, this.counts].map((buffer, i) => ({ binding: i + 1, resource: { buffer } })), { binding: 6, resource: this.far.createView() }] }); this.drawGroup = d.createBindGroup({ layout: this.lDraw, entries: [{ binding: 0, resource: { buffer: this.which, size: 16 } }, { binding: 1, resource: { buffer: this.lists } }] }); }
    const anew = this.edition !== s.edition; if (anew) { this.edition = s.edition; this.things = Math.min(THINGS, s.counts.length); q.writeBuffer(this.counts, 0, s.counts, 0, this.things); }
    // jobs: 0 spread what stands still, 1 what moves, 2 and 3 cull them, 4 ask again
    const how = new Uint32Array(64 * 5); [[0, 0], [1, 0], [0, 0], [1, 0], [2, 1]].forEach(([from, round], k) => how.set([from, round, this.things, levels], k * 64)); q.writeBuffer(this.how, 0, how);
    const t = new Uint32Array(64); for (let k = 0; k < 6; k++) t[16 + k * 4] = 384; q.writeBuffer(this.tally, 4, t, 1); if (anew) q.writeBuffer(this.tally, 0, t, 0, 1);
    const begin = (label: string) => { const c = pass(label); c.setBindGroup(0, r.g0); c.setBindGroup(1, r.g1); return c; }, set = (c: GPUComputePassEncoder, pipe: GPUComputePipeline, k: number) => { c.setPipeline(pipe); c.setBindGroup(2, this.cullGroup!, [k * 256]); };
    { const c = begin("cull"); if (anew) { set(c, p.spread, 0); c.dispatchWorkgroups(Math.ceil(this.things / 64)); } set(c, p.spread, 1); c.dispatchWorkgroups(16); set(c, p.jobs, 0); c.dispatchWorkgroups(1); c.end(); } enc.copyBufferToBuffer(this.tally, 16, this.jobs, 0, 36);
    { const c = begin("cull"); set(c, p.cull, 2); c.dispatchWorkgroupsIndirect(this.jobs, 0); set(c, p.cull, 3); c.dispatchWorkgroupsIndirect(this.jobs, 12); c.end(); }
    const paint = (round: number) => {
      const load = round ? "load" : "clear", c = enc.beginRenderPass({ label: "draw", colorAttachments: [{ view: this.vis.createView(), loadOp: load, storeOp: "store", clearValue: [0, 0, 0, 0] }, { view: this.pane.createView(), loadOp: load, storeOp: "store", clearValue: [0, 0, 0, 0] }], depthStencilAttachment: { view: this.depth.createView(), depthLoadOp: load, depthStoreOp: "store", depthClearValue: 0 }, ...marks("draw") });
      c.setBindGroup(0, r.g0); c.setBindGroup(1, r.g1); const go = (pipe: GPURenderPipeline, k: number) => { c.setPipeline(pipe); c.setBindGroup(2, this.drawGroup, [k * 256]); c.drawIndirect(this.tally, 64 + k * 16); };
      go(this.r_.solid, round * 3); go(this.r_.cut, round * 3 + 1); if (round) { go(this.r_.glass, 2); go(this.r_.glass, 5); } c.end();
    };
    paint(0); { const c = pass("cull"); for (let m = 0; m < levels; m++) { c.setPipeline(m ? p.next : p.first); c.setBindGroup(0, this.farGroups[m]); c.dispatchWorkgroups(Math.ceil(Math.max(1, this.far.width >> m) / 8), Math.ceil(Math.max(1, this.far.height >> m) / 8)); } c.end(); }
    { const c = begin("cull"); set(c, p.jobs, 0); c.dispatchWorkgroups(1); c.end(); } enc.copyBufferToBuffer(this.tally, 40, this.jobs, 24, 12); { const c = begin("cull"); set(c, p.cull, 4); c.dispatchWorkgroupsIndirect(this.jobs, 24); c.end(); } paint(1);
  }
  /** Gives every pixel its surface and light. */
  fill(pass: Pass, cur: number, x: { seen: GPUBuffer; noisy: GPUBuffer; matt: GPUTexture[]; mirrored: GPUTexture; back: GPUBuffer; dim: number; bulbs: boolean }) {
    const r = this.r, d = r.device, v = (t: GPUTexture) => t.createView(), b = (buffer: GPUBuffer) => ({ buffer }); d.queue.writeBuffer(this.dim, 0, new Float32Array([x.dim, 0, 0, 0])); const c = pass("fill"); c.setBindGroup(0, r.g0); c.setBindGroup(1, r.g1);
    c.setBindGroup(2, d.createBindGroup({ layout: this.lFill, entries: [v(this.vis), v(this.pane), b(this.lists), b(x.seen), b(x.noisy), v(x.matt[0]), v(x.mirrored), v(this.depth), v(this.full), v(this.way[cur]), b(x.back), b(this.dim), v(x.matt[1]), v(x.matt[2])].map((resource, binding) => ({ binding, resource })) })); for (const p of x.bulbs ? [this.p.fillBy, this.p.groundBy] : [this.p.fill, this.p.ground]) { c.setPipeline(p); c.dispatchWorkgroups(Math.ceil(r.width / 8), Math.ceil(r.height / 8)); } c.end();
  }
}
