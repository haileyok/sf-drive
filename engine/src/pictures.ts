/**
 * The city's pictures. All of them lie on the card in a small size from the start; the card says which ones it would like sharper (every few frames some pixels write down what size
 * they needed, wgsl/live.wgsl), and those are fetched in that size, packed on the card, and take the small one's place until others need the room.
 */
import pictureCode from "../wgsl/pictures.wgsl?raw";
import type { Look, Opened } from "./open.worker";

/** Sizes of the lists of pictures; the last two are for the small ones that are always there. */
export const SIZES = [4096, 2048, 1024, 512, 256, 128, 128], SLOTS = SIZES.length * 2048;
/** Bytes of a mask: 128 x 128 bits. */
export const MASK = 2048;
/** Where the masks of cut-out pictures lie in `words` (bytes): first a number for each material (how many fours further on its mask lies), then the masks; and which pictures have one, with their materials. */
export interface Masks { at: number; first: number; of: Map<number, number[]> }
const USES = ["color", "cutout", "detail", "linear"];

/** Makes the smaller steps of a picture and packs it into blocks, on the card. */
export class Bench {
  private lay: GPUBindGroupLayout; private pipes!: GPUComputePipeline[]; private spare: GPUTexture; private spareBuf: GPUBuffer; private places = new Map<number, { raw: GPUTexture; work: GPUTexture; packed: GPUBuffer; how: GPUBuffer }>();
  constructor(private readonly d: GPUDevice) {
    const C = GPUShaderStage.COMPUTE, T = GPUTextureUsage; this.lay = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: "uniform", hasDynamicOffset: true } }, { binding: 1, visibility: C, texture: {} }, { binding: 2, visibility: C, storageTexture: { format: "rgba8unorm" } }, { binding: 3, visibility: C, buffer: { type: "storage" } }] });
    this.spare = d.createTexture({ size: [1, 1], format: "rgba8unorm", usage: T.STORAGE_BINDING | T.TEXTURE_BINDING }); this.spareBuf = d.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
  }
  async start() { const module = this.d.createShaderModule({ code: pictureCode }), layout = this.d.createPipelineLayout({ bindGroupLayouts: [this.lay] }); this.pipes = await Promise.all(["copy", "half_", "pack", "mask"].map((entryPoint) => this.d.createComputePipelineAsync({ layout, compute: { module, entryPoint } }))); return this; }
  private at(size: number) {
    let b = this.places.get(size); const d = this.d, T = GPUTextureUsage, B = GPUBufferUsage;
    if (!b) { b = { raw: d.createTexture({ size: [size, size], format: "rgba8unorm", usage: T.TEXTURE_BINDING | T.COPY_DST | T.RENDER_ATTACHMENT }), work: d.createTexture({ size: [size, size], mipLevelCount: Math.log2(size) + 1, format: "rgba8unorm", usage: T.TEXTURE_BINDING | T.STORAGE_BINDING }), packed: d.createBuffer({ size: size * size * 2, usage: B.STORAGE | B.COPY_SRC }), how: d.createBuffer({ size: 256 * 48, usage: B.UNIFORM | B.COPY_DST }) }; this.places.set(size, b); }
    return b;
  }
  /** Puts an opened picture into one layer of a list of pictures. What it gives back are the pieces of that work, each small enough to go beside a frame; done when all have run. */
  put(image: Plain, size: number, use: string, to: GPUTexture, layer: number): (() => void)[] {
    const d = this.d, { raw, work, packed, how } = this.at(size), [copy, half, pack] = this.pipes, steps = Math.log2(size) + 1, u = USES.indexOf(use), h = new Uint32Array(64 * 48), hf = new Float32Array(h.buffer), row = (b: number) => Math.max(256, b * 16), firsts: number[] = [], BAND = 32; let first = 0, n = 0;
    const bands: { at: number; m: number; rows: number; blocks: number }[] = [], entry = (s: number, m: number, from: number, r: number) => { h.set([s, u, 0, from, r], n * 64); hf[n * 64 + 2] = u === 1 ? 1 + 0.12 * m : 1; return n++; }, plain: number[] = [];
    for (let m = 0; m < steps; m++) { const s = Math.max(1, size >> m), b = Math.max(1, s / 4); firsts.push(first); plain.push(entry(s, m, first, 0)); for (let r = 0; r < b; r += b > 256 ? BAND * 4 : b) { const rows = Math.min(b > 256 ? BAND * 4 : b, b - r); bands.push({ at: r ? entry(s, m, first, r) : plain[m], m, rows, blocks: rows * b }); } first += (row(b) / 16) * b; first = Math.ceil(first / 16) * 16; }
    const view = (m: number) => work.createView({ baseMipLevel: m, mipLevelCount: 1 }), run = (f: (go: (pipe: GPUComputePipeline, at: number, src: GPUTextureView, dst: GPUTextureView, buf: GPUBuffer, x: number, y: number) => void, e: GPUCommandEncoder, end: () => void) => void) => {
      const e = d.createCommandEncoder(), pass = e.beginComputePass(); let open = true; f((pipe, at, src, dst, buf, x, y) => { pass.setPipeline(pipe); pass.setBindGroup(0, d.createBindGroup({ layout: this.lay, entries: [{ binding: 0, resource: { buffer: how, size: 32 } }, { binding: 1, resource: src }, { binding: 2, resource: dst }, { binding: 3, resource: { buffer: buf } }] }), [at * 256]); pass.dispatchWorkgroups(x, y); }, e, () => { pass.end(); open = false; }); if (open) pass.end(); d.queue.submit([e.finish()]);
    };
    // the picture goes over in strips
    const jobs: (() => void)[] = [], raw8 = image instanceof ArrayBuffer ? image : null, strip = Math.max(16, Math.min(size, Math.floor((raw8 ? 1048576 : 524288) / size)));
    for (let y = 0; y < size; y += strip) jobs.push(() => { const h = Math.min(strip, size - y); if (raw8) d.queue.writeTexture({ texture: raw, origin: [0, y] }, raw8, { offset: y * size * 4, bytesPerRow: size * 4 }, [size, h]); else d.queue.copyExternalImageToTexture({ source: image as ImageBitmap, origin: [0, y] }, { texture: raw, origin: [0, y], premultipliedAlpha: false }, [size, h]); });
    jobs.push(() => { if (!raw8) (image as ImageBitmap).close(); d.queue.writeBuffer(how, 0, h); run((go) => { go(copy, 0, raw.createView(), view(0), this.spareBuf, Math.ceil(size / 8), Math.ceil(size / 8)); for (let m = 1; m < steps; m++) { const k = Math.ceil(Math.max(1, size >> m) / 8); go(half, plain[m], view(m - 1), view(m), this.spareBuf, k, k); } }); });
    for (let i = 0; i < bands.length;) { const part: typeof bands = []; let sum = 0; while (i < bands.length && (!part.length || sum + bands[i].blocks <= 140000)) { sum += bands[i].blocks; part.push(bands[i++]); } jobs.push(() => run((go) => { for (const b of part) go(pack, b.at, view(b.m), this.spare.createView(), packed, Math.ceil(Math.max(1, (size >> b.m) / 4) / 4), Math.ceil(b.rows / 4)); })); }
    jobs.push(() => run((_, e, end) => { end(); for (let m = 0; m < steps; m++) { const b = Math.max(1, (size >> m) / 4); e.copyBufferToTexture({ buffer: packed, offset: firsts[m] * 16, bytesPerRow: row(b), rowsPerImage: b }, { texture: to, mipLevel: m, origin: [0, 0, layer] }, [b * 4, b * 4, 1]); } }));
    return jobs;
  }
  /** Writes the mask of the picture of 128 pixels that was put last into `to`, from byte `at` on. */
  mask(to: GPUBuffer, at: number) { const d = this.d, { work, how } = this.at(128), e = d.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(this.pipes[3]); p.setBindGroup(0, d.createBindGroup({ layout: this.lay, entries: [{ binding: 0, resource: { buffer: how, size: 32 } }, { binding: 1, resource: work.createView({ baseMipLevel: 0, mipLevelCount: 1 }) }, { binding: 2, resource: this.spare.createView() }, { binding: 3, resource: { buffer: to, offset: at, size: MASK } }] }), [0]); p.dispatchWorkgroups(4); p.end(); d.queue.submit([e.finish()]); }
  end() { for (const b of this.places.values()) { b.raw.destroy(); b.work.destroy(); b.packed.destroy(); b.how.destroy(); } this.places.clear(); }
}
/** a picture that is open: four bytes a pixel, or a bitmap */
export type Plain = ArrayBuffer | ImageBitmap;
const drop = (p: Plain) => { if (!(p instanceof ArrayBuffer)) p.close(); };
/** Workers that fetch and open pictures. */
class Openers {
  private all = Array.from({ length: 4 }, () => { const w = new Worker(new URL("./open.worker.ts", import.meta.url), { type: "module" }); w.onmessage = (e: MessageEvent<Opened>) => { const m = e.data, q = this.wait.get(m.id)!; this.wait.delete(m.id); if ("failed" in m) q[1](new Error(m.failed)); else q[0]({ bytes: m.bytes, plain: "raw" in m ? m.raw : m.image }); }; return w; }); private wait = new Map<number, [(o: { bytes: number; plain: Plain }) => void, (e: Error) => void]>(); private n = 0;
  open(what: Blob | string): Promise<{ bytes: number; plain: Plain }> { const id = this.n++; return new Promise((yes, no) => { this.wait.set(id, [yes, no]); this.all[id % this.all.length].postMessage((typeof what === "string" ? { id, url: new URL(what, location.href).href } : { id, blob: what }) satisfies Look); }); }
}

/** class and layer as materials name it | use | the small one: file, place, bytes | the others: size, bytes, file */
export interface Pic { class: number; layer: number; use: string; small: [string, number, number]; more: [number, number, string][] }
interface State { /** where it lies in the materials' words */ at: number[]; base: number; now: number; slot: number; want: number; seen: number; busy: boolean }

export class Pictures {
  textures: GPUTexture[] = []; bytes = 0; private bench: Bench; private st: State[] = []; private owner: Int32Array; private free: number[][] = []; private frames = 0; private read: GPUBuffer; private reading = false; private jobs = 0; private ready: { p: number; size: number; image: Plain }[] = []; private openers = new Openers(); /** small ones that came, still to be put onto the card */ private smalls: { p: number; image: Plain }[] = []; private awaited = 0; /** while nobody watches, all that is there goes onto the card at once */ hurry = true; private quiet = 0; private work: (() => void)[] = [];
  constructor(private readonly d: GPUDevice, private readonly base: string, private readonly pics: Pic[], private readonly native: number[], private readonly words: GPUBuffer, private readonly masks?: Masks) {
    this.bench = new Bench(d); this.owner = new Int32Array(SLOTS).fill(-1); this.read = d.createBuffer({ size: SLOTS * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }
  /** `lists`: the materials' words and where each lies in `words` (bytes); every one that names a picture is rewritten. */
  async start(lists: { data: Uint32Array; at: number; is: (i: number) => boolean }[], step: (bytes: number) => void, first?: [number, number, number, number][]) {
    const d = this.d, n = this.pics.length, T = GPUTextureUsage, byRef = new Map(this.pics.map((p, i) => [((p.class << 16) | p.layer) >>> 0, i])); await this.bench.start(); this.st = this.pics.map((_, i) => ({ at: [], base: ((i < 2048 ? 5 : 6) << 16) | (i % 2048), now: -1, slot: -1, want: 0, seen: 0, busy: false }));
    const small = Math.min(1, d.limits.maxBufferSize / 4e9), room = [10, 90, 260, 640, 1700].map((r, c) => Math.max(4, Math.min(Math.ceil(r * (c < 2 ? small : 1)), this.pics.filter((p) => this.native[p.class] >= SIZES[c]).length)));
    this.textures = SIZES.map((size, c) => { const layers = c < 5 ? room[c] : c === 5 ? Math.min(2048, n) : Math.max(0, n - 2048), none = layers < 1; return d.createTexture({ label: `pictures ${size}`, size: none ? [4, 4, 1] : [size, size, layers], mipLevelCount: none ? 1 : Math.log2(size) + 1, format: "bc7-rgba-unorm", viewFormats: ["bc7-rgba-unorm-srgb"], usage: T.TEXTURE_BINDING | T.COPY_DST }); }); this.free = room.map((r) => Array.from({ length: r }, (_, i) => r - 1 - i));
    for (const l of lists) { for (let i = 0; i < l.data.length; i++) if (l.is(i)) { const p = byRef.get(l.data[i]); if (p === undefined) continue; this.st[p].at.push(l.at + i * 4); l.data[i] = this.st[p].base; } d.queue.writeBuffer(this.words, l.at, l.data as Uint32Array<ArrayBuffer>); }
    const bags = new Map<string, Promise<Blob>>(), bag = (f: string) => { let b = bags.get(f); if (!b) { b = fetch(`${this.base}/${f}`).then(async (r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.blob(); }); bags.set(f, b); } return b; }; let i = 0, k = 0;
    // those of the opening come first, each in the size the first picture wants, from a file of their own
    const had = new Set<number>(); if (first) { const b = await fetch(`${this.base}/opening_pics.bin`).then((r) => { if (!r.ok) throw new Error(`opening_pics.bin: ${r.status}`); return r.blob(); }); let q = 0; await Promise.all(Array.from({ length: 12 }, async () => { while (q < first.length) { const [p, size, at, bytes] = first[q++], image = (await this.openers.open(b.slice(at, at + bytes))).plain, s = this.st[p]; step(bytes); this.bytes += bytes; const c = SIZES.indexOf(size), l = size > 128 ? this.free[c].pop() : undefined; if (l === undefined) { if (size > 128) { drop(image); continue; } had.add(p); for (const job of this.bench.put(image, 128, this.pics[p].use, this.textures[s.base >> 16], s.base & 0xffff)) job(); this.mask(p); } else { for (const job of this.bench.put(image, size, this.pics[p].use, this.textures[c], l)) job(); s.slot = c * 2048 + l; s.now = c; this.owner[s.slot] = p; this.point(p, (c << 16) | l); } if (++k % 32 === 0) await d.queue.onSubmittedWorkDone(); } })); }
    this.awaited = n - had.size; const rest = Promise.all(Array.from({ length: 12 }, async () => { while (i < n) { const me = i++, p = this.pics[me]; if (had.has(me)) continue; const b = await bag(p.small[0]), image = (await this.openers.open(b.slice(p.small[1], p.small[1] + p.small[2]))).plain; step(p.small[2]); this.bytes += p.small[2]; if (first) { this.smalls.push({ p: me, image }); while (this.smalls.length > 200) await new Promise((r) => setTimeout(r, 30)); } else { this.small(me, image); if (++k % 64 === 0) await d.queue.onSubmittedWorkDone(); } } })); if (first) void rest.catch((e) => { console.warn("small pictures:", String(e)); this.awaited = this.smalls.length; }); else await rest;
  }
  /** The picture that was just put in its small size: if materials are cut out by it, they get its mask. */
  private mask(p: number) { const m = this.masks, mats = m?.of.get(p); if (!m || !mats) return; let k = this.masked.get(p); if (k === undefined) { k = this.masked.size; this.masked.set(p, k); } const at = m.first + k * MASK; this.bench.mask(this.words, at); const w = new Uint32Array([(at - m.at) / 16]); for (const i of mats) this.d.queue.writeBuffer(this.words, m.at + i * 4, w); }
  private masked = new Map<number, number>();
  private small(p: number, image: Plain) { const r = this.st[p].base; for (const job of this.bench.put(image, 128, this.pics[p].use, this.textures[r >> 16], r & 0xffff)) job(); this.mask(p); this.owner[(r >> 16) * 2048 + (r & 0xffff)] = p; this.awaited--; }
  /** the size every picture has now, for the opening */ sizes(): number[] { return this.st.map((s) => (s.seen > 0 && s.now >= 0 ? SIZES[s.now] : 128)); }
  private point(p: number, ref: number) { const w = new Uint32Array([ref]); for (const a of this.st[p].at) this.d.queue.writeBuffer(this.words, a, w); }

  /** After every frame: `needs` holds, from byte `at` on, the size every slot was wanted in. */
  update(needs: GPUBuffer, at: number) {
    // what has come goes onto the card piece by piece, a little in every frame
    for (let k = this.hurry ? 60 : 4; k > 0 && this.smalls.length; k--) { const q = this.smalls.shift()!; this.small(q.p, q.image); }
    if (this.work.length) do this.work.shift()!(); while (this.hurry && this.work.length);
    else { const r = this.ready.shift(); if (r) { const s = this.st[r.p], c = SIZES.indexOf(r.size), l = this.room(c); if (l < 0) { drop(r.image); s.busy = false; s.want = 0; } else { this.work = this.bench.put(r.image, r.size, this.pics[r.p].use, this.textures[c], l); this.work.push(() => { const old = s.slot; s.slot = c * 2048 + l; s.now = c; s.busy = false; this.owner[s.slot] = r.p; this.point(r.p, (c << 16) | l); if (old >= 0) { this.owner[old] = -1; this.free[old >> 11].push(old & 2047); } }); if (r.size < 1024) while (this.work.length) this.work.shift()!(); this.quiet = 0; } } }
    if (++this.frames % 6 || this.reading) return; this.reading = true; const e = this.d.createCommandEncoder(); e.copyBufferToBuffer(needs, at, this.read, 0, SLOTS * 4); e.clearBuffer(needs, at, SLOTS * 4); this.d.queue.submit([e.finish()]);
    void this.read.mapAsync(GPUMapMode.READ).then(() => { this.look(new Uint32Array(this.read.getMappedRange())); this.read.unmap(); this.reading = false; });
  }
  private look(u: Uint32Array) {
    const now = this.frames, list: { p: number; size: number; gain: number }[] = []; this.quiet++;
    for (let i = 0; i < SLOTS; i++) { if (!u[i]) continue; const p = this.owner[i]; if (p < 0) continue; const s = this.st[p], n = 2 ** Math.min(12, u[i] - 1); if (now - s.seen > 240 || n > s.want) s.want = n; s.seen = now; }
    this.st.forEach((s, p) => { if (s.busy || now - s.seen > 240) return; const have = s.now < 0 ? 128 : SIZES[s.now], q = this.pics[p]; let best = 0; for (const [size] of q.more) if (best < s.want) best = size; if (best > have) list.push({ p, size: best, gain: s.want / have }); });
    list.sort((a, b) => b.gain - a.gain || a.size - b.size); this.left = list.length;
    for (const { p, size } of list) { if (this.jobs >= 10) break; const q = this.pics[p].more.find((m) => m[0] === size)!; this.st[p].busy = true; this.jobs++; void this.openers.open(`${this.base}/${q[2]}`).then((o) => { this.bytes += o.bytes; this.ready.push({ p, size, image: o.plain }); }).catch((e) => { console.warn("a picture didn't come:", String(e)); this.st[p].busy = false; this.st[p].seen = -1e9; }).finally(() => { this.jobs--; }); }
  }
  /** pictures that should be sharper */ left = 0;
  /** Nothing on its way, and nothing asked for in the last few looks. */
  get calm() { return !this.awaited && !this.jobs && !this.ready.length && !this.work.length && !this.left && this.quiet > 12; }
  /** A free layer; if there is none, what nobody has looked at for longest goes back to its small picture. */
  private room(c: number): number {
    const f = this.free[c].pop(); if (f !== undefined) return f; let old = -1; for (let l = 0; l < 2048; l++) { const p = this.owner[c * 2048 + l]; if (p >= 0 && (old < 0 || this.st[p].seen < this.st[old].seen)) old = p; } if (old < 0 || this.frames - this.st[old].seen < 60) return -1;
    const s = this.st[old], l = s.slot & 2047; this.point(old, s.base); this.owner[s.slot] = -1; s.slot = -1; s.now = -1; s.want = 0; return l;
  }
}
