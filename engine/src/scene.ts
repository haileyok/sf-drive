import unpackCode from "../wgsl/unpack.wgsl?raw";
import pictureCode from "../wgsl/pictures.wgsl?raw";

/** Loads a packed scene (engine/tools/pack.ts) into the card's memory. */
export interface LightJson { kind: "point" | "spot" | "rect"; pos: number[]; dir?: number[]; radius?: number; size?: number[]; right?: number[]; angle?: number[]; lumens: number; color?: number[]; kelvin?: number; when?: string | number[]; why?: string; /** in a room, behind glass */ inside?: boolean }
export interface SceneJson { scene: string; tris: number; verts: number; instances: number; families: string[]; classes: number[]; layers: number[]; materials: string[]; meshes: string[]; lights: LightJson[]; movers?: string[]; moving?: { name: string; node: number; tri: number; box: number[] }[] }
export interface Scene {
  json: SceneJson; verts: GPUBuffer; tris: GPUBuffer; nodes: GPUBuffer; btris: GPUBuffer; words: GPUBuffer;
  /** where in `words`, in fours */ at: { inst: number; mats: number; recs: number; refs: number; tlas: number; lights: number; grid: number; air: number };
  textures: GPUTexture[]; bytes: number; /** nodes of the tree over what stands still */ tops: number;
}
/** Room behind the instances and their tree for what moves. */
const SPARE = 512;
export const MOST_LIGHTS = 65536, MOVING_LIGHTS = 64;
const TREE_WORDS = MOST_LIGHTS * 16;
/** Lamps that shine into the air near the eye. */
export const AIR = 32;

const spare = (n: string) => (n === "inst" ? SPARE * 8 : n === "tlas" ? (SPARE + 1) * 4 : 0);

async function pour(url: string, sink: (part: Uint8Array<ArrayBuffer>, at: number) => void, step: (n: number) => void, bytes = 0) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); const flow = url.endsWith(".gz") ? r.body!.pipeThrough(new DecompressionStream("gzip")) : r.body!;
  const size = bytes || Number(r.headers.get("content-length")), read = flow.getReader(); let hold = new Uint8Array(1 << 22), n = 0, at = 0;
  for (;;) {
    const { done, value } = await read.read(); if (done) break; let from = 0; step(value.length);
    while (from < value.length) { const k = Math.min(hold.length - n, value.length - from); hold.set(value.subarray(from, from + k), n); n += k; from += k; if (n === hold.length) { sink(hold, at); at += n; n = 0; } }
  }
  if (n) sink(hold.subarray(0, (n + 3) & ~3), at);
  if (size && at + n !== size) throw new Error(`${url}: ${at + n} of ${size} bytes`);
}

/** Loads a scene that was made small for the line (engine/tools/ship.ts): the card gives it its full size. */
async function loadSmall(device: GPUDevice, base: string, json: SceneJson & { small: Small; pics: Pic[] }, progress: (share: number, what: string) => void): Promise<Scene> {
  const { small } = json, sent = Object.values(small.sent).reduce((a, b) => a + b, 0), pics = json.pics.reduce((a, p) => a + p.bytes, 0), all = sent + pics; let got = 0, saidAt = 0;
  const step = (what: string, share = 1) => (n: number) => { got += n * share; const now = performance.now(); if (now - saidAt > 100) { saidAt = now; progress(got / all, what); } };
  const S = GPUBufferUsage.STORAGE, D = GPUBufferUsage.COPY_DST, buf = (size: number, label = "", more = 0) => device.createBuffer({ label, size: Math.max(16, Math.ceil(size / 16) * 16), usage: S | D | more });
  const module = device.createShaderModule({ code: unpackCode }), layout = device.createBindGroupLayout({ entries: [0, 1, 2, 3, 4, 5].map((binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: binding === 0 ? "uniform" : binding === 2 ? "storage" : "read-only-storage" } as GPUBufferBindingLayout })) });
  const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] }), pipes: Record<string, GPUComputePipeline> = {}, none = [0, 1, 2, 3].map(() => buf(16));
  const run = async (entry: string, count: number, from: GPUBuffer, to: GPUBuffer, first = 0, blocks = none[0], v = none[1], t = none[2]) => {
    const pipe = (pipes[entry] ??= await device.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: entry } })), u = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | D }); device.queue.writeBuffer(u, 0, new Uint32Array([count, first, 0, 0]));
    const e = device.createCommandEncoder(), p = e.beginComputePass(), g = Math.ceil(count / 256); p.setPipeline(pipe); p.setBindGroup(0, device.createBindGroup({ layout, entries: [u, from, to, blocks, v, t].map((b, binding) => ({ binding, resource: { buffer: b } })) })); p.dispatchWorkgroups(Math.min(g, 32768), Math.ceil(g / 32768)); p.end(); device.queue.submit([e.finish()]); u.destroy();
  };
  /** One file, its bytes woven back into words; into `to` from word `first`, or into a buffer of its own. */
  const words = async (f: string, to?: GPUBuffer, first = 0, more = 0) => {
    const n = small.files[f], raw = buf(n, f); await pour(`${base}/${f}.gz`, (p, at) => device.queue.writeBuffer(raw, at, p), step("shapes", small.sent[f] / n), n); const out = to ?? buf(n, f, more); await run("weave", n / 4, raw, out, first); raw.destroy(); return out;
  };
  const off: Record<string, number> = {}; let w = 0; for (const n of ["inst", "mats", "recs", "texrefs", "tlas"]) { off[n] = w; w += Math.ceil(small.files[n] / 16) + spare(n); } const lights = w; w += MOST_LIGHTS * 4; const grid = w; w += TREE_WORDS / 4; const air = w; w += AIR * 2;
  const wordsBuf = buf(w * 16, "words"); await Promise.all(["inst", "mats", "recs", "texrefs", "tlas"].map((n) => words(n, wordsBuf, off[n] * 4)));
  // the big ones come in pieces
  const pieces = async (f: string, k: number) => { let n = 0; const at: number[] = []; for (let i = 0; i < k; i++) { at.push(n); n += small.files[`${f}${i}`]; } const out = buf(n, f); await Promise.all(at.map((a, i) => words(`${f}${i}`, out, a / 4))); return out; };
  const [c, cb, t, tb, n0] = await Promise.all([pieces("corners", 6), words("cornerblocks"), pieces("triangles", 4), words("triangleblocks"), pieces("nodes", 4)]);
  const verts = buf(small.corners * 32, "verts"), tris = buf(small.triangles * 16, "tris"), nodes = buf(small.nodes * 80, "nodes"), btris = buf(small.triangles * 48, "btris"), matsOnly = buf(small.files.mats, "mats");
  await run("corners", small.corners, c, verts, 0, cb); await run("triangles", small.triangles, t, tris, 0, tb); await run("turn", small.nodes * 20, n0, nodes); await words("mats", matsOnly); await run("edges", small.triangles, matsOnly, btris, 0, none[0], verts, tris);
  await device.queue.onSubmittedWorkDone(); for (const b of [c, cb, t, tb, n0, matsOnly]) b.destroy();
  const textures = await loadPictures(device, base, json, step("pictures"));
  return { json, verts, tris, nodes, btris, words: wordsBuf, at: { inst: off.inst, mats: off.mats, recs: off.recs, refs: off.texrefs, tlas: off.tlas, lights, grid, air }, textures, bytes: all, tops: small.files.tlas / 64 };
}
interface Small { corners: number; triangles: number; nodes: number; files: Record<string, number>; sent: Record<string, number> }
interface Pic { class: number; layer: number; use: string; file: string; at: number; bytes: number }

/** Fetches the pictures, lets the browser open them, and has the card make their smaller steps and pack them. */
async function loadPictures(device: GPUDevice, base: string, json: SceneJson & { pics: Pic[] }, step: (n: number) => void): Promise<GPUTexture[]> {
  const module = device.createShaderModule({ code: pictureCode }), T = GPUTextureUsage, B = GPUBufferUsage, C = GPUShaderStage.COMPUTE;
  const lay = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: "uniform", hasDynamicOffset: true } }, { binding: 1, visibility: C, texture: {} }, { binding: 2, visibility: C, storageTexture: { format: "rgba8unorm" } }, { binding: 3, visibility: C, buffer: { type: "storage" } }] }), pl = device.createPipelineLayout({ bindGroupLayouts: [lay] });
  const [copy, half, pack] = await Promise.all(["copy", "half_", "pack"].map((entryPoint) => device.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint } })));
  const out = json.classes.map((size, c) => device.createTexture({ label: `pictures ${size}`, size: json.layers[c] ? [size, size, json.layers[c]] : [4, 4, 1], mipLevelCount: json.layers[c] ? Math.log2(size) + 1 : 1, format: "bc7-rgba-unorm", viewFormats: ["bc7-rgba-unorm-srgb"], usage: T.TEXTURE_BINDING | T.COPY_DST }));
  const spare = device.createTexture({ size: [1, 1], format: "rgba8unorm", usage: T.STORAGE_BINDING | T.TEXTURE_BINDING }), spareBuf = device.createBuffer({ size: 16, usage: B.STORAGE });
  const uses = ["color", "cutout", "detail", "linear"], bags = new Map<string, Promise<Blob>>(), blob = (f: string) => { let b = bags.get(f); if (!b) { b = fetch(`${base}/${f}`).then((r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.blob(); }); if (f.includes("bag_")) bags.set(f, b); } return b; };
  // a place to work for each size, reused
  const bench = new Map<number, { raw: GPUTexture; work: GPUTexture; packed: GPUBuffer; how: GPUBuffer }>(), at = (size: number) => { let b = bench.get(size); if (!b) { b = { raw: device.createTexture({ size: [size, size], format: "rgba8unorm", usage: T.TEXTURE_BINDING | T.COPY_DST | T.RENDER_ATTACHMENT }), work: device.createTexture({ size: [size, size], mipLevelCount: Math.log2(size) + 1, format: "rgba8unorm", usage: T.TEXTURE_BINDING | T.STORAGE_BINDING }), packed: device.createBuffer({ size: size * size * 2, usage: B.STORAGE | B.COPY_SRC }), how: device.createBuffer({ size: 256 * 16, usage: B.UNIFORM | B.COPY_DST }) }; bench.set(size, b); } return b; };
  const one = (p: Pic, image: ImageBitmap) => {
    const size = json.classes[p.class], { raw, work, packed, how } = at(size), steps = Math.log2(size) + 1, use = uses.indexOf(p.use), h = new Uint32Array(64 * 16), hf = new Float32Array(h.buffer), row = (b: number) => Math.max(256, b * 16), firsts: number[] = [];
    device.queue.copyExternalImageToTexture({ source: image }, { texture: raw, premultipliedAlpha: false }, [size, size]); image.close(); let first = 0;
    for (let m = 0; m < steps; m++) { const s = Math.max(1, size >> m), b = Math.max(1, s / 4); firsts.push(first); h.set([s, use, 0, first], m * 64); hf[m * 64 + 2] = use === 1 ? 1 + 0.12 * m : 1; first += (row(b) / 16) * b; first = Math.ceil(first / 16) * 16; }
    device.queue.writeBuffer(how, 0, h); const e = device.createCommandEncoder(), pass = e.beginComputePass(), view = (m: number) => work.createView({ baseMipLevel: m, mipLevelCount: 1 });
    const go = (pipe: GPUComputePipeline, m: number, src: GPUTextureView, dst: GPUTextureView, buf: GPUBuffer, n: number) => { pass.setPipeline(pipe); pass.setBindGroup(0, device.createBindGroup({ layout: lay, entries: [{ binding: 0, resource: { buffer: how, size: 16 } }, { binding: 1, resource: src }, { binding: 2, resource: dst }, { binding: 3, resource: { buffer: buf } }] }), [m * 256]); pass.dispatchWorkgroups(n, n); };
    go(copy, 0, raw.createView(), view(0), spareBuf, Math.ceil(size / 8)); for (let m = 1; m < steps; m++) go(half, m, view(m - 1), view(m), spareBuf, Math.ceil(Math.max(1, size >> m) / 8));
    for (let m = 0; m < steps; m++) go(pack, m, view(m), spare.createView(), packed, Math.ceil(Math.max(1, (size >> m) / 4) / 4)); pass.end();
    for (let m = 0; m < steps; m++) { const b = Math.max(1, (size >> m) / 4); e.copyBufferToTexture({ buffer: packed, offset: firsts[m] * 16, bytesPerRow: row(b), rowsPerImage: b }, { texture: out[p.class], mipLevel: m, origin: [0, 0, p.layer] }, [b * 4, b * 4, 1]); }
    device.queue.submit([e.finish()]);
  };
  const todo = json.pics.slice().sort((a, b) => b.bytes - a.bytes); let i = 0, n = 0;
  await Promise.all(Array.from({ length: 10 }, async () => { while (i < todo.length) { const p = todo[i++], b = await blob(p.file), image = await createImageBitmap(b.slice(p.at, p.at + p.bytes, "image/avif"), { premultiplyAlpha: "none", colorSpaceConversion: "none" }); one(p, image); step(p.bytes); if (++n % 24 === 0) await device.queue.onSubmittedWorkDone(); } }));
  await device.queue.onSubmittedWorkDone(); for (const b of bench.values()) { b.raw.destroy(); b.work.destroy(); b.packed.destroy(); b.how.destroy(); } spare.destroy(); return out;
}

export async function loadScene(device: GPUDevice, base: string, progress: (share: number, what: string) => void): Promise<Scene> {
  const json = await (await fetch(`${base}/scene.json`)).json() as SceneJson, sizes: Record<string, number> = {}; if ("small" in json) return loadSmall(device, base, json as SceneJson & { small: Small; pics: Pic[] }, progress);
  const names = ["verts", "tris", "nodes", "btris", "inst", "mats", "recs", "texrefs", "tlas", ...json.classes.map((c) => `tex_${c}`)];
  await Promise.all(names.map(async (n) => { sizes[n] = Number((await fetch(`${base}/${n}.bin`, { method: "HEAD" })).headers.get("content-length")); }));
  const all = Object.values(sizes).reduce((a, b) => a + b, 0); let got = 0;
  const step = (what: string) => (n: number) => { got += n; progress(got / all, what); };
  const big = async (n: string) => { const b = device.createBuffer({ label: n, size: sizes[n], usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); await pour(`${base}/${n}.bin`, (p, at) => device.queue.writeBuffer(b, at, p), step("shapes")); return b; };
  const verts = await big("verts"), tris = await big("tris"), nodes = await big("nodes"), btris = await big("btris");
  const small = ["inst", "mats", "recs", "texrefs", "tlas"], off: Record<string, number> = {}; let w = 0;
  for (const n of small) { off[n] = w; w += Math.ceil(sizes[n] / 16) + spare(n); }
  const lights = w; w += MOST_LIGHTS * 4; const grid = w; w += TREE_WORDS / 4; const air = w; w += AIR * 2;
  const words = device.createBuffer({ label: "words", size: w * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  for (const n of small) await pour(`${base}/${n}.bin`, (p, at) => device.queue.writeBuffer(words, off[n] * 16 + at, p), step("shapes"));
  const textures: GPUTexture[] = [];
  for (let c = 0; c < json.classes.length; c++) {
    const size = json.classes[c], layers = json.layers[c], steps = Math.log2(size) + 1, none = !layers;
    const t = device.createTexture({ label: `pictures ${size}`, size: none ? [4, 4, 1] : [size, size, layers], mipLevelCount: none ? 1 : steps, format: "bc7-rgba-unorm", viewFormats: ["bc7-rgba-unorm-srgb"], usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    textures.push(t); if (none) continue;
    // the file is one layer after the other, each with all its steps, big to small
    const plan: { m: number; b: number; bytes: number }[] = []; for (let m = 0; m < steps; m++) { const b = Math.max(1, (size >> m) / 4); plan.push({ m, b, bytes: b * b * 16 }); }
    let layer = 0, k = 0, n = 0, hold = new Uint8Array(plan[0].bytes);
    await pour(`${base}/tex_${size}.bin`, (p) => {
      let from = 0;
      while (from < p.length && layer < layers) {
        const { m, b, bytes } = plan[k], take = Math.min(bytes - n, p.length - from); hold.set(p.subarray(from, from + take), n); n += take; from += take;
        if (n < bytes) break;
        device.queue.writeTexture({ texture: t, mipLevel: m, origin: [0, 0, layer] }, hold, { bytesPerRow: b * 16, rowsPerImage: b }, [b * 4, b * 4, 1]); n = 0; if (++k === plan.length) { k = 0; layer++; }
      }
    }, step("pictures"));
  }
  await device.queue.onSubmittedWorkDone();
  return { json, verts, tris, nodes, btris, words, at: { inst: off.inst, mats: off.mats, recs: off.recs, refs: off.texrefs, tlas: off.tlas, lights, grid, air }, textures, bytes: all, tops: sizes.tlas / 64 };
}

/** Colour of a glowing body, brightest channel 1 (fit by Tanner Helland, made linear). */
export function kelvin(k: number): number[] {
  const t = k / 100, c = (v: number) => Math.min(255, Math.max(0, v)) / 255;
  const r = t <= 66 ? 1 : c(329.7 * (t - 60) ** -0.1332), g = t <= 66 ? c(99.47 * Math.log(t) - 161.1) : c(288.1 * (t - 60) ** -0.0755), b = t >= 66 ? 1 : t <= 19 ? 0 : c(138.5 * Math.log(t - 10) - 305);
  return [r, g, b].map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
}
const on = (l: LightJson, hour: number, night: number) => l.when === undefined || l.when === "always" || (l.when === "night" ? night > 0.35 : Array.isArray(l.when) && (l.when[0] <= l.when[1] ? hour >= l.when[0] && hour < l.when[1] : hour >= l.when[0] || hour < l.when[1]));

/** Puts the lights of this hour into `words`. Returns how many burn, and where the trees over those in the open and those in rooms begin, with their numbers. */
export function placeLights(device: GPUDevice, s: Scene, hour: number, night: number): { n: number; trees: [number, number, number, number]; open: Float32Array<ArrayBuffer> } {
  const none = new URLSearchParams(location.search).has("nolamps"), burn = none ? [] : s.json.lights.filter((l) => on(l, hour, night)).slice(0, MOST_LIGHTS - MOVING_LIGHTS), n = burn.length, f = new Float32Array(Math.max(1, n) * 16), power = new Float32Array(n);
  burn.forEach((l, i) => {
    const o = i * 16, col = l.color ?? kelvin(l.kelvin ?? 3000), sum = 0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2], kind = l.kind === "rect" ? 2 : l.kind === "spot" ? 1 : 0, d = l.dir ?? [0, -1, 0], dl = Math.hypot(d[0], d[1], d[2]) || 1;
    const [a0, a1] = (l.angle ?? [30, 60]).map((a) => Math.cos((a * Math.PI) / 180)); let k: number;
    if (kind === 2) k = l.lumens / (Math.PI * l.size![0] * l.size![1]); else if (kind === 1) k = l.lumens / (2 * Math.PI * (1 - (a0 + a1) / 2)); else k = l.lumens / (4 * Math.PI);
    f.set([l.pos[0], l.pos[1], l.pos[2], kind, d[0] / dl, d[1] / dl, d[2] / dl, Math.max(l.radius ?? 0.05, 0.01), (col[0] / sum) * k, (col[1] / sum) * k, (col[2] / sum) * k, a0], o);
    if (kind === 2) { const r = l.right ?? [1, 0, 0], rl = Math.hypot(r[0], r[1], r[2]) || 1, hw = l.size![0] / 2; f.set([(r[0] / rl) * hw, (r[1] / rl) * hw, (r[2] / rl) * hw, l.size![1] / 2], o + 12); } else f[o + 15] = a1;
    power[i] = kind === 2 ? k * l.size![0] * l.size![1] : k;
  });
  device.queue.writeBuffer(s.words, s.at.lights * 16, f);
  // two trees over them, those in the open and those in rooms: every branch knows where its lamps are and how strong they are together, so that one can be drawn by chance
  // without looking at the others, and a wall in the street doesn't ask the lamps behind it
  const u = new Uint32Array(Math.max(1, 2 * n) * 8), g = new Float32Array(u.buffer); let used = 0;
  const grow = (ids: number[]) => {
    const root = used++, stack: [number, number, number][] = [[root, 0, ids.length]];
    while (stack.length) {
      const [k, a, b] = stack.pop()!, o = k * 8, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]; let w = 0;
      for (let i = a; i < b; i++) { const p = burn[ids[i]].pos; w += power[ids[i]]; for (let c = 0; c < 3; c++) { if (p[c] < lo[c]) lo[c] = p[c]; if (p[c] > hi[c]) hi[c] = p[c]; } }
      g.set([...lo, w, ...hi], o);
      if (b - a === 1) { u[o + 7] = (0x80000000 | ids[a]) >>> 0; continue; }
      const e = hi.map((v, c) => v - lo[c]), ax = e[0] > e[1] ? (e[0] > e[2] ? 0 : 2) : e[1] > e[2] ? 1 : 2, mid = (lo[ax] + hi[ax]) / 2; let i = a, j = b - 1;
      while (i <= j) if (burn[ids[i]].pos[ax] < mid) i++; else { const t = ids[i]; ids[i] = ids[j]; ids[j--] = t; }
      if (i === a || i === b) i = (a + b) >> 1;
      u[o + 7] = used; stack.push([used + 1, i, b], [used, a, i]); used += 2;
    }
    return s.at.grid + root * 2;
  };
  const open: number[] = [], rooms: number[] = []; burn.forEach((l, i) => (l.inside ?? /^(flat|hotel room|office|shop|room|pendant|ceiling|table_lamp)/.test(l.why ?? "") ? rooms : open).push(i));
  // the shader takes branch numbers from the start of `u`
  const trees: [number, number, number, number] = [open.length ? grow(open) : 0, open.length, rooms.length ? grow(rooms) : 0, rooms.length];
  device.queue.writeBuffer(s.words, s.at.grid * 16, u);
  // those in the open that are strong enough to light the air: place, strength, colour, whether they shine down
  const strong = open.filter((i) => power[i] > 25), air = new Float32Array(strong.length * 8); strong.forEach((i, k) => { air.set(f.subarray(i * 16, i * 16 + 3), k * 8); air[k * 8 + 3] = power[i]; air.set(f.subarray(i * 16 + 8, i * 16 + 11), k * 8 + 4); air[k * 8 + 7] = burn[i].kind === "spot" && (burn[i].dir?.[1] ?? -1) < -0.5 ? 1 : 0; if (burn[i].kind === "rect") for (let c = 4; c < 7; c++) air[k * 8 + c] *= burn[i].size![0] * burn[i].size![1]; });
  return { n, trees, open: air };
}
