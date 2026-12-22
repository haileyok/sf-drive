import { Pictures, type Pic } from "./pictures";
import { Stream } from "./stream";
import { LAMP, lampNumbers, type LightJson } from "./lamp";
import { fetchPacked } from "./packed";
import { wideTree } from "./tree";

/** Loads a packed scene (engine/tools/pack.ts) into the card's memory. */
export interface SceneJson { scene: string; tris: number; verts: number; instances: number; families: string[]; classes: number[]; layers: number[]; materials: string[]; meshes: string[]; /** in a scene in cells they come as numbers instead (lamps.bin) */ lights?: LightJson[]; movers?: string[]; moving?: { name: string; node: number; tri: number; box: number[] }[] }
export interface Scene {
  json: SceneJson; verts: GPUBuffer; tris: GPUBuffer; nodes: GPUBuffer; btris: GPUBuffer; words: GPUBuffer;
  /** where in `words`, in fours */ at: { inst: number; mats: number; recs: number; refs: number; tlas: number; lights: number; grid: number; air: number };
  textures: GPUTexture[]; bytes: number; /** the node above all, where rays begin; and where the places of what moves begin in the tree's list of things (`at.tlas`) */ top: number; moves: number; /** the city comes in cells */ stream?: Stream; pictures?: Pictures; /** all lamps, LAMP numbers each (src/lamp.ts) */ lamps: Float32Array<ArrayBuffer>;
}
/** Room behind the instances and their tree for what moves. */
export const SPARE = 512;
export const MOST_LIGHTS = 65536, MOVING_LIGHTS = 64;
export const TREE_WORDS = MOST_LIGHTS * 16;
/** Lamps that shine into the air near the eye. */
export const AIR = 32;

const spare = (n: string) => (n === "inst" ? SPARE * 8 : 0);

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

/** A scene in cells: first a coarse picture of everything round `eye`, the rest comes while one looks. */
async function loadCells(device: GPUDevice, base: string, json: SceneJson & { pics: Pic[] }, progress: (share: number, what: string) => void): Promise<Scene> {
  const q = new URLSearchParams(location.search), yaw = Number(q.get("yaw") ?? 135), eye: [number, number, number] = [Number(q.get("x") ?? 797) - 830, 0, Number(q.get("z") ?? 2193) - 2135], stream = await Stream.open(device, base, json, eye, yaw), s = stream.scene, o = stream.opening, small = o ? o.pics.reduce((a, p) => a + p[3], 0) : json.pics.reduce((a, p) => a + p.small[2], 0); let got = 0;
  const tick = setInterval(() => progress((stream.bytes + got) / Math.max(1, stream.bytes + stream.left().first + small), "city"), 150), pictures = new Pictures(device, base, json.pics, json.classes, s.words);
  const shapes = stream.begin(eye, yaw), lamps = fetchPacked(`${base}/lamps.bin`).then(async (r) => new Float32Array(await r.arrayBuffer()));
  // in a material's 32 words the third, fourth, fifth and sixth name pictures (wgsl/lib.wgsl), and the list for those with more
  await pictures.start([{ data: stream.mats, at: s.at.mats * 16, is: (i) => (i & 31) >= 2 && (i & 31) <= 5 }, { data: stream.refs, at: s.at.refs * 16, is: () => true }], (n) => { got += n; }, o?.pics);
  await shapes; clearInterval(tick); s.textures = pictures.textures; s.pictures = pictures; s.lamps = await lamps; s.bytes = stream.bytes + pictures.bytes; return s;
}

const numbersOf = (l: LightJson[]) => { const f = new Float32Array(l.length * LAMP); l.forEach((q, i) => lampNumbers(q, f, i * LAMP)); return f; };

export async function loadScene(device: GPUDevice, base: string, progress: (share: number, what: string) => void): Promise<Scene> {
  const json = await (await fetchPacked(`${base}/scene.json`)).json() as SceneJson, sizes: Record<string, number> = {}; if ("cells" in json) return loadCells(device, base, json as unknown as SceneJson & { pics: Pic[] }, progress);
  const names = ["verts", "tris", "nodes", "btris", "inst", "mats", "recs", "texrefs", ...json.classes.map((c) => `tex_${c}`)];
  await Promise.all(names.map(async (n) => { sizes[n] = Number((await fetch(`${base}/${n}.bin`, { method: "HEAD" })).headers.get("content-length")); }));
  const all = Object.values(sizes).reduce((a, b) => a + b, 0); let got = 0;
  const step = (what: string) => (n: number) => { got += n; progress(got / all, what); };
  const big = async (n: string, more = 0) => { const b = device.createBuffer({ label: n, size: sizes[n] + more, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); await pour(`${base}/${n}.bin`, (p, at) => device.queue.writeBuffer(b, at, p), step("shapes")); return b; };
  const verts = await big("verts"), tris = await big("tris"), btris = await big("btris");
  // the tree over the things, from their boxes
  const inst = new Uint32Array(await (await fetch(`${base}/inst.bin`)).arrayBuffer()), shapes = new Uint32Array(await (await fetch(`${base}/meshat.bin`)).arrayBuffer()), I = new Float32Array(inst.buffer), Q = new Float32Array(shapes.buffer), at = new Map<number, number>(), things = inst.length / 32, box = new Float32Array(things * 6); for (let i = 0; i < shapes.length; i += 8) at.set(shapes[i], i);
  for (let i = 0; i < things; i++) { const o = i * 32, b = at.get(inst[o + 24])! + 2; for (let g = 0; g < 3; g++) { const x = I[o + 12 + g * 4], y = I[o + 13 + g * 4], z = I[o + 14 + g * 4], m = I[o + 15 + g * 4] + (x * (Q[b] + Q[b + 3]) + y * (Q[b + 1] + Q[b + 4]) + z * (Q[b + 2] + Q[b + 5])) / 2, h = (Math.abs(x) * (Q[b + 3] - Q[b]) + Math.abs(y) * (Q[b + 4] - Q[b + 1]) + Math.abs(z) * (Q[b + 5] - Q[b + 2])) / 2 + 0.002; box[i * 6 + g] = m - h; box[i * 6 + 3 + g] = m + h; } }
  const wide = wideTree(box), top = sizes.nodes / 80, nodes = await big("nodes", wide.nodes.byteLength), moves = wide.table.length; device.queue.writeBuffer(nodes, top * 80, wide.nodes);
  const small = ["inst", "mats", "recs", "texrefs"], off: Record<string, number> = {}; let w = 0;
  for (const n of small) { off[n] = w; w += Math.ceil(sizes[n] / 16) + spare(n); } const tlas = w; w += moves / 4 + SPARE / 4;
  const lights = w; w += MOST_LIGHTS * 4; const grid = w; w += TREE_WORDS / 4; const air = w; w += AIR * 2;
  const words = device.createBuffer({ label: "words", size: w * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  for (const n of small) await pour(`${base}/${n}.bin`, (p, at) => device.queue.writeBuffer(words, off[n] * 16 + at, p), step("shapes"));
  device.queue.writeBuffer(words, tlas * 16, wide.table); const textures: GPUTexture[] = [];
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
  return { json, verts, tris, nodes, btris, words, at: { inst: off.inst, mats: off.mats, recs: off.recs, refs: off.texrefs, tlas, lights, grid, air }, textures, bytes: all, top, moves, lamps: numbersOf(json.lights ?? []) };
}

const on = (F: Float32Array, o: number, hour: number, night: number) => { const a = F[o + 16], b = F[o + 17]; return a < 0 ? night > 0.35 : a === b ? true : a < b ? hour >= a && hour < b : hour >= a || hour < b; };
/** How far lamps in rooms and lamps in the open are taken along; the strong ones in the open further. */
const ROOMS = 150, OPEN = 420;

/** Puts the lights of this hour round `eye` into `words`. Returns how many burn, and where the trees over those in the open and those in rooms begin, with their numbers. */
export function placeLights(device: GPUDevice, s: Scene, hour: number, night: number, eye: [number, number]): { n: number; trees: [number, number, number, number]; open: Float32Array<ArrayBuffer> } {
  const F = s.lamps, all = F.length / LAMP, none = new URLSearchParams(location.search).has("nolamps"), burn: number[] = [];
  for (let i = 0; i < all && !none; i++) { const o = i * LAMP; if (!on(F, o, hour, night)) continue; const dx = F[o] - eye[0], dz = F[o + 2] - eye[1], d2 = dx * dx + dz * dz; if (d2 > (F[o + 18] ? ROOMS * ROOMS : Math.max(OPEN * OPEN, F[o + 19] * 900))) continue; burn.push(o); if (burn.length >= MOST_LIGHTS - MOVING_LIGHTS) break; }
  const n = burn.length, f = new Float32Array(Math.max(1, n) * 16), power = new Float32Array(n); burn.forEach((o, i) => { f.set(F.subarray(o, o + 16), i * 16); power[i] = F[o + 19]; });
  device.queue.writeBuffer(s.words, s.at.lights * 16, f);
  // two trees over them, those in the open and those in rooms: every branch knows where its lamps are and how strong they are together, so that one can be drawn by chance
  // without looking at the others, and a wall in the street doesn't ask the lamps behind it
  const u = new Uint32Array(Math.max(1, 2 * n) * 8), g = new Float32Array(u.buffer); let used = 0;
  const grow = (ids: number[]) => {
    const root = used++, stack: [number, number, number][] = [[root, 0, ids.length]];
    while (stack.length) {
      const [k, a, b] = stack.pop()!, o = k * 8, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]; let w = 0;
      for (let i = a; i < b; i++) { const p = ids[i] * 16; w += power[ids[i]]; for (let c = 0; c < 3; c++) { if (f[p + c] < lo[c]) lo[c] = f[p + c]; if (f[p + c] > hi[c]) hi[c] = f[p + c]; } }
      g.set([...lo, w, ...hi], o);
      if (b - a === 1) { u[o + 7] = (0x80000000 | ids[a]) >>> 0; continue; }
      const e = hi.map((v, c) => v - lo[c]), ax = e[0] > e[1] ? (e[0] > e[2] ? 0 : 2) : e[1] > e[2] ? 1 : 2, mid = (lo[ax] + hi[ax]) / 2; let i = a, j = b - 1;
      while (i <= j) if (f[ids[i] * 16 + ax] < mid) i++; else { const t = ids[i]; ids[i] = ids[j]; ids[j--] = t; }
      if (i === a || i === b) i = (a + b) >> 1;
      u[o + 7] = used; stack.push([used + 1, i, b], [used, a, i]); used += 2;
    }
    return s.at.grid + root * 2;
  };
  const open: number[] = [], rooms: number[] = []; burn.forEach((o, i) => (F[o + 18] ? rooms : open).push(i));
  // the shader takes branch numbers from the start of `u`
  const trees: [number, number, number, number] = [open.length ? grow(open) : 0, open.length, rooms.length ? grow(rooms) : 0, rooms.length];
  device.queue.writeBuffer(s.words, s.at.grid * 16, u);
  // those in the open that are strong enough to light the air: place, strength, colour, whether they shine down
  const strong = open.filter((i) => power[i] > 25), air = new Float32Array(strong.length * 8); strong.forEach((i, k) => { air.set(f.subarray(i * 16, i * 16 + 3), k * 8); air[k * 8 + 3] = power[i]; air.set(f.subarray(i * 16 + 8, i * 16 + 11), k * 8 + 4); const o = i * 16; air[k * 8 + 7] = f[o + 3] === 1 && f[o + 5] < -0.5 ? 1 : 0; if (f[o + 3] === 2) { const a = 4 * Math.hypot(f[o + 12], f[o + 13], f[o + 14]) * f[o + 15]; for (let c = 4; c < 7; c++) air[k * 8 + c] *= a; } });
  return { n, trees, open: air };
}
