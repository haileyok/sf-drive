/** Loads a packed scene (engine/tools/pack.ts) into the card's memory. */
export interface LightJson { kind: "point" | "spot" | "rect"; pos: number[]; dir?: number[]; radius?: number; size?: number[]; right?: number[]; angle?: number[]; lumens: number; color?: number[]; kelvin?: number; when?: string | number[]; why?: string; /** in a room, behind glass */ inside?: boolean }
export interface SceneJson { scene: string; tris: number; verts: number; instances: number; families: string[]; classes: number[]; layers: number[]; materials: string[]; meshes: string[]; lights: LightJson[] }
export interface Scene {
  json: SceneJson; verts: GPUBuffer; tris: GPUBuffer; nodes: GPUBuffer; btris: GPUBuffer; words: GPUBuffer;
  /** where in `words`, in fours */ at: { inst: number; mats: number; recs: number; refs: number; tlas: number; lights: number; grid: number };
  textures: GPUTexture[]; bytes: number;
}
const MOST_LIGHTS = 65536, TREE_WORDS = MOST_LIGHTS * 16;

async function pour(url: string, sink: (part: Uint8Array<ArrayBuffer>, at: number) => void, step: (n: number) => void) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const size = Number(r.headers.get("content-length")), read = r.body!.getReader(); let hold = new Uint8Array(1 << 22), n = 0, at = 0;
  for (;;) {
    const { done, value } = await read.read(); if (done) break; let from = 0; step(value.length);
    while (from < value.length) { const k = Math.min(hold.length - n, value.length - from); hold.set(value.subarray(from, from + k), n); n += k; from += k; if (n === hold.length) { sink(hold, at); at += n; n = 0; } }
  }
  if (n) sink(hold.subarray(0, (n + 3) & ~3), at);
  if (size && at + n !== size) throw new Error(`${url}: ${at + n} of ${size} bytes`);
}

export async function loadScene(device: GPUDevice, base: string, progress: (share: number, what: string) => void): Promise<Scene> {
  const json = await (await fetch(`${base}/scene.json`)).json() as SceneJson, sizes: Record<string, number> = {};
  const names = ["verts", "tris", "nodes", "btris", "inst", "mats", "recs", "texrefs", "tlas", ...json.classes.map((c) => `tex_${c}`)];
  await Promise.all(names.map(async (n) => { sizes[n] = Number((await fetch(`${base}/${n}.bin`, { method: "HEAD" })).headers.get("content-length")); }));
  const all = Object.values(sizes).reduce((a, b) => a + b, 0); let got = 0;
  const step = (what: string) => (n: number) => { got += n; progress(got / all, what); };
  const big = async (n: string) => { const b = device.createBuffer({ label: n, size: sizes[n], usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); await pour(`${base}/${n}.bin`, (p, at) => device.queue.writeBuffer(b, at, p), step("shapes")); return b; };
  const verts = await big("verts"), tris = await big("tris"), nodes = await big("nodes"), btris = await big("btris");
  const small = ["inst", "mats", "recs", "texrefs", "tlas"], off: Record<string, number> = {}; let w = 0;
  for (const n of small) { off[n] = w; w += Math.ceil(sizes[n] / 16); }
  const lights = w; w += MOST_LIGHTS * 4; const grid = w; w += TREE_WORDS / 4;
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
  return { json, verts, tris, nodes, btris, words, at: { inst: off.inst, mats: off.mats, recs: off.recs, refs: off.texrefs, tlas: off.tlas, lights, grid }, textures, bytes: all };
}

/** Colour of a glowing body, brightest channel 1 (fit by Tanner Helland, made linear). */
export function kelvin(k: number): number[] {
  const t = k / 100, c = (v: number) => Math.min(255, Math.max(0, v)) / 255;
  const r = t <= 66 ? 1 : c(329.7 * (t - 60) ** -0.1332), g = t <= 66 ? c(99.47 * Math.log(t) - 161.1) : c(288.1 * (t - 60) ** -0.0755), b = t >= 66 ? 1 : t <= 19 ? 0 : c(138.5 * Math.log(t - 10) - 305);
  return [r, g, b].map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
}
const on = (l: LightJson, hour: number, night: number) => l.when === undefined || l.when === "always" || (l.when === "night" ? night > 0.35 : Array.isArray(l.when) && (l.when[0] <= l.when[1] ? hour >= l.when[0] && hour < l.when[1] : hour >= l.when[0] || hour < l.when[1]));

/** Puts the lights of this hour into `words`. Returns how many burn, and where the trees over those in the open and those in rooms begin, with their numbers. */
export function placeLights(device: GPUDevice, s: Scene, hour: number, night: number): { n: number; trees: [number, number, number, number] } {
  const none = new URLSearchParams(location.search).has("nolamps"), burn = none ? [] : s.json.lights.filter((l) => on(l, hour, night)).slice(0, MOST_LIGHTS), n = burn.length, f = new Float32Array(Math.max(1, n) * 16), power = new Float32Array(n);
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
  return { n, trees };
}
